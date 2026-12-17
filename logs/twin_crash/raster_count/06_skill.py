# KIND: skill
import math
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import regionprops
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {
    "name": "raster_count",
    "task": "raster_count",
    "instrument": "TEM",
    "description": "Counts gold particles in a region: spreads the beam, measures the image axes with stage "
                   "moves, tracks position by image registration, tiles the region at higher magnification "
                   "and counts every particle once.",
    "parameters": {"region_nm": "[x0, y0, x1, y1] in nm, stage frame"},
}

C2_FOCUS = 0.479      # C2 value where the beam is smallest
MIN_CONTRAST = 0.10   # least darkness of a particle relative to its background
MIN_D_NM = 2.5
MAX_D_NM = 60.0


def grab(m, size, exp=0.2):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    a = np.asarray(im.data).astype(float)
    return a, im.metadata.binary_result.pixel_size.x * 1e9


def set_mag(m, nominal):
    v = min(list(m.optics.magnification.available_values), key=lambda q: abs(q.nominal - nominal))
    m.optics.magnification.value = v
    return v.nominal


def stage(m):
    p = m.specimen.stage.position
    return np.array([p.x, p.y]) * 1e9


def move(m, xy):
    m.specimen.stage.absolute_move(StagePosition(x=float(xy[0]) * 1e-9, y=float(xy[1]) * 1e-9))


def darkness(a, px):
    """1 - image / local background (0 where unlit), and the lit mask"""
    n = a.shape[0]
    f = 1
    while f < 8 and px * f * 2 <= 6.5:
        f *= 2
    small = a.reshape(n // f, f, n // f, f).mean((1, 3))
    bg = ndi.median_filter(small, size=11)
    lit = bg > 0.3 * np.percentile(bg, 99)
    lit = ndi.binary_erosion(lit, iterations=3, border_value=1)
    if f > 1:
        g = (np.arange(n) + 0.5) / f - 0.5
        yy, xx = np.meshgrid(g, g, indexing="ij")
        bg = ndi.map_coordinates(bg, [yy, xx], order=1, mode="nearest")
        lit = np.kron(lit, np.ones((f, f))) > 0.5
    return np.where(lit, 1 - a / np.maximum(bg, 1), 0.0), lit


def feat(d, sig=0.7):
    f = np.clip(ndi.gaussian_filter(d, sig), -0.2, 0.6)
    return f - f.mean()


def register(fa, fb, centre, rmax, rmin=0.0):
    """displacement (dx, dy) px of features from fa to fb, searched rmin..rmax px from centre"""
    n = fa.shape[0]
    s = (2 * n, 2 * n)
    c = np.fft.irfft2(np.conj(np.fft.rfft2(fa, s)) * np.fft.rfft2(fb, s), s)
    k = np.fft.fftfreq(2 * n, 1.0 / (2 * n))
    dist = np.hypot(k[None, :] - centre[0], k[:, None] - centre[1])
    ok = (dist <= rmax) & (dist >= rmin)
    v = c[ok]
    i, j = np.unravel_index(np.argmax(np.where(ok, c, -np.inf)), c.shape)
    q = (c[i, j] - v.mean()) / (v.std() + 1e-12)
    return np.array([k[j], k[i]]), float(q)


def spread_beam(m):
    c0 = m.optics.intensity
    delta = c0 - C2_FOCUS
    if abs(delta) < 0.005:
        delta = -0.022
    best = (-1.0, c0)
    for k in (3.0, 3.7, 4.6, 6.0, 8.0):
        c2 = float(np.clip(C2_FOCUS + k * delta, 0.05, 0.95))
        m.optics.intensity = c2
        a, px = grab(m, 512)
        f = float(darkness(a, px)[1].mean())
        if f > best[0]:
            best = (f, c2)
        if f > 0.97:
            break
    m.optics.intensity = best[1]
    return best


def measure_axes(m, toward, size):
    """orthogonal matrix O: stage frame (nm) -> image frame (nm), and tracking state"""
    s = [stage(m)]
    a, px = grab(m, size)
    f = [feat(darkness(a, px)[0])]
    L = 600.0
    sx = 1.0 if toward[0] >= 0 else -1.0
    sy = 1.0 if toward[1] >= 0 else -1.0
    D, S, Q = [], [], []
    for step in ((sx * L, 0.0), (0.0, sy * L)):
        move(m, s[-1] + np.array(step))
        s.append(stage(m))
        a, px = grab(m, size)
        f.append(feat(darkness(a, px)[0]))
        ds = s[-1] - s[-2]
        r = np.hypot(*ds) / px
        d, q = register(f[-2], f[-1], (0, 0), r * 1.2, r * 0.8)
        D.append(d * px)
        S.append(ds)
        Q.append(q)
    B = np.array(D).T @ np.linalg.inv(np.array(S).T)
    U, w, Vt = np.linalg.svd(B)
    good = bool(w.min() > 0.85 and w.max() < 1.15)
    O = -(U @ Vt)
    e = s[0] - O.T @ (D[0] + D[1])
    return O, good, w, Q, e, s[-1], f[-1], px


def components(sm, thr, px):
    lab, n = ndi.label(sm > thr)
    if n == 0:
        return lab, np.zeros((0, 2))
    idx = np.arange(1, n + 1)
    area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    d = np.sqrt(4 * area / math.pi) * px
    com = np.array(ndi.center_of_mass(sm, lab, idx)).reshape(-1, 2)[:, ::-1]
    return lab, com[(d >= MIN_D_NM) & (d <= MAX_D_NM)]


def detect(sm, thr, px):
    """particle centres (x, y) px; blobs with a waist are split"""
    lab, _ = components(sm, thr, px)
    out, diam = [], []
    for p in regionprops(lab):
        d = math.sqrt(4 * p.area / math.pi) * px
        if d < MIN_D_NM or d > MAX_D_NM:
            continue
        y, x = p.centroid
        if p.area >= 40 and p.solidity < 0.88:
            mask = np.pad(p.image, 2)
            dt = ndi.gaussian_filter(ndi.distance_transform_edt(mask), 0.8)
            pk = (dt == ndi.maximum_filter(dt, size=5)) & (dt > 0.5 * dt.max())
            pl, k = ndi.label(pk, np.ones((3, 3)))
            if k > 1:
                for cy, cx in ndi.center_of_mass(pk, pl, range(1, k + 1)):
                    out.append((cx - 2 + p.bbox[1], cy - 2 + p.bbox[0]))
                    diam.append(d / math.sqrt(k))
                continue
        out.append((x, y))
        diam.append(d)
    return np.array(out, float).reshape(-1, 2), np.array(diam)


def plan_axis(ext, fov):
    n = 1
    while True:
        margin = (n * fov - ext) / (n + 1)
        if margin >= 0.06 * fov or n >= 6:
            break
        n += 1
    return (np.arange(n) - (n - 1) / 2.0) * (fov - margin)


def run(microscope, **params):
    m = microscope
    t0 = time.time()
    x0, y0, x1, y1 = [float(v) for v in params["region_nm"]]
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    s0 = stage(m)

    nom_map = set_mag(m, 20000)
    lit_f, c2 = spread_beam(m)
    print("C2 %.4f lit %.3f" % (c2, lit_f))

    # image axes from two stage moves
    O, good, w, Q, e, s, f, px = measure_axes(m, centre - s0, 512)
    if not good:
        print("axes retry, sv", w.round(2), "q", np.round(Q, 1))
        move(m, s0)
        O, good, w, Q, e2, s, f, px = measure_axes(m, centre - s0, 1024)
        e = e2
    if not good:
        O = np.diag([1.0, -1.0])
        e = s.copy()
    print("axes ok", good, "O", O.round(3).tolist(), "sv", w.round(3), "q", np.round(Q, 1),
          "track-readout", (e - s).round(0))

    # go to the region, registering every step
    size = f.shape[0]
    for _ in range(8):
        left = centre - e
        dist = float(np.hypot(*left))
        if dist < 100:
            break
        move(m, s + left * min(1.0, 1200.0 / dist))
        sn = stage(m)
        a, px = grab(m, size)
        fn = feat(darkness(a, px)[0])
        ds = sn - s
        d, q = register(f, fn, -(O @ ds) / px, 200.0 / px)
        use = q > 5
        e = e - O.T @ (d * px) if use else e + ds
        print("step", ds.round(0), "q %.1f" % q, "used", use, "track-readout", (e - sn).round(0))
        s, f = sn, fn

    # overview map of the region
    a, px_map = grab(m, 1024)
    fmap = feat(darkness(a, px_map)[0])
    e_map, s_map = e.copy(), s.copy()
    n = fmap.shape[0]
    c = (n - 1) / 2.0

    # tiles along the image axes
    nom = set_mag(m, 46000)
    fov = px_map * n * nom_map / nom
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
    qc = (corners - e_map) @ O.T
    mid = (qc.min(0) + qc.max(0)) / 2
    ext = qc.max(0) - qc.min(0)
    gx, gy = plan_axis(ext[0], fov), plan_axis(ext[1], fov)
    plan = []
    for k, v in enumerate(gy):
        for u in (gx if k % 2 == 0 else gx[::-1]):
            plan.append(mid + [u, v])
    plan = np.array(plan)
    g = (np.arange(50) + 0.5) / 50
    G = np.array([[x0 + u * (x1 - x0), y0 + v * (y1 - y0)] for u in g for v in g])
    qg = (G - e_map) @ O.T
    own = np.abs(qg[:, None] - plan[None]).max(2).argmin(1)
    plan = plan[np.unique(own)]

    levels = (0.06, 0.10, 0.15, 0.20, 0.30)
    tiles = []
    for qt in plan:
        if time.time() - t0 > 240:
            print("time limit, tiles skipped")
            break
        move(m, s_map + O.T @ qt)
        sn = stage(m)
        a, px_t = grab(m, 1024)
        dk, lit = darkness(a, px_t)
        ratio = px_map / px_t
        ct = (a.shape[0] - 1) / 2.0
        sm_reg = ndi.gaussian_filter(dk, 0.5 * ratio)
        emb = ndi.affine_transform(sm_reg, [ratio, ratio], offset=ct - c * ratio,
                                   output_shape=(n, n), order=1, cval=0.0)
        pred = O @ (sn - s_map)
        d, q = register(feat(emb), fmap, pred / px_map, 150.0 / px_map)
        use = q > 5
        et = e_map + (O.T @ (d * px_map) if use else sn - s_map)
        sm = ndi.gaussian_filter(dk, 1.0)
        v = sm[lit] if lit.any() else sm.ravel()
        noise = 1.4826 * float(np.median(np.abs(v - np.median(v))))
        thr = max(MIN_CONTRAST, 5 * noise)
        P, dia = detect(sm, thr, px_t)
        tiles.append({"e": et, "px": px_t, "ct": ct, "lit": lit, "P": P, "dia": dia,
                      "lev": [components(sm, t, px_t)[1] for t in levels]})
        print("tile q %.1f" % q, "fix", (et - e_map - sn + s_map).round(0), "lit %.2f" % lit.mean(),
              "noise %.3f" % noise, "n", len(P))

    if not tiles:
        return {"count": 0}
    E = np.array([t["e"] for t in tiles])

    def owner(W):
        return np.abs((W[:, None] - E[None]) @ O.T).max(2).argmin(1)

    def select(i, P):
        """world positions of the detections that tile i is responsible for"""
        t = tiles[i]
        if not len(P):
            return np.zeros((0, 2)), np.zeros(0, bool)
        W = t["e"] + ((P - t["ct"]) * t["px"]) @ O
        k = (W[:, 0] >= x0) & (W[:, 0] < x1) & (W[:, 1] >= y0) & (W[:, 1] < y1) & (owner(W) == i)
        return W[k], k

    allW, allT, allD = [], [], []
    for i, t in enumerate(tiles):
        W, k = select(i, t["P"])
        allW.append(W)
        allT.append(np.full(len(W), i))
        allD.append(t["dia"][k] if len(W) else np.zeros(0))
    W, T, D = np.vstack(allW), np.concatenate(allT), np.concatenate(allD)
    drop = set()
    if len(W) > 1:
        for i, j in cKDTree(W).query_pairs(8.0):
            if T[i] != T[j] and i not in drop and j not in drop:
                drop.add(j)
    count = len(W) - len(drop)

    # part of the region that was really imaged
    og = owner(G)
    seen = np.zeros(len(G), bool)
    for i, t in enumerate(tiles):
        k = og == i
        ij = np.round(((G[k] - t["e"]) @ O.T) / t["px"] + t["ct"]).astype(int)
        N = t["lit"].shape[0]
        ins = np.all((ij >= 0) & (ij < N), axis=1)
        ij = np.clip(ij, 0, N - 1)
        seen[k] = ins & t["lit"][ij[:, 1], ij[:, 0]]
    cover = float(seen.mean())
    result = int(round(count / cover)) if cover > 0.3 else int(count)

    lev = [sum(len(select(i, t["lev"][j])[0]) for i, t in enumerate(tiles)) for j in range(len(levels))]
    print("counts at contrast", dict(zip(levels, lev)))
    if len(D):
        print("d nm pct 5,25,50,75,95", np.percentile(D, [5, 25, 50, 75, 95]).round(1))
    print("count", count, "dup", len(drop), "cover %.3f" % cover, "result", result,
          "t %.1f" % (time.time() - t0))
    return {"count": result}
