# KIND: skill
import time
import numpy as np
from scipy import ndimage as ndi
from scipy import fft as sfft
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {
    "name": "find_particles",
    "task": "find_particles",
    "instrument": "TEM",
    "description": "Maps 6 x 6 um around the start position with defocus pairs at 12 degrees tilt (flat crystal faces "
                   "can be invisible without tilt), reconstructs the phase, and returns the centres of particles "
                   "with the requested size and aspect ratio in the untilted start frame. Needles are sized by "
                   "their summed phase (volume), which does not depend on their inclination.",
    "parameters": {"size_nm": [10.0, 30.0], "aspect": [1.0, 1.6]},
}

# image axes (x right, y down) to stage axes; instrument geometry, measured in experiments
ANG = np.radians(83.77)
M = 0.9985 * np.array([[np.cos(ANG), np.sin(ANG)], [np.sin(ANG), -np.cos(ANG)]])
IM = np.linalg.inv(M).T
NPX = 1024
MID = (NPX - 1) / 2
DF = 4.0                    # half distance of the defocus pair, um
TILT = np.radians(12)
STEP = 1980.0               # tile distance, nm
AIM = 400e3                 # wanted counts in the bright fringes
LIMIT = 460e3               # above this a frame is treated as saturated
BIAS = {False: 0.91, True: 1.09}       # measured / true diameter of the contours: round, needle
REF_BIAS = 1.12                        # the same for clearly elongated needles (little foreshortening)
SLOPE = {False: 0.015, True: 0.018}    # least phase per diameter, rad/nm


def phase_map(A, B, px, dz, L0=500.0):
    """Transport of intensity; A at negative, B at positive defocus, dz in nm."""
    A = A / np.median(A)
    B = B / np.median(B)
    D = (B - A) / np.maximum(0.5 * (A + B), 0.2)
    D = D - D.mean()
    n = D.shape[0]
    w = (2 - 2 * np.cos(np.pi * np.arange(n) / n)) / px ** 2
    q2 = w[:, None] + w[None, :]
    q0 = (2 * np.pi / L0) ** 2
    P = sfft.idctn(sfft.dctn(D, norm="ortho") * q2 / (q2 + q0) ** 2, norm="ortho") * 2513.0 / dz
    sm = ndi.gaussian_filter(P, 2)[::8, ::8]
    bg = ndi.gaussian_filter(ndi.percentile_filter(sm, 40, size=max(5, int(400 / (8 * px)))), 2)
    return P - ndi.zoom(bg, 8, order=1)[:n, :n]


def detect(P, px, sm):
    """Multi-level components, steepest contour kept. Rows: x, y (px), d (nm), aspect, peak (rad)."""
    s = ndi.gaussian_filter(P, sm)
    s = s - np.median(s)
    sig = 1.4826 * np.median(-s[s < 0])
    gy, gx = np.gradient(s)
    g = np.hypot(gx, gy)
    gm = np.median(g)
    top = np.percentile(s, 99.97)
    labs, rows = [], []
    t = 3.5 * sig
    cap = np.pi / 4 * (200.0 / px) ** 2
    while t < top and len(labs) < 18:
        k = len(labs)
        mask = s > t
        lab, n = ndi.label(mask)
        labs.append(lab)
        t *= 1.3
        if n == 0:
            continue
        yy, xx = np.nonzero(mask)
        l = lab[yy, xx]
        cnt = np.maximum(np.bincount(l, minlength=n + 1), 1).astype(float)
        mx = np.bincount(l, xx, n + 1) / cnt
        my = np.bincount(l, yy, n + 1) / cnt
        dx, dy = xx - mx[l], yy - my[l]
        cxx = np.bincount(l, dx * dx, n + 1) / cnt + 1 / 12
        cyy = np.bincount(l, dy * dy, n + 1) / cnt + 1 / 12
        cxy = np.bincount(l, dx * dy, n + 1) / cnt
        det = np.maximum(cxx * cyy - cxy ** 2, 1e-6)
        comp = 4 * np.pi * np.sqrt(det) / cnt
        tr = (cxx + cyy) / 2
        dd = np.sqrt(np.maximum(tr ** 2 - det, 0))
        asp = np.sqrt((tr + dd) / np.maximum(tr - dd, 1e-3))
        pad = np.pad(mask, 1)
        inner = mask & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        by, bx = np.nonzero(mask & ~inner)
        bl = lab[by, bx]
        E = np.bincount(bl, g[by, bx], n + 1) / np.maximum(np.bincount(bl, minlength=n + 1), 1)
        peak = np.zeros(n + 1)
        np.maximum.at(peak, l, s[yy, xx])
        rep = np.zeros(n + 1, int)
        rep[l[::-1]] = np.arange(len(l))[::-1]
        ok = (cnt >= 4) & (cnt <= cap) & (comp < 1.25) & (E > 2.2 * gm) & (peak > 5 * sig)
        ok[0] = False
        for i in np.nonzero(ok)[0]:
            rows.append((E[i] / comp[i] ** 3, k, i, yy[rep[i]], xx[rep[i]], cnt[i], mx[i], my[i], asp[i], E[i],
                         peak[i]))
    if not rows:
        return np.zeros((0, 5)), sig, s
    R = np.array(rows)
    R = R[np.argsort(-R[:, 0])]
    acc = np.zeros((len(R), R.shape[1]))
    na = 0
    reach = 250.0 / px
    for c in R:
        a = acc[:na]
        near = np.nonzero((np.abs(a[:, 6] - c[6]) < reach) & (np.abs(a[:, 7] - c[7]) < reach))[0]
        good, inside = True, 0.0
        for j in near:
            q = a[j]
            if q[1] <= c[1]:
                if labs[int(q[1])][int(c[3]), int(c[4])] == int(q[2]):
                    good = False
                    break
            elif labs[int(c[1])][int(q[3]), int(q[4])] == int(c[2]):
                inside += q[5]
                if q[5] > 0.3 * c[5] or inside > 0.5 * c[5] or c[9] < 2.5 * gm:
                    good = False
                    break
        if good:
            acc[na] = c
            na += 1
    a = acc[:na]
    return np.c_[a[:, 6], a[:, 7], 2 * np.sqrt(a[:, 5] / np.pi) * px, a[:, 8], a[:, 10]], sig, s


def half_max(s, row, px, up=3):
    """Diameter (nm) and aspect at half of the local peak, and the summed phase (rad nm^2, 0 if unknown)."""
    x, y, d, asp = row[:4]
    r = int(np.clip(1.3 * d / px * np.sqrt(asp) + 6, 12, 70))
    xi, yi = int(round(x)), int(round(y))
    y0, x0 = max(yi - r, 0), max(xi - r, 0)
    p = s[y0:yi + r + 1, x0:xi + r + 1]
    if min(p.shape) < 6:
        return d, asp, 0.0
    z = ndi.zoom(p, up, order=1)
    fy, fx = (p.shape[0] - 1) / (z.shape[0] - 1), (p.shape[1] - 1) / (z.shape[1] - 1)
    Y, X = np.mgrid[:z.shape[0], :z.shape[1]]
    X, Y = X * fx + x0, Y * fy + y0
    core = np.hypot(X - x, Y - y) <= max(1.5, 0.25 * d / px)
    if not core.any():
        return d, asp, 0.0
    v = np.where(core, z, -np.inf)
    j = np.unravel_index(v.argmax(), v.shape)
    lab, _ = ndi.label(z > 0.5 * z[j])
    k = lab == lab[j]
    if lab[j] == 0 or k.sum() < 4:
        return d, asp, 0.0
    ev = np.maximum(np.linalg.eigvalsh(np.cov(np.vstack([X[k], Y[k]]))), 0.02)
    # sum over the contour widened by 3 px, against the level just outside
    far = ndi.distance_transform_edt(~k, sampling=(fy, fx))
    body = far <= 3.0
    ring = (far > 4.0) & (far <= 7.0)
    base = float(np.median(z[ring])) if ring.sum() > 20 else 0.0
    vol = float((z[body] - base).sum() * fx * fy * px ** 2)
    return 2 * np.sqrt(k.sum() * fx * fy / np.pi) * px, np.sqrt(ev[1] / ev[0]), max(vol, 0.0)


def feature(A):
    f = A / np.median(A)
    f = ndi.gaussian_filter(f, 1) - ndi.gaussian_filter(f, 12)
    f = np.clip(f, -0.15, 0.15).reshape(NPX // 2, 2, NPX // 2, 2).mean((1, 3))
    return f - f.mean()


def energy(A, B):
    """Fringe energy; it survives a tilt, unlike the sign of the contrast."""
    e = 0.0
    for a in (A, B):
        a = a / np.median(a)
        e = e + (a - ndi.gaussian_filter(a, 2.5)) ** 2
    e = np.sqrt(ndi.gaussian_filter(e, 1.5))
    return np.minimum(e, np.percentile(e, 99))


def tilt_offset(E0, E1, K, reach=450):
    """Shift (px; x, y) of the tilted image against the flat one brought to the tilted geometry."""
    mat = np.linalg.inv(K).T[::-1, ::-1]
    c = np.array([MID, MID])
    W = ndi.affine_transform(E0, mat, offset=c - mat @ c, order=1, cval=float(np.median(E0)))
    win = np.hanning(NPX + 2)[1:-1] ** 0.5
    win = win[:, None] * win[None]
    a, b = (E1 - E1.mean()) * win, (W - W.mean()) * win
    cc = sfft.irfft2(sfft.rfft2(a) * np.conj(sfft.rfft2(b)), s=(NPX, NPX))
    cc = np.roll(cc, (NPX // 2, NPX // 2), (0, 1))
    h = NPX // 2
    v = cc[h - reach:h + reach + 1, h - reach:h + reach + 1]
    i, j = np.unravel_index(v.argmax(), v.shape)
    out = [float(j - reach), float(i - reach)]
    if 0 < i < v.shape[0] - 1 and 0 < j < v.shape[1] - 1:
        for n, (p, q) in enumerate(((v[i, j - 1], v[i, j + 1]), (v[i - 1, j], v[i + 1, j]))):
            den = p - 2 * v[i, j] + q
            if den < 0:
                out[n] += float(np.clip(0.5 * (p - q) / den, -0.5, 0.5))
    return np.array(out), float((v[i, j] - v.mean()) / v.std())


class Canvas:
    """Registration mosaic (array in memory) in pixels binned by 2."""

    def __init__(self, px, nc):
        self.pb = 2 * px
        self.nc = nc
        self.im = np.zeros((nc, nc))
        self.ok = np.zeros((nc, nc))

    def corner(self, t):
        return np.array([t[1], t[0]]) / self.pb + self.nc / 2 - NPX / 4      # row, column

    def add(self, f, t):
        c = self.corner(t)
        i = np.round(c).astype(int)
        h = NPX // 2
        if i.min() < 0 or i.max() + h > self.nc:
            return
        g = ndi.shift(f, c - i, order=1, mode="nearest")
        sl = (slice(i[0], i[0] + h), slice(i[1], i[1] + h))
        new = self.ok[sl] == 0
        self.im[sl][new] = g[new]
        self.ok[sl] = 1

    def locate(self, f, guess, reach=900.0):
        """Real tile centre (nm, image axes) and a peak score."""
        sh = (self.nc, self.nc)
        cc = sfft.irfft2(sfft.rfft2(self.im) * np.conj(sfft.rfft2(f, s=sh)), s=sh)
        ov = sfft.irfft2(sfft.rfft2(self.ok) * np.conj(sfft.rfft2(np.ones_like(f), s=sh)), s=sh)
        q = cc / np.sqrt(np.maximum(ov, 0.05 * f.size))
        c = np.round(self.corner(guess)).astype(int)
        w = int(reach / self.pb)
        lo = np.maximum(c - w, 1)
        hi = np.minimum(c + w + 1, self.nc - NPX // 2 - 1)
        if np.any(hi <= lo):
            return np.array(guess, float), 0.0
        v = q[lo[0]:hi[0], lo[1]:hi[1]]
        j = np.array(np.unravel_index(v.argmax(), v.shape))
        z = (v[j[0], j[1]] - v.mean()) / v.std()
        p = (j + lo).astype(float)
        a, b = j + lo
        for ax, (m1, p1) in enumerate(((q[a - 1, b], q[a + 1, b]), (q[a, b - 1], q[a, b + 1]))):
            den = m1 - 2 * q[a, b] + p1
            if den < 0:
                p[ax] += np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5)
        r = (p - self.nc / 2 + NPX / 4) * self.pb
        return np.array([r[1], r[0]]), float(z)


def dedupe(xy, d):
    keep = []
    for j in np.argsort(-d):
        if keep:
            kk = np.array(keep)
            if np.any(np.hypot(*(xy[kk] - xy[j]).T) <= np.maximum(6.0, 0.35 * d[kk])):
                continue
        keep.append(j)
    return np.array(keep, int)


def classify(dg, asp, peak, vol):
    """True diameter estimate (nm), needle flag and plausibility for each detection."""
    nd = asp >= 2.2
    dc = dg / np.where(nd, BIAS[True], BIAS[False])
    dn = dg / BIAS[True]                       # contour size if it is a needle
    ok = peak / np.maximum(dc, 1.0) >= np.where(nd, SLOPE[True], SLOPE[False])
    size = dc.copy()
    root = np.cbrt(np.maximum(vol, 0.0))
    sl = peak / np.maximum(dn, 1.0)
    ref = (asp >= 4.0) & (asp <= 9.0) & (dn >= 15) & (dn <= 90) & (sl >= 0.025) & (sl <= 0.06) & (root > 0)
    if ref.sum() < 8:
        print("few reference needles (%d), contour sizes used" % ref.sum())
        return size, nd, ok
    # diameter per cube root of the summed phase, from this run's own elongated needles
    kv = float(np.median(dg[ref] / REF_BIAS / root[ref]))
    a0 = float(np.median(asp[ref]))
    dv = kv * root
    lr = np.log(np.maximum(dv, 1e-3) / np.maximum(dn, 1e-3))
    # an inclined needle keeps its volume and width, so its outline shrinks with its aspect
    want = dv * np.sqrt(np.minimum(asp / a0, 1.0))
    fits = np.abs(np.log(np.maximum(dn, 1e-3) / np.maximum(want, 1e-3))) < 0.2
    steep = (asp >= 1.5) & (asp < 2.2) & fits & (root > 0)
    long_ = nd & (root > 0)
    use = steep | long_
    size[use] = dv[use]
    ok[long_] &= lr[long_] > np.log(0.75)
    ok[steep] = sl[steep] >= SLOPE[True]
    power = np.polyfit(np.log(root[ref]), np.log(dg[ref]), 1)[0]
    print("ref %d kv %.3f a0 %.1f scatter %.3f power %.2f steep %d of %d; dv/dn long pct 10/50/90 %s"
          % (ref.sum(), kv, a0, 1.4826 * np.median(np.abs(lr[ref] - np.median(lr[ref]))), power, steep.sum(),
             ((asp >= 1.5) & (asp < 2.2)).sum(),
             np.round(np.exp(np.percentile(lr[long_], [10, 50, 90])), 2).tolist()))
    return size, nd | steep, ok


def run(microscope, **params):
    t0 = time.time()
    m = microscope
    size = params.get("size_nm", SKILL["parameters"]["size_nm"])
    aspect = params.get("aspect", SKILL["parameters"]["aspect"])
    lo, hi = float(size[0]), float(size[1])
    needle = float(aspect[0]) >= 2.0
    foc = m.optics.focusing.tem
    stage = m.specimen.stage
    mag = m.optics.magnification
    p0 = stage.position
    c0 = np.array([p0.x, p0.y]) * 1e9
    a0 = p0.a if p0.a is not None else 0.0
    f_start, c2_start, mag_start = foc.defocus, m.optics.intensity, mag.value
    st = {"e": 0.5, "f0": f_start, "b": 0.0}

    m.detectors.screen.retract()
    mags = list(mag.available_values)
    mag.value = mags[int(np.argmin([abs(v.nominal - 20000) for v in mags]))]
    m.optics.intensity = 0.39

    def grab(df):
        foc.defocus = st["f0"] + df * 1e-6
        while True:
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, NPX, st["e"])
            a = np.asarray(im.data).astype(float)
            st["b"] = float(np.percentile(a, 99.9))
            if st["b"] > LIMIT and st["e"] > 0.02:
                st["e"] *= 0.6
                continue
            return a, im.metadata.binary_result.pixel_size.x * 1e9

    def rough(a):
        return ndi.laplace(ndi.gaussian_filter(a / np.median(a), 1))[8:-8, 8:-8].var()

    # illumination and exposure
    A, px = grab(-DF)
    blocks = A.reshape(8, 128, 8, 128).mean((1, 3))
    even = blocks.min() / blocks.max()
    if even < 0.5:
        m.optics.intensity = 0.35
        A, px = grab(-DF)
    st["e"] = float(np.clip(st["e"] * AIM / max(st["b"], 1.0), 0.02, 8.0))

    # focus from three frames
    A, px = grab(-DF)
    Z, _ = grab(0.0)
    B, _ = grab(DF)
    l1, l2, l3 = rough(A), rough(Z), rough(B)
    curv = (l1 + l3 - 2 * l2) / (2 * DF ** 2)
    vert = -(l3 - l1) / (2 * DF) / (2 * curv) if curv > 0 else (DF if l3 < l1 else -DF)
    vert = float(np.clip(vert, -6, 6))
    if abs(vert) > 0.5:
        st["f0"] += vert * 1e-6
        A, px = grab(-DF)
        B, _ = grab(DF)

    # the flat tile fixes the frame; the map itself is made tilted
    flat = (A, B)
    stage.absolute_move(StagePosition(a=a0 + (TILT if a0 < 0.3 else -TILT)))
    a1 = stage.position.a
    kc = float(np.cos(a1) / np.cos(a0))
    K = M.T @ np.diag([1.0, kc]) @ IM
    A, _ = grab(-DF)
    B, _ = grab(DF)
    off, score = tilt_offset(energy(*flat), energy(A, B), K)
    pos = -off * px
    if score < 12:
        print("tilt registration failed, mapping flat")
        stage.absolute_move(StagePosition(a=a0))
        stage.absolute_move(StagePosition(x=p0.x, y=p0.y))
        kc = 1.0
        A, _ = grab(-DF)
        B, _ = grab(DF)
        off2, score2 = tilt_offset(energy(*flat), energy(A, B), np.eye(2))
        pos = -off2 * px if score2 >= 12 else np.zeros(2)
    print("exp %.2f even %.2f focus %.2f px %.3f tilt %.1f shift %.0f,%.0f score %.0f"
          % (st["e"], even, vert, px, np.degrees(a1), off[0], off[1], score))

    canvas = Canvas(px, 1536)
    tiles, dets, log = [], [], []
    grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    for i, gxy in enumerate(grid):
        if time.time() - t0 > 200:
            print("time guard, tiles done", len(tiles))
            break
        if i:
            target = np.array(gxy, float) * STEP
            z = 0.0
            for _ in range(2):
                want = target - pos
                q = stage.position
                s = (M @ want) * 1.12e-9
                stage.absolute_move(StagePosition(x=q.x + s[0], y=q.y + s[1]))
                guess = pos + 0.9 * want
                A, _ = grab(-DF)
                f = feature(A)
                found, z = canvas.locate(f, guess)
                pos = found if z >= 6 else guess
                if z < 6 or np.abs(pos - target).max() <= 300:
                    break
            log.append("%d:z%.0f" % (i, z))
            if z < 6:
                continue
            B, _ = grab(DF)
        else:
            f = feature(A)
        canvas.add(f, pos)
        d, sig, s = detect(phase_map(A, B, px, 2000.0 * DF), px, 0.7)
        tiles.append(np.array(pos, float))
        # x, y (tilted image frame, nm), d, aspect, peak, then d, aspect, summed phase at half maximum, tile
        u = (d[:, :2] - MID) * px + pos
        near = np.abs(u - np.array(gxy, float) * STEP).max(1) < NPX / 2 * px
        d, u = d[near], u[near]
        h = np.array([half_max(s, q, px) for q in d], float).reshape(-1, 3)
        dets.append(np.c_[u, d[:, 2:], h, np.full(len(d), len(tiles) - 1)])
        if i == 0:
            print("sig %.3f det %d" % (sig, len(d)))
    print(" ".join(log))

    foc.defocus = f_start
    m.optics.intensity = c2_start
    mag.value = mag_start
    stage.absolute_move(StagePosition(a=a0))
    stage.absolute_move(StagePosition(x=p0.x, y=p0.y))

    D = np.concatenate(dets)
    if len(D) == 0:
        print("nothing detected")
        return {"positions_nm": []}

    # each place belongs to the tile whose centre is nearest; small margin, doubles go later
    C = np.array(tiles)
    cheb = np.abs(D[:, None, :2] - C[None]).max(2)
    D = D[cheb[np.arange(len(D)), D[:, 8].astype(int)] <= cheb.min(1) + 10]
    S = (D[:, :2] @ M.T) / [1.0, kc]          # back to the untilted stage frame
    inside = np.abs(S).max(1) <= 3000
    D, S = D[inside], S[inside]
    if len(D) == 0:
        print("nothing inside the area")
        return {"positions_nm": []}

    gx = np.linspace(-2990, 2990, 60)
    G = np.stack(np.meshgrid(gx, gx), -1).reshape(-1, 2)
    U = (G * [1.0, kc]) @ IM
    cover = (np.abs(U[:, None] - C[None]).max(2).min(1) < NPX / 2 * px).mean()

    dg = np.sqrt(D[:, 2] * D[:, 5])
    asp = np.sqrt(D[:, 3] * D[:, 6])
    dt, nd, ok = classify(dg, asp, D[:, 4], D[:, 7])
    cls = (dt >= lo) & (dt <= hi) & (nd == needle)
    k = np.nonzero(cls & ok)[0]
    if len(k):
        k = k[dedupe(S[k], dt[k])]
    near_lo = int(((dt >= 0.93 * lo) & (dt < lo) & (nd == needle) & ok).sum())
    near_hi = int(((dt > hi) & (dt <= 1.07 * hi) & (nd == needle) & ok).sum())
    print("in class %d, implausible removed %d, just below %d, just above %d"
          % (cls.sum(), (cls & ~ok).sum(), near_lo, near_hi))
    xy = S[k] + c0
    print("cover %.3f all %d size %s aspect %s tiles %d returned %d t %.0f"
          % (cover, len(D), size, aspect, len(tiles), len(k), time.time() - t0))
    return {"positions_nm": [[float(x), float(y)] for x, y in xy]}
