# KIND: experiment
# SEED: 1
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


def grab(m, size=1024, exp=0.2):
    t = time.time()
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    a = np.asarray(im.data).astype(float)
    return a, im.metadata.binary_result.pixel_size.x * 1e9, time.time() - t


def set_mag(m, nominal):
    v = min(list(m.optics.magnification.available_values), key=lambda q: abs(q.nominal - nominal))
    m.optics.magnification.value = v


def norm(a, px):
    """image / local background, and mask of the lit area"""
    k = int(max(7, 50 / px / 2)) | 1
    bg = ndi.median_filter(a[::2, ::2], size=k)
    bg = np.kron(bg, np.ones((2, 2)))[:a.shape[0], :a.shape[1]]
    lit = bg > 0.3 * np.percentile(bg, 99)
    lit = ndi.binary_erosion(lit, iterations=8, border_value=1)
    return np.where(lit, a / np.maximum(bg, 1), 1.0), lit


def shift_of(ra, rb):
    """(dx, dy) px of the features from a to b, from normalised images"""
    w = np.outer(np.hanning(ra.shape[0]), np.hanning(ra.shape[1]))
    fa = ndi.gaussian_filter(np.clip(ra, 0, 1.2) - 1, 1.5) * w
    fb = ndi.gaussian_filter(np.clip(rb, 0, 1.2) - 1, 1.5) * w
    c = np.real(np.fft.ifft2(np.fft.fft2(fb) * np.conj(np.fft.fft2(fa))))
    i, j = np.unravel_index(np.argmax(c), c.shape)
    q = (c.max() - c.mean()) / (c.std() + 1e-12)
    i = i - c.shape[0] if i > c.shape[0] // 2 else i
    j = j - c.shape[1] if j > c.shape[1] // 2 else j
    return int(j), int(i), float(q)


def detect(r, thr, sig=0.8, amin=3):
    s = ndi.gaussian_filter(r, sig)
    lab, n = ndi.label(s < thr)
    if n == 0:
        return np.zeros((0, 2)), np.zeros(0)
    idx = np.arange(1, n + 1)
    area = ndi.sum(np.ones_like(s), lab, idx)
    com = np.array(ndi.center_of_mass(np.clip(1 - s, 0, None), lab, idx))
    k = area >= amin
    return com[k][:, ::-1], area[k]


def stage(m):
    p = m.specimen.stage.position
    return np.array([p.x, p.y]) * 1e9


def move(m, xy):
    m.specimen.stage.absolute_move(StagePosition(x=xy[0] * 1e-9, y=xy[1] * 1e-9))


def fit(r, px, sc, T, name):
    P, A = detect(r, 0.85)
    print(name, "detections at 0.85:", len(P))
    if len(P) < 8:
        return None
    half = np.array(r.shape[::-1]) / 2
    Q = (P - half) * px
    Q = Q[np.argsort(-A)[:200]]
    bins = np.arange(-600, 601, 25)
    res = []
    for flip in (1, -1):
        for ang in range(0, 360):
            th = np.radians(ang)
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            W = (Q * [1, flip]) @ R.T + sc
            d = (T[:, None] - W[None]).reshape(-1, 2)
            h = np.histogram2d(d[:, 0], d[:, 1], bins=[bins, bins])[0]
            i, j = np.unravel_index(np.argmax(h), h.shape)
            res.append((int(h.max()), flip, ang, float(bins[i] + 12.5), float(bins[j] + 12.5)))
    res.sort(reverse=True)
    print(name, "fit (matches, yflip, angle, offx, offy):", res[:5])
    _, flip, ang, ox, oy = res[0]
    th = np.radians(ang)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    M = R @ np.diag([1, flip])
    off = np.array([ox, oy]) + sc
    tree = cKDTree(T)
    for tol in (30, 20, 12, 8):
        d, k = tree.query(Q @ M.T + off)
        ok = d < tol
        if ok.sum() < 6:
            print(name, "refine failed at tol", tol)
            return None
        X = np.c_[Q[ok], np.ones(ok.sum())]
        S = np.linalg.lstsq(X, T[k[ok]], rcond=None)[0]
        M, off = S[:2].T, S[2]
    d, _ = tree.query(Q @ M.T + off)
    ok = d < 8
    print(name, "matrix", M.round(4).tolist(), "offset from stage readout", (off - sc).round(1),
          "matched", int(ok.sum()), "of", len(Q),
          "residual nm", round(float(np.median(d[ok])), 2) if ok.any() else None)
    return M, off


def evaluate(r, lit, px, tf, T, D, name):
    M, off = tf
    half = np.array(r.shape[::-1]) / 2
    pix = (T - off) @ np.linalg.inv(M).T / px + half
    n = r.shape[0]
    ins = np.all((pix > 10) & (pix < n - 10), axis=1)
    ij = np.clip(pix.astype(int), 0, n - 1)
    ins &= lit[ij[:, 1], ij[:, 0]]
    lo, hi = T.min(0) + 10, T.max(0) - 10
    print(name, "true particles in view", int(ins.sum()))
    if not ins.any():
        return
    for thr in (0.95, 0.92, 0.88, 0.84, 0.78, 0.7):
        P, A = detect(r, thr)
        if not len(P):
            continue
        W = ((P - half) * px) @ M.T + off
        W = W[np.all((W > lo) & (W < hi), axis=1)]
        if not len(W):
            continue
        hit = cKDTree(W).query(T[ins])[0] < 8
        false = int((cKDTree(T).query(W)[0] > 12).sum())
        rec = [round(float(hit[(D[ins] >= a) & (D[ins] < b)].mean()), 2)
               if ((D[ins] >= a) & (D[ins] < b)).any() else None
               for a, b in ((0, 5), (5, 7), (7, 10), (10, 99))]
        print("   thr", thr, "det", len(W), "recall", round(float(hit.mean()), 2),
              "by d <5,5-7,7-10,>10", rec, "false", false)


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    tr = list(truth())
    T = np.array([[q["x_nm"], q["y_nm"]] for q in tr], float)
    D = np.array([q["d_nm"] for q in tr], float)
    reg = params["region_nm"]
    s0 = stage(m)

    def spread_beam():
        c0 = m.optics.intensity
        best = None
        for c2 in (c0, 0.44, 0.42, 0.40, 0.36, 0.32, 0.50, 0.52, 0.55):
            try:
                m.optics.intensity = c2
                a, px, _ = grab(m, 512)
            except Exception as e:
                print("C2", c2, "error", str(e)[:80])
                continue
            f = float((a > 0.3 * np.percentile(a, 99)).mean())
            med = float(np.median(a))
            print("C2", round(c2, 4), "lit", round(f, 3), "median", round(med),
                  "p99", round(float(np.percentile(a, 99))))
            key = (min(f, 0.97), med)
            if best is None or key > best[0]:
                best = (key, c2)
        if best is None:
            raise RuntimeError("no frame could be taken")
        m.optics.intensity = best[1]
        print("use C2", best[1])

    def mapping():
        c = np.array([(reg[0] + reg[2]) / 2, (reg[1] + reg[3]) / 2])
        move(m, c)
        sc = stage(m)
        print("centre asked", c.round(1), "readout", sc.round(1))
        for nominal in (46000, 28500, 20000):
            name = "%.1fk" % (nominal / 1000)
            set_mag(m, nominal)
            a, px, dt = grab(m)
            r, lit = norm(a, px)
            print(name, "px", round(px, 3), "frame s", round(dt, 2), "lit",
                  round(float(lit.mean()), 3), "median", float(np.median(a)),
                  "std", round(float(r[lit].std()), 4) if lit.any() else None)
            tf = fit(r, px, sc, T, name)
            if tf is not None:
                evaluate(r, lit, px, tf, T, D, name)

    def stage_axes():
        set_mag(m, 20000)
        move(m, s0)
        sp = stage(m)
        a, px, _ = grab(m)
        prev, _ = norm(a, px)
        for dx, dy in ((-500, 0), (0, 500), (500, -500)):
            move(m, sp + [dx, dy])
            b, px, _ = grab(m)
            rb, _ = norm(b, px)
            sn = stage(m)
            sh = shift_of(prev, rb)
            print("move", (dx, dy), "readout", (sn - sp).round(1), "feature shift nm",
                  round(sh[0] * px, 1), round(sh[1] * px, 1), "q", round(sh[2], 1))
            prev, sp = rb, sn

    def defocus_series():
        set_mag(m, 46000)
        d0 = m.optics.focusing.tem.defocus
        for off in (-3e-6, -2e-6, -1e-6, -0.5e-6, 0, 0.5e-6, 1e-6, 2e-6, 3e-6):
            m.optics.focusing.tem.defocus = d0 + off
            a, px, _ = grab(m, 512)
            r, lit = norm(a, px)
            v = r[lit] if lit.any() else r.ravel()
            print("defocus", off, "std", round(float(v.std()), 4), "pct .1,1,50,99",
                  np.percentile(v, [.1, 1, 50, 99]).round(3), "det .85", len(detect(r, 0.85)[0]))
        m.optics.focusing.tem.defocus = d0

    parts = (("spread_beam", spread_beam), ("mapping", mapping),
             ("stage_axes", stage_axes), ("defocus_series", defocus_series))
    for label, part in parts:
        print("==", label, "at", round(time.time() - t0, 1), "s")
        try:
            part()
        except Exception as e:
            print("FAILED", label, repr(e)[:200])
    print("total s", round(time.time() - t0, 1))
