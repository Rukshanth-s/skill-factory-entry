# KIND: experiment
# SEED: 1
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


def detect(im, k=4.0):
    a = im.astype(float)
    s = ndi.gaussian_filter(a, 1.0)
    small = s[::8, ::8]
    bg = ndi.zoom(ndi.percentile_filter(small, 70, size=17), 8, order=1)[:a.shape[0], :a.shape[1]]
    r = s / np.maximum(bg, 1e-6)
    med = np.median(r)
    sig = 1.4826 * np.median(np.abs(r - med))
    mask = r < med - max(k * sig, 0.03)
    lab, n = ndi.label(mask)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        yy, xx = np.nonzero(lab[sl] == i + 1)
        if len(yy) < 6:
            continue
        y = yy + sl[0].start
        x = xx + sl[1].start
        c = np.cov(np.vstack([x, y])) + np.eye(2) / 12
        ev = np.linalg.eigvalsh(c)
        out.append((x.mean(), y.mean(), len(x), np.sqrt(ev[1] / max(ev[0], 1e-3)), r[y, x].mean()))
    return np.array(out).reshape(-1, 5), med, sig


def fit(d, T):
    """d: detections in nm from image centre (x right, y down); T: truth x, y, d"""
    best = (-1,)
    dd = d[np.argsort(-d[:, 2])][:150, :2]
    tt = T[np.argsort(-T[:, 2])][:400, :2]
    edges = np.arange(-2000, 2001, 40)
    for flip in (1, -1):
        for ang in range(0, 360, 2):
            t = np.radians(ang)
            M = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([1, flip])
            q = dd @ M.T
            df = (tt[:, None] - q[None]).reshape(-1, 2)
            h = np.histogram2d(df[:, 0], df[:, 1], bins=[edges, edges])[0]
            j = np.unravel_index(h.argmax(), h.shape)
            if h[j] > best[0]:
                best = (h[j], flip, ang, M, np.array([edges[j[0]] + 20, edges[j[1]] + 20]), np.median(np.sort(h.ravel())[-20:]))
    M, o = best[3], best[4]
    tree = cKDTree(T[:, :2])
    res, n, ix, ok = None, 0, None, None
    for tol in (80, 60, 40, 30, 30):
        p = d[:, :2] @ M.T + o
        dist, ix = tree.query(p)
        ok = dist < tol
        n = int(ok.sum())
        if n < 6:
            break
        A = np.c_[d[ok, :2], np.ones(n)]
        s = np.linalg.lstsq(A, T[ix[ok], :2], rcond=None)[0]
        M, o = s[:2].T, s[2]
        res = np.median(np.linalg.norm(A @ s - T[ix[ok], :2], axis=1))
    print("  fit votes", best[0], "runner-up", best[5], "flip", best[1], "ang", best[2],
          "M", np.round(M, 4).tolist(), "off", np.round(o, 1), "matched", n, "/", len(d), "res", res)
    return ix, ok


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    print("params", params)
    p0 = m.specimen.stage.position
    print("stage", p0.x, p0.y, p0.z, p0.a, "defocus", m.optics.focusing.tem.defocus, "int", m.optics.intensity)
    t = truth()
    print("truth", type(t), str(t)[:300])
    if isinstance(t, dict):
        for k, v in t.items():
            if isinstance(v, (list, tuple)) and len(v) > 5:
                t = v
                break
    T = np.array([[q["x_nm"], q["y_nm"], q["d_nm"], q["aspect"]] for q in t], float)
    print("n", len(T), "min", T.min(0), "max", T.max(0))
    print("d pct", np.round(np.percentile(T[:, 2], [5, 25, 50, 75, 95]), 1))
    for lo in (10, 20, 40):
        s = (T[:, 2] >= lo) & (T[:, 2] <= 3 * lo)
        print("  size", lo, "round", int((s & (T[:, 3] <= 1.6)).sum()), "needle", int((s & (T[:, 3] >= 3)).sum()),
              "between", int((s & (T[:, 3] > 1.6) & (T[:, 3] < 3)).sum()))
    c0 = np.array([p0.x, p0.y]) * 1e9

    def grab(n=1024, e=0.2):
        a = time.time()
        g = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, e)
        return np.asarray(g.data), g.metadata.binary_result.pixel_size.x * 1e9, time.time() - a

    def look(tag, n=1024):
        im, px, dt = grab(n)
        d, med, sig = detect(im)
        print(tag, "n", n, "px %.3f nm fov %.0f dt %.1f" % (px, px * n, dt), "mean %.0f min %d max %d" % (im.mean(), im.min(), im.max()),
              "sig %.4f" % sig, "det", len(d), "corners", [int(im[a:a + 50, b:b + 50].mean()) for a in (0, n - 50) for b in (0, n - 50)])
        if len(d) < 6:
            return im, px
        e = d.copy()
        e[:, :2] = (d[:, :2] - (n - 1) / 2) * px
        ix, ok = fit(e, np.c_[T[:, :2], T[:, 2:]])
        s = np.nonzero(ok)[0][::max(1, int(ok.sum()) // 8)][:8]
        print("   det(d,asp,level)|true(d,asp):", "; ".join("%.0f,%.1f,%.2f|%.0f,%.1f" % (
            2 * np.sqrt(e[i, 2] / np.pi) * px, e[i, 3], e[i, 4], T[ix[i], 2], T[ix[i], 3]) for i in s))
        return im, px

    mag = m.optics.magnification
    print("mag start", mag.value.nominal if hasattr(mag.value, "nominal") else mag.value, "stage nm", c0)
    look("start")
    look("start512", 512)
    f0 = m.optics.focusing.tem.defocus
    for df in (-8, -4, -2, -1, 0, 1, 2, 4, 8):
        m.optics.focusing.tem.defocus = f0 + df * 1e-6
        im, px, dt = grab(512)
        a = im / ndi.gaussian_filter(im.astype(float), 10)
        g = ndi.gaussian_filter(a, 1)
        print("  df %d um std %.4f grad %.5f" % (df, g.std(), np.hypot(*np.gradient(g)).std()))
    m.optics.focusing.tem.defocus = f0
    m.specimen.stage.absolute_move(StagePosition(x=p0.x + 1e-6, y=p0.y))
    q = m.specimen.stage.position
    print("moved readout nm", (q.x - p0.x) * 1e9, (q.y - p0.y) * 1e9, "t", time.time() - t0)
    look("x+1um")
    m.specimen.stage.absolute_move(StagePosition(x=p0.x, y=p0.y))
    q = m.specimen.stage.position
    print("back readout nm", (q.x - p0.x) * 1e9, (q.y - p0.y) * 1e9)
    look("back")
    mags = list(mag.available_values)
    print("mags", [int(v.nominal) for v in mags])
    for want in (8300, 11000, 46000):
        i = int(np.argmin([abs(v.nominal - want) for v in mags]))
        mag.value = mags[i]
        look("mag %d" % want)
    print("total t", time.time() - t0)
