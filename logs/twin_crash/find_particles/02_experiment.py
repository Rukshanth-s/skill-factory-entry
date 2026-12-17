# KIND: experiment
# SEED: 1
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


def blobs(im, k=4.0):
    g = ndi.gaussian_filter(im, 1.0)
    bg = float(np.median(g))
    sd = 1.4826 * float(np.median(np.abs(g - bg)))
    mask = ndi.binary_opening(g < bg - max(k * sd, 0.05 * bg), iterations=1)
    lab, n = ndi.label(mask)
    if n == 0:
        return np.zeros((0, 2)), np.zeros(0), bg, sd
    idx = np.arange(1, n + 1)
    area = ndi.sum(mask, lab, idx)
    com = np.array(ndi.center_of_mass(mask, lab, idx))
    keep = area >= 6
    return com[keep], area[keep], bg, sd


def fit(uv, T):
    # uv: nm from image centre (right, down); T: truth minus stage, nm
    best = (-1, 0, 1, np.zeros(2))
    tree = cKDTree(T)
    for flip in (1, -1):
        for deg in np.arange(0, 360, 1.0):
            t = np.deg2rad(deg)
            R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            p = (uv * [1, flip]) @ R.T
            near = tree.query_ball_point(p, 600)
            d = [T[j] - p[i] for i, js in enumerate(near) for j in js]
            if not d:
                continue
            d = np.array(d)
            h, ex, ey = np.histogram2d(d[:, 0], d[:, 1], bins=40,
                                       range=[[-600, 600], [-600, 600]])
            i, j = np.unravel_index(np.argmax(h), h.shape)
            if h[i, j] > best[0]:
                best = (int(h[i, j]), deg, flip,
                        np.array([ex[i] + 15, ey[j] + 15]))
    n, deg, flip, off = best
    t = np.deg2rad(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    A = R @ np.diag([1, flip])
    b = off
    for tol in (60, 40, 25, 15):
        dist, j = tree.query(uv @ A.T + b)
        ok = dist < tol
        if ok.sum() < 4:
            break
        X = np.c_[uv[ok], np.ones(ok.sum())]
        sol = np.linalg.lstsq(X, T[j[ok]], rcond=None)[0]
        A, b = sol[:2].T, sol[2]
    dist, j = tree.query(uv @ A.T + b)
    return n, deg, flip, A, b, int((dist < 15).sum())


def run(microscope, truth, **params):
    m = microscope
    print("params", params)
    tr = truth()
    print("truth type", type(tr), str(tr)[:350])
    if isinstance(tr, dict):
        for k, v in tr.items():
            if isinstance(v, (list, tuple)) and len(v) and isinstance(v[0], dict):
                tr = v
                break
    P = np.array([[q["x_nm"], q["y_nm"], q["d_nm"], q["aspect"]] for q in tr], float)
    print("n", len(P), "min", P.min(0), "max", P.max(0))
    print("d pct", np.percentile(P[:, 2], [5, 25, 50, 75, 95]).round(1))
    print("aspect hist", np.histogram(P[:, 3], [0, 1.1, 1.3, 1.6, 2, 3, 5, 10, 60]))
    print("other keys", [k for k in tr[0] if k not in ("x_nm", "y_nm", "d_nm", "aspect")])
    s0 = m.specimen.stage.position
    S0 = np.array([s0.x, s0.y]) * 1e9
    print("stage", s0.x, s0.y, s0.z, s0.a, s0.b,
          "defocus", m.optics.focusing.tem.defocus, "C2", m.optics.intensity)
    T = P[:, :2] - S0

    def shot(n=1024, e=0.2):
        t = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, e)
        d = np.asarray(img.data).astype(float)
        px = img.metadata.binary_result.pixel_size.x * 1e9
        print("shot", n, "dt %.1f px %.3f nm fov %.0f nm" % (time.time() - t, px, px * n),
              "pct", np.percentile(d, [0, 1, 10, 50, 90, 99, 100]).round(0))
        return d, px

    def analyse(d, px, label):
        c, a, bg, sd = blobs(d)
        uv = (c[:, ::-1] - (np.array(d.shape[::-1]) - 1) / 2) * px
        print(label, "blobs", len(c), "bg %.0f sd %.1f" % (bg, sd))
        if len(c) < 5:
            return None
        if len(uv) > 400:
            uv = uv[np.argsort(-a)[:400]]
        r = fit(uv, T)
        print("  votes", r[0], "deg", r[1], "flip", r[2], "A", r[3].round(4).tolist(),
              "b", r[4].round(1), "matched<15nm", r[5])
        return r

    mags = list(m.optics.magnification.available_values)
    i0 = int(np.argmin([abs(v.nominal - 20000) for v in mags]))
    d, px = shot(1024)
    r = analyse(d, px, "start")
    if r is not None:
        A, b = r[3], r[4]
        uv = (T - b) @ np.linalg.inv(A).T
        pc = uv / px + (d.shape[0] - 1) / 2
        ins = np.all((pc > 12) & (pc < d.shape[0] - 13), axis=1)
        bg = np.median(d)
        print("inside", int(ins.sum()), "rows: d aspect centre/bg localbg/bg")
        for k in np.where(ins)[0][:30]:
            x, y = np.round(pc[k]).astype(int)
            w = d[y - 12:y + 13, x - 12:x + 13]
            print("  %.0f %.1f %.2f %.2f" % (P[k, 2], P[k, 3],
                  d[y - 1:y + 2, x - 1:x + 2].mean() / bg, np.median(w) / bg), end=";")
        print()
    for nom in (8300, 11000, 14000):
        i = int(np.argmin([abs(v.nominal - nom) for v in mags]))
        m.optics.magnification.value = mags[i]
        d, px = shot(1024)
        analyse(d, px, "mag %d" % nom)
    m.optics.magnification.value = mags[i0]
    t = time.time()
    m.specimen.stage.absolute_move(StagePosition(x=s0.x + 1.0e-6, y=s0.y))
    p = m.specimen.stage.position
    print("move dt %.1f readback dx dy nm" % (time.time() - t),
          (p.x - s0.x) * 1e9, (p.y - s0.y) * 1e9)
    d, px = shot(1024)
    analyse(d, px, "after +1um x")
