# KIND: experiment
# SEED: 1
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


def flatten(im):
    a = im.astype(float)
    small = ndi.gaussian_filter(a, 1.5)[::8, ::8]
    b = ndi.percentile_filter(small, 70, size=17)
    b = ndi.gaussian_filter(b, 3)
    bg = ndi.zoom(b, 8, order=1)[:a.shape[0], :a.shape[1]]
    valid = bg > 0.2 * np.percentile(bg, 98)
    r = np.where(valid, a / np.maximum(bg, 1e-6), 1.0)
    return r, valid


def detect(r, valid, k=4.0, sm=0.8):
    s = ndi.gaussian_filter(r, sm)
    v = s[valid]
    med = np.median(v)
    sig = 1.4826 * np.median(np.abs(v - med))
    lab, n = ndi.label((s < med - max(k * sig, 0.03)) & valid)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        yy, xx = np.nonzero(lab[sl] == i + 1)
        if len(yy) < 5:
            continue
        y = yy + sl[0].start
        x = xx + sl[1].start
        ev = np.linalg.eigvalsh(np.cov(np.vstack([x, y])) + np.eye(2) / 12)
        out.append((x.mean(), y.mean(), len(x), np.sqrt(ev[1] / max(ev[0], 1e-3)), s[y, x].mean()))
    return np.array(out).reshape(-1, 5), med, sig


def fit(d, T, c):
    """d: x, y in nm from image centre; c: expected centre. Returns M, offset."""
    best = (-1,)
    dd = d[np.argsort(-d[:, 2])][:200, :2]
    tt = T[:, :2] - c
    edges = np.arange(-800, 801, 40)
    for flip in (1, -1):
        for ang in range(0, 360):
            t = np.radians(ang)
            M = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([1, flip])
            df = (tt[:, None] - (dd @ M.T)[None]).reshape(-1, 2)
            df = df[np.abs(df).max(1) < 800]
            h = np.histogram2d(df[:, 0], df[:, 1], bins=[edges, edges])[0]
            j = np.unravel_index(h.argmax(), h.shape)
            if h[j] > best[0]:
                best = (h[j], flip, ang, M, c + np.array([edges[j[0]] + 20, edges[j[1]] + 20]), np.sort(h.ravel())[-10])
    M, o = best[3], best[4]
    M, o, n, res = refine(d, T, M, o)
    print("  fit votes", best[0], "10th", best[5], "flip", best[1], "ang", best[2], "M", np.round(M, 4).tolist(),
          "off-c", np.round(o - c, 1), "matched", n, "/", len(d), "res %.1f" % res)
    return M, o


def refine(d, T, M, o, tols=(70, 50, 30, 20, 15)):
    tree = cKDTree(T[:, :2])
    n, res = 0, -1.0
    for tol in tols:
        dist, ix = tree.query(d[:, :2] @ M.T + o)
        ok = dist < tol
        n = int(ok.sum())
        if n < 8:
            break
        A = np.c_[d[ok, :2], np.ones(n)]
        s = np.linalg.lstsq(A, T[ix[ok], :2], rcond=None)[0]
        M, o = s[:2].T, s[2]
        res = float(np.median(np.linalg.norm(A @ s - T[ix[ok], :2], axis=1)))
    return M, o, n, res


def report(r, valid, d, px, T, M, o, full=True):
    """Compare detections (pixels) with truth projected into the image."""
    n = r.shape[0]
    uv = (T[:, :2] - o) @ np.linalg.inv(M).T / px + (n - 1) / 2
    iu = np.round(uv).astype(int)
    ins = np.all((iu >= 4) & (iu < n - 4), axis=1)
    ins[ins] = valid[iu[ins, 1], iu[ins, 0]]
    t, u, ii = T[ins], uv[ins], iu[ins]
    s = ndi.gaussian_filter(r, 0.8)
    lev = s[ii[:, 1], ii[:, 0]]
    dist, ix = cKDTree(d[:, :2]).query(u)
    hit = dist * px < 0.5 * t[:, 2] + 5
    dd = 2 * np.sqrt(d[:, 2] / np.pi) * px
    print("  truth inside", len(t), "hit", int(hit.sum()), "det", len(d))
    if full:
        for nm, c in (("round", t[:, 3] < 2), ("needle", t[:, 3] >= 2)):
            for lo, hi in ((3, 10), (10, 20), (20, 30), (30, 45), (45, 120)):
                q = c & (t[:, 2] >= lo) & (t[:, 2] < hi)
                if q.sum() < 2:
                    continue
                h = q & hit
                print("   %s %d-%d n %d recall %.2f level p10/50/90 %s" % (nm, lo, hi, q.sum(), hit[q].mean(),
                      np.round(np.percentile(lev[q], [10, 50, 90]), 2)), end="")
                if h.any():
                    print(" d_det/d p10/50/90", np.round(np.percentile(dd[ix[h]] / t[h, 2], [10, 50, 90]), 2),
                          "asp", np.round(np.percentile(d[ix[h], 3], [10, 50, 90]), 2), end="")
                print()
    f = []
    for lo in (10, 20, 40):
        for a0, a1 in ((1.0, 1.6), (3.0, 50.0)):
            tt = (t[:, 2] >= lo) & (t[:, 2] <= 3 * lo) & (t[:, 3] >= a0) & (t[:, 3] <= a1)
            p = (dd >= lo) & (dd <= 3 * lo) & ((d[:, 3] < 2) if a0 < 2 else (d[:, 3] >= 2))
            tp = 0
            if tt.any() and p.any():
                e = cKDTree(d[p, :2]).query(u[tt])[0] * px
                tp = int((e < 0.5 * t[tt, 2] + 5).sum())
            f.append("%d%s %.2f(t%d p%d)" % (lo, "R" if a0 < 2 else "N", 2 * tp / max(1, tt.sum() + p.sum()), tt.sum(), p.sum()))
    print("  approx F1:", " ".join(f))


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    p0 = m.specimen.stage.position
    c0 = np.array([p0.x, p0.y]) * 1e9

    def get_truth():
        return np.array([[q["x_nm"], q["y_nm"], q["d_nm"], q["aspect"]] for q in truth()], float)

    T = get_truth()

    def grab(n=1024, e=0.2):
        a = time.time()
        g = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, e)
        return np.asarray(g.data), g.metadata.binary_result.pixel_size.x * 1e9, time.time() - a

    # 1. beam size against C2
    rows = []
    for c2 in (0.457138, 0.45, 0.44, 0.42, 0.40, 0.37, 0.33, 0.28, 0.50, 0.52, 0.55, 0.60):
        m.optics.intensity = c2
        im, px, dt = grab(512)
        b = np.median(im.reshape(16, 32, 16, 32).transpose(0, 2, 1, 3).reshape(16, 16, -1), axis=2)
        on = b > 0.3 * np.percentile(b, 95)
        yy, xx = np.nonzero(on)
        rows.append((c2, on.mean(), np.median(b[on])))
        print("C2 %.4f read %.4f lit %.2f eq.diam %.0f nm centre(px from mid) %.0f %.0f level %.0f mean %.0f" % (
            c2, m.optics.intensity, on.mean(), 2 * np.sqrt(on.sum() / np.pi) * 32 * px,
            xx.mean() * 32 + 16 - 256, yy.mean() * 32 + 16 - 256, np.median(b[on]), im.mean()))
    top = max(q[1] for q in rows)
    c2 = max((q for q in rows if q[1] >= top - 0.02), key=lambda q: q[2])[0]
    m.optics.intensity = c2
    print("using C2", c2, "t %.0f" % (time.time() - t0))

    # 2. focus in the lit area
    f0 = m.optics.focusing.tem.defocus
    for df in (-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16):
        m.optics.focusing.tem.defocus = f0 + df * 1e-6
        im, px, dt = grab(1024)
        r, v = flatten(im)
        g = ndi.gaussian_filter(r, 1)
        print("  df %d std %.4f lap %.5f p1 %.3f p99.9 %.3f" % (
            df, g[v].std(), ndi.laplace(g)[v].std(), np.percentile(g[v], 1), np.percentile(g[v], 99.9)))
    m.optics.focusing.tem.defocus = f0

    # 3. detection and image axes
    im, px, dt = grab(1024)
    r, v = flatten(im)
    d, med, sig = detect(r, v)
    print("start px %.3f dt %.1f lit %.2f med %.3f sig %.4f det %d" % (px, dt, v.mean(), med, sig, len(d)))
    if len(d) < 10:
        print("too few detections; ratio pct", np.round(np.percentile(r[v], [0.1, 1, 5, 50, 95, 99]), 3))
        return
    e = d.copy()
    e[:, :2] = (d[:, :2] - 511.5) * px
    M, o = fit(e, T, c0)
    report(r, v, d, px, T, M, o)
    for ex in (0.5, 1.0):
        im, _, dt = grab(1024, ex)
        r, v = flatten(im)
        d, med, sig = detect(r, v)
        print("exposure", ex, "dt %.1f sig %.4f" % (dt, sig))
        report(r, v, d, px, T, M, o, False)

    # 4. stage moves: real offset against readout
    for dx, dy in ((2e-6, 0), (2e-6, 2e-6), (-2e-6, -2e-6), (0, 0)):
        m.specimen.stage.absolute_move(StagePosition(x=p0.x + dx, y=p0.y + dy))
        q = m.specimen.stage.position
        c = np.array([q.x, q.y]) * 1e9
        T2 = get_truth()
        same = len(T2) == len(T) and np.abs(T2[:, :2] - T[:, :2]).max() < 0.01
        im, px, dt = grab(1024)
        r, v = flatten(im)
        d, med, sig = detect(r, v)
        print("move", dx * 1e9, dy * 1e9, "readout", np.round(c - c0, 1), "truth same", same, "det", len(d))
        if len(d) >= 10:
            e = d.copy()
            e[:, :2] = (d[:, :2] - 511.5) * px
            fit(e, T, c)
    print("t %.0f" % (time.time() - t0))

    # 5. one step higher magnification
    mags = list(m.optics.magnification.available_values)
    i = int(np.argmin([abs(q.nominal - 28500) for q in mags]))
    m.optics.magnification.value = mags[i]
    im, px, dt = grab(1024)
    r, v = flatten(im)
    d, med, sig = detect(r, v)
    print("28500 px %.3f lit %.2f sig %.4f det %d" % (px, v.mean(), sig, len(d)))
    if len(d) >= 10:
        q = m.specimen.stage.position
        e = d.copy()
        e[:, :2] = (d[:, :2] - 511.5) * px
        M, o = fit(e, T, np.array([q.x, q.y]) * 1e9)
        report(r, v, d, px, T, M, o, False)
    print("total t %.0f" % (time.time() - t0))
