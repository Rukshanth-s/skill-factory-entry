# KIND: experiment
# SEED: 2
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


def mat(ang):
    t = np.radians(ang)
    return np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]])


def flatten(im):
    a = im.astype(float)
    small = a.reshape(a.shape[0] // 8, 8, a.shape[1] // 8, 8).mean((1, 3))
    b = ndi.gaussian_filter(ndi.percentile_filter(small, 60, size=15), 2)
    bg = ndi.zoom(b, 8, order=1, grid_mode=True, mode="nearest")
    return a / np.maximum(bg, 1e-6)


def detect(r, thr, sm=0.8):
    s = ndi.gaussian_filter(r, sm)
    lab, n = ndi.label(s < np.median(s) - thr)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        yy, xx = np.nonzero(lab[sl] == i + 1)
        if len(yy) < 5:
            continue
        ev = np.linalg.eigvalsh(np.cov(np.vstack([xx, yy])) + np.eye(2) / 12)
        out.append((xx.mean() + sl[1].start, yy.mean() + sl[0].start, len(xx), np.sqrt(ev[1] / max(ev[0], 1e-3))))
    return np.array(out).reshape(-1, 4)


def register(r, px, T, c, angs):
    """Correlate a truth map with image darkness; returns z score, angle, offset (nm)."""
    n = r.shape[0] // 2
    q = np.clip(1 - ndi.gaussian_filter(r, 1), 0, 0.1).reshape(n, 2, n, 2).mean((1, 3))
    q = q - q.mean()
    N = 2 * n
    pad = np.zeros((N, N))
    h = n // 2
    pad[h:h + n, h:h + n] = q
    F = np.fft.rfft2(pad)
    p2 = 2 * px
    best = (-1, 0, c)
    lim = min(h - 2, int(1200 / p2))
    for ang in angs:
        M = mat(ang)
        uv = (T[:, :2] - c) @ np.linalg.inv(M).T / p2 + (N - 1) / 2
        k = np.round(uv).astype(int)
        ok = np.all((k >= 0) & (k < N), axis=1)
        g = np.zeros((N, N))
        np.add.at(g, (k[ok, 1], k[ok, 0]), np.minimum(T[ok, 2], 50.0))
        g = ndi.gaussian_filter(g, max(1.0, 10 / p2))
        cc = np.fft.fftshift(np.fft.irfft2(F * np.conj(np.fft.rfft2(g)), s=(N, N)))
        w = cc[n - lim:n + lim + 1, n - lim:n + lim + 1]
        j = np.unravel_index(w.argmax(), w.shape)
        z = (w[j] - w.mean()) / w.std()
        if z > best[0]:
            du = np.array([j[1] - lim, j[0] - lim]) * p2
            best = (z, ang, c - M @ du)
    return best


def refine(d, px, n, T, M, o):
    tree = cKDTree(T[:, :2])
    e = (d[:, :2] - (n - 1) / 2) * px
    cnt, res = 0, -1.0
    for tol in (30, 20, 12, 10):
        dist, ix = tree.query(e @ M.T + o)
        ok = dist < tol
        if ok.sum() < 12:
            break
        cnt = int(ok.sum())
        A = np.c_[e[ok], np.ones(cnt)]
        s = np.linalg.lstsq(A, T[ix[ok], :2], rcond=None)[0]
        M, o = s[:2].T, s[2]
        res = float(np.median(np.linalg.norm(A @ s - T[ix[ok], :2], axis=1)))
    return M, o, cnt, res


BINS = ((5, 10), (10, 20), (20, 30), (30, 45), (45, 130))


def project(T, M, o, px, n):
    uv = (T[:, :2] - o) @ np.linalg.inv(M).T / px + (n - 1) / 2
    return uv, np.all((uv >= 5) & (uv < n - 5), axis=1)


def contrast(r, px, T, M, o):
    """Median and 10/90 percentiles of darkness at the true centres."""
    n = r.shape[0]
    uv, ins = project(T, M, o, px, n)
    s = ndi.gaussian_filter(r, 0.8)
    lev = 1 - s[np.round(uv[ins, 1]).astype(int), np.round(uv[ins, 0]).astype(int)]
    t = T[ins]
    txt = []
    for nm, c in (("R", t[:, 3] < 2), ("N", t[:, 3] >= 2)):
        for lo, hi in BINS:
            q = c & (t[:, 2] >= lo) & (t[:, 2] < hi)
            if q.sum() > 2:
                txt.append("%s%d:%s" % (nm, lo, "/".join("%.3f" % v for v in np.percentile(lev[q], [10, 50, 90]))))
    return " ".join(txt)


def score(r, px, T, M, o, thr):
    n = r.shape[0]
    d = detect(r, thr)
    uv, ins = project(T, M, o, px, n)
    t, u = T[ins], uv[ins]
    if len(d) < 3 or len(t) < 3:
        return "thr %.3f det %d" % (thr, len(d))
    dd = 2 * np.sqrt(d[:, 2] / np.pi) * px
    dist, ix = cKDTree(d[:, :2]).query(u)
    hit = dist * px < 0.5 * t[:, 2] + 5
    out = ["thr %.3f det %d true %d hit %d" % (thr, len(d), len(t), hit.sum())]
    for nm, c in (("R", t[:, 3] < 2), ("N", t[:, 3] >= 2)):
        h = hit & c & (t[:, 2] >= 15)
        if h.sum() > 2:
            out.append("%s size ratio %s asp %s" % (nm, np.round(np.percentile(dd[ix[h]] / t[h, 2], [10, 50, 90]), 2),
                                                  np.round(np.percentile(d[ix[h], 3], [10, 50, 90]), 1)))
    f = []
    for lo in (10, 20, 40):
        for nd in (False, True):
            a = (t[:, 2] >= lo) & (t[:, 2] <= 3 * lo) & ((t[:, 3] >= 2) == nd)
            p = (dd >= lo) & (dd <= 3 * lo) & ((d[:, 3] >= 2) == nd)
            tp = 0
            if a.any() and p.any():
                tp = int((cKDTree(d[p, :2]).query(u[a])[0] * px < 0.5 * t[a, 2] + 5).sum())
            f.append("%d%s %.2f" % (lo, "N" if nd else "R", 2 * tp / max(1, a.sum() + p.sum())))
    return " ".join(out) + "\n     F1 " + " ".join(f)


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    p0 = m.specimen.stage.position
    c0 = np.array([p0.x, p0.y]) * 1e9
    T = np.array([[q["x_nm"], q["y_nm"], q["d_nm"], q["aspect"]] for q in truth()], float)
    nn = cKDTree(T[:, :2]).query(T[:, :2], k=2)[0][:, 1]
    print("n", len(T), "stage", np.round(c0, 1), "neighbour dist pct", np.round(np.percentile(nn, [5, 25, 50, 75]), 1),
          "touching %.2f" % (nn < T[:, 2]).mean())
    mags = list(m.optics.magnification.available_values)
    foc = m.optics.focusing.tem

    def setmag(want, c2):
        i = int(np.argmin([abs(v.nominal - want) for v in mags]))
        m.optics.magnification.value = mags[i]
        m.optics.intensity = c2

    def grab(e=0.5):
        a = time.time()
        g = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, e)
        r = flatten(np.asarray(g.data))
        return r, g.metadata.binary_result.pixel_size.x * 1e9, time.time() - a

    def align(tag, r, px, dt, c, angs):
        z, ang, o = register(r, px, T, c, angs)
        s = ndi.gaussian_filter(r, 0.8)
        sig = 1.4826 * np.median(np.abs(s - np.median(s)))
        M, o2, cnt, res = refine(detect(r, max(0.015, 4 * sig)), px, 1024, T, mat(ang), o)
        print("%s px %.3f dt %.1f sig %.4f z %.1f ang %d off-c %s refined %s M %s matched %d res %.1f" % (
            tag, px, dt, sig, z, ang, np.round(o - c, 0), np.round(o2 - c, 1), np.round(M, 3).tolist(), cnt, res))
        return M, o2, sig

    near = range(78, 91)
    # start frame: offset should be near zero if the frame is understood
    setmag(20000, 0.39)
    r, px, dt = grab()
    M, o, sig = align("start 20000", r, px, dt, c0, near)
    print("  contrast", contrast(r, px, T, M, o))

    # focus at 28500x
    setmag(28500, 0.41)
    r, px, dt = grab()
    M, o, sig = align("28500", r, px, dt, c0, near)
    f0 = foc.defocus
    laps = []
    for df in (-6, -4, -3, -2, -1, 0, 2, 4):
        foc.defocus = f0 + df * 1e-6
        r, px, dt = grab()
        lap = ndi.laplace(ndi.gaussian_filter(r, 1)).std()
        laps.append((lap, df))
        print(" df %d lap %.5f %s" % (df, lap, contrast(r, px, T, M, o)))
    best = min(laps)[1]
    foc.defocus = f0 + best * 1e-6
    print("focus used", best, "t %.0f" % (time.time() - t0))

    # magnification comparison at that focus
    for want, c2 in ((8300, 0.28), (20000, 0.39), (28500, 0.41), (46000, 0.43)):
        setmag(want, c2)
        r, px, dt = grab()
        M, o, sig = align("mag %d" % want, r, px, dt, c0, near)
        print("  contrast", contrast(r, px, T, M, o))
        for thr in (4 * sig, 8 * sig) if want > 8300 else (4 * sig,):
            print("  ", score(r, px, T, M, o, thr))

        if want == 28500:
            # small crop around a typical needle that has neighbours
            uv, ins = project(T, M, o, px, 1024)
            cand = np.nonzero(ins & (T[:, 3] > 2) & (T[:, 2] > 20) & np.all(np.abs(uv - 512) < 440, axis=1))[0]
            if len(cand):
                cnt = [(np.abs(uv - uv[i]).max(1) < 25).sum() for i in cand]
                i = cand[int(np.argsort(cnt)[len(cnt) // 2])]
                x, y = np.round(uv[i]).astype(int)
                s = ndi.gaussian_filter(r, 0.5)[y - 14:y + 14, x - 26:x + 26]
                chars = " .:-=+*#%@"
                print("crop, one char = 1 px, darkness 0.03 per step")
                for row in np.clip((1 - s) / 0.03, 0, 9).astype(int):
                    print("".join(chars[k] for k in row))
                w = (np.abs(uv[:, 0] - x) < 26) & (np.abs(uv[:, 1] - y) < 14)
                print("in crop col,row,d,asp:", [(int(a - x + 26), int(b - y + 14), round(float(q[2])), round(float(q[3])))
                                               for (a, b), q in zip(uv[w], T[w])])

    # one stage move, true position from the truth map
    setmag(20000, 0.39)
    m.specimen.stage.absolute_move(StagePosition(x=p0.x + 1.5e-6, y=p0.y + 1.5e-6))
    q = m.specimen.stage.position
    r, px, dt = grab()
    align("moved 1500,1500", r, px, dt, np.array([q.x, q.y]) * 1e9, near)
    print("total t %.0f" % (time.time() - t0))
