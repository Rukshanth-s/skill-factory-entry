# KIND: experiment
# SEED: 2
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.fft import dctn, idctn
from scipy.spatial import cKDTree
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point


def mat(ang):
    t = np.radians(ang)
    return np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]])


def phase(A, B, px, dz, L0=600.0):
    """Transport of intensity. A: negative defocus, B: positive, dz in nm. Returns phase (rad, 200 kV)."""
    A = A / np.median(A)
    B = B / np.median(B)
    D = (B - A) / np.maximum(0.5 * (A + B), 0.2)
    D = D - D.mean()
    n = D.shape[0]
    w = (2 - 2 * np.cos(np.pi * np.arange(n) / n)) / px ** 2
    q2 = w[:, None] + w[None, :]
    q0 = (2 * np.pi / L0) ** 2
    P = idctn(dctn(D, norm="ortho") * q2 / (q2 + q0) ** 2, norm="ortho") * 2513.0 / dz
    sm = P[::8, ::8]
    bg = ndi.gaussian_filter(ndi.percentile_filter(sm, 40, size=max(5, int(400 / (8 * px)))), 2)
    bg = ndi.zoom(bg, 8, order=1)[:n, :n]
    return P - bg


def detect(P, px, k=5.0):
    s = ndi.gaussian_filter(P, 0.7)
    med = np.median(s)
    lo = s[s < med]
    sig = 1.4826 * np.median(med - lo)
    t0 = med + k * sig
    lab, n = ndi.label(s > t0)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        c = lab[sl] == i + 1
        if c.sum() < 4:
            continue
        v = s[sl]
        pk = np.percentile(v[c], 95) - med
        l2, n2 = ndi.label(c & (v - med > 0.5 * pk))
        for j in range(1, n2 + 1):
            yy, xx = np.nonzero(l2 == j)
            if len(yy) < 3:
                continue
            ev = np.linalg.eigvalsh(np.cov(np.vstack([xx, yy])) + np.eye(2) / 12)
            out.append((xx.mean() + sl[1].start, yy.mean() + sl[0].start, 2 * np.sqrt(len(xx) / np.pi) * px,
                        np.sqrt(ev[1] / max(ev[0], 1e-3)), pk))
    return np.array(out).reshape(-1, 5), med, sig


def register(P, px, T, c, angs):
    """Coarse: correlate truth map with the phase map. Returns z, angle, offset."""
    b = 4
    n = P.shape[0] // b
    q = np.clip(P, 0, np.percentile(P, 99)).reshape(n, b, n, b).mean((1, 3))
    q = q - q.mean()
    N = 2 * n
    F = np.fft.rfft2(q, s=(N, N))
    pb = px * b
    best = (-1, 0, c)
    for ang in angs:
        M = mat(ang)
        uv = (T[:, :2] - c) @ np.linalg.inv(M).T / pb + (n - 1) / 2
        kk = np.round(uv).astype(int)
        ok = np.all((kk >= 0) & (kk < n), axis=1)
        g = np.zeros((n, n))
        np.add.at(g, (kk[ok, 1], kk[ok, 0]), np.minimum(T[ok, 2], 50.0))
        g = ndi.gaussian_filter(g, 1.0)
        g = g - g.mean()
        cc = np.fft.fftshift(np.fft.irfft2(F * np.conj(np.fft.rfft2(g, s=(N, N))), s=(N, N)))
        j = np.unravel_index(cc.argmax(), cc.shape)
        z = cc[j] / cc.std()
        if z > best[0]:
            best = (z, ang, c - M @ (np.array([j[1] - n, j[0] - n]) * pb))
    return best


def refine(d, px, T, M, o):
    tree = cKDTree(T[:, :2])
    e = (d[:, :2] - 511.5) * px
    cnt, res = 0, -1.0
    for tol in (50, 30, 20, 15):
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


def report(P, d, med, px, T, M, o, full):
    uv = (T[:, :2] - o) @ np.linalg.inv(M).T / px + 511.5
    ins = np.all((uv >= 5) & (uv < 1019), axis=1)
    t, u = T[ins], uv[ins]
    if len(t) < 5 or len(d) < 5:
        return
    s = ndi.gaussian_filter(P, 0.7) - med
    lev = s[np.round(u[:, 1]).astype(int), np.round(u[:, 0]).astype(int)]
    dist, ix = cKDTree(d[:, :2]).query(u)
    hit = dist * px < 0.5 * t[:, 2] + 5
    if full:
        for nm, c in (("R", t[:, 3] < 2), ("N", t[:, 3] >= 2)):
            for a, b in ((5, 10), (10, 20), (20, 30), (30, 45), (45, 130)):
                q = c & (t[:, 2] >= a) & (t[:, 2] < b)
                h = q & hit
                if h.sum() < 2:
                    continue
                f = lambda v: "/".join("%.2f" % x for x in np.percentile(v, [10, 50, 90]))
                print("   %s%d n%d rec %.2f lev %s d/d0 %s asp %s" % (
                    nm, a, q.sum(), hit[q].mean(), f(lev[q]), f(d[ix[h], 2] / t[h, 2]), f(d[ix[h], 3])))
    out = []
    for lo in (10, 20, 40):
        for nd in (False, True):
            a = (t[:, 2] >= lo) & (t[:, 2] <= 3 * lo) & ((t[:, 3] >= 2) == nd)
            p = (d[:, 2] >= lo) & (d[:, 2] <= 3 * lo) & ((d[:, 3] >= 2) == nd)
            tp = 0
            if a.any() and p.any():
                tp = int((cKDTree(d[p, :2]).query(u[a])[0] * px < 0.5 * t[a, 2] + 5).sum())
            out.append("%d%s %.2f(t%d p%d)" % (lo, "N" if nd else "R", 2 * tp / max(1, a.sum() + p.sum()), a.sum(), p.sum()))
    print("   true %d hit %d det %d F1 %s" % (len(t), hit.sum(), len(d), " ".join(out)))


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    p0 = m.specimen.stage.position
    c0 = np.array([p0.x, p0.y]) * 1e9
    T = np.array([[q["x_nm"], q["y_nm"], q["d_nm"], q["aspect"]] for q in truth()], float)
    mags = list(m.optics.magnification.available_values)
    foc = m.optics.focusing.tem
    f0 = foc.defocus

    def setmag(want, c2):
        i = int(np.argmin([abs(v.nominal - want) for v in mags]))
        m.optics.magnification.value = mags[i]
        m.optics.intensity = c2

    def grab(e=1.0):
        a = time.time()
        g = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, e)
        return np.asarray(g.data).astype(float), g.metadata.binary_result.pixel_size.x * 1e9, time.time() - a

    def pair(df, e=1.0):
        a = time.time()
        foc.defocus = f0 - df * 1e-6
        A, px, _ = grab(e)
        foc.defocus = f0 + df * 1e-6
        B, px, _ = grab(e)
        foc.defocus = f0
        return phase(A, B, px, 2000.0 * df), px, time.time() - a

    def analyse(tag, P, px, dt, c, angs, full=False):
        d, med, sig = detect(P, px)
        z, ang, o = register(P, px, T, c, angs)
        M, o2, cnt, res = refine(d, px, T, mat(ang), o)
        print("%s px %.2f dt %.1f sig %.3f z %.1f ang %.1f off %s M %s matched %d/%d res %.1f" % (
            tag, px, dt, sig, z, ang, np.round(o2 - c, 1), np.round(M, 3).tolist(), cnt, len(d), res))
        if cnt:
            report(P, d, med, px, T, M, o2, full)
        return o2

    near = (82.8, 83.8, 84.8)
    setmag(20000, 0.39)
    for e in (1.0, 2.0, 4.0):
        im, px, dt = grab(e)
        s = ndi.gaussian_filter(im / np.median(im), 0.8)
        print("exposure %.0f dt %.1f median %.0f max %.0f sig %.4f" % (
            e, dt, np.median(im), im.max(), 1.4826 * np.median(np.abs(s - np.median(s)))))
    for df, e in ((2, 1.0), (4, 1.0), (4, 4.0), (8, 1.0)):
        P, px, dt = pair(df, e)
        analyse("20000 df %d e %.0f" % (df, e), P, px, dt, c0, near, (df, e) in ((4, 4.0), (8, 1.0)))
    print("t %.0f" % (time.time() - t0))

    # image shift instead of stage moves
    s0 = m.optics.deflectors.image_shift
    x0, y0 = s0.x, s0.y
    for sx, sy in ((1e-6, 0.0), (0.0, 1e-6), (2e-6, 0.0)):
        try:
            m.optics.deflectors.image_shift = Point(x0 + sx, y0 + sy)
            P, px, dt = pair(4)
            analyse("image_shift %.0f %.0f" % (sx * 1e9, sy * 1e9), P, px, dt, c0, near)
        except Exception as ex:
            print("image_shift", sx, sy, "failed", str(ex)[:150])
    m.optics.deflectors.image_shift = Point(x0, y0)
    print("t %.0f" % (time.time() - t0))

    # lower magnifications, any rotation
    for want, c2 in ((14000, 0.36), (11000, 0.33), (8300, 0.30)):
        setmag(want, c2)
        im, px, dt = grab(1.0)
        b = im.reshape(8, 128, 8, 128).mean((1, 3))
        print("mag %d median %.0f dt %.1f evenness %.2f" % (want, np.median(im), dt, b.min() / b.max()))
        P, px, dt = pair(6, 2.0)
        analyse(str(want), P, px, dt, c0, np.arange(0, 360, 1.0) + 0.8, want == 14000)
    setmag(28500, 0.41)
    P, px, dt = pair(4, 2.0)
    analyse("28500", P, px, dt, c0, near, True)
    print("total t %.0f" % (time.time() - t0))
