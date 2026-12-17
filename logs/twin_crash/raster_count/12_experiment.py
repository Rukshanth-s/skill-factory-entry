# KIND: experiment
# SEED: 1
import math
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


def register(fa, fb, rmax, rmin):
    n = fa.shape[0]
    s = (2 * n, 2 * n)
    c = np.fft.irfft2(np.conj(np.fft.rfft2(fa, s)) * np.fft.rfft2(fb, s), s)
    k = np.fft.fftfreq(2 * n, 1.0 / (2 * n))
    dist = np.hypot(k[None, :], k[:, None])
    ok = (dist <= rmax) & (dist >= rmin)
    v = c[ok]
    i, j = np.unravel_index(np.argmax(np.where(ok, c, -np.inf)), c.shape)
    return np.array([k[j], k[i]]), float((c[i, j] - v.mean()) / (v.std() + 1e-12))


def blobs(sm, thr, px):
    """centres (x, y) px, equivalent diameter nm, peak darkness"""
    lab, n = ndi.label(sm > thr)
    if n == 0:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    idx = np.arange(1, n + 1)
    area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    d = np.sqrt(4 * area / math.pi) * px
    com = np.array(ndi.center_of_mass(sm, lab, idx)).reshape(-1, 2)[:, ::-1]
    pk = np.asarray(ndi.maximum(sm, lab, idx))
    k = (d >= 2.5) & (d <= 60)
    return com[k], d[k], pk[k]


def vote(Q, T, M, sc):
    """best offset (truth - predicted) for a given image -> stage matrix"""
    bins = np.arange(-600, 601, 25)
    W = Q @ M.T + sc
    d = (T[:, None] - W[None]).reshape(-1, 2)
    h = np.histogram2d(d[:, 0], d[:, 1], bins=[bins, bins])[0]
    i, j = np.unravel_index(np.argmax(h), h.shape)
    return int(h.max()), np.array([bins[i] + 12.5, bins[j] + 12.5])


def refine(Q, T, M, off, free):
    tree = cKDTree(T)
    d = None
    for tol in (30, 20, 12, 8):
        d, k = tree.query(Q @ M.T + off)
        ok = d < tol
        if ok.sum() < 6:
            return None
        if free:
            X = np.c_[Q[ok], np.ones(ok.sum())]
            S = np.linalg.lstsq(X, T[k[ok]], rcond=None)[0]
            M, off = S[:2].T, S[2]
        else:
            off = off + np.median(T[k[ok]] - (Q[ok] @ M.T + off), axis=0)
    d, _ = tree.query(Q @ M.T + off)
    return M, off, int((d < 8).sum()), float(np.median(d[d < 8])) if (d < 8).any() else None


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    tr = list(truth())
    T = np.array([[q["x_nm"], q["y_nm"]] for q in tr], float)
    D = np.array([q["d_nm"] for q in tr], float)
    x0, y0, x1, y1 = [float(v) for v in params["region_nm"]]
    lo = np.array([x0, y0]) + 10
    hi = np.array([x1, y1]) - 10
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    st = {"O": None, "M": None}

    def beam():
        c0 = m.optics.intensity
        best = (-1.0, c0)
        for c2 in (c0, 0.435, 0.413, 0.398, 0.378, 0.347, 0.303):
            m.optics.intensity = c2
            a, px, dt = grab(m, 512)
            f = float(darkness(a, px)[1].mean())
            print("C2 %.3f lit %.3f median %.0f p99 %.0f t %.1f"
                  % (c2, f, np.median(a), np.percentile(a, 99), dt))
            if f > best[0] + 0.005:
                best = (f, c2)
            if f > 0.97:
                break
        m.optics.intensity = best[1]
        print("use C2", best[1])

    def axes():
        sp = stage(m)
        a, px, _ = grab(m, 512)
        fp = feat(darkness(a, px)[0])
        S, V = [], []
        for step in ((-600, 0), (0, 600)):
            move(m, sp + np.array(step))
            sn = stage(m)
            a, px, _ = grab(m, 512)
            fn = feat(darkness(a, px)[0])
            ds = sn - sp
            r = float(np.hypot(*ds)) / px
            d, q = register(fp, fn, 1.2 * r, 0.8 * r)
            print("move", step, "readout", ds.round(1), "feature shift nm", (d * px).round(1), "q %.1f" % q)
            S.append(ds)
            V.append(d * px)
            sp, fp = sn, fn
        B = np.array(V).T @ np.linalg.inv(np.array(S).T)
        U, w, Vt = np.linalg.svd(B)
        st["O"] = -(U @ Vt)
        print("O", st["O"].round(3).tolist(), "sv", w.round(3))

    def look(name, sc, full):
        a, px, dt = grab(m)
        dk, lit = darkness(a, px)
        sm = ndi.gaussian_filter(dk, 1.0)
        v = sm[lit] if lit.any() else sm.ravel()
        noise = 1.4826 * float(np.median(np.abs(v - np.median(v))))
        half = (a.shape[0] - 1) / 2.0
        P, d, pk = blobs(sm, 0.10, px)
        print(name, "px %.3f t %.1f lit %.3f median %.0f noise %.4f n(0.10) %d"
              % (px, dt, lit.mean(), np.median(a), noise, len(P)))
        if len(P) < 8:
            return
        Q = ((P - half) * px)[np.argsort(-pk * d)[:150]]
        if full or st["M"] is None:
            res = []
            for flip in (1, -1):
                for ang in range(360):
                    th = math.radians(ang)
                    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
                    M = R @ np.diag([1.0, flip])
                    h, o = vote(Q, T, M, sc)
                    res.append((h, flip, ang, o, M))
            res.sort(key=lambda z: -z[0])
            print("  fit votes/flip/angle/off", [(z[0], z[1], z[2], z[3].tolist()) for z in res[:3]])
            if st["O"] is not None:
                h, o = vote(Q, T, st["O"].T, sc)
                print("  using measured axes: votes", h, "off", o.tolist())
            fit = refine(Q, T, res[0][4], sc + res[0][3], True)
        else:
            h, o = vote(Q, T, st["M"], sc)
            print("  votes", h, "off", o.tolist())
            fit = refine(Q, T, st["M"], sc + o, False)
        if fit is None:
            print("  refine failed")
            return
        M, off, nm, resid = fit
        if full and st["M"] is None:
            st["M"] = M
        print("  M", M.round(4).tolist(), "true-readout nm", (off - sc).round(1), "matched", nm,
              "of", len(Q), "residual", resid)

        pix = (T - off) @ np.linalg.inv(M).T / px + half
        n = a.shape[0]
        ij = np.clip(np.round(pix).astype(int), 0, n - 1)
        ins = np.all((pix > 5) & (pix < n - 6), axis=1) & lit[ij[:, 1], ij[:, 0]]
        ins &= np.all((T > lo) & (T < hi), axis=1)
        print("  true in view", int(ins.sum()))
        if not ins.any():
            return
        tree = cKDTree(T)
        for thr in (0.05, 0.08, 0.10, 0.15, 0.20, 0.30):
            P, d, pk = blobs(sm, thr, px)
            if not len(P):
                continue
            W = ((P - half) * px) @ M.T + off
            k = np.all((W > lo) & (W < hi), axis=1) & np.all((P > 5) & (P < n - 6), axis=1)
            W, d, pk = W[k], d[k], pk[k]
            if not len(W):
                continue
            hit = cKDTree(W).query(T[ins])[0] < 8
            bad = tree.query(W)[0] > 10
            rec = []
            for p, q in ((0, 5), (5, 7), (7, 10), (10, 99)):
                g = (D[ins] >= p) & (D[ins] < q)
                rec.append(round(float(hit[g].mean()), 2) if g.any() else None)
            print("  thr %.2f n/true %.2f recall %.2f by d %s false %d"
                  % (thr, len(W) / ins.sum(), hit.mean(), rec, bad.sum()))
            if thr == 0.10:
                for lab, g in (("true", ~bad), ("false", bad)):
                    if g.any():
                        print("   ", lab, "d pct10,50,90", np.percentile(d[g], [10, 50, 90]).round(1),
                              "peak", np.percentile(pk[g], [10, 50, 90]).round(2))

    def mags():
        move(m, centre)
        sc = stage(m)
        print("centre asked", centre.round(1), "readout", sc.round(1))
        for nominal in (46000, 28500, 20000):
            set_mag(m, nominal)
            look("%.1fk" % (nominal / 1000), sc, True)

    def tiles():
        set_mag(m, 46000)
        for dx, dy in ((-450, -450), (450, 450)):
            move(m, centre + np.array([dx, dy]))
            look("tile %d %d" % (dx, dy), stage(m), False)

    def focus():
        set_mag(m, 46000)
        move(m, centre)
        d0 = m.optics.focusing.tem.defocus
        for off in (-2e-6, -1e-6, 0.0, 1e-6, 2e-6):
            m.optics.focusing.tem.defocus = d0 + off
            a, px, _ = grab(m, 512)
            dk, lit = darkness(a, px)
            sm = ndi.gaussian_filter(dk, 0.7)
            P, d, pk = blobs(sm, 0.10, px)
            print("defocus %.1e std %.4f n %d median peak %s"
                  % (off, sm[lit].std() if lit.any() else 0, len(P),
                     round(float(np.median(pk)), 3) if len(pk) else None))
        m.optics.focusing.tem.defocus = d0

    print("true n", len(T), "start", stage(m).round(1))
    set_mag(m, 20000)
    for label, part in (("beam", beam), ("axes", axes), ("mags", mags), ("tiles", tiles), ("focus", focus)):
        print("==", label, "at %.1f s" % (time.time() - t0))
        try:
            part()
        except Exception as ex:
            print("FAILED", label, repr(ex)[:200])
    print("total %.1f s" % (time.time() - t0))
