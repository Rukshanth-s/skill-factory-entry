# KIND: experiment
# SEED: 1
import time
import numpy as np
from scipy import ndimage as ndi
from scipy import fft as sfft
from scipy.optimize import least_squares
from scipy.special import erf
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

ANG = np.radians(83.77)
M = 0.9985 * np.array([[np.cos(ANG), np.sin(ANG)], [np.sin(ANG), -np.cos(ANG)]])
IM = np.linalg.inv(M).T
NPX = 1024
MID = (NPX - 1) / 2
DF = 4.0
FR = (0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
CLASSES = [(10, 30, False), (20, 60, False), (40, 120, False), (10, 30, True), (20, 60, True), (40, 120, True)]


def phase_map(A, B, px, dz, L0=500.0):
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
    """Detector of the skill. Rows: x, y (px), d (nm), aspect, peak (rad)."""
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


def contours(s, row, px, up=3):
    """For each fraction of the local peak: d (nm), aspect, compactness, angle, x, y (px)."""
    x, y, d, asp = row[:4]
    out = np.tile([d, asp, 9.0, 0.0, x, y], (len(FR), 1))
    r = int(np.clip(1.3 * d / px * np.sqrt(asp) + 12, 14, 70))
    xi, yi = int(round(x)), int(round(y))
    y0, x0 = max(yi - r, 0), max(xi - r, 0)
    p = s[y0:yi + r + 1, x0:xi + r + 1]
    if min(p.shape) < 6:
        return out
    z = ndi.zoom(p, up, order=1)
    fy, fx = (p.shape[0] - 1) / (z.shape[0] - 1), (p.shape[1] - 1) / (z.shape[1] - 1)
    Y, X = np.mgrid[:z.shape[0], :z.shape[1]]
    X, Y = X * fx + x0, Y * fy + y0
    core = np.hypot(X - x, Y - y) <= max(1.5, 0.25 * d / px)
    if not core.any():
        return out
    v = np.where(core, z, -np.inf)
    j = np.unravel_index(v.argmax(), v.shape)
    for n, f in enumerate(FR):
        lab, _ = ndi.label(z > f * z[j])
        if lab[j] == 0:
            continue
        k = lab == lab[j]
        if k.sum() < 6:
            continue
        ar = k.sum() * fx * fy
        w, V = np.linalg.eigh(np.cov(np.vstack([X[k], Y[k]])))
        w = np.maximum(w, 0.02)
        edge = k[0].any() or k[-1].any() or k[:, 0].any() or k[:, -1].any()
        out[n] = (2 * np.sqrt(ar / np.pi) * px, np.sqrt(w[1] / w[0]),
                  9.0 if edge else 4 * np.pi * np.sqrt(w[0] * w[1]) / ar,
                  np.arctan2(V[1, 1], V[0, 1]), X[k].mean(), Y[k].mean())
    return out


def rect_fit(s, c, px, sg=1.2):
    """Blurred rectangle fitted to the map, started from a contour row; returns d (nm), aspect, misfit."""
    d, asp, _, th, x, y = c
    asp = min(max(asp, 1.2), 8)
    L, w = d / px * np.sqrt(asp * np.pi / 4), d / px * np.sqrt(np.pi / 4 / asp)
    r = int(np.clip(0.6 * L + 5, 7, 40))
    xi, yi = int(round(x)), int(round(y))
    if xi - r < 0 or yi - r < 0 or xi + r >= NPX or yi + r >= NPX:
        return d, asp, 9.0
    p = s[yi - r:yi + r + 1, xi - r:xi + r + 1]
    Y, X = np.mgrid[yi - r:yi + r + 1, xi - r:xi + r + 1]
    u0 = (X - x) * np.cos(th) + (Y - y) * np.sin(th)
    v0 = -(X - x) * np.sin(th) + (Y - y) * np.cos(th)
    k = (np.abs(u0) < L / 2 + 5) & (np.abs(v0) < w / 2 + 4)
    X, Y, p = X[k], Y[k], p[k]
    am = max(float(np.percentile(p, 95)), 1e-3)
    q = 1.4142 * sg

    def model(t):
        cs, sn = np.cos(t[4]), np.sin(t[4])
        u = (X - t[0]) * cs + (Y - t[1]) * sn
        v = -(X - t[0]) * sn + (Y - t[1]) * cs
        a, b = np.exp(t[2]) / 2, np.exp(t[3]) / 2
        return t[5] * 0.25 * (erf((u + a) / q) - erf((u - a) / q)) * (erf((v + b) / q) - erf((v - b) / q)) + t[6]

    try:
        o = least_squares(lambda t: (model(t) - p) / am, [x, y, np.log(L), np.log(max(w, 0.8)), th, am, 0.0],
                          loss="soft_l1", f_scale=0.1, max_nfev=25)
    except ValueError:
        return d, asp, 9.0
    a, b = np.exp(np.clip(o.x[2:4], -2, 5))
    mis = float(np.sqrt(np.mean((model(o.x) - p) ** 2)) / max(abs(o.x[5]), 1e-3))
    return 2 * np.sqrt(a * b / np.pi) * px, max(a, b) / min(a, b), mis


def match(T, D):
    out = np.full(len(D), -1)
    if len(T) == 0 or len(D) == 0:
        return out
    r = np.hypot(D[:, None, 0] - T[None, :, 0], D[:, None, 1] - T[None, :, 1])
    i, j = np.nonzero(r <= 0.5 * T[None, :, 2] + 5)
    used = np.zeros(len(T), bool)
    for k in np.argsort(r[i, j]):
        if out[i[k]] < 0 and not used[j[k]]:
            out[i[k]] = j[k]
            used[j[k]] = True
    return out


def run(microscope, truth, **params):
    t0 = time.time()
    m = microscope
    foc = m.optics.focusing.tem
    stage = m.specimen.stage
    mag = m.optics.magnification
    p0 = stage.position
    c0 = np.array([p0.x, p0.y]) * 1e9
    a0 = p0.a if p0.a is not None else 0.0
    T = np.array([[t["x_nm"], t["y_nm"], t["d_nm"], t["aspect"]] for t in truth()], float)
    T[:, :2] -= c0
    m.detectors.screen.retract()
    mags = list(mag.available_values)
    st = {"e": 0.5, "f0": foc.defocus, "b": 0.0}
    SET = ((20000, 0.39), (28500, 0.41))
    exps = {}

    def setup(n):
        mag.value = mags[int(np.argmin([abs(v.nominal - SET[n][0]) for v in mags]))]
        m.optics.intensity = SET[n][1]
        st["e"] = exps.get(n, 0.5)

    def grab(df):
        foc.defocus = st["f0"] + df * 1e-6
        while True:
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, NPX, st["e"])
            a = np.asarray(im.data).astype(float)
            st["b"] = float(np.percentile(a, 99.9))
            if st["b"] > 460e3 and st["e"] > 0.02:
                st["e"] *= 0.6
                continue
            return a, im.metadata.binary_result.pixel_size.x * 1e9

    def rough(a):
        return ndi.laplace(ndi.gaussian_filter(a / np.median(a), 1))[8:-8, 8:-8].var()

    for n in (1, 0):
        setup(n)
        grab(-DF)
        exps[n] = float(np.clip(st["e"] * 400e3 / max(st["b"], 1.0), 0.02, 8.0))
    setup(0)
    l1, l2, l3 = [rough(grab(f)[0]) for f in (-DF, 0.0, DF)]
    curv = (l1 + l3 - 2 * l2) / (2 * DF ** 2)
    v = -(l3 - l1) / (2 * DF) / (2 * curv) if curv > 0 else 0.0
    st["f0"] += float(np.clip(v, -6, 6)) * 1e-6
    stage.absolute_move(StagePosition(a=a0 + np.radians(12)))
    kc = float(np.cos(stage.position.a) / np.cos(a0))
    T[:, :2] = (T[:, :2] * [1, kc]) @ IM              # truth in the tilted image frame

    data = {0: [], 1: []}       # per tile: truth, detections, contours, fits, map, frames, centre, px
    for gxy in ((0, 0), (1, 1), (-1, 1), (-1, -1), (1, -1)):
        if time.time() - t0 > 170:
            print("time guard")
            break
        want = np.array(gxy, float) * 1980.0
        mv = M @ want * 1e-9
        stage.absolute_move(StagePosition(x=p0.x + mv[0], y=p0.y + mv[1]))
        for n in (0, 1):
            setup(n)
            A, px = grab(-DF)
            B, _ = grab(DF)
            d, sig, s = detect(phase_map(A, B, px, 2000.0 * DF), px, 0.7)
            u = (d[:, :2] - MID) * px
            # tile centre from the truth by voting
            bd, bt = u[d[:, 2] > 20], T[T[:, 2] > 20]
            df_ = (bt[None, :, :2] - bd[:, None]).reshape(-1, 2) - want
            df_ = df_[np.abs(df_).max(1) < 1100]
            H, ex, ey = np.histogram2d(df_[:, 0], df_[:, 1], bins=220, range=[[-1100, 1100]] * 2)
            H = ndi.gaussian_filter(H, 1)
            i, j = np.unravel_index(H.argmax(), H.shape)
            near = df_[np.hypot(*(df_ - [ex[i] + 5, ey[j] + 5]).T) < 15]
            cen = want + np.median(near, axis=0)
            # both magnifications are judged on the same central field
            half = 1020.0
            t = T.copy()
            t[:, :2] -= cen
            t = t[np.abs(t[:, :2]).max(1) < half]
            k = np.abs(u).max(1) < half
            d, u = d[k], u[k]
            C = np.array([contours(s, q, px) for q in d]).reshape(-1, len(FR), 6)
            F = np.zeros((len(d), 3))
            for i in range(len(d)):
                e = C[i]
                c = np.nonzero((e[:, 2] < 1.15) & (e[:, 1] > 1.8))[0]
                F[i] = rect_fit(s, e[c[0]], px) if len(c) else (d[i, 2], d[i, 3], 9.0)
            data[n].append((t, np.c_[u, d[:, 2:]], C, F, s / sig, (A / np.median(A), B / np.median(B)), px, sig))
    print("focus %.2f kc %.3f exps %s t %.0f" % (v, kc, exps, time.time() - t0))

    def ratio(x):
        return "/".join("%.2f" % q for q in np.percentile(x, [10, 50, 90])) if len(x) else "-"

    for n in (0, 1):
        tiles = data[n]
        mts = [match(q[0], q[1]) for q in tiles]
        D = np.concatenate([q[1] for q in tiles])
        C = np.concatenate([q[2] for q in tiles])
        F = np.concatenate([q[3] for q in tiles])
        snr = np.concatenate([q[1][:, 4] / q[7] for q in tiles])
        tid = np.concatenate([np.full(len(q[1]), i) for i, q in enumerate(tiles)])
        TT = np.concatenate([np.where((mt >= 0)[:, None], q[0][np.maximum(mt, 0)], np.nan)
                             for q, mt in zip(tiles, mts)])
        hit = np.isfinite(TT[:, 2])
        isn = hit & (np.nan_to_num(TT[:, 3]) > 2)
        isr = hit & ~isn
        dg, ag = np.sqrt(D[:, 2] * C[:, 5, 0]), np.sqrt(D[:, 3] * C[:, 5, 1])
        tn = np.where(isn, TT[:, 2], 1.0)
        big = isn & (TT[:, 2] >= 12)
        small = big & ((dg / 1.09 / tn < 0.8) | (ag < 2.2))
        good = big & ~small
        print("\n=== %d px %.2f: needles>=12 true %d matched %d small %d" % (
            SET[n][0], tiles[0][6], sum(int(((q[0][:, 3] > 2) & (q[0][:, 2] >= 12)).sum()) for q in tiles),
            big.sum(), small.sum()))
        bias = []
        for i, f in enumerate(FR):
            r = C[:, i, 0] / tn
            cok = C[:, i, 2] < 1.15
            bias.append(float(np.median(r[good & cok])) if (good & cok).any() else 1.0)
            print("f%.2f good d %s asp %.1f comp<1.15 %.2f | small d %s asp %s comp<1.15 %.2f | round asp p90 %.1f" % (
                f, ratio(r[good]), np.median(C[good, i, 1]), cok[good].mean(), ratio(r[small]),
                ratio(C[small, i, 1]), cok[small].mean() if small.any() else 0,
                np.percentile(C[isr & cok, i, 1], 90)))
        print("fit good d %s asp %s mis %s | small d %s asp %s mis %s" % (
            ratio(F[good, 0] / tn[good]), ratio(F[good, 1]), ratio(F[good, 2]),
            ratio(F[small, 0] / tn[small]), ratio(F[small, 1]), ratio(F[small, 2])))
        print("rad/nm good %s small %s; snr good %s small %s" % (
            ratio(D[good, 4] / tn[good]), ratio(D[small, 4] / tn[small]), ratio(snr[good]), ratio(snr[small])))

        # size measures: present, lower contour when compact and elongated, rectangle fit
        ndl = ag >= 2.2
        base = dg / np.where(ndl, 1.09, 0.91)
        meas = {"present": (base, ndl)}
        for name, lim in (("low2.5", 2.5), ("low3.2", 3.2)):
            for order, idx in (("lowest", range(len(FR))), ("highest", range(len(FR) - 1, -1, -1))):
                dd, nn = base.copy(), ndl.copy()
                for q in range(len(D)):
                    for i in idx:
                        c = C[q, i]
                        if c[2] < 1.15 and c[1] >= lim and FR[i] * snr[q] > 3:
                            dd[q], nn[q] = c[0] / bias[i], True
                            break
                meas[name + order] = (dd, nn)
        kf = good & (F[:, 2] < 9)
        bf = float(np.median(F[kf, 0] / tn[kf])) if kf.any() else 1.0
        fo = (F[:, 2] < 0.3) & (F[:, 1] >= 2.5)
        meas["fit"] = (np.where(fo, F[:, 0] / bf, base), ndl | fo)
        for name, (dd, nn) in meas.items():
            res = []
            for c in CLASSES:
                tp = nt = nr = 0
                for i, q in enumerate(tiles):
                    sl = D[:, 4] / np.maximum(dd, 1) >= (0.018 if c[2] else 0.015)
                    k = (tid == i) & (dd >= c[0]) & (dd <= c[1]) & (nn == c[2]) & sl
                    t = q[0][(q[0][:, 2] >= c[0]) & (q[0][:, 2] <= c[1]) & ((q[0][:, 3] > 2) == c[2])]
                    tp += int((match(t, D[k]) >= 0).sum())
                    nt += len(t)
                    nr += int(k.sum())
                res.append("%.2f(%d/%d/%d)" % (2 * tp / max(nt + nr, 1), tp, nt, nr))
            print("%-13s" % name, " ".join(res))

        # profiles along the needle axis, distance in units of the true length
        if n == 0:
            edges = np.array([-0.8, -0.6, -0.45, -0.3, -0.15, 0, 0.15, 0.3, 0.45, 0.6, 0.8])
            print("profiles along axis: phase/sig ; A %, ; B % at", np.round((edges[1:] + edges[:-1]) / 2, 2).tolist())
            for tag, grp, cnt in (("small", small, 6), ("good", good, 3)):
                ids = np.nonzero(grp & (TT[:, 2] >= 18) & (TT[:, 2] <= 40))[0]
                for q in ids[:: max(1, len(ids) // cnt)][:cnt]:
                    tl = tiles[int(tid[q])]
                    px = tl[6]
                    c = C[q, 1] if C[q, 1, 2] < 1.3 else C[q, 3]
                    L = TT[q, 2] * np.sqrt(TT[q, 3] * np.pi / 4) / px
                    e = (edges[1:] + edges[:-1]) / 2 * L
                    tx, ty = TT[q, 0] / px + MID, TT[q, 1] / px + MID
                    xs, ys = tx + e * np.cos(c[3]), ty + e * np.sin(c[3])
                    ph = ndi.map_coordinates(tl[4], [ys, xs], order=1)
                    ab = [100 * (ndi.map_coordinates(ndi.gaussian_filter(im, 0.7), [ys, xs], order=1) - 1)
                          for im in tl[5]]
                    print("%s d%.0f ang%.0f g%.2f,%.1f |" % (tag, TT[q, 2], np.degrees(c[3]) % 180, dg[q] / 1.09 / TT[q, 2], ag[q]),
                          " ".join("%.0f" % w for w in ph), ";", " ".join("%.0f" % w for w in ab[0]), ";",
                          " ".join("%.0f" % w for w in ab[1]))
    foc.defocus = st["f0"]
    stage.absolute_move(StagePosition(a=a0))
    print("t %.0f" % (time.time() - t0))
