# KIND: experiment
# SEED: 20
import time
import numpy as np
from scipy import ndimage as ndi
from scipy import fft as sfft
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

ANG = np.radians(83.77)
M = 0.9985 * np.array([[np.cos(ANG), np.sin(ANG)], [np.sin(ANG), -np.cos(ANG)]])
IM = np.linalg.inv(M).T
NPX = 1024
MID = (NPX - 1) / 2
DF = 4.0
TILT = np.radians(12)
STEP = 1980.0
CLASSES = [(10, 30, False), (20, 60, False), (40, 120, False), (10, 30, True), (20, 60, True), (40, 120, True)]
VN = ["n1 L500 w3", "n1 L500 w2", "n1 L500 w4.5", "n2 L500 w3", "n1 L250 w3", "n1 L1000 w3"]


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


def measure(maps, row, px, up=3):
    """d, aspect at half maximum of maps[0], then the summed phase for every variant in VN."""
    x, y, d, asp = row[:4]
    none = [d, asp] + [0.0] * len(VN)
    r = int(np.clip(1.3 * d / px * np.sqrt(asp) + 6, 12, 70))
    xi, yi = int(round(x)), int(round(y))
    y0, x0 = max(yi - r, 0), max(xi - r, 0)
    sl = (slice(y0, yi + r + 1), slice(x0, xi + r + 1))
    p = maps[0][sl]
    if min(p.shape) < 6:
        return none
    z = ndi.zoom(p, up, order=1)
    fy, fx = (p.shape[0] - 1) / (z.shape[0] - 1), (p.shape[1] - 1) / (z.shape[1] - 1)
    Y, X = np.mgrid[:z.shape[0], :z.shape[1]]
    X, Y = X * fx + x0, Y * fy + y0
    core = np.hypot(X - x, Y - y) <= max(1.5, 0.25 * d / px)
    if not core.any():
        return none
    v = np.where(core, z, -np.inf)
    j = np.unravel_index(v.argmax(), v.shape)
    lab, _ = ndi.label(z > 0.5 * z[j])
    k = lab == lab[j]
    if lab[j] == 0 or k.sum() < 4:
        return none
    ev = np.maximum(np.linalg.eigvalsh(np.cov(np.vstack([X[k], Y[k]]))), 0.02)
    far = ndi.distance_transform_edt(~k, sampling=(fy, fx))

    def vol(zz, w):
        ring = (far > w + 1) & (far <= w + 4)
        base = float(np.median(zz[ring])) if ring.sum() > 20 else 0.0
        return max(float((zz[far <= w] - base).sum() * fx * fy * px ** 2), 0.0)

    out = [2 * np.sqrt(k.sum() * fx * fy / np.pi) * px, np.sqrt(ev[1] / ev[0]), vol(z, 3.0), vol(z, 2.0), vol(z, 4.5)]
    return out + [vol(ndi.zoom(q[sl], up, order=1), 3.0) for q in maps[1:]]


def feature(A):
    f = A / np.median(A)
    f = ndi.gaussian_filter(f, 1) - ndi.gaussian_filter(f, 12)
    f = np.clip(f, -0.15, 0.15).reshape(NPX // 2, 2, NPX // 2, 2).mean((1, 3))
    return f - f.mean()


def match(T, D):
    """Greedy one to one; truth index for each detection or -1."""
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


def dedupe(xy, d):
    keep = []
    for j in np.argsort(-d):
        if keep:
            kk = np.array(keep)
            if np.any(np.hypot(*(xy[kk] - xy[j]).T) <= np.maximum(6.0, 0.35 * d[kk])):
                continue
        keep.append(j)
    return np.array(keep, int)


def classify(dg, asp, peak, root, kv=None):
    """Rules of the present skill; also returns the steep flag, kv and a0."""
    nd = asp >= 2.2
    dc = dg / np.where(nd, 1.09, 0.91)
    dn = dg / 1.09
    ok = peak / np.maximum(dc, 1.0) >= np.where(nd, 0.018, 0.015)
    sl = peak / np.maximum(dn, 1.0)
    ref = (asp >= 4) & (asp <= 9) & (dn >= 15) & (dn <= 90) & (sl >= 0.025) & (sl <= 0.06) & (root > 0)
    if kv is None:
        kv = float(np.median(dg[ref] / 1.12 / root[ref]))
    a0 = float(np.median(asp[ref]))
    dv = kv * root
    lr = np.log(np.maximum(dv, 1e-3) / np.maximum(dn, 1e-3))
    want = dv * np.sqrt(np.minimum(asp / a0, 1.0))
    fits = np.abs(np.log(np.maximum(dn, 1e-3) / np.maximum(want, 1e-3))) < 0.2
    steep = (asp >= 1.5) & (asp < 2.2) & fits & (root > 0)
    lg = nd & (root > 0)
    size = np.where(steep | lg, dv, dc)
    ok = np.where(lg, ok & (lr > np.log(0.75)), ok)
    ok = np.where(steep, sl >= 0.018, ok)
    return size, nd | steep, ok.astype(bool), steep, kv, a0


def pct(x):
    return "/".join("%.2f" % q for q in np.percentile(x, [10, 50, 90])) if len(x) else "-"


def rsd(x):
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else 0.0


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
    Tall = T.copy()
    T = T[np.abs(T[:, :2]).max(1) <= 3000]
    st = {"e": 0.5, "f0": foc.defocus, "b": 0.0}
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
            if st["b"] > 460e3 and st["e"] > 0.02:
                st["e"] *= 0.6
                continue
            return a, im.metadata.binary_result.pixel_size.x * 1e9

    def rough(a):
        return ndi.laplace(ndi.gaussian_filter(a / np.median(a), 1))[8:-8, 8:-8].var()

    grab(-DF)
    st["e"] = float(np.clip(st["e"] * 400e3 / max(st["b"], 1.0), 0.02, 8.0))
    l1, l2, l3 = [rough(grab(f)[0]) for f in (-DF, 0.0, DF)]
    curv = (l1 + l3 - 2 * l2) / (2 * DF ** 2)
    v = -(l3 - l1) / (2 * DF) / (2 * curv) if curv > 0 else 0.0
    st["f0"] += float(np.clip(v, -6, 6)) * 1e-6
    stage.absolute_move(StagePosition(a=a0 + TILT))
    kc = float(np.cos(stage.position.a) / np.cos(a0))
    Ti = Tall.copy()
    Ti[:, :2] = (Tall[:, :2] * [1, kc]) @ IM

    tiles, dets = [], []
    for gxy in [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]:
        if time.time() - t0 > 190:
            print("time guard, tiles", len(tiles))
            break
        want = np.array(gxy, float) * STEP
        # two moves: the second corrects the error of the first, seen against the truth
        cen = None
        for trial in range(2):
            if trial == 0:
                mv = M @ want * 1e-9
                stage.absolute_move(StagePosition(x=p0.x + mv[0], y=p0.y + mv[1]))
            else:
                q = stage.position
                mv = M @ (want - cen) * 1.1e-9
                stage.absolute_move(StagePosition(x=q.x + mv[0], y=q.y + mv[1]))
            A, px = grab(-DF)
            B, _ = grab(DF)
            P = phase_map(A, B, px, 2000.0 * DF)
            d, sig, s = detect(P, px, 0.7)
            u = (d[:, :2] - MID) * px
            bd, bt = u[d[:, 2] > 20], Ti[Ti[:, 2] > 20]
            df_ = (bt[None, :, :2] - bd[:, None]).reshape(-1, 2) - want
            df_ = df_[np.abs(df_).max(1) < 1100]
            H, ex, ey = np.histogram2d(df_[:, 0], df_[:, 1], bins=220, range=[[-1100, 1100]] * 2)
            H = ndi.gaussian_filter(H, 1)
            i, j = np.unravel_index(H.argmax(), H.shape)
            near = df_[np.hypot(*(df_ - [ex[i] + 5, ey[j] + 5]).T) < 15]
            cen = want + np.median(near, axis=0)
            if np.abs(cen - want).max() <= 300:
                break
        A2, _ = grab(-DF)
        B2, _ = grab(DF)
        maps = [s]
        for a, b, L in ((A + A2, B + B2, 500.0), (A, B, 250.0), (A, B, 1000.0)):
            q = ndi.gaussian_filter(phase_map(a, b, px, 2000.0 * DF, L), 0.7)
            maps.append(q - np.median(q))
        h = np.array([measure(maps, q, px) for q in d], float).reshape(-1, 2 + len(VN))
        dets.append(np.c_[u + cen, d[:, 2:], h, np.full(len(d), len(tiles)), np.full(len(d), sig)])
        tiles.append(cen)
    stage.absolute_move(StagePosition(a=a0))
    stage.absolute_move(StagePosition(x=p0.x, y=p0.y))

    C = np.array(tiles)
    D = np.concatenate(dets)
    ch = np.abs(D[:, None, :2] - C[None]).max(2)
    D = D[ch[np.arange(len(D)), D[:, -2].astype(int)] <= ch.min(1) + 10]
    S = (D[:, :2] @ M.T) / [1.0, kc]
    k = np.abs(S).max(1) <= 3000
    D, S = D[k], S[k]
    dg, asp, peak = np.sqrt(D[:, 2] * D[:, 5]), np.sqrt(D[:, 3] * D[:, 6]), D[:, 4]
    roots = np.cbrt(D[:, 7:7 + len(VN)])
    snr = peak / D[:, -1]
    mt = match(T, S)
    hit = mt >= 0
    TT = np.where(hit[:, None], T[np.maximum(mt, 0)], np.nan)
    td = np.nan_to_num(TT[:, 2], nan=1.0)
    isn = hit & (np.nan_to_num(TT[:, 3]) > 2)
    isr = hit & ~isn
    print("tiles %d det %d matched %d of %d, t %.0f" % (len(C), len(D), hit.sum(), len(T), time.time() - t0))

    def select(res, c, f=1.0):
        size, nd, ok = res[0] * f, res[1], res[2]
        k = np.nonzero((size >= c[0]) & (size <= c[1]) & (nd == c[2]) & ok)[0]
        return k[dedupe(S[k], size[k])] if len(k) else k

    def score(k, c):
        t = T[(T[:, 2] >= c[0]) & (T[:, 2] <= c[1]) & ((T[:, 3] > 2) == c[2])]
        tp = int((match(t, S[k]) >= 0).sum())
        return "%.2f(%d/%d/%d)" % (2 * tp / max(len(t) + len(k), 1), tp, len(t), len(k))

    print("variant: skill kv, kv from truth | dv/true long 20+ nm, scatter, steep (asp<3) | F1 10R 10N 20N 40N")
    lg = isn & (asp >= 2.2) & (td >= 20)
    base = None
    for n, name in enumerate(VN):
        root = roots[:, n]
        res = classify(dg, asp, peak, root)
        good = lg & (root > 0)
        kt = float(np.median(td[good] / root[good]))
        r = res[4] * root / td
        st_ = isn & (td >= 20) & (asp < 3)
        print("%-12s %.3f %.3f | %s sc %.3f | %s |" % (name, res[4], kt, pct(r[good]), rsd(np.log(r[good])), pct(r[st_])),
              " ".join(score(select(res, c), c) for c in (CLASSES[0], *CLASSES[3:])))
        if n == 0:
            base = res
    dv = base[4] * roots[:, 0]
    print("dv/true by true d:", " | ".join("%d-%d n%d %s" % (a, b, q.sum(), pct((dv / td)[q])) for a, b in
          ((12, 20), (20, 30), (30, 36), (36, 44), (44, 60), (60, 121)) for q in [isn & (td >= a) & (td < b)]))
    print("dv/true by peak rad:", " | ".join("%.1f-%.1f n%d %s" % (a, b, q.sum(), pct((dv / td)[q])) for a, b in
          ((0, .8), (.8, 1.2), (1.2, 1.8), (1.8, 2.5), (2.5, 9)) for q in [isn & (td >= 20) & (td < 60) & (peak >= a) & (peak < b)]))

    def fit(sel, cols):
        """Robust linear fit of log true d; returns the prediction for all rows and prints the formula."""
        X = np.c_[np.ones(len(D)), np.log(np.maximum(cols, 1e-3)).T] if cols.ndim == 2 else None
        y = np.log(td)
        k = sel.copy()
        for _ in range(4):
            w = np.linalg.lstsq(X[k], y[k], rcond=None)[0]
            e = y - X @ w
            k = sel & (np.abs(e) < 3 * max(rsd(e[sel]), 0.01))
        print("   coef %s scatter %.3f p90 %.3f" % (np.round(w, 3).tolist(), rsd(e[sel]), np.percentile(np.abs(e[sel]), 90)))
        return np.exp(X @ w)

    print("needle fits: [root] ; [root,dg,asp] ; [root,dg,asp,peak]")
    ns = isn & (asp >= 1.5) & (td >= 15) & (roots[:, 0] > 0)
    for cols in (np.array([roots[:, 0]]), np.array([roots[:, 0], dg, asp]), np.array([roots[:, 0], dg, asp, peak])):
        pr = fit(ns, cols)
        res = (np.where(base[1], pr, base[0]), base[1], base[2])
        print("   F1", " ".join(score(select(res, c), c) for c in CLASSES[3:]))
    print("round fits 8-40 nm: [dg] ; [dg,peak] ; [dg,peak,root]")
    rs = isr & (td >= 8) & (td <= 40) & (asp < 1.6) & (roots[:, 0] > 0)
    for cols in (np.array([dg]), np.array([dg, peak]), np.array([dg, peak, roots[:, 0]])):
        pr = fit(rs, cols)
        res = (np.where(base[1], base[0], pr), base[1], base[2])
        print("   F1", " ".join(score(select(res, c), c) for c in CLASSES[:2]))
    print("present F1", " ".join(score(select(base, c), c) for c in CLASSES))
    print("needle size factor:")
    for f in (0.92, 0.95, 0.97, 1.0, 1.03, 1.06):
        print("  %.2f" % f, " ".join(score(select(base, c, f), c) for c in CLASSES[3:]))

    # errors: what each false or missed one really is
    for c, lim in ((CLASSES[5], 24), (CLASSES[0], 14)):
        k = select(base, c)
        t = T[(T[:, 2] >= c[0]) & (T[:, 2] <= c[1]) & ((T[:, 3] > 2) == c[2])]
        mm = match(t, S[k])
        out = []
        for j in k[mm < 0][:lim]:
            r = np.hypot(*(Tall[:, :2] - S[j]).T)
            i = r.argmin()
            out.append("%.0f%s,dn%.0f,a%.1f,p%.1f,s%.0f>%.0f:%.0f,%.0f" % (
                base[0][j], "S" if base[3][j] else "", dg[j] / 1.09, asp[j], peak[j], snr[j], r[i], Tall[i, 2], Tall[i, 3]))
        print("FP", c, "est(S steep),dn,asp,peak,snr>dist:true |", " | ".join(out))
        out = []
        for i in np.setdiff1d(np.arange(len(t)), mm[mm >= 0])[:lim // 2]:
            r = np.hypot(*(S - t[i, :2]).T)
            j = r.argmin()
            out.append("%.0f>%.0f:%.0f%s,a%.1f,p%.1f,ok%d" % (
                t[i, 2], r[j], base[0][j], "N" if base[1][j] else "R", asp[j], peak[j], base[2][j]))
        print("FN true>dist:est,asp,peak,ok |", " | ".join(out))
    print("t %.0f" % (time.time() - t0))
