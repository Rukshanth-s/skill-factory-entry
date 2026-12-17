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
NPX = 1024
MID = (NPX - 1) / 2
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
    while t < top and len(labs) < 16:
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
                         comp[i], peak[i] / sig))
    if not rows:
        return np.zeros((0, 6)), sig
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
    return np.c_[a[:, 6], a[:, 7], 2 * np.sqrt(a[:, 5] / np.pi) * px, a[:, 8], a[:, 10], a[:, 11]], sig


def in_class(d, asp, c, low=1.0, high=1.0, cut=None):
    lo, hi, needle = c
    s = (d >= low * lo) & (d <= high * hi)
    if cut is None:
        return s & ((asp >= 3.0) if needle else (asp <= 1.6))
    return s & ((asp >= cut) == needle)


def match(T, D):
    """Greedy one to one matching; returns truth index for each detection (-1: none)."""
    out = np.full(len(D), -1)
    if len(T) == 0 or len(D) == 0:
        return out
    r = np.hypot(D[:, None, 0] - T[None, :, 0], D[:, None, 1] - T[None, :, 1])
    r = np.where(r <= 0.5 * T[None, :, 2] + 5, r, np.inf)
    while np.isfinite(r).any():
        i, j = np.unravel_index(r.argmin(), r.shape)
        out[i] = j
        r[i, :] = np.inf
        r[:, j] = np.inf
    return out


def run(microscope, truth, **params):
    t0 = time.time()
    m = microscope
    foc = m.optics.focusing.tem
    stage = m.specimen.stage
    mag = m.optics.magnification
    p0 = stage.position
    c0 = np.array([p0.x, p0.y]) * 1e9
    raw = truth()
    if isinstance(raw, dict):
        print("truth keys", list(raw.keys()))
        raw = [v for v in raw.values() if isinstance(v, (list, tuple))][0]
    print("truth n", len(raw), "first", raw[0])
    T = np.array([[t["x_nm"], t["y_nm"], t["d_nm"], t["aspect"]] if isinstance(t, dict) else list(t)[:4]
                  for t in raw], float)
    T[:, :2] = (T[:, :2] - c0) @ np.linalg.inv(M).T        # truth in image axes, nm from the start
    print("truth per class", [int(in_class(T[:, 2], T[:, 3], c).sum()) for c in CLASSES],
          "aspect 1.6-3:", int(((T[:, 3] > 1.6) & (T[:, 3] < 3)).sum()),
          "d<10:", int((T[:, 2] < 10).sum()), "d>120:", int((T[:, 2] > 120).sum()))

    m.detectors.screen.retract()
    mags = list(mag.available_values)
    st = {"e": 0.5, "f0": foc.defocus, "b": 0.0}

    def setup(want, c2):
        mag.value = mags[int(np.argmin([abs(v.nominal - want) for v in mags]))]
        m.optics.intensity = c2

    def grab(df):
        foc.defocus = st["f0"] + df * 1e-6
        while True:
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, NPX, st["e"])
            a = np.asarray(im.data).astype(float)
            b = float(np.percentile(a, 99.9))
            if b > 460e3 and st["e"] > 0.02:
                st["e"] *= 0.6
                continue
            st["b"] = b
            return a, im.metadata.binary_result.pixel_size.x * 1e9

    def expose(df):
        A, _ = grab(-df)
        bl = A.reshape(8, 128, 8, 128).mean((1, 3))
        st["e"] = float(np.clip(st["e"] * 400e3 / max(st["b"], 1.0), 0.02, 8.0))
        return bl.min() / bl.max()

    def rough(a):
        return ndi.laplace(ndi.gaussian_filter(a / np.median(a), 1))[8:-8, 8:-8].var()

    def table(name, D, px, centre):
        half = NPX / 2 * px
        res = []
        It = np.abs(T[:, :2] - centre).max(1) < half
        for c in CLASSES:
            tt = T[It & in_class(T[:, 2], T[:, 3], c)]
            dd = D[in_class(D[:, 2], D[:, 3], c, 0.95, 1.05, 2.2)]
            tp = int((match(tt, dd) >= 0).sum())
            res.append("%d/%d/%d" % (tp, len(tt), len(dd)))
        print("%-18s" % name, " ".join("%9s" % r for r in res))

    def analyse(A, B, px, df, sm):
        d, sig = detect(phase_map(A, B, px, 2000.0 * df), px, sm)
        d = d.copy()
        d[:, :2] = (d[:, :2] - MID) * px
        return d, sig

    # focus, as in the skill
    setup(20000, 0.39)
    ev = expose(4.0)
    A, px = grab(-4.0)
    Z, _ = grab(0.0)
    B, _ = grab(4.0)
    l1, l2, l3 = rough(A), rough(Z), rough(B)
    curv = (l1 + l3 - 2 * l2) / 32.0
    v = -(l3 - l1) / 8.0 / (2 * curv) if curv > 0 else 0.0
    st["f0"] += float(np.clip(v, -6, 6)) * 1e-6
    print("focus %.2f um, even %.2f" % (v, ev))
    print("tp/true/returned   round10 round20 round40 needle10 needle20 needle40")

    # 1. settings, all on the start tile
    for want, c2, df, n in ((20000, 0.39, 4.0, 2), (20000, 0.39, 2.0, 2), (28500, 0.41, 4.0, 1),
                            (28500, 0.41, 2.0, 1), (46000, 0.43, 2.0, 1)):
        setup(want, c2)
        ev = expose(df)
        t1 = time.time()
        sa = sb = 0.0
        for k in range(n):
            a, px = grab(-df)
            b, _ = grab(df)
            sa, sb = sa + a, sb + b
            tf = time.time() - t1
            d, sig = analyse(sa, sb, px, df, 0.7)
            table("%d df%.0f n%d" % (want, df, k + 1), d, px, np.zeros(2))
        print("   exp %.2f even %.2f px %.3f sig %.3f frames %.1f s" % (st["e"], ev, px, sig, tf))

    # 2. error list with the present settings on more tiles
    setup(20000, 0.39)
    expose(4.0)
    allT, allD = [], []
    for gxy in ((0, 0), (1, 1), (-1, 1), (-1, -1), (1, -1)):
        if time.time() - t0 > 220:
            print("time guard")
            break
        want = np.array(gxy, float) * 1980.0
        if any(gxy):
            s = M @ want * 1e-9
            stage.absolute_move(StagePosition(x=p0.x + s[0], y=p0.y + s[1]))
        A, px = grab(-4.0)
        B, _ = grab(4.0)
        d, sig = analyse(A, B, px, 4.0, 0.9)
        # tile centre from the truth: vote over position differences
        big, tb = d[d[:, 2] > 25], T[T[:, 2] > 25]
        df_ = (tb[None, :, :2] - big[:, None, :2]).reshape(-1, 2) - want
        df_ = df_[np.abs(df_).max(1) < 1000]
        H, ex, ey = np.histogram2d(df_[:, 0], df_[:, 1], bins=200, range=[[-1000, 1000]] * 2)
        H = ndi.gaussian_filter(H, 1)
        i, j = np.unravel_index(H.argmax(), H.shape)
        pk = np.array([ex[i] + 5, ey[j] + 5])
        near = df_[np.hypot(*(df_ - pk).T) < 20]
        cen = want + np.median(near, axis=0)
        d[:, :2] += cen
        table("tile %s" % (gxy,), d, px, cen)
        print("   centre offset %.0f %.0f votes %d" % (cen[0] - want[0], cen[1] - want[1], len(near)))
        tag = 1e5 * len(allT)          # keeps the tiles apart
        tt = T[np.abs(T[:, :2] - cen).max(1) < NPX / 2 * px].copy()
        tt[:, 0] += tag
        d[:, 0] += tag
        allT.append(tt)
        allD.append(d)
    TT, DD = np.concatenate(allT), np.concatenate(allD)

    for c, lim in ((CLASSES[5], 24), (CLASSES[0], 22)):
        ti = np.nonzero(in_class(TT[:, 2], TT[:, 3], c))[0]
        ds = DD[in_class(DD[:, 2], DD[:, 3], c, 0.95, 1.05, 2.2)]
        mt = match(TT[ti], ds)
        print("CLASS", c, "true", len(ti), "returned", len(ds), "tp", int((mt >= 0).sum()))
        out = []
        for q in ds[mt < 0]:
            r = np.hypot(*(TT[:, :2] - q[:2]).T)
            k = r.argmin()
            nn = int((r < 0.6 * q[2] * max(1.0, np.sqrt(q[3]))).sum())
            out.append("%.0f,%.1f,c%.2f,p%.0f>%.0f:%.0f,%.1f n%d" % (q[2], q[3], q[4], q[5], r[k], TT[k, 2], TT[k, 3], nn))
        print(" FP d,asp,comp,peak>dist:true d,asp,n true near |", " | ".join(out[:lim]))
        hit = set(mt[mt >= 0].tolist())
        out = []
        for k, i in enumerate(ti):
            if k in hit:
                continue
            q = TT[i]
            r = np.hypot(*(DD[:, :2] - q[:2]).T)
            j = r.argmin()
            rt = np.hypot(*(TT[:, :2] - q[:2]).T) - 0.5 * TT[:, 2] - 0.5 * q[2]
            rt[i] = np.inf
            out.append("%.0f,%.1f,gap%.0f>%.0f:%.0f,%.1f" % (q[2], q[3], rt.min(), r[j], DD[j, 2], DD[j, 3]))
        print(" FN true d,asp,gap>dist:found d,asp |", " | ".join(out[:lim]))
        good = mt >= 0
        if good.any():
            tr = TT[ti][mt[good]]
            print(" TP size ratio pct 10/50/90", np.round(np.percentile(ds[good, 2] / tr[:, 2], [10, 50, 90]), 2),
                  "aspect ratio", np.round(np.percentile(ds[good, 3] / tr[:, 3], [10, 50, 90]), 2))
    print("t %.0f" % (time.time() - t0))
