# KIND: experiment
# SEED: 4
import time
import numpy as np
from scipy import ndimage as ndi
from scipy import fft as sfft
from scipy.spatial import cKDTree
from autoscript_tem_microscope_client.enumerations import CameraType

ANG = np.radians(83.77)
M = 0.9985 * np.array([[np.cos(ANG), np.sin(ANG)], [np.sin(ANG), -np.cos(ANG)]])
NPX = 1024
MID = (NPX - 1) / 2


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
    """Same detector as the skill. Rows: x, y (px), d (nm), aspect."""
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
            rows.append((E[i] / comp[i] ** 3, k, i, yy[rep[i]], xx[rep[i]], cnt[i], mx[i], my[i], asp[i], E[i]))
    if not rows:
        return np.zeros((0, 4)), sig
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
    return np.c_[a[:, 6], a[:, 7], 2 * np.sqrt(a[:, 5] / np.pi) * px, a[:, 8]], sig


RB = [0, 0.4, 0.7, 0.9, 1.1, 1.3, 1.7]


def profile(im, u, d, px):
    """Mean in rings of r / (d/2)."""
    h = int(np.ceil(0.85 * d / px)) + 2
    x, y = np.round(u).astype(int)
    if min(x, y) < h or max(x, y) >= NPX - h:
        return np.full(len(RB) - 1, np.nan)
    yy, xx = np.mgrid[y - h:y + h + 1, x - h:x + h + 1]
    r = np.hypot(xx - u[0], yy - u[1]) * px / (d / 2)
    v = im[y - h:y + h + 1, x - h:x + h + 1]
    return np.array([v[(r >= a) & (r < b)].mean() if ((r >= a) & (r < b)).any() else np.nan
                     for a, b in zip(RB[:-1], RB[1:])])


def fmt(v, k=2):
    return "/".join("%.*f" % (k, x) for x in v)


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    p0 = m.specimen.stage.position
    c0 = np.array([p0.x, p0.y]) * 1e9
    T = np.array([[q["x_nm"], q["y_nm"], q["d_nm"], q["aspect"]] for q in truth()], float)
    nn = cKDTree(T[:, :2]).query(T[:, :2], k=2)[0][:, 1]
    foc = m.optics.focusing.tem
    mags = list(m.optics.magnification.available_values)
    st = {"e": 4.0, "f": foc.defocus}

    def grab(df, navg=1):
        foc.defocus = st["f"] + df * 1e-6
        tot, k = 0.0, 0
        while k < navg:
            g = m.acquisition.acquire_camera_image(CameraType.BM_CETA, NPX, st["e"])
            a = np.asarray(g.data).astype(float)
            if np.percentile(a, 99.9) > 460e3 and st["e"] > 0.02:
                st["e"] *= 0.7
                tot, k = 0.0, 0
                continue
            tot = tot + a / np.median(a)
            k += 1
        return tot / navg, g.metadata.binary_result.pixel_size.x * 1e9

    def rough(a):
        return ndi.laplace(ndi.gaussian_filter(a, 1))[8:-8, 8:-8].var()

    def setmag(want, c2):
        m.optics.magnification.value = mags[int(np.argmin([abs(v.nominal - want) for v in mags]))]
        m.optics.intensity = c2

    setmag(20000, 0.39)
    l1, l2, l3 = [rough(grab(q)[0]) for q in (-4.0, 0.0, 4.0)]
    curv = (l1 + l3 - 2 * l2) / 32
    v = float(np.clip(-(l3 - l1) / 8 / (2 * curv), -6, 6)) if curv > 0 else 0.0
    st["f"] += v * 1e-6
    print("focus %.2f exposure %.2f" % (v, st["e"]))

    for want, c2, df, full in ((20000, 0.39, 4.0, True), (20000, 0.39, 2.0, False), (20000, 0.39, 8.0, False),
                               (28500, 0.41, 4.0, True), (28500, 0.41, 2.0, False)):
        setmag(want, c2)
        st["e"] = 4.0
        A, px = grab(-df, 2)
        B, _ = grab(df, 2)
        P = phase_map(A, B, px, 2000.0 * df)
        P = P - np.median(P)
        uv = (T[:, :2] - c0) @ np.linalg.inv(M).T / px + MID
        ins = np.all((uv > 12) & (uv < NPX - 12), axis=1)
        t, u, near = T[ins], uv[ins], nn[ins]
        for sm in (0.7, 1.3):
            d, sig = detect(P, px, sm)
            if len(d) < 5:
                print(want, df, sm, "few detections", len(d))
                continue
            # remove a small common offset
            dist, ix = cKDTree(u).query(d[:, :2])
            q = dist * px < 15
            off = np.median(d[q, :2] - u[ix[q]], axis=0) if q.sum() > 8 else np.zeros(2)
            d[:, :2] -= off
            out = []
            for lo in (10, 20, 40):
                for nd in (False, True):
                    a = (t[:, 2] >= lo) & (t[:, 2] <= 3 * lo) & ((t[:, 3] >= 2) == nd)
                    p = (d[:, 2] >= 0.95 * lo) & (d[:, 2] <= 3.15 * lo) & ((d[:, 3] >= 2.2) == nd)
                    tp = 0
                    if a.any() and p.any():
                        tp = int((cKDTree(d[p, :2]).query(u[a])[0] * px < 0.5 * t[a, 2] + 5).sum())
                    out.append("%d%s %.2f(t%d p%d m%d)" % (lo, "N" if nd else "R", 2 * tp / max(1, a.sum() + p.sum()),
                                                          a.sum(), p.sum(), tp))
            print("## %d df%.0f sm%.1f e%.1f sig %.3f off %s det %d: %s" % (
                want, df, sm, st["e"], sig, fmt(off * px, 1), len(d), " ".join(out)))
            if sm == 0.7:
                continue
            dist, ix = cKDTree(d[:, :2]).query(u)
            hit = dist * px < 0.5 * t[:, 2] + 5
            rd = t[:, 3] < 2
            lev = ndi.gaussian_filter(P, 1.0)[np.round(u[:, 1]).astype(int), np.round(u[:, 0]).astype(int)]
            txt = []
            for a in range(20, 80, 5):
                q = rd & (t[:, 2] >= a) & (t[:, 2] < a + 5)
                if q.sum() > 2:
                    txt.append("%d:n%d r%.2f %s" % (a, q.sum(), hit[q].mean(), fmt(np.percentile(lev[q], [10, 50, 90]), 1)))
            print(" round recall, centre level:", " | ".join(txt))
            if not full:
                continue
            for a, b in ((30, 40), (40, 50), (50, 90)):
                for h in (True, False):
                    q = np.nonzero(rd & (t[:, 2] >= a) & (t[:, 2] < b) & (hit == h) & (near > 0.9 * t[:, 2]))[0]
                    if len(q) < 2:
                        continue
                    print(" rings d%d-%d %s n%d" % (a, b, "hit" if h else "MISS", len(q)), " ".join(
                        nm + " " + fmt(np.nanmedian([profile(im, u[i], t[i, 2], px) for i in q], axis=0), k)
                        for nm, im, k in (("P", P, 2), ("A", A, 3), ("B", B, 3))))
            big = rd & (t[:, 2] >= 40)
            good = (d[:, 2] >= 38) & (d[:, 2] <= 126) & (d[:, 3] < 2.2)
            dg = cKDTree(d[good, :2]).query(u)[0] * px if good.any() else np.full(len(u), 1e9)
            bad = np.nonzero(big & (dg >= 0.5 * t[:, 2] + 5))[0]
            print(" big round", int(big.sum()), "lost", len(bad), "of which detected with wrong size/shape", int(hit[bad].sum()))
            for i in bad[:8 if want == 20000 else 5]:
                print("  lost d%.0f asp%.1f nn%.0f det(dist%.0f d%.0f asp%.1f) P %s" % (
                    t[i, 2], t[i, 3], near[i], dist[i] * px, d[ix[i], 2], d[ix[i], 3], fmt(profile(P, u[i], t[i, 2], px))))
            if good.any():
                e, j = cKDTree(u).query(d[good, :2])
                fp = np.nonzero(~(big[j] & (e * px < 0.5 * t[j, 2] + 5)))[0]
                print(" false big round", len(fp), "det d,asp>truth d,asp,dist:", "; ".join("%.0f,%.1f>%.0f,%.1f,%.0f" % (
                    d[good][k, 2], d[good][k, 3], t[j[k], 2], t[j[k], 3], e[k] * px) for k in fp[:7]))
            if want == 20000 and len(bad):
                i = bad[np.argsort(t[bad, 2])[len(bad) // 2]]
                x, y = np.round(u[i]).astype(int)
                if 14 < x < NPX - 14 and 14 < y < NPX - 14:
                    print(" crop of P x10 around lost d%.0f" % t[i, 2])
                    for row in P[y - 11:y + 12, x - 12:x + 13]:
                        print(" ".join("%d" % round(10 * w) for w in row))
    print("total t %.0f" % (time.time() - t0))
