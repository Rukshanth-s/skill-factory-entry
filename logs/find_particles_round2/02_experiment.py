# KIND: experiment
# SEED: 4
import time
import numpy as np
from scipy import ndimage as ndi
from scipy import fft as sfft
from autoscript_tem_microscope_client.enumerations import CameraType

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
    """Present detector; also returns what is needed to trace its decisions."""
    s = ndi.gaussian_filter(P, sm)
    s = s - np.median(s)
    sig = 1.4826 * np.median(-s[s < 0])
    gy, gx = np.gradient(s)
    g = np.hypot(gx, gy)
    gm = np.median(g)
    top = np.percentile(s, 99.97)
    labs, stats, rows = [], [], []
    t = 3.5 * sig
    cap = np.pi / 4 * (200.0 / px) ** 2
    while t < top and len(labs) < 16:
        k = len(labs)
        mask = s > t
        lab, n = ndi.label(mask)
        labs.append(lab)
        t *= 1.3
        if n == 0:
            stats.append(np.zeros((1, 5)))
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
        stats.append(np.c_[2 * np.sqrt(cnt / np.pi) * px, asp, comp, E / gm, peak / sig])
        ok = (cnt >= 4) & (cnt <= cap) & (comp < 1.25) & (E > 2.2 * gm) & (peak > 5 * sig)
        ok[0] = False
        for i in np.nonzero(ok)[0]:
            rows.append((E[i] / comp[i] ** 3, k, i, yy[rep[i]], xx[rep[i]], cnt[i], mx[i], my[i], asp[i], E[i]))
    dbg = {"s": s, "labs": labs, "stats": stats}
    if not rows:
        return np.zeros((0, 4)), sig, dbg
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
    return np.c_[a[:, 6], a[:, 7], 2 * np.sqrt(a[:, 5] / np.pi) * px, a[:, 8]], sig, dbg


def half_max(s, row, px, up=3):
    """Contour at half of the local peak; row: x, y (px), d (nm), aspect. Same columns back."""
    x, y, d, asp = row
    r = int(np.clip(1.3 * d / px * np.sqrt(asp) + 5, 8, 70))
    xi, yi = int(round(x)), int(round(y))
    y0, x0 = max(yi - r, 0), max(xi - r, 0)
    p = s[y0:yi + r + 1, x0:xi + r + 1]
    if min(p.shape) < 6:
        return row
    z = ndi.zoom(p, up, order=1)
    fy, fx = (p.shape[0] - 1) / (z.shape[0] - 1), (p.shape[1] - 1) / (z.shape[1] - 1)
    Y, X = np.mgrid[:z.shape[0], :z.shape[1]]
    X, Y = X * fx + x0, Y * fy + y0
    core = np.hypot(X - x, Y - y) <= max(1.5, 0.25 * d / px)
    if not core.any():
        return row
    v = np.where(core, z, -np.inf)
    j = np.unravel_index(v.argmax(), v.shape)
    lab, _ = ndi.label(z > 0.5 * z[j])
    k = lab == lab[j]
    xx, yy = X[k], Y[k]
    cv = np.cov(np.vstack([xx, yy])) if len(xx) > 3 else np.eye(2) * 0.1
    ev = np.maximum(np.linalg.eigvalsh(cv), 0.02)
    return np.array([xx.mean(), yy.mean(), 2 * np.sqrt(k.sum() * fx * fy / np.pi) * px, np.sqrt(ev[1] / ev[0])])


def in_class(d, asp, c, low=1.0, high=1.0, cut=2.2):
    return (d >= low * c[0]) & (d <= high * c[1]) & ((asp >= cut) == c[2])


def match(T, D):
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
    mag = m.optics.magnification
    p0 = m.specimen.stage.position
    c0 = np.array([p0.x, p0.y]) * 1e9
    T0 = np.array([[t["x_nm"], t["y_nm"], t["d_nm"], t["aspect"]] for t in truth()], float)
    T0[:, :2] = (T0[:, :2] - c0) @ np.linalg.inv(M).T
    r = np.hypot(T0[:, None, 0] - T0[None, :, 0], T0[:, None, 1] - T0[None, :, 1])
    r = r - 0.5 * T0[:, None, 2] - 0.5 * T0[None, :, 2]
    np.fill_diagonal(r, np.inf)
    gap0 = r.min(1)
    print("truth n", len(T0), "per class", [int(in_class(T0[:, 2], T0[:, 3], c).sum()) for c in CLASSES])

    m.detectors.screen.retract()
    mags = list(mag.available_values)
    st = {"e": 0.5, "f0": foc.defocus, "b": 0.0}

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

    for num, (want, c2, sm) in enumerate(((20000, 0.39, 0.9), (28500, 0.41, 0.7))):
        mag.value = mags[int(np.argmin([abs(v.nominal - want) for v in mags]))]
        m.optics.intensity = c2
        st["e"] = 0.5
        grab(-4.0)
        st["e"] = float(np.clip(st["e"] * 400e3 / max(st["b"], 1.0), 0.02, 8.0))
        A, px = grab(-4.0)
        Z, _ = grab(0.0)
        B, _ = grab(4.0)
        if num == 0:
            l1, l2, l3 = rough(A), rough(Z), rough(B)
            curv = (l1 + l3 - 2 * l2) / 32.0
            v = -(l3 - l1) / 8.0 / (2 * curv) if curv > 0 else 0.0
            st["f0"] += float(np.clip(v, -6, 6)) * 1e-6
            print("focus %.2f um" % v)
            A, px = grab(-4.0)
            Z, _ = grab(0.0)
            B, _ = grab(4.0)

        d, sig, dbg = detect(phase_map(A, B, px, 8000.0), px, sm)
        s = dbg["s"]
        h = np.array([half_max(s, q, px) for q in d]).reshape(-1, 4)
        for q in (d, h):
            q[:, :2] = (q[:, :2] - MID) * px
        ins = np.abs(T0[:, :2]).max(1) < NPX / 2 * px - 15
        T, gap = T0[ins].copy(), gap0[ins]
        mt = match(T, d)
        off = np.median(d[mt >= 0, :2] - T[mt[mt >= 0], :2], axis=0)
        T[:, :2] += off
        mt = match(T, d)
        print("\n== %d px %.2f exp %.2f sig %.3f offset %.1f %.1f det %d true %d"
              % (want, px, st["e"], sig, off[0], off[1], len(d), len(T)))
        for name, q in (("present", d), ("halfmax", h)):
            res = []
            for c in CLASSES:
                tt = T[in_class(T[:, 2], T[:, 3], c)]
                dd = q[in_class(q[:, 2], q[:, 3], c, 0.95, 1.05)]
                res.append("%d/%d/%d" % ((match(tt, dd) >= 0).sum(), len(tt), len(dd)))
            print(name, "tp/true/ret", " ".join(res))

        # found at all (any size) against the gap to the nearest neighbour
        found = np.zeros(len(T), bool)
        found[mt[mt >= 0]] = True
        bins = [(5, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 60), (60, 120)]
        for needle in (False, True):
            out = []
            for a, b in bins:
                k = (T[:, 2] >= a) & (T[:, 2] < b) & ((T[:, 3] > 2) == needle)
                out.append("%d-%d " % (a, b) + " ".join(
                    "%d/%d" % (found[k & g].sum(), (k & g).sum()) for g in (gap < 0, (gap >= 0) & (gap < 10), gap >= 10)))
            print("found needle" if needle else "found round", "gap<0, 0-10, >10:", " | ".join(out))
            out = []
            for a, b in bins:
                i = np.nonzero(mt >= 0)[0]
                t = T[mt[i]]
                k = (t[:, 2] >= a) & (t[:, 2] < b) & ((t[:, 3] > 2) == needle)
                if k.sum() < 3:
                    continue
                f = [np.percentile(q[i][k, 2] / t[k, 2], [10, 50, 90]) for q in (d, h)]
                g = [np.median(q[i][k, 3]) for q in (d, h)]
                out.append("%d-%d p%.2f/%.2f/%.2f a%.1f h%.2f/%.2f/%.2f a%.1f" % (a, b, *f[0], g[0], *f[1], g[1]))
            print(" size ratio 10/50/90, aspect:", " | ".join(out))

        # contrast in the core: A, Z, B (relative to the median) and phase / sig
        yy, xx = np.mgrid[:NPX, :NPX]
        An, Zn, Bn = A / np.median(A), Z / np.median(Z), B / np.median(B)

        def core(t):
            cx, cy = t[0] / px + MID, t[1] / px + MID
            w = int(t[2] / px) + 3
            y0, x0 = max(int(cy) - w, 0), max(int(cx) - w, 0)
            sl = (slice(y0, int(cy) + w + 1), slice(x0, int(cx) + w + 1))
            rr = np.hypot(xx[sl] - cx, yy[sl] - cy)
            k = rr <= max(1.0, 0.3 * t[2] / px)
            return [float(q[sl][k].mean()) for q in (An, Zn, Bn)] + [float(s[sl][k].mean() / sig)]

        iso = (gap >= 8) & (T[:, 3] < 2) & (T[:, 2] >= 18)
        for name, k in (("found", iso & found), ("missed", iso & ~found)):
            if k.any():
                V = np.array([core(t) for t in T[k]])
                print("isolated round d>=18", name, int(k.sum()), "A Z B s/sig pct 10/50/90:",
                      " ; ".join("/".join("%.2f" % v for v in np.percentile(V[:, j], [10, 50, 90])) for j in range(4)))
        # every decision for isolated particles that were lost: level: d, aspect, comp, edge, peak
        for i in np.nonzero(iso & ~found)[0][:9 if num == 0 else 5]:
            t = T[i]
            cx, cy = int(round(t[0] / px + MID)), int(round(t[1] / px + MID))
            out = []
            for k, lab in enumerate(dbg["labs"]):
                n = lab[cy, cx]
                if n:
                    q = dbg["stats"][k][n]
                    out.append("%d:%.0f,%.1f,%.2f,%.1f,%.0f" % (k, q[0], q[1], q[2], q[3], q[4]))
            j = np.hypot(*(d[:, :2] - t[:2]).T).argmin()
            print("lost d%.0f gap%.0f A%.2f Z%.2f B%.2f s%.1f" % (t[2], gap[i], *core(t)),
                  "near %.0f:%.0f |" % (np.hypot(*(d[j, :2] - t[:2])), d[j, 2]), " ".join(out[:6]))
    print("t %.0f" % (time.time() - t0))
