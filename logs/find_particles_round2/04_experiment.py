# KIND: experiment
# SEED: 12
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
    """Rows: x, y (px), d (nm), aspect, compactness, peak (rad), peak / sigma; also the smoothed map."""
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
                         comp[i], peak[i], peak[i] / sig))
    if not rows:
        return np.zeros((0, 7)), sig, s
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
    return np.c_[a[:, 6], a[:, 7], 2 * np.sqrt(a[:, 5] / np.pi) * px, a[:, 8], a[:, 10:13]], sig, s


def half_max(s, row, px, up=3):
    """Diameter (nm) and aspect of the contour at half of the local peak."""
    x, y, d, asp = row[:4]
    r = int(np.clip(1.3 * d / px * np.sqrt(asp) + 5, 8, 70))
    xi, yi = int(round(x)), int(round(y))
    y0, x0 = max(yi - r, 0), max(xi - r, 0)
    p = s[y0:yi + r + 1, x0:xi + r + 1]
    if min(p.shape) < 6:
        return d, asp
    z = ndi.zoom(p, up, order=1)
    fy, fx = (p.shape[0] - 1) / (z.shape[0] - 1), (p.shape[1] - 1) / (z.shape[1] - 1)
    Y, X = np.mgrid[:z.shape[0], :z.shape[1]]
    X, Y = X * fx + x0, Y * fy + y0
    core = np.hypot(X - x, Y - y) <= max(1.5, 0.25 * d / px)
    if not core.any():
        return d, asp
    v = np.where(core, z, -np.inf)
    j = np.unravel_index(v.argmax(), v.shape)
    lab, _ = ndi.label(z > 0.5 * z[j])
    k = lab == lab[j]
    if lab[j] == 0 or k.sum() < 4:
        return d, asp
    ev = np.maximum(np.linalg.eigvalsh(np.cov(np.vstack([X[k], Y[k]]))), 0.02)
    return 2 * np.sqrt(k.sum() * fx * fy / np.pi) * px, np.sqrt(ev[1] / ev[0])


def feature(A):
    f = A / np.median(A)
    f = ndi.gaussian_filter(f, 1) - ndi.gaussian_filter(f, 12)
    f = np.clip(f, -0.15, 0.15).reshape(NPX // 2, 2, NPX // 2, 2).mean((1, 3))
    return f - f.mean()


def energy(A, B):
    """Fringe energy; it survives a tilt, unlike the sign of the contrast."""
    e = 0.0
    for a in (A, B):
        a = a / np.median(a)
        e = e + (a - ndi.gaussian_filter(a, 2.5)) ** 2
    e = np.sqrt(ndi.gaussian_filter(e, 1.5))
    return np.minimum(e, np.percentile(e, 99))


def tilt_offset(E0, E1, K, reach=450):
    """Shift (px; x, y) of the tilted image against the flat one, which is first brought to the tilted geometry."""
    mat = np.linalg.inv(K).T[::-1, ::-1]
    c = np.array([MID, MID])
    W = ndi.affine_transform(E0, mat, offset=c - mat @ c, order=1, cval=float(np.median(E0)))
    win = np.hanning(NPX + 2)[1:-1] ** 0.5
    win = win[:, None] * win[None]
    a, b = (E1 - E1.mean()) * win, (W - W.mean()) * win
    cc = sfft.irfft2(sfft.rfft2(a) * np.conj(sfft.rfft2(b)), s=(NPX, NPX))
    cc = np.roll(cc, (NPX // 2, NPX // 2), (0, 1))
    h = NPX // 2
    v = cc[h - reach:h + reach + 1, h - reach:h + reach + 1]
    i, j = np.unravel_index(v.argmax(), v.shape)
    out = [float(j - reach), float(i - reach)]
    if 0 < i < v.shape[0] - 1 and 0 < j < v.shape[1] - 1:
        for n, (p, q) in enumerate(((v[i, j - 1], v[i, j + 1]), (v[i - 1, j], v[i + 1, j]))):
            den = p - 2 * v[i, j] + q
            if den < 0:
                out[n] += float(np.clip(0.5 * (p - q) / den, -0.5, 0.5))
    return np.array(out), float((v[i, j] - v.mean()) / v.std())


class Canvas:
    """Registration mosaic in pixels binned by 2."""

    def __init__(self, px, nc):
        self.pb = 2 * px
        self.nc = nc
        self.im = np.zeros((nc, nc))
        self.ok = np.zeros((nc, nc))

    def corner(self, t):
        return np.array([t[1], t[0]]) / self.pb + self.nc / 2 - NPX / 4

    def add(self, f, t):
        c = self.corner(t)
        i = np.round(c).astype(int)
        h = NPX // 2
        if i.min() < 0 or i.max() + h > self.nc:
            return
        g = ndi.shift(f, c - i, order=1, mode="nearest")
        sl = (slice(i[0], i[0] + h), slice(i[1], i[1] + h))
        new = self.ok[sl] == 0
        self.im[sl][new] = g[new]
        self.ok[sl] = 1

    def locate(self, f, guess, reach=900.0):
        sh = (self.nc, self.nc)
        cc = sfft.irfft2(sfft.rfft2(self.im) * np.conj(sfft.rfft2(f, s=sh)), s=sh)
        ov = sfft.irfft2(sfft.rfft2(self.ok) * np.conj(sfft.rfft2(np.ones_like(f), s=sh)), s=sh)
        q = cc / np.sqrt(np.maximum(ov, 0.05 * f.size))
        c = np.round(self.corner(guess)).astype(int)
        w = int(reach / self.pb)
        lo = np.maximum(c - w, 1)
        hi = np.minimum(c + w + 1, self.nc - NPX // 2 - 1)
        if np.any(hi <= lo):
            return np.array(guess, float), 0.0
        v = q[lo[0]:hi[0], lo[1]:hi[1]]
        j = np.array(np.unravel_index(v.argmax(), v.shape))
        z = (v[j[0], j[1]] - v.mean()) / v.std()
        p = (j + lo).astype(float)
        a, b = j + lo
        for ax, (m1, p1) in enumerate(((q[a - 1, b], q[a + 1, b]), (q[a, b - 1], q[a, b + 1]))):
            den = m1 - 2 * q[a, b] + p1
            if den < 0:
                p[ax] += np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5)
        r = (p - self.nc / 2 + NPX / 4) * self.pb
        return np.array([r[1], r[0]]), float(z)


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
        if not keep:
            keep.append(j)
            continue
        kk = np.array(keep)
        if np.all(np.hypot(*(xy[kk] - xy[j]).T) > np.maximum(6.0, 0.35 * d[kk])):
            keep.append(j)
    return np.array(keep, int)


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

    def focus():
        l1, l2, l3 = [rough(grab(f)[0]) for f in (-DF, 0.0, DF)]
        curv = (l1 + l3 - 2 * l2) / (2 * DF ** 2)
        v = -(l3 - l1) / (2 * DF) / (2 * curv) if curv > 0 else (DF if l3 < l1 else -DF)
        return float(np.clip(v, -6, 6))

    grab(-DF)
    st["e"] = float(np.clip(st["e"] * 400e3 / max(st["b"], 1.0), 0.02, 8.0))
    v = focus()
    st["f0"] += v * 1e-6

    # flat start tile fixes the frame, then everything else is done tilted
    A, px = grab(-DF)
    B, _ = grab(DF)
    E0 = energy(A, B)
    stage.absolute_move(StagePosition(a=a0 + TILT))
    a1 = stage.position.a
    kc = np.cos(a1) / np.cos(a0)
    K = M.T @ np.diag([1.0, kc]) @ IM            # flat image to tilted image, row vectors
    A, _ = grab(-DF)
    B, _ = grab(DF)
    off, score = tilt_offset(E0, energy(A, B), K)
    pos = -off * px
    print("alpha %.2f -> %.2f deg, focus %.2f, exp %.2f, tilt shift %.1f,%.1f px score %.1f"
          % (np.degrees(a0), np.degrees(a1), v, st["e"], off[0], off[1], score))
    print("focus left after tilt %.2f um" % focus())

    canvas = Canvas(px, 1536)
    tiles, frames, log = [], [], []
    tacq = time.time()
    for i, gxy in enumerate([(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]):
        if time.time() - t0 > 130:
            print("time guard, tiles", len(tiles))
            break
        if i:
            target = np.array(gxy, float) * 1980.0
            for trial in range(2):
                want = target - pos
                q = stage.position
                s = (M @ want) * 1.12e-9
                stage.absolute_move(StagePosition(x=q.x + s[0], y=q.y + s[1]))
                guess = pos + 0.9 * want
                A, _ = grab(-DF)
                found, z = canvas.locate(feature(A), guess)
                pos = found if z >= 6 else guess
                if z < 6 or np.abs(pos - target).max() <= 300:
                    break
            log.append("%d:%.0f,%.0f z%.0f" % (i, pos[0] - target[0], pos[1] - target[1], z))
            if z < 6:
                continue
            B, _ = grab(DF)
        canvas.add(feature(A), pos)
        A2, _ = grab(-DF)
        B2, _ = grab(DF)
        tiles.append(np.array(pos, float))
        frames.append((A, B, A + A2, B + B2))
    print(" ".join(log), "| tiles took %.0f s with 2 frames each" % (time.time() - tacq))
    stage.absolute_move(StagePosition(a=a0))
    stage.absolute_move(StagePosition(x=p0.x, y=p0.y))

    C = np.array(tiles)
    gx = np.linspace(-2990, 2990, 60)
    G = np.stack(np.meshgrid(gx, gx), -1).reshape(-1, 2)
    U = (G * [1, kc]) @ IM
    print("cover %.3f" % (np.abs(U[:, None] - C[None]).max(2).min(1) < NPX / 2 * px).mean())

    def collect(avg, sm):
        """Columns: x, y (stage, nm), d, aspect, comp, peak, snr, d half max, aspect half max."""
        out, sg = [], []
        for n, fr in enumerate(frames):
            P = phase_map(fr[2 * avg], fr[2 * avg + 1], px, 2000.0 * DF)
            d, sig, s = detect(P, px, sm)
            sg.append(sig)
            u = (d[:, :2] - MID) * px + tiles[n]
            ch = np.abs(u[:, None] - C[None]).max(2)
            own = ch[:, n] <= ch.min(1) + 10
            S = (u @ M.T) / [1, kc]
            own &= np.abs(S).max(1) <= 3000
            h = np.array([half_max(s, q, px) for q in d[own]]).reshape(-1, 2)
            out.append(np.c_[S[own], d[own, 2:], h])
        return np.concatenate(out), float(np.mean(sg))

    def select(D, dm, asp, c, cal):
        nd = asp >= 2.2
        dc = dm / np.where(nd, cal[1], cal[0])
        k = np.nonzero((dc >= c[0]) & (dc <= c[1]) & (nd == c[2]))[0]
        return k[dedupe(D[k, :2], dc[k])] if len(k) else k

    keepD = None
    print("\nF1 (tp/true/ret)  " + "  ".join("%d%s" % (c[0], "N" if c[2] else "R") for c in CLASSES))
    for name, avg, sm in (("n1 s0.7", 0, 0.7), ("n1 s0.9", 0, 0.9), ("n2 s0.7", 1, 0.7)):
        if time.time() - t0 > 230:
            print("time guard")
            break
        t1 = time.time()
        D, sig = collect(avg, sm)
        tc = time.time() - t1
        mt = match(T, D)
        hit = mt >= 0
        tt = T[mt[hit]]
        print("%s: det %d matched %d of %d, sig %.3f, %.0f s" % (name, len(D), hit.sum(), len(T), sig, tc))
        sizes = {"p": (D[:, 2], D[:, 3]), "h": (D[:, 7], D[:, 8]),
                 "g": (np.sqrt(D[:, 2] * D[:, 7]), np.sqrt(D[:, 3] * D[:, 8]))}
        for key, (dm, asp) in sizes.items():
            cal = []
            for nd in (False, True):
                k = (tt[:, 2] >= 12) & ((tt[:, 3] > 2) == nd)
                cal.append(float(np.median(dm[hit][k] / tt[k, 2])) if k.any() else 1.0)
            for lab, cc in (("raw", (1.0, 1.0)), ("cal", cal)):
                res = []
                for c in CLASSES:
                    k = select(D, dm, asp, c, cc)
                    t = T[(T[:, 2] >= c[0]) & (T[:, 2] <= c[1]) & ((T[:, 3] > 2) == c[2])]
                    tp = int((match(t, D[k]) >= 0).sum())
                    res.append("%.2f(%d/%d/%d)" % (2 * tp / max(len(t) + len(k), 1), tp, len(t), len(k)))
                print("  %s %s %.2f %.2f " % (key, lab, *cc), " ".join(res))
        if keepD is None:
            keepD = (D, mt, sizes)

    # details for one frame, smoothing 0.7
    D, mt, sizes = keepD
    hit = np.nonzero(mt >= 0)[0]
    tt = T[mt[hit]]
    e = D[hit, :2] - tt[:, :2]
    ok = np.hypot(*(e - np.median(e, axis=0)).T) < 15
    X = np.c_[tt[ok, :2] / 3000.0, np.ones(ok.sum())]
    F = np.linalg.lstsq(X, e[ok], rcond=None)[0]
    print("\nposition error nm: median %s, p90 %.1f, linear x %s y %s const %s (at 3 um)"
          % (np.round(np.median(e, axis=0), 1), np.percentile(np.hypot(*e.T), 90),
             np.round(F[0], 1), np.round(F[1], 1), np.round(F[2], 1)))
    slope = D[hit, 5] / tt[:, 2]
    for nd in (False, True):
        for a, b in ((8, 12), (12, 20), (20, 30), (30, 40), (40, 60), (60, 121)):
            base = (tt[:, 2] >= a) & (tt[:, 2] < b) & ((tt[:, 3] > 2) == nd)
            tr = (T[:, 2] >= a) & (T[:, 2] < b) & ((T[:, 3] > 2) == nd)
            txt = "%s %d-%d found %d/%d" % ("N" if nd else "R", a, b, base.sum(), tr.sum())
            if base.sum() >= 4:
                sm_ = np.median(slope[base])
                txt += " rad/nm %s" % np.round(np.percentile(slope[base], [10, 50, 90]), 3)
                for key in ("p", "h"):
                    rr = sizes[key][0][hit] / tt[:, 2]
                    txt += " %s %.2f/%.2f/%.2f" % (key, *np.percentile(rr[base], [10, 50, 90]))
                    if not nd:
                        txt += " lo %.2f hi %.2f" % (np.median(rr[base & (slope <= sm_)]),
                                                     np.median(rr[base & (slope > sm_)]))
                txt += " asp %.1f" % np.median(sizes["h"][1][hit][base])
            print(txt)

    # errors of the two weakest classes with the geometric mean size, calibrated
    dm, asp = sizes["g"]
    cal = [float(np.median(dm[hit][(tt[:, 3] > 2) == nd] / tt[(tt[:, 3] > 2) == nd, 2])) for nd in (False, True)]
    score_ = []
    for c in CLASSES:
        k = select(D, dm, asp, c, cal)
        t = T[(T[:, 2] >= c[0]) & (T[:, 2] <= c[1]) & ((T[:, 3] > 2) == c[2])]
        mm = match(t, D[k])
        score_.append((2 * (mm >= 0).sum() / max(len(t) + len(k), 1), c, k, t, mm))
    score_.sort(key=lambda q: q[0])
    for f1, c, k, t, mm in score_[:2]:
        print("\nweak class", c, "F1 %.2f" % f1)
        out = []
        for j in k[mm < 0][:14]:
            r = np.hypot(*(T[:, :2] - D[j, :2]).T)
            n = r.argmin()
            out.append("%.0f,%.1f,c%.2f,p%.0f>%.0f:%.0f,%.0f" % (dm[j], asp[j], D[j, 4], D[j, 6], r[n], T[n, 2], T[n, 3]))
        print("FP d,asp,comp,snr>dist:true d,asp |", " | ".join(out))
        miss = np.setdiff1d(np.arange(len(t)), mm[mm >= 0])
        out = []
        for i in miss[:14]:
            r = np.hypot(*(D[:, :2] - t[i, :2]).T)
            n = r.argmin()
            out.append("%.0f>%.0f:%.0f,%.1f" % (t[i, 2], r[n], dm[n], asp[n]))
        print("FN true d>dist:found d,asp |", " | ".join(out))
    print("t %.0f" % (time.time() - t0))
