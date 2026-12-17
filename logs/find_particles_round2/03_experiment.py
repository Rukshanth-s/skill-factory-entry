# KIND: experiment
# SEED: 4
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
BINS = [(10, 20), (20, 30), (30, 40), (40, 60), (60, 121)]
NAMES = ["ampA", "ampZ", "ampB", "edgA", "edgZ", "edgB", "phase"]


def phase_map(A, B, px, dz, L0=500.0):
    D = (B - A) / np.maximum(0.5 * (A + B), 0.2)
    D = D - D.mean()
    n = D.shape[0]
    w = (2 - 2 * np.cos(np.pi * np.arange(n) / n)) / px ** 2
    q2 = w[:, None] + w[None, :]
    q0 = (2 * np.pi / L0) ** 2
    return sfft.idctn(sfft.dctn(D, norm="ortho") * q2 / (q2 + q0) ** 2, norm="ortho") * 2513.0 / dz


def hp2(a):
    return (a - ndi.gaussian_filter(a, 2.5)) ** 2


def align(E, xy, d, px, reach):
    """Offset (px, x y) that puts the true discs on the energy map, and the peak score."""
    R = np.zeros((NPX, NPX))
    for (x, y), dd in zip(xy, d):
        cx, cy, r = x / px + MID, y / px + MID, max(0.5 * dd / px, 1.0)
        x0, x1 = max(int(cx - r), 0), min(int(cx + r) + 2, NPX)
        y0, y1 = max(int(cy - r), 0), min(int(cy + r) + 2, NPX)
        if x1 <= x0 or y1 <= y0:
            continue
        Y, X = np.mgrid[y0:y1, x0:x1]
        R[y0:y1, x0:x1] = np.maximum(R[y0:y1, x0:x1], np.hypot(X - cx, Y - cy) <= r)
    e = ndi.gaussian_filter(np.minimum(E, np.percentile(E, 99)), 1)
    cc = sfft.irfft2(sfft.rfft2(e - e.mean()) * np.conj(sfft.rfft2(R - R.mean())), s=(NPX, NPX))
    cc = np.roll(cc, (NPX // 2, NPX // 2), (0, 1))
    c = NPX // 2
    v = cc[c - reach:c + reach + 1, c - reach:c + reach + 1]
    j = np.unravel_index(v.argmax(), v.shape)
    return np.array([j[1] - reach, j[0] - reach], float), float((v.max() - cc.mean()) / cc.std())


def run(microscope, truth, **params):
    t0 = time.time()
    m = microscope
    foc = m.optics.focusing.tem
    mag = m.optics.magnification
    stage = m.specimen.stage
    p0 = stage.position
    c0 = np.array([p0.x, p0.y]) * 1e9
    T = np.array([[t["x_nm"], t["y_nm"], t["d_nm"], t["aspect"]] for t in truth()], float)
    S = T[:, :2] - c0                       # stage frame, from the start
    iM = np.linalg.inv(M).T
    I0 = S @ iM                             # image frame
    r = np.hypot(S[:, None, 0] - S[None, :, 0], S[:, None, 1] - S[None, :, 1])
    r = r - 0.5 * T[:, None, 2] - 0.5 * T[None, :, 2]
    np.fill_diagonal(r, np.inf)
    gap = r.min(1)
    # isolated round particles that stay in view in every condition
    sel = np.nonzero((np.abs(I0).max(1) < 980) & (gap >= 15) & (T[:, 3] < 2) & (T[:, 2] >= 10))[0]
    d = T[sel, 2]
    print("followed", len(sel), "per bin", [int(((d >= a) & (d < b)).sum()) for a, b in BINS])

    m.detectors.screen.retract()
    mags = list(mag.available_values)
    st = {"e": 0.5, "f0": foc.defocus, "b": 0.0}
    rng = np.random.default_rng(0)

    def setup(want, c2):
        mag.value = mags[int(np.argmin([abs(v.nominal - want) for v in mags]))]
        m.optics.intensity = c2

    def grab(df, n=1):
        foc.defocus = st["f0"] + df * 1e-6
        out, k = 0.0, 0
        while k < n:
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, NPX, st["e"])
            a = np.asarray(im.data).astype(float)
            st["b"] = float(np.percentile(a, 99.9))
            if st["b"] > 460e3 and st["e"] > 0.02:
                st["e"] *= 0.6
                out, k = 0.0, 0
                continue
            out, k = out + a, k + 1
        out = out / np.median(out)
        out = out / ndi.zoom(ndi.gaussian_filter(ndi.median_filter(out[::16, ::16], 9), 3), 16, order=1)
        return out, im.metadata.binary_result.pixel_size.x * 1e9

    def expose(df):
        st["e"] = 0.5
        grab(-df)
        st["e"] = float(np.clip(st["e"] * 400e3 / max(st["b"], 1.0), 0.02, 8.0))

    def rough(a):
        return ndi.laplace(ndi.gaussian_filter(a, 1))[8:-8, 8:-8].var()

    def measure(imgs, xy, px):
        """Values and z scores against empty places, particles x metrics."""
        pool = rng.uniform(-NPX / 2 * px + 60, NPX / 2 * px - 60, (4000, 2))
        dist = np.full(len(pool), np.inf)
        for (x, y), dd in zip(xy, T[:, 2]):
            dist = np.minimum(dist, np.hypot(pool[:, 0] - x, pool[:, 1] - y) - 0.6 * dd)
        V, Z = np.zeros((len(sel), 7)), np.zeros((len(sel), 7))
        for i, k in enumerate(sel):
            D = T[k, 2] / px
            w = int(0.65 * D + 7)
            Y, X = np.mgrid[-w:w + 1, -w:w + 1]
            rr = np.hypot(X, Y)
            core = rr <= max(1.0, 0.3 * D)
            ring = (rr > 0.65 * D + 2) & (rr <= 0.65 * D + 6)
            body = rr <= 0.5 * D + 2
            free = np.nonzero(dist > (0.65 * D + 4) * px)[0]
            if len(free) < 15:
                free = np.argsort(-dist)[:30]
            q = np.vstack([xy[k], pool[free[:40]]]) / px + MID
            q = np.round(q).astype(int)

            def mean(im, sh):
                yy = np.clip(q[:, 1, None] + Y[sh][None], 0, NPX - 1)
                xx = np.clip(q[:, 0, None] + X[sh][None], 0, NPX - 1)
                return im[yy, xx].mean(1)

            for j, im in enumerate(imgs):
                v = mean(im, body) if 3 <= j <= 5 else mean(im, core) - mean(im, ring)
                e = v[1:]
                md = np.median(e)
                V[i, j] = v[0] - md
                Z[i, j] = (v[0] - md) / max(1.4826 * np.median(np.abs(e - md)), 1e-12)
        return V, Z

    def condition(name, df, n, tilt=0.0):
        t1 = time.time()
        A, px = grab(-df, n)
        Zf, _ = grab(0.0, n)
        B, _ = grab(df, n)
        tf = time.time() - t1
        eA, eZ, eB = hp2(A), hp2(Zf), hp2(B)
        cand = [("none", I0)]
        if tilt:
            c = np.cos(tilt)
            cand = [("x axis", (S * [1, c]) @ iM), ("y axis", (S * [c, 1]) @ iM)]
        best = None
        for nm, xy in cand:
            off, score = align(eA + eB, xy, T[:, 2], px, 350 if tilt else 25)
            if best is None or score > best[1]:
                best = (off, score, nm, xy)
        off, score, nm, xy = best
        xy = xy + off * px
        V, Z = measure([A, Zf, B, eA, eZ, eB, phase_map(A, B, px, 2000.0 * df)], xy, px)
        noise = 1.4826 * np.median(np.abs(Zf - ndi.gaussian_filter(Zf, 2.5)))
        print("\n%s: px %.2f exp %.2f frames %.1f s offset %.0f,%.0f px score %.1f tilt %s noise/px %.4f"
              % (name, px, st["e"], tf, off[0], off[1], score, nm, noise))
        hit = np.abs(Z) > 5
        hit[:, 3:6] = Z[:, 3:6] > 5
        for a, b in BINS:
            k = (d >= a) & (d < b)
            print("  %d-%d n%d z>5:" % (a, b, k.sum()),
                  " ".join("%s %d" % (q, hit[k, j].sum()) for j, q in enumerate(NAMES)),
                  "any %d" % hit[k].any(1).sum())
        return V, Z, (A, Zf, B), xy, px

    # focus as in the skill
    setup(20000, 0.39)
    expose(4.0)
    l1, l2, l3 = [rough(grab(f)[0]) for f in (-4.0, 0.0, 4.0)]
    curv = (l1 + l3 - 2 * l2) / 32.0
    v = -(l3 - l1) / 8.0 / (2 * curv) if curv > 0 else 0.0
    st["f0"] += float(np.clip(v, -6, 6)) * 1e-6
    print("focus %.2f um" % v)

    res = []
    base = condition("20k df4 n3", 4.0, 3)
    res.append(("df4", base[1]))
    for df in (10.0, 25.0):
        res.append(("df%.0f" % df, condition("20k df%.0f n1" % df, df, 1)[1]))
    setup(28500, 0.41)
    expose(4.0)
    res.append(("28k", condition("28.5k df4 n1", 4.0, 1)[1]))
    setup(20000, 0.39)
    expose(4.0)
    if time.time() - t0 < 200:
        a0 = p0.a if p0.a is not None else 0.0
        stage.absolute_move(StagePosition(a=a0 + np.radians(12)))
        a1 = stage.position.a
        res.append(("tilt", condition("20k df4 n1 tilt 12", 4.0, 1, a1)[1]))
        stage.absolute_move(StagePosition(a=a0))

    # weakest particles of the base condition through all conditions
    V, Z, ims, xy, px = base
    big = np.nonzero(d >= 20)[0]
    weak = big[np.argsort(np.abs(Z[big, 6]))]
    print("\nweakest (by phase z), z of ampZ/edgA/edgZ/edgB/phase per condition")
    for i in weak[:12]:
        print("d%.0f" % d[i], " | ".join("%s " % n + "/".join("%.0f" % z[i, j] for j in (1, 3, 4, 5, 6))
                                         for n, z in res))

    # contrast against size: do visible and invisible ones form two groups?
    print("\nd:ampZ%,phase(rad) base condition, sorted by d")
    o = big[np.argsort(d[big])]
    print(" ".join("%.0f:%.2f,%.2f" % (d[i], 100 * V[i, 1], V[i, 6]) for i in o[:45]))

    # radial profiles in percent from the background, r in units of d
    print("\nprofiles A;Z;B in %, r/d 0-.1-.2-.3-.4-.5-.6-.7-.9")
    edges = [0, .1, .2, .3, .4, .5, .6, .7, .9]
    strong = big[np.argsort(-np.abs(Z[big, 6]))]
    picks = [("weak", i) for i in weak if d[i] >= 35][:5] + [("strong", i) for i in strong if d[i] >= 35][:3]
    yy, xx = np.mgrid[:NPX, :NPX]
    for tag, i in picks:
        k = sel[i]
        q = np.hypot(xx - xy[k, 0] / px - MID, yy - xy[k, 1] / px - MID) * px / d[i]
        rows = []
        for im in ims:
            rows.append(" ".join("%.1f" % (100 * (im[(q >= a) & (q < b)].mean() - 1))
                                 for a, b in zip(edges[:-1], edges[1:])))
        print(tag, "d%.0f" % d[i], " ; ".join(rows))
    print("t %.0f" % (time.time() - t0))
