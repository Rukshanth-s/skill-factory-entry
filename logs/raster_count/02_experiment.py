# KIND: experiment
# SEED: 1
import time
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition, Point


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    tr = truth()
    P = np.array([[p["x_nm"], p["y_nm"], p["d_nm"]] for p in tr], float)
    reg = params["region_nm"]

    def pos():
        p = m.specimen.stage.position
        return np.array([p.x, p.y]) * 1e9

    def grab(size=1024, exp=0.2):
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
        return np.asarray(im.data).astype(float), im.metadata.binary_result.pixel_size.x * 1e9

    def beam(a, px):
        s = ndi.gaussian_filter(a, 3)
        k = s > 0.3 * np.percentile(s, 99.5)
        i, j = np.nonzero(k)
        n = a.shape[0]
        return ((j.mean() - n / 2) * px, (i.mean() - n / 2) * px,
                2 * np.sqrt(k.sum() / np.pi) * px, k.mean(), float(np.median(a[k])))

    m.detectors.screen.retract()
    bs = m.optics.deflectors.beam_shift
    b0 = np.array([bs.x, bs.y], float)
    ap = m.optics.aperture_mechanisms.C2.position
    print("beam shift", b0, "C2 ap", ap, "spot", m.optics.spot_size_index)

    # 1. beam shift calibration and centring
    a, px = grab(512)
    c0 = np.array(beam(a, px)[:2])
    print("beam at start: col,row nm, diam nm, cover, level", np.round(beam(a, px), 2))
    J = np.zeros((2, 2))
    for k in range(2):
        b = b0.copy()
        b[k] += 0.2e-6
        m.optics.deflectors.beam_shift = Point(b[0], b[1])
        q = beam(*grab(512))
        J[:, k] = (np.array(q[:2]) - c0) / 200.0
        print("beam shift axis", k, "+200 nm ->", np.round(q, 2))
    print("J (nm image per nm shift)", np.round(J, 3).tolist())
    if abs(np.linalg.det(J)) > 1e-3:
        b = b0 - np.linalg.solve(J, c0) * 1e-9
    else:
        b = b0
    m.optics.deflectors.beam_shift = Point(b[0], b[1])
    print("centred:", np.round(beam(*grab(512)), 2), "shift", b)

    # 2. spread the beam
    best = None
    for c2 in (0.445, 0.43, 0.415, 0.40, 0.385, 0.37, 0.50, 0.52):
        try:
            m.optics.intensity = c2
            a, px = grab(512)
            q = beam(a, px)
            print("C2", c2, np.round(q, 2))
            if best is None or (best[0] < 0.995 and q[3] > best[0]):
                best = (q[3], c2)
        except Exception as e:
            print("C2", c2, "failed", str(e)[:100])
    m.optics.intensity = best[1]
    print("use C2", best)

    # 3. region centre, defocus scan
    cx, cy = (reg[0] + reg[2]) / 2, (reg[1] + reg[3]) / 2
    m.specimen.stage.absolute_move(StagePosition(x=cx * 1e-9, y=cy * 1e-9))

    def norm(a):
        s = ndi.gaussian_filter(a, 3)
        k = s > 0.3 * np.percentile(s, 99.5)
        k = ndi.binary_erosion(k, iterations=12, border_value=1)
        lg = np.log(np.maximum(a, 1))
        bg = ndi.median_filter(lg[::4, ::4], 15)
        bg = ndi.zoom(bg, 4, order=1)
        return np.where(k, lg - bg, 0.0), k

    rows = []
    for df in np.array([-8, -5, -3, -1.5, 0, 1.5, 3, 5, 8]) * 1e-6:
        m.optics.focusing.tem.defocus = float(df)
        a, px = grab()
        h, k = norm(a)
        g = ndi.gaussian_filter(h, 1.0)
        r = (np.percentile(g[k], 0.2), np.percentile(g[k], 99.8), g[k].std(),
             (h - ndi.gaussian_filter(h, 1))[k].std())
        rows.append((r[0], df))
        print("df um %.1f  p0.2 %.3f p99.8 %.3f sd %.4f hf %.4f" % ((df * 1e6,) + r))
    df = min(rows)[1]
    m.optics.focusing.tem.defocus = float(df)
    print("use defocus um", df * 1e6, "t", round(time.time() - t0, 1))

    # 4. stage moves against image shifts
    def shift(h1, h2):
        w = np.hanning(h1.shape[0])
        w = w[:, None] * w[None, :]
        f1 = np.fft.fft2(ndi.gaussian_filter(h1, 1) * w)
        f2 = np.fft.fft2(ndi.gaussian_filter(h2, 1) * w)
        c = np.fft.ifft2(np.conj(f1) * f2).real
        i = np.array(np.unravel_index(c.argmax(), c.shape), float)
        i[i > c.shape[0] / 2] -= c.shape[0]
        return i[1] * px, i[0] * px, (c.max() - c.mean()) / c.std()

    a, px = grab()
    h0, k0 = norm(a)
    s0 = pos()
    print("frame level", np.median(a), "mask cover", round(k0.mean(), 3))
    for dx, dy in [(0, 0), (500, 0), (0, 500), (-500, 0), (0, -500), (0, 0)]:
        if dx or dy:
            m.specimen.stage.absolute_move(StagePosition(x=(s0[0] + dx) * 1e-9, y=(s0[1] + dy) * 1e-9))
        else:
            m.specimen.stage.absolute_move(StagePosition(x=s0[0] * 1e-9, y=s0[1] * 1e-9))
        s1 = pos()
        h, _ = norm(grab()[0])
        print("cmd", dx, dy, "readout d", (s1 - s0).round(1), "image col,row,peak",
              np.round(shift(h0, h), 1))

    # 5. orientation against truth, using the reference frame h0 at s0
    n = h0.shape[0]
    small = np.clip(-h0, 0, 1).reshape(512, 2, 512, 2).mean((1, 3))
    small -= small.mean()
    F = np.fft.fft2(small)
    sp = 2 * px
    u, v = P[:, 0] - s0[0], P[:, 1] - s0[1]

    def score(ang, fl):
        t = np.deg2rad(ang)
        X = np.cos(t) * u - np.sin(t) * v * fl
        Y = np.sin(t) * u + np.cos(t) * v * fl
        j = np.round(X / sp + 256).astype(int)
        i = np.round(Y / sp + 256).astype(int)
        ok = (i >= 0) & (i < 512) & (j >= 0) & (j < 512)
        M = np.zeros((512, 512))
        M[i[ok], j[ok]] = 1
        M = ndi.gaussian_filter(M, 1.5)
        M -= M.mean()
        cc = np.fft.ifft2(np.conj(np.fft.fft2(M)) * F).real
        k = np.array(np.unravel_index(cc.argmax(), cc.shape), float)
        k[k > 256] -= 512
        return (cc.max() / (np.linalg.norm(M) * np.linalg.norm(small) + 1e-12),
                ang, fl, k[1] * sp, k[0] * sp)

    res = sorted([score(g, f) for f in (1, -1) for g in range(0, 360)], reverse=True)
    print("score, angle, flip, offset col, row nm")
    for r in res[:5]:
        print(np.round(r, 3).tolist())
    r = max(score(res[0][1] + d, res[0][2]) for d in np.arange(-1.5, 1.51, 0.1))
    print("fine", np.round(r, 3).tolist())

    # 6. contrast of true particles
    t = np.deg2rad(r[1])
    X = (np.cos(t) * u - np.sin(t) * v * r[2] + r[3]) / px + n / 2
    Y = (np.sin(t) * u + np.cos(t) * v * r[2] + r[4]) / px + n / 2
    ok = (X > 10) & (X < n - 11) & (Y > 10) & (Y < n - 11)
    g = ndi.gaussian_filter(h0, 1.0)
    lo = ndi.minimum_filter(g, 5)
    con = lo[np.round(Y[ok]).astype(int), np.round(X[ok]).astype(int)]
    d = P[ok, 2]
    noise = 1.4826 * np.median(np.abs(g[k0] - np.median(g[k0])))
    print("in view", int(ok.sum()), "of", len(P), "noise sd", round(noise, 4),
          "random-place 5x5 min pct 1,10,50", np.percentile(lo[k0], [1, 10, 50]).round(3))
    for a1, a2 in [(0, 5), (5, 6.5), (6.5, 8), (8, 10), (10, 13), (13, 99)]:
        q = (d >= a1) & (d < a2)
        if q.any():
            print("d", a1, a2, "n", int(q.sum()), "contrast pct 10,50,90",
                  np.percentile(con[q], [10, 50, 90]).round(3))
    mn = (g == lo) & k0
    for th in (3, 4, 5, 6, 8, 10):
        i, j = np.nonzero(mn & (g < -th * noise))
        if len(i) == 0:
            continue
        D = np.hypot(i[:, None] - Y[ok][None], j[:, None] - X[ok][None])
        print("thr", th, "sd: minima", len(i), "truth matched", int((D.min(0) < 3).sum()),
              "minima near truth", int((D.min(1) < 3).sum()))
    if ok.any():
        e = np.flatnonzero(ok)[np.argmin(np.abs(d - np.median(d)))]
        yi, xi = int(round(Y[e])), int(round(X[e]))
        print("particle d", P[e, 2], "log contrast x100")
        print((h0[yi - 5:yi + 6, xi - 5:xi + 6] * 100).astype(int))
    print("total s", round(time.time() - t0, 1))
