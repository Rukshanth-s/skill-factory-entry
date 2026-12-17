# KIND: experiment
# SEED: 1
import time
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    print("params", params)
    tr = truth()
    print("truth type", type(tr), "len", len(tr))
    if isinstance(tr, dict):
        print("keys", list(tr.keys())[:20])
        for v in tr.values():
            if isinstance(v, (list, tuple)) and len(v) and isinstance(v[0], dict):
                tr = v
                break
    print("first", list(tr)[:3])
    P = np.array([[p["x_nm"], p["y_nm"], p["d_nm"], p["aspect"]] for p in tr], float)
    print("x", P[:, 0].min(), P[:, 0].max(), "y", P[:, 1].min(), P[:, 1].max())
    print("d pct", np.percentile(P[:, 2], [0, 5, 25, 50, 75, 95, 100]).round(1),
          "aspect pct", np.percentile(P[:, 3], [0, 50, 95, 100]).round(2))
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    np.fill_diagonal(D, 1e9)
    print("nn dist pct", np.percentile(D.min(1), [0, 5, 25, 50, 75]).round(1))

    def pos():
        p = m.specimen.stage.position
        return np.array([p.x, p.y, p.z, p.a, p.b], float)

    def grab(size=1024, exp=0.2):
        t = time.time()
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
        px = im.metadata.binary_result.pixel_size.x * 1e9
        return np.asarray(im.data).astype(float), px, time.time() - t

    print("stage nm/rad", pos() * np.array([1e9, 1e9, 1e9, 1, 1]))
    print("mag", m.optics.magnification.value, "defocus", m.optics.focusing.tem.defocus,
          "C2", m.optics.intensity)
    try:
        m.detectors.screen.retract()
    except Exception as e:
        print("retract", e)

    def stats(a, name):
        print(name, a.shape, "mean %.1f sd %.1f" % (a.mean(), a.std()),
              "pct", np.percentile(a, [0, 1, 5, 25, 50, 75, 95, 100]).round(0))

    def coarse(a, n=12):
        k = a.shape[0] // n
        b = a[:k * n, :k * n].reshape(n, k, n, k).mean((1, 3))
        for r in b:
            print(" ".join("%5d" % v for v in r))

    def shift(a, b):
        # displacement of features going from a to b, in pixels
        def hp(q):
            q = np.log(np.maximum(q, 1))
            q = ndi.gaussian_filter(q, 1) - ndi.gaussian_filter(q, 20)
            w = np.hanning(q.shape[0])
            return q * w[:, None] * w[None, :]
        c = np.fft.ifft2(np.conj(np.fft.fft2(hp(a))) * np.fft.fft2(hp(b))).real
        i = np.array(np.unravel_index(c.argmax(), c.shape), float)
        n = np.array(c.shape)
        i[i > n / 2] -= n[0]
        return i[1], i[0], (c.max() - c.mean()) / c.std()

    a0, px, dt = grab()
    print("1024: px nm %.4f fov %.0f time %.2f" % (px, px * a0.shape[0], dt))
    stats(a0, "start")
    coarse(a0)
    a1, px1, dt1 = grab(512)
    print("512: px nm %.4f time %.2f" % (px1, dt1))

    # stage moves near the start: image shift against readout
    s0 = pos()
    for dx, dy in [(400e-9, 0), (0, 400e-9)]:
        t = time.time()
        m.specimen.stage.absolute_move(StagePosition(x=s0[0] + dx, y=s0[1] + dy))
        tm = time.time() - t
        s1 = pos()
        b, _, _ = grab()
        sx, sy, q = shift(a0, b)
        print("cmd", dx * 1e9, dy * 1e9, "readout d", ((s1 - s0)[:2] * 1e9).round(1),
              "image shift nm col,row", round(sx * px, 1), round(sy * px, 1),
              "peak", round(q, 1), "move s", round(tm, 2))

    # go to the region centre and fit orientation against the truth
    reg = params.get("region_nm")
    if reg is None:
        reg = [P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()]
    cx, cy = (reg[0] + reg[2]) / 2, (reg[1] + reg[3]) / 2
    m.specimen.stage.absolute_move(StagePosition(x=cx * 1e-9, y=cy * 1e-9))
    s = pos()
    c, px, _ = grab()
    print("region", reg, "stage now", (s[:2] * 1e9).round(1))
    stats(c, "region centre")
    coarse(c)
    n = c.shape[0]
    lg = np.log(np.maximum(c, 1))
    hp = ndi.gaussian_filter(lg, 1) - ndi.median_filter(lg[::4, ::4], 15).repeat(4, 0).repeat(4, 1)[:n, :n]
    dark = np.clip(-hp, 0, None)
    N = 512
    f = n // N
    small = dark.reshape(N, f, N, f).mean((1, 3))
    small -= small.mean()
    F = np.fft.fft2(small)
    sp = px * f
    u = P[:, 0] - s[0] * 1e9
    v = P[:, 1] - s[1] * 1e9
    res = []

    def score(ang, fl):
        t = np.deg2rad(ang)
        X = np.cos(t) * u - np.sin(t) * v * fl
        Y = np.sin(t) * u + np.cos(t) * v * fl
        j = np.round(X / sp + N / 2).astype(int)
        i = np.round(Y / sp + N / 2).astype(int)
        ok = (i >= 0) & (i < N) & (j >= 0) & (j < N)
        M = np.zeros((N, N))
        M[i[ok], j[ok]] = 1
        M = ndi.gaussian_filter(M, 1.5)
        M -= M.mean()
        cc = np.fft.ifft2(np.conj(np.fft.fft2(M)) * F).real
        k = np.array(np.unravel_index(cc.argmax(), cc.shape), float)
        k[k > N / 2] -= N
        return cc.max() / (np.linalg.norm(M) * np.linalg.norm(small) + 1e-12), ang, fl, k[1] * sp, k[0] * sp

    for fl in (1, -1):
        for ang in range(0, 360, 1):
            res.append(score(ang, fl))
    res.sort(reverse=True)
    print("orientation: score, angle, flip, offset col nm, offset row nm")
    for r in res[:6]:
        print(np.round(r, 3))
    best = res[0]
    fine = sorted([score(best[1] + d, best[2]) for d in np.arange(-1.5, 1.51, 0.1)], reverse=True)[0]
    print("fine", np.round(fine, 3))

    # contrast of true particles under the fitted transform
    t = np.deg2rad(fine[1])
    X = (np.cos(t) * u - np.sin(t) * v * fine[2] + fine[3]) / px + n / 2
    Y = (np.sin(t) * u + np.cos(t) * v * fine[2] + fine[4]) / px + n / 2
    ok = (X > 15) & (X < n - 16) & (Y > 15) & (Y < n - 16)
    print("true particles in view", int(ok.sum()), "of", len(P))
    con = ndi.map_coordinates(hp, [Y[ok], X[ok]], order=1)
    print("log contrast at truth pct", np.percentile(con, [0, 5, 25, 50, 75, 95, 100]).round(3))
    print("hp noise sd (MAD)", round(1.4826 * np.median(np.abs(hp - np.median(hp))), 4))
    d = P[ok, 2]
    for lo, hi in [(0, 5), (5, 8), (8, 12), (12, 20), (20, 100)]:
        q = (d >= lo) & (d < hi)
        if q.any():
            print("d", lo, hi, "n", int(q.sum()), "median contrast", round(float(np.median(con[q])), 3))
    if ok.any():
        k = np.flatnonzero(ok)[np.argsort(np.abs(d - np.median(d)))[0]]
        yi, xi = int(round(Y[k])), int(round(X[k]))
        print("median particle d", P[k, 2])
        print(c[yi - 6:yi + 7, xi - 6:xi + 7].astype(int))
    print("total s", round(time.time() - t0, 1))
