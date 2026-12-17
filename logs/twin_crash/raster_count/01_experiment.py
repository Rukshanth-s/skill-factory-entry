# KIND: experiment
# SEED: 1
import time
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


def grab(m, size=1024, exp=0.2):
    t = time.time()
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    a = np.asarray(im.data).astype(float)
    px = im.metadata.binary_result.pixel_size.x * 1e9
    return a, px, time.time() - t


def shift_of(a, b):
    """displacement (dx, dy) in px of the features from a to b"""
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = ndi.gaussian_filter(a, 1.5)
    fb = ndi.gaussian_filter(b, 1.5)
    fa = (fa - fa.mean()) / (fa.std() + 1e-9) * w
    fb = (fb - fb.mean()) / (fb.std() + 1e-9) * w
    F = np.fft.fft2(fb) * np.conj(np.fft.fft2(fa))
    c = np.real(np.fft.ifft2(F / (np.abs(F) ** 0.7 + 1e-9)))
    i, j = np.unravel_index(np.argmax(c), c.shape)
    q = (c.max() - c.mean()) / c.std()
    n0, n1 = c.shape
    if i > n0 // 2:
        i -= n0
    if j > n1 // 2:
        j -= n1
    return int(j), int(i), float(q)


def detect(a, px):
    s = ndi.gaussian_filter(a, 1.0)
    k = max(5, int(60 / px)) | 1
    bg = ndi.median_filter(s[::2, ::2], size=k)
    bg = np.kron(bg, np.ones((2, 2)))[:a.shape[0], :a.shape[1]]
    r = s / np.maximum(bg, 1)
    lab, n = ndi.label(r < 0.8)
    if n == 0:
        return np.zeros((0, 2)), np.zeros(0), r
    idx = np.arange(1, n + 1)
    area = ndi.sum(np.ones_like(r), lab, idx)
    com = np.array(ndi.center_of_mass(np.ones_like(r), lab, idx))
    keep = area >= 6
    return com[keep][:, ::-1], area[keep], r


def stage(m):
    p = m.specimen.stage.position
    return np.array([p.x, p.y]) * 1e9, p


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    print("params", params)
    s0, p = stage(m)
    print("stage nm", s0, "z", p.z, "a", p.a, "b", p.b)
    print("mag", m.optics.magnification.value, "defocus", m.optics.focusing.tem.defocus,
          "C2", m.optics.intensity, "spot", m.optics.spot_size_index)

    tr = truth()
    print("truth type", type(tr), "len", len(tr))
    if isinstance(tr, dict):
        print("keys", list(tr.keys())[:20])
        for v in tr.values():
            if isinstance(v, (list, tuple)) and len(v) and isinstance(v[0], dict):
                tr = v
                break
    tr = list(tr)
    print("truth[0:3]", tr[:3])
    T = np.array([[q["x_nm"], q["y_nm"]] for q in tr], float)
    D = np.array([q["d_nm"] for q in tr], float)
    print("n", len(T), "min", T.min(0), "max", T.max(0))
    print("d pct 0,5,25,50,75,95,100", np.percentile(D, [0, 5, 25, 50, 75, 95, 100]).round(1))
    dd = np.hypot(*(T[:, None] - T[None]).transpose(2, 0, 1)) + np.eye(len(T)) * 1e9
    nn = dd.min(1)
    print("nearest neighbour pct 5,25,50", np.percentile(nn, [5, 25, 50]).round(1),
          "touching frac", float((nn < D).mean()))

    a0, px, dt = grab(m)
    print("px nm", px, "shape", a0.shape, "FOV nm", px * a0.shape[1], "frame s", round(dt, 2))
    print("int pct 1,10,50,90,99", np.percentile(a0, [1, 10, 50, 90, 99]))
    print("8x8 block means\n", a0[:1024, :1024].reshape(8, 128, 8, 128).mean((1, 3)).round(0))

    # stage axes in the image
    prev, sp = a0, s0
    for dx, dy in ((300, 0), (0, 300)):
        t = time.time()
        m.specimen.stage.absolute_move(StagePosition(x=(sp[0] + dx) * 1e-9, y=(sp[1] + dy) * 1e-9))
        tm = time.time() - t
        b, _, _ = grab(m)
        sn, _ = stage(m)
        sh = shift_of(prev, b)
        print("move asked", (dx, dy), "readout", (sn - sp).round(1), "feature shift nm",
              round(sh[0] * px, 1), round(sh[1] * px, 1), "q", round(sh[2], 1), "move s", round(tm, 2))
        prev, sp = b, sn

    # go to the region
    reg = params.get("region_nm")
    if reg is None:
        reg = [T[:, 0].min(), T[:, 1].min(), T[:, 0].max(), T[:, 1].max()]
    c = np.array([(reg[0] + reg[2]) / 2, (reg[1] + reg[3]) / 2])
    m.specimen.stage.absolute_move(StagePosition(x=c[0] * 1e-9, y=c[1] * 1e-9))
    a, px, _ = grab(m)
    sc, _ = stage(m)
    print("region", reg, "stage at centre", sc.round(1), "asked", c.round(1))
    print("int pct", np.percentile(a, [1, 10, 50, 90, 99]))
    P, A, r = detect(a, px)
    print("detected", len(P), "area px pct", np.percentile(A, [5, 25, 50, 75, 95]) if len(A) else None)
    print("ratio pct .1,1,5,50,99", np.percentile(r, [.1, 1, 5, 50, 99]).round(3))

    # fit image -> truth frame
    if len(P) > 5:
        Q = (P - np.array(a.shape[::-1]) / 2) * px
        if len(Q) > 400:
            Q = Q[np.argsort(-A)[:400]]
        res = []
        bins = np.arange(-1500, 1501, 25)
        for flip in (1, -1):
            for ang in np.arange(0, 360, 1.0):
                th = np.radians(ang)
                R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                W = (Q * [1, flip]) @ R.T + sc
                d = (T[:, None] - W[None]).reshape(-1, 2)
                h, _, _ = np.histogram2d(d[:, 0], d[:, 1], bins=[bins, bins])
                i, j = np.unravel_index(np.argmax(h), h.shape)
                res.append((int(h.max()), flip, float(ang), float(bins[i] + 12.5), float(bins[j] + 12.5)))
        res.sort(reverse=True)
        print("fit (matches, yflip, angle, offx, offy):")
        for q in res[:8]:
            print("  ", q)
    for size in (512, 2048):
        _, pxs, dt = grab(m, size)
        print("size", size, "px", pxs, "frame s", round(dt, 2))
    print("total s", round(time.time() - t0, 1))
