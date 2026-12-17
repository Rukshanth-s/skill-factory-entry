# KIND: experiment
# SEED: 2
import time
import numpy as np
from scipy import ndimage
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


def grab(m, size=512, exp=0.2):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    return np.asarray(im.data).astype(float), im.metadata.binary_result.pixel_size.x


def prep(a):
    a = ndimage.gaussian_filter(a, 1.0)
    s = ndimage.gaussian_filter(a, 20)
    lit = ndimage.median_filter(a[::4, ::4], 9)
    lit = np.kron(lit, np.ones((4, 4))) > 0.3 * np.percentile(lit, 90)
    lit = np.pad(lit, 1)  # frame border counts as an edge
    core = ndimage.distance_transform_edt(lit)[1:-1, 1:-1]
    w = np.clip((core - 25) / 40.0, 0, 1)
    r = a / np.maximum(s, 1e-3 * s.max() + 1e-9) - 1
    if w.sum() < 100:
        return np.zeros_like(a), 0.0
    mu = (r * w).sum() / w.sum()
    sd = np.sqrt((w * (r - mu) ** 2).sum() / w.sum()) + 1e-12
    return np.clip((r - mu) / sd, -4, 4) * w, float(lit.mean())


def shift(a, b):
    pa, pb = prep(a)[0], prep(b)[0]
    n = a.shape[0]
    A = np.fft.fft2(pa, (2 * n, 2 * n))
    B = np.fft.fft2(pb, (2 * n, 2 * n))
    c = np.fft.ifft2(B * np.conj(A)).real
    c /= np.sqrt((pa ** 2).sum() * (pb ** 2).sum()) + 1e-12
    i, j = np.unravel_index(np.argmax(c), c.shape)
    q = float(c[i, j])
    d = c.copy()
    ii = (np.arange(-12, 13) + i) % (2 * n)
    jj = (np.arange(-12, 13) + j) % (2 * n)
    d[np.ix_(ii, jj)] = -1
    di = i - 2 * n if i >= n else i
    dj = j - 2 * n if j >= n else j
    return int(di), int(dj), q, float(d.max())


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    m.detectors.screen.retract()
    mags = list(m.optics.magnification.available_values)
    start_mag = m.optics.magnification.value
    c20 = m.optics.intensity
    df0 = m.optics.focusing.tem.defocus
    z0 = m.specimen.stage.position.z

    def set_mag(n):
        m.optics.magnification.value = min(mags, key=lambda v: abs(v.nominal - n))

    def tilt(deg):
        m.specimen.stage.absolute_move(StagePosition(a=float(np.deg2rad(deg))))
        return m.specimen.stage.position.a

    def series(tag, degs):
        a0 = tilt(0)
        ref, px = grab(m)
        e = truth()["eucentricZ_um"]
        print("%s err %.2f px_nm %.3f lit %.2f mean %.0f std %.0f" %
              (tag, e, px * 1e9, prep(ref)[1], ref.mean(), ref.std()))
        for d in degs:
            a = tilt(d)
            im, px = grab(m)
            di, dj, q, q2 = shift(ref, im)
            print("  deg %g d_read %.3f expect_nm %.0f row %.0f col %.0f q %.2f q2 %.2f" %
                  (d, np.rad2deg(a - a0), e * 1e3 * (np.sin(a) - np.sin(a0)),
                   di * px * 1e9, dj * px * 1e9, q, q2))
        tilt(0)

    print("truth err", truth()["eucentricZ_um"], "defocus_nm", truth()["defocus_nm"])

    # find which sign of the defocus control focuses on the specimen
    m.optics.focusing.tem.defocus = df0 + 1e-6
    print("defocus +1um -> truth defocus_nm", truth()["defocus_nm"])
    s = np.sign(truth()["defocus_nm"])
    m.optics.focusing.tem.defocus = df0
    d0 = truth()["defocus_nm"]
    m.optics.focusing.tem.defocus = df0 + 1e-6
    gain = (truth()["defocus_nm"] - d0) / 1000.0
    m.optics.focusing.tem.defocus = df0
    df_spec = df0 - d0 * 1e-9 / gain if abs(gain) > 0.1 else df0

    for c2 in (c20, 0.43, 0.40):
        m.optics.intensity = c2
        for n in (14000, 28500, 46000, 98000):
            set_mag(n)
            a, px = grab(m)
            print("C2 %.3f mag %d lit %.2f mean %.0f max %.0f" %
                  (c2, n, prep(a)[1], a.mean(), a.max()))

    for c2 in (c20, 0.43):
        m.optics.intensity = c2
        for n in (28500, 46000, 98000):
            set_mag(n)
            series("C2 %.3f mag %d focus=start" % (c2, n), (0.5, 1, 2))
    set_mag(46000)
    m.optics.focusing.tem.defocus = df_spec
    series("C2 0.43 mag 46000 focus=specimen", (0.5, 1, 2, -1))
    m.optics.focusing.tem.defocus = df0

    # nearer to eucentric: larger tilts, focus at start value
    e = truth()["eucentricZ_um"]
    for left in (2.0, 0.0):
        m.specimen.stage.absolute_move(StagePosition(z=z0 - (e - left) * 1e-6))
        series("z moved, want %.1f, mag 46000" % left, (2, 5, 10))

    m.optics.intensity = c20
    m.optics.magnification.value = start_mag
    print("total %.1fs" % (time.time() - t0))
