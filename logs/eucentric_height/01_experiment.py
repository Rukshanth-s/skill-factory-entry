# KIND: experiment
# SEED: 1
import time
import numpy as np
from scipy import ndimage
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition


def grab(m, size=512, exp=0.2):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    return np.asarray(im.data).astype(float), im.metadata.binary_result.pixel_size.x


def prep(a):
    a = ndimage.gaussian_filter(a, 1.0) - ndimage.gaussian_filter(a, 25)
    a = a / (a.std() + 1e-9)
    a = np.clip(a, -4, 4)
    w = np.hanning(a.shape[0])[:, None] * np.hanning(a.shape[1])[None, :]
    return (a - a.mean()) * w


def shift(a, b):
    # displacement (row, col) of b relative to a, in pixels, and peak quality
    A = np.fft.fft2(prep(a))
    B = np.fft.fft2(prep(b))
    c = np.fft.ifft2(B * np.conj(A)).real
    c /= np.sqrt((np.abs(A) ** 2).mean() * (np.abs(B) ** 2).mean()) + 1e-12
    i, j = np.unravel_index(np.argmax(c), c.shape)
    n0, n1 = c.shape
    di = i - n0 if i > n0 // 2 else i
    dj = j - n1 if j > n1 // 2 else j
    return int(di), int(dj), float(c[i, j])


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    m.detectors.screen.retract()
    p = m.specimen.stage.position
    print("truth", str(truth())[:1200])
    print("stage", p.x, p.y, p.z, p.a, p.b)
    print("mag", m.optics.magnification.value, "defocus", m.optics.focusing.tem.defocus,
          "C2", m.optics.intensity)
    mags = list(m.optics.magnification.available_values)
    start = m.optics.magnification.value

    def by_nominal(n):
        return min(mags, key=lambda v: abs(v.nominal - n))

    for n in (8300, 14000, 28500, 46000, 98000):
        m.optics.magnification.value = by_nominal(n)
        t = time.time()
        a, px = grab(m)
        b, px = grab(m)
        print("mag", n, "px_nm %.3f" % (px * 1e9), "mean %.1f std %.1f min %.0f max %.0f" %
              (a.mean(), a.std(), a.min(), a.max()),
              "repeat", shift(a, b), "2 frames %.2fs" % (time.time() - t))

    for n in (8300, 28500):
        m.optics.magnification.value = by_nominal(n)
        ref, px = grab(m)
        print("--- tilt series at", n, "err_um", truth().get("eucentricZ_um"))
        for deg in (1, 2, 4, 8, -4, 0):
            t = time.time()
            m.specimen.stage.absolute_move(StagePosition(a=float(np.deg2rad(deg))))
            tm = time.time() - t
            im, px = grab(m)
            di, dj, q = shift(ref, im)
            q_pos = m.specimen.stage.position
            print("deg %g read %.3f shift_um row %.3f col %.3f q %.2f move %.2fs x %.3f y %.3f z %.3f" %
                  (deg, np.rad2deg(q_pos.a), di * px * 1e6, dj * px * 1e6, q, tm,
                   q_pos.x * 1e6, q_pos.y * 1e6, q_pos.z * 1e6))

    print("--- z moves")
    for dz in (3e-6, -3e-6):
        z = m.specimen.stage.position.z
        e0 = truth().get("eucentricZ_um")
        m.specimen.stage.absolute_move(StagePosition(z=z + dz))
        print("dz asked %.2f read %.3f err before %s after %s" %
              (dz * 1e6, (m.specimen.stage.position.z - z) * 1e6, e0, truth().get("eucentricZ_um")))

    m.optics.magnification.value = start
    print("total %.1fs" % (time.time() - t0))
