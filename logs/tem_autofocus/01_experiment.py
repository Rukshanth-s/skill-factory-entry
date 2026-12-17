# KIND: experiment
# SEED: 1
import time
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    print("truth", str(truth())[:1200])
    foc = m.optics.focusing.tem
    print("mag", m.optics.magnification.value, "defocus readback", foc.defocus,
          "intensity", m.optics.intensity)
    bt0 = m.optics.deflectors.beam_tilt
    bx, by = bt0.x, bt0.y
    print("beam tilt", bx, by)
    m.detectors.screen.retract()

    def grab(n=512, e=0.2):
        t = time.time()
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, e)
        d = np.asarray(im.data).astype(float)
        return d, im.metadata.binary_result.pixel_size.x, time.time() - t

    def metrics(d):
        g = d / max(d.mean(), 1e-9)
        s1 = ndi.gaussian_filter(g, 1)
        s2 = ndi.gaussian_filter(g, 2)
        s4 = ndi.gaussian_filter(g, 4)
        s16 = ndi.gaussian_filter(g, 16)
        return [g.std(), (g - s1).std(), (s1 - s2).std(),
                (s2 - s4).std(), (s4 - s16).std()]

    def shift(a, b):
        n = a.shape[0]
        w = np.hanning(n)[:, None] * np.hanning(n)[None, :]

        def prep(q):
            q = ndi.gaussian_filter(q / q.mean(), 1.5)
            q = q - ndi.gaussian_filter(q, 30)
            return np.fft.fft2((q - q.mean()) * w)

        c = np.fft.ifft2(np.conj(prep(a)) * prep(b)).real
        iy, ix = np.unravel_index(np.argmax(c), c.shape)

        def sub(l, c0, r):
            den = l - 2 * c0 + r
            return 0.5 * (l - r) / den if den != 0 else 0.0

        dy = iy + sub(c[(iy - 1) % n, ix], c[iy, ix], c[(iy + 1) % n, ix])
        dx = ix + sub(c[iy, (ix - 1) % n], c[iy, ix], c[iy, (ix + 1) % n])
        dy = dy - n if dy > n / 2 else dy
        dx = dx - n if dx > n / 2 else dx
        return dx, dy, c.max() / c.std()

    d0 = foc.defocus
    true0 = truth()["defocus_nm"]
    for n in (512, 1024):
        d, px, dt = grab(n)
        print("size", n, "pixel nm", px * 1e9, "dt", round(dt, 2),
              "mean", d.mean(), "min/max", d.min(), d.max())

    foc.defocus = d0 + 0.5e-6
    true1 = truth()["defocus_nm"]
    print("true at start", true0, "after +500 nm", true1)
    sign = 1.0 if true1 > true0 else -1.0

    print("target | true | std, hf1, hf2, hf4, hf16")
    for target in (-3000, -1500, -700, -300, -150, -75, 0,
                   75, 150, 300, 700, 1500, 3000):
        foc.defocus = d0 + sign * (target - true0) * 1e-9
        d, px, dt = grab()
        print(target, round(truth()["defocus_nm"], 1),
              " ".join("%.4f" % v for v in metrics(d)))

    print("tilt test: true | tilt mrad | dx dy px | peak quality")
    for target in (-2000, -500, 0, 500, 2000):
        foc.defocus = d0 + sign * (target - true0) * 1e-9
        for tilt in (0.002, 0.005):
            m.optics.deflectors.beam_tilt = Point(bx - tilt, by)
            a, px, _ = grab()
            m.optics.deflectors.beam_tilt = Point(bx + tilt, by)
            b, px, _ = grab()
            m.optics.deflectors.beam_tilt = Point(bx, by)
            s = shift(a, b)
            print(target, round(truth()["defocus_nm"], 1), tilt * 1e3,
                  "%.2f %.2f q%.1f" % s, "means %.0f %.0f" % (a.mean(), b.mean()))
    print("elapsed", round(time.time() - t0, 1))
