# KIND: skill
import time
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

SKILL = {
    "name": "tem_autofocus",
    "task": "tem_autofocus",
    "instrument": "TEM",
    "description": "Focus the objective lens from the image shift induced by "
                   "a +/- beam tilt, measured away from focus where contrast is good.",
    "parameters": {},
}

TILT = 0.005          # rad, applied as +/- along x
OFFSET = 500e-9       # m, defocus at which the fine measurement is made
# image shift direction for positive defocus and +x tilt (instrument geometry)
UX, UY = -0.0917, -0.9958
MIN_Q = 20.0


def _prep(q):
    n = q.shape[0]
    w = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    q = ndi.gaussian_filter(q / max(q.mean(), 1e-9), 1.5)
    q = q - ndi.gaussian_filter(q, 30)
    return np.fft.fft2((q - q.mean()) * w)


def _shift(a, b):
    n = a.shape[0]
    c = np.fft.ifft2(np.conj(_prep(a)) * _prep(b)).real
    iy, ix = np.unravel_index(np.argmax(c), c.shape)

    def sub(l, c0, r):
        den = l - 2 * c0 + r
        return 0.5 * (l - r) / den if den != 0 else 0.0

    dy = iy + sub(c[(iy - 1) % n, ix], c[iy, ix], c[(iy + 1) % n, ix])
    dx = ix + sub(c[iy, (ix - 1) % n], c[iy, ix], c[iy, (ix + 1) % n])
    dy = dy - n if dy > n / 2 else dy
    dx = dx - n if dx > n / 2 else dx
    return float(dx), float(dy), float(c.max() / max(c.std(), 1e-12))


def run(microscope, **params):
    m = microscope
    t0 = time.time()
    foc = m.optics.focusing.tem
    defl = m.optics.deflectors
    bt = defl.beam_tilt
    bx, by = bt.x, bt.y
    m.detectors.screen.retract()
    start = float(foc.defocus)

    def grab(exposure):
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exposure)
        return (np.asarray(im.data).astype(float),
                im.metadata.binary_result.pixel_size.x)

    def measure(exposure):
        """Return (defocus in m, valid)."""
        try:
            defl.beam_tilt = Point(bx - TILT, by)
            a, px = grab(exposure)
            defl.beam_tilt = Point(bx + TILT, by)
            b, px = grab(exposure)
        finally:
            defl.beam_tilt = Point(bx, by)
        dx, dy, q = _shift(a, b)
        along = dx * UX + dy * UY
        across = -dx * UY + dy * UX
        d = along * px / (2 * TILT)
        ok = (q >= MIN_Q and abs(across) < 1.5 + 0.1 * abs(along)
              and abs(d) < 5e-6)
        print("ctrl %.0f nm: dx %.2f dy %.2f q %.1f -> defocus %.0f nm ok=%s"
              % (foc.defocus * 1e9, dx, dy, q, d * 1e9, ok))
        return d, ok

    # Coarse: measure where we are; if unusable, try other defocus values.
    focus = None
    for k, step in enumerate((0.0, 1.0e-6, -1.0e-6, 2.0e-6, -2.0e-6)):
        if step != 0.0:
            foc.defocus = start + step
        here = start + step
        d, ok = measure(0.2 if k == 0 else 0.4)
        if ok:
            focus = here - d
            break
    if focus is None:
        foc.defocus = start
        print("no valid measurement")
        return {"success": False, "elapsed_s": time.time() - t0}

    # Fine: measure at a known small distance from the estimated focus.
    side = 1.0 if start >= focus else -1.0
    converged = False
    for k in range(4):
        here = focus + side * OFFSET
        foc.defocus = here
        d, ok = measure(0.2 if k == 0 else 0.4)
        if ok:
            new = here - d
            change = abs(new - focus)
            focus = new
            if change < 150e-9:
                converged = True
                break
        else:
            side = -side

    foc.defocus = focus
    el = time.time() - t0
    print("focus at ctrl %.0f nm, converged %s, %.1f s"
          % (focus * 1e9, converged, el))
    return {"success": converged, "focus_control_m": focus, "elapsed_s": el}
