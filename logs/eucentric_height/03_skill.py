# KIND: skill
import time
import numpy as np
from scipy import ndimage
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {
    "name": "eucentric_height",
    "task": "eucentric_height",
    "instrument": "TEM",
    "description": "Sets stage z to the eucentric height from the image shift caused by "
                   "small alpha tilts, measured by cross-correlation and iterated.",
    "parameters": {},
}

# image direction (row, col) of the shift for positive height error and positive tilt
U = np.array([0.11, -0.994])


def grab(m):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2)
    return np.asarray(im.data).astype(float), im.metadata.binary_result.pixel_size.x


def prep(a):
    a = ndimage.gaussian_filter(a, 1.0)
    s = ndimage.gaussian_filter(a, 20)
    lit = ndimage.median_filter(a[::4, ::4], 9)
    lit = np.kron(lit, np.ones((4, 4))) > 0.3 * np.percentile(lit, 90)
    core = ndimage.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1]
    w = np.clip((core - 25) / 40.0, 0, 1)
    if w.sum() < 100:
        return np.zeros_like(a)
    r = a / np.maximum(s, 1e-3 * s.max() + 1e-9) - 1
    mu = (r * w).sum() / w.sum()
    sd = np.sqrt((w * (r - mu) ** 2).sum() / w.sum()) + 1e-12
    return np.clip((r - mu) / sd, -4, 4) * w


def shift(a, b):
    pa, pb = prep(a), prep(b)
    n = a.shape[0]
    A = np.fft.fft2(pa, (2 * n, 2 * n))
    B = np.fft.fft2(pb, (2 * n, 2 * n))
    c = np.fft.ifft2(B * np.conj(A)).real
    c /= np.sqrt((pa ** 2).sum() * (pb ** 2).sum()) + 1e-12
    i, j = np.unravel_index(np.argmax(c), c.shape)
    q = float(c[i, j])
    ii = (np.arange(-12, 13) + i) % (2 * n)
    jj = (np.arange(-12, 13) + j) % (2 * n)
    c[np.ix_(ii, jj)] = -1
    di = i - 2 * n if i >= n else i
    dj = j - 2 * n if j >= n else j
    return np.array([di, dj], float), q, float(c.max())


def run(microscope, **params):
    m = microscope
    t0 = time.time()
    m.detectors.screen.retract()
    stage = m.specimen.stage
    focusing = m.optics.focusing.tem
    mags = list(m.optics.magnification.available_values)
    mag0 = m.optics.magnification.value
    c20 = m.optics.intensity
    df0 = focusing.defocus
    z0 = stage.position.z

    def tilt(deg):
        stage.absolute_move(StagePosition(a=float(np.deg2rad(deg))))
        return stage.position.a

    def measure(deg):
        """Height error in metres and whether the correlation is trustworthy."""
        a0 = tilt(0)
        ref, px = grab(m)
        a1 = tilt(deg)
        im, px = grab(m)
        d, q, q2 = shift(ref, im)
        d = d * px
        along = float(d @ U)
        perp = float(d[0] * U[1] - d[1] * U[0])
        err = along / (np.sin(a1) - np.sin(a0))
        ok = (q > 1.5 * max(q2, 0.0) and q > 0.03
              and abs(perp) < 0.15 * abs(along) + 8 * px
              and abs(err) < 25e-6)
        print("deg %.1f err %.2f um q %.2f q2 %.2f perp %.0f nm ok %s" %
              (deg, err * 1e6, q, q2, perp * 1e9, ok))
        return err, ok

    sign = 1.0
    last = None        # size of the error that the last z move should have removed
    fails = 0
    converged = False
    residual = None
    offsets = (-4e-6, 4e-6, -7e-6, 7e-6)
    try:
        m.optics.magnification.value = min(mags, key=lambda v: abs(v.nominal - 46000))
        m.optics.intensity = c20 - 0.027
        for _ in range(12):
            if time.time() - t0 > 150:
                break
            err, ok = measure(1.0 if last is None else 3.0)
            if not ok and last is not None:
                err, ok = measure(1.0)   # a large residual can leave the field at 3 deg
            if not ok:
                focusing.defocus = df0 + offsets[fails % len(offsets)]
                fails += 1
                if fails % 3 == 0:
                    p = stage.position
                    stage.absolute_move(StagePosition(x=p.x + 0.7e-6, y=p.y + 0.4e-6))
                continue
            residual = err
            if last is not None and abs(err) < 0.12e-6:
                converged = True
                break
            if last is not None and abs(last) > 2e-6 and 1.6 < err / last < 2.4:
                sign = -sign
                print("shift direction reversed")
            z = stage.position.z
            target = float(np.clip(z - sign * err, z0 - 22e-6, z0 + 22e-6))
            stage.absolute_move(StagePosition(z=target))
            print("z %.2f -> %.2f um" % (z * 1e6, stage.position.z * 1e6))
            # near the eucentric plane the start focus gives no contrast
            if last is None:
                focusing.defocus = df0 + offsets[0]
            last = err
    finally:
        tilt(0)
        if abs(stage.position.a) > np.deg2rad(0.02):
            tilt(0)
        focusing.defocus = df0
        m.optics.intensity = c20
        m.optics.magnification.value = mag0
    print("end z %.2f um tilt %.3f deg converged %s" %
          (stage.position.z * 1e6, np.rad2deg(stage.position.a), converged))
    return {"converged": converged,
            "last_measured_error_um": None if residual is None else residual * 1e6,
            "z_um": stage.position.z * 1e6}
