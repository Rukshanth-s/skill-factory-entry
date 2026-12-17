# KIND: experiment
# SEED: 1
import time
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point


def run(microscope, truth, **params):
    m = microscope
    t0 = time.time()
    ap = m.optics.aperture_mechanisms.C2

    def tr():
        try:
            return truth()["c2Aperture"]
        except Exception as e:
            return repr(e)

    def stats(label, exposure=0.05, size=512):
        t = time.time()
        im = m.acquisition.acquire_camera_image(CameraType.FLUCAM, size, exposure)
        d = np.asarray(im.data).astype(float)
        dt = time.time() - t
        px = None
        try:
            px = im.metadata.binary_result.pixel_size.x
        except Exception as e:
            px = repr(e)
        lo, hi = np.percentile(d, 1), np.percentile(d, 99.8)
        mask = d > lo + 0.5 * (hi - lo)
        yy, xx = np.nonzero(mask)
        h, w = d.shape
        edge = int(mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum())
        if len(xx):
            cx, cy = xx.mean() - w / 2, yy.mean() - h / 2
        else:
            cx = cy = float("nan")
        print("%s shape=%s px=%s min=%.0f p1=%.0f med=%.0f p99.8=%.0f max=%.0f c=(%.2f,%.2f) r=%.1f edge=%d dt=%.2f"
              % (label, d.shape, px, d.min(), lo, np.median(d), hi, d.max(), cx, cy,
                 np.sqrt(mask.sum() / np.pi), edge, dt))
        return d

    print("truth keys", list(truth().keys()))
    print("c2Aperture", tr())
    p0 = ap.position
    x0, y0 = p0.x, p0.y
    i0 = m.optics.intensity
    print("ap", x0, y0, "I", i0, "mag", m.optics.magnification.value,
          "spot", m.optics.spot_size_index)
    bs = m.optics.deflectors.beam_shift
    print("beam shift", bs.x, bs.y)

    m.detectors.screen.insert()
    for e in (0.01, 0.05, 0.2):
        stats("exp=%.2f I0" % e, e)

    for I in (0.440, 0.457, 0.465, 0.470, 0.474, 0.479, 0.484, 0.490, 0.500, 0.515):
        m.optics.intensity = I
        stats("I=%.3f" % I)

    for dx, dy in ((10e-6, 0), (0, 10e-6), (-10e-6, 0)):
        ap.position = Point(x0 + dx, y0 + dy)
        q = ap.position
        print("moved", dx, dy, "readback", q.x, q.y, "truth", tr())
        for I in (0.470, 0.474, 0.484, 0.490):
            m.optics.intensity = I
            stats("  I=%.3f" % I)

    ap.position = Point(x0, y0)
    m.optics.intensity = i0
    print("restored truth", tr(), "total s %.1f" % (time.time() - t0))
