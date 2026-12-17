# KIND: skill
import time
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

SKILL = {
    "name": "center_c2_aperture",
    "task": "center_c2_aperture",
    "instrument": "TEM",
    "description": "Centres the C2 aperture by nulling the sideways walk of the beam on the "
                   "fluorescent screen between two C2 intensities, using a measured 2x2 response.",
    "parameters": {},
}

I_PRE, I_LO, I_HI = 0.450, 0.465, 0.497   # always approached from below (hysteresis)
STEP = 8e-6        # calibration shift of the aperture, m
TOL = 0.06e-6      # stop when the remaining correction is below this, m
MAX_TOTAL = 60e-6  # do not move further than this from the start, m


def run(microscope, **params):
    m = microscope
    t0 = time.time()
    ap = m.optics.aperture_mechanisms.C2
    i_start = m.optics.intensity
    p = ap.position
    start = np.array([p.x, p.y])

    def centroid():
        exposure = 0.05
        for _ in range(4):
            im = m.acquisition.acquire_camera_image(CameraType.FLUCAM, 512, exposure)
            d = np.asarray(im.data).astype(float)
            if np.percentile(d, 99.8) < 60000:
                break
            exposure /= 4.0
        lo, hi = np.percentile(d, 1), np.percentile(d, 99.8)
        mask = d > lo + 0.5 * (hi - lo)
        yy, xx = np.nonzero(mask)
        if len(xx) < 20:
            raise RuntimeError("beam not found on the screen")
        edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        if edge:
            print("warning: beam touches the frame edge")
        w = d[mask] - lo
        return np.array([(xx * w).sum(), (yy * w).sum()]) / w.sum()

    def walk():
        m.optics.intensity = I_PRE
        m.optics.intensity = I_LO
        a = centroid()
        m.optics.intensity = I_HI
        b = centroid()
        return b - a

    def move(q):
        ap.position = Point(float(q[0]), float(q[1]))
        r = ap.position
        return np.array([r.x, r.y])

    converged = False
    history = []
    m.detectors.screen.insert()
    try:
        w0 = walk()
        # Response matrix: walk (px) per metre of aperture movement
        px = move(start + np.array([STEP, 0.0]))
        wx = walk()
        py = move(start + np.array([0.0, STEP]))
        wy = walk()
        dP = np.column_stack([px - start, py - start])
        dW = np.column_stack([wx - w0, wy - w0])
        J = dW @ np.linalg.inv(dP)
        print("w0", np.round(w0, 2), "J px/um", np.round(J * 1e-6, 3).tolist())
        if np.linalg.cond(J) > 20:
            raise RuntimeError("aperture response is badly conditioned")
        Jinv = np.linalg.inv(J)

        pos = move(start - Jinv @ w0)
        for _ in range(4):
            w = walk()
            corr = -Jinv @ w
            history.append([float(c * 1e6) for c in corr])
            print("walk", np.round(w, 3), "correction um", np.round(corr * 1e6, 3))
            if np.linalg.norm(corr) < TOL:
                converged = True
                break
            target = pos + corr
            if np.linalg.norm(target - start) > MAX_TOTAL:
                raise RuntimeError("correction out of range")
            pos = move(target)
    except (RuntimeError, np.linalg.LinAlgError) as e:
        print("failed:", e)
        move(start)
    finally:
        m.optics.intensity = I_PRE
        m.optics.intensity = i_start
        m.detectors.screen.retract()

    q = ap.position
    print("moved um", round((q.x - start[0]) * 1e6, 3), round((q.y - start[1]) * 1e6, 3),
          "converged", converged, "time %.1f" % (time.time() - t0))
    return {"converged": converged, "x": q.x, "y": q.y, "corrections_um": history}
