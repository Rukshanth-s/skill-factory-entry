# KIND: skill
import time
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition, Point

SKILL = {
    "name": "raster_count",
    "task": "raster_count",
    "instrument": "TEM",
    "description": "Count gold particles whose centre is inside a 2 x 2 um region. Spreads the beam, "
                   "finds focus, sets a defocus for contrast, walks to the region with image "
                   "registration and counts dark blobs.",
    "parameters": {
        "region_nm": {"type": "list", "description": "[x0, y0, x1, y1] in nm, start-image/stage frame"}
    },
}

# image offset (col, row) = R @ (specimen position - image centre position); R is its own inverse
ANG = np.deg2rad(83.8)
R = np.array([[np.cos(ANG), np.sin(ANG)], [np.sin(ANG), -np.cos(ANG)]])


def run(microscope, **params):
    m = microscope
    t0 = time.time()
    reg = [float(v) for v in params["region_nm"]]
    x0, x1 = sorted((reg[0], reg[2]))
    y0, y1 = sorted((reg[1], reg[3]))
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    corners = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])

    def pos():
        p = m.specimen.stage.position
        return np.array([p.x, p.y], float) * 1e9

    def grab(size, exp=0.2):
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
        return np.asarray(im.data).astype(float), im.metadata.binary_result.pixel_size.x * 1e9

    def flat(a):
        lg = np.log(np.maximum(a, 1))
        bg = ndi.zoom(ndi.median_filter(lg[::4, ::4], 15), 4, order=1)
        return lg - bg

    m.detectors.screen.retract()
    start = pos()

    # 1. spread the beam until it covers the field
    c2 = 0.40
    for _ in range(5):
        m.optics.intensity = c2
        a, px = grab(512)
        s = ndi.gaussian_filter(a, 3)
        k = s > 0.3 * np.percentile(s, 99.5)
        cover = k.mean()
        if cover > 0.99:
            break
        i, j = np.nonzero(k)
        b = m.optics.deflectors.beam_shift
        m.optics.deflectors.beam_shift = Point(b.x - (j.mean() - 256) * px * 1e-9,
                                               b.y + (i.mean() - 256) * px * 1e-9)
        c2 -= 0.012
    print("C2 %.3f cover %.3f" % (m.optics.intensity, cover))

    # 2. focus = minimum of fine contrast, from fast frames
    foc = m.optics.focusing.tem
    base = float(foc.defocus)
    met = {}

    def metric(um):
        if um not in met:
            foc.defocus = base + um * 1e-6
            lg = np.log(np.maximum(grab(512)[0], 1))
            g = ndi.gaussian_filter(lg, 0.7) - ndi.gaussian_filter(lg, 3)
            met[um] = float(np.var(g[8:-8, 8:-8]))
        return met[um]

    for um in (-12, -8, -4, 0, 4, 8, 12):
        metric(um)
    for _ in range(6):
        u = min(met, key=met.get)
        if u == min(met):
            metric(u - 4)
        elif u == max(met):
            metric(u + 4)
        else:
            break
    u = min(met, key=met.get)
    f0 = float(u)
    if u - 4 in met and u + 4 in met:
        l, c, r = met[u - 4], met[u], met[u + 4]
        den = l - 2 * c + r
        if den > 0:
            f0 += float(np.clip(2 * (l - r) / den, -2, 2))
    foc.defocus = base + (f0 - 7.5) * 1e-6
    print("focus um %.2f" % f0, "sd", [(q, round(1e3 * met[q] ** 0.5, 1)) for q in sorted(met)])

    # 3. walk to the region, registering every frame to the one before
    def register(h1, h2, pred, px):
        n = h1.shape[0]
        f = []
        for h in (h1, h2):
            g = np.clip(ndi.gaussian_filter(h, 1), -0.4, 0.4)
            f.append(np.fft.rfft2(g - g.mean(), (2 * n, 2 * n)))
        c = np.fft.irfft2(np.conj(f[0]) * f[1], (2 * n, 2 * n))
        c = np.fft.fftshift(c)
        w = int(700 / px)
        ci = int(np.clip(round(n + pred[1] / px), w, 2 * n - w - 1))
        cj = int(np.clip(round(n + pred[0] / px), w, 2 * n - w - 1))
        sub = c[ci - w:ci + w + 1, cj - w:cj + w + 1]
        i, j = np.unravel_index(sub.argmax(), sub.shape)
        q = (sub.max() - sub.mean()) / sub.std()
        return np.array([cj - w + j - n, ci - w + i - n], float) * px, q

    a, px = grab(1024)
    h = flat(a)
    n = h.shape[0]
    half = n * px / 2
    e = start.copy()           # true position of the image centre in the start frame
    covered = False
    for step in range(9):
        off = (corners - e) @ R.T
        covered = np.abs(off).max() < half - 12 * px
        if covered or step == 8:
            break
        d = centre - e
        dist = np.hypot(*d)
        if dist > 1600:
            d = d / np.ceil(dist / 1600)
        p1 = pos()
        tgt = (p1 + d) * 1e-9
        m.specimen.stage.absolute_move(StagePosition(x=float(tgt[0]), y=float(tgt[1])))
        p2 = pos()
        h2 = flat(grab(1024)[0])
        pred = -R @ (p2 - p1)
        sh, q = register(h, h2, pred, px)
        if q < 8:
            print("weak registration, using readout")
            sh = pred
        e = e - R.T @ sh
        h = h2
        print("move", (p2 - p1).round(0), "pred", pred.round(0), "meas", sh.round(0),
              "peak %.0f" % q, "err", (sh - pred).round(0))

    # 4. dark blobs
    g = ndi.gaussian_filter(h, 1.0)
    noise = 1.4826 * np.median(np.abs(g - np.median(g)))
    i, j = np.nonzero((g == ndi.minimum_filter(g, 5)) & (g < -4 * noise))
    val = -g[i, j] / noise
    hyy = ndi.gaussian_filter(h, 1.5, order=(2, 0))[i, j]
    hxx = ndi.gaussian_filter(h, 1.5, order=(0, 2))[i, j]
    hxy = ndi.gaussian_filter(h, 1.5, order=(1, 1))[i, j]
    mid = (hxx + hyy) / 2
    rad = np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    ratio = (mid - rad) / np.maximum(mid + rad, 1e-9)
    xy = (np.stack([j - n / 2, i - n / 2], 1) * px) @ R + e
    ins = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    blob = ratio > 0.2
    count = int((ins & blob & (val > 5)).sum())

    if not covered:
        gx, gy = np.meshgrid(np.linspace(x0, x1, 60), np.linspace(y0, y1, 60))
        o = (np.stack([gx.ravel(), gy.ravel()], 1) - e) @ R.T
        frac = float((np.abs(o).max(1) < half).mean())
        print("region only partly covered", round(frac, 3))
        if frac > 0.1:
            count = int(round(count / frac))

    print("noise %.4f" % noise, "thr: all/blob", [
        (t, int((ins & (val > t)).sum()), int((ins & blob & (val > t)).sum()))
        for t in (4, 5, 6, 8, 12)])
    if ins.any():
        print("ratio pct", np.percentile(ratio[ins], [2, 5, 10, 25, 50]).round(2),
              "contrast pct", (val[ins] * noise).round(3)[np.argsort(val[ins])][
                  [0, ins.sum() // 10, ins.sum() // 2]])
    print("count", count, "covered", bool(covered), "t %.1f" % (time.time() - t0))
    return {"count": count}
