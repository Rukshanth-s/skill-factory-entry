# KIND: skill
import time
import numpy as np
from scipy import ndimage as ndi
from scipy import fft as sfft
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {
    "name": "find_particles",
    "task": "find_particles",
    "instrument": "TEM",
    "description": "Maps 6 x 6 um around the start position with defocus pairs, reconstructs the phase, "
                   "and returns the centres of particles with the requested size and aspect ratio. "
                   "Large round particles are mapped at a higher magnification.",
    "parameters": {"size_nm": [10.0, 30.0], "aspect": [1.0, 1.6]},
}

# image axes (x right, y down) to stage axes; instrument geometry, measured in experiments
ANG = np.radians(83.77)
M = 0.9985 * np.array([[np.cos(ANG), np.sin(ANG)], [np.sin(ANG), -np.cos(ANG)]])
NPX = 1024         # camera frame size
MID = (NPX - 1) / 2
DF = 4.0           # half distance of the defocus pair, um
AIM = 400e3        # wanted counts in the bright fringes (camera clips near 516e3 at 1024)
LIMIT = 460e3      # above this a frame is treated as saturated


def phase_map(A, B, px, dz, L0=500.0):
    """Transport of intensity; A at negative, B at positive defocus, dz in nm."""
    A = A / np.median(A)
    B = B / np.median(B)
    D = (B - A) / np.maximum(0.5 * (A + B), 0.2)
    D = D - D.mean()
    n = D.shape[0]
    w = (2 - 2 * np.cos(np.pi * np.arange(n) / n)) / px ** 2
    q2 = w[:, None] + w[None, :]
    q0 = (2 * np.pi / L0) ** 2
    P = sfft.idctn(sfft.dctn(D, norm="ortho") * q2 / (q2 + q0) ** 2, norm="ortho") * 2513.0 / dz
    sm = ndi.gaussian_filter(P, 2)[::8, ::8]
    bg = ndi.gaussian_filter(ndi.percentile_filter(sm, 40, size=max(5, int(400 / (8 * px)))), 2)
    return P - ndi.zoom(bg, 8, order=1)[:n, :n]


def detect(P, px, sm):
    """Multi-level components; keeps the contour with the steepest edge. Rows: x, y (px), d (nm), aspect."""
    s = ndi.gaussian_filter(P, sm)
    med = np.median(s)
    s = s - med
    sig = 1.4826 * np.median(-s[s < 0])
    gy, gx = np.gradient(s)
    g = np.hypot(gx, gy)
    gm = np.median(g)
    top = np.percentile(s, 99.97)
    labs, rows = [], []
    t = 3.5 * sig
    cap = np.pi / 4 * (200.0 / px) ** 2
    while t < top and len(labs) < 16:
        k = len(labs)
        mask = s > t
        lab, n = ndi.label(mask)
        labs.append(lab)
        t *= 1.3
        if n == 0:
            continue
        yy, xx = np.nonzero(mask)
        l = lab[yy, xx]
        cnt = np.maximum(np.bincount(l, minlength=n + 1), 1).astype(float)
        mx = np.bincount(l, xx, n + 1) / cnt
        my = np.bincount(l, yy, n + 1) / cnt
        dx, dy = xx - mx[l], yy - my[l]
        cxx = np.bincount(l, dx * dx, n + 1) / cnt + 1 / 12
        cyy = np.bincount(l, dy * dy, n + 1) / cnt + 1 / 12
        cxy = np.bincount(l, dx * dy, n + 1) / cnt
        det = np.maximum(cxx * cyy - cxy ** 2, 1e-6)
        comp = 4 * np.pi * np.sqrt(det) / cnt
        tr = (cxx + cyy) / 2
        dd = np.sqrt(np.maximum(tr ** 2 - det, 0))
        asp = np.sqrt((tr + dd) / np.maximum(tr - dd, 1e-3))
        pad = np.pad(mask, 1)
        inner = mask & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        by, bx = np.nonzero(mask & ~inner)
        bl = lab[by, bx]
        E = np.bincount(bl, g[by, bx], n + 1) / np.maximum(np.bincount(bl, minlength=n + 1), 1)
        peak = np.zeros(n + 1)
        np.maximum.at(peak, l, s[yy, xx])
        rep = np.zeros(n + 1, int)
        rep[l[::-1]] = np.arange(len(l))[::-1]
        ok = (cnt >= 4) & (cnt <= cap) & (comp < 1.25) & (E > 2.2 * gm) & (peak > 5 * sig)
        ok[0] = False
        for i in np.nonzero(ok)[0]:
            rows.append((E[i] / comp[i] ** 3, k, i, yy[rep[i]], xx[rep[i]], cnt[i], mx[i], my[i], asp[i], E[i]))
    if not rows:
        return np.zeros((0, 4)), sig
    R = np.array(rows)
    R = R[np.argsort(-R[:, 0])]
    acc = np.zeros((len(R), R.shape[1]))
    na = 0
    reach = 250.0 / px
    for c in R:
        a = acc[:na]
        near = np.nonzero((np.abs(a[:, 6] - c[6]) < reach) & (np.abs(a[:, 7] - c[7]) < reach))[0]
        good, inside = True, 0.0
        for j in near:
            q = a[j]
            if q[1] <= c[1]:
                # the accepted one may contain this one; it already had the better edge
                if labs[int(q[1])][int(c[3]), int(c[4])] == int(q[2]):
                    good = False
                    break
            elif labs[int(c[1])][int(q[3]), int(q[4])] == int(c[2]):
                inside += q[5]
                if q[5] > 0.3 * c[5] or inside > 0.5 * c[5] or c[9] < 2.5 * gm:
                    good = False
                    break
        if good:
            acc[na] = c
            na += 1
    a = acc[:na]
    return np.c_[a[:, 6], a[:, 7], 2 * np.sqrt(a[:, 5] / np.pi) * px, a[:, 8]], sig


def feature(A):
    f = A / np.median(A)
    f = ndi.gaussian_filter(f, 1) - ndi.gaussian_filter(f, 12)
    f = np.clip(f, -0.15, 0.15).reshape(NPX // 2, 2, NPX // 2, 2).mean((1, 3))
    return f - f.mean()


class Canvas:
    """Registration mosaic (array in memory) in pixels binned by 2."""

    def __init__(self, px, nc):
        self.pb = 2 * px
        self.nc = nc
        self.im = np.zeros((nc, nc))
        self.ok = np.zeros((nc, nc))

    def corner(self, t):
        return np.array([t[1], t[0]]) / self.pb + self.nc / 2 - NPX / 4      # row, column

    def add(self, f, t):
        c = self.corner(t)
        i = np.round(c).astype(int)
        h = NPX // 2
        if i.min() < 0 or i.max() + h > self.nc:
            return
        g = ndi.shift(f, c - i, order=1, mode="nearest")
        sl = (slice(i[0], i[0] + h), slice(i[1], i[1] + h))
        new = self.ok[sl] == 0
        self.im[sl][new] = g[new]
        self.ok[sl] = 1

    def locate(self, f, guess, reach=900.0):
        """Real tile centre (nm, image axes) and a peak score."""
        sh = (self.nc, self.nc)
        F = sfft.rfft2(self.im) * np.conj(sfft.rfft2(f, s=sh))
        cc = sfft.irfft2(F, s=sh)
        O = sfft.rfft2(self.ok) * np.conj(sfft.rfft2(np.ones_like(f), s=sh))
        ov = sfft.irfft2(O, s=sh)
        q = cc / np.sqrt(np.maximum(ov, 0.05 * f.size))
        c = np.round(self.corner(guess)).astype(int)
        w = int(reach / self.pb)
        lo = np.maximum(c - w, 1)
        hi = np.minimum(c + w + 1, self.nc - NPX // 2 - 1)
        if np.any(hi <= lo):
            return np.array(guess, float), 0.0
        v = q[lo[0]:hi[0], lo[1]:hi[1]]
        j = np.array(np.unravel_index(v.argmax(), v.shape))
        z = (v[j[0], j[1]] - v.mean()) / v.std()
        p = (j + lo).astype(float)
        a, b = j + lo
        for ax, (m1, p1) in enumerate(((q[a - 1, b], q[a + 1, b]), (q[a, b - 1], q[a, b + 1]))):
            den = m1 - 2 * q[a, b] + p1
            if den < 0:
                p[ax] += np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5)
        r = (p - self.nc / 2 + NPX / 4) * self.pb
        return np.array([r[1], r[0]]), float(z)


def run(microscope, **params):
    t0 = time.time()
    m = microscope
    size = params.get("size_nm", SKILL["parameters"]["size_nm"])
    aspect = params.get("aspect", SKILL["parameters"]["aspect"])
    lo, hi = float(size[0]), float(size[1])
    needle = float(aspect[0]) >= 2.0
    fine = (not needle) and lo >= 35      # large cubes need finer sampling
    navg = 1 if (needle or fine) else 2
    foc = m.optics.focusing.tem
    stage = m.specimen.stage
    mag = m.optics.magnification
    p0 = stage.position
    c0 = np.array([p0.x, p0.y]) * 1e9
    f_start, c2_start, mag_start = foc.defocus, m.optics.intensity, mag.value
    state = {"e": 1.0, "f0": f_start, "bright": 0.0}

    if fine:
        step, redo_at, nc, sm, want_mag, c2 = 1600.0, 220.0, 1920, 0.7, 28500, 0.41
        # the first tile at the start position fixes the frame, then a 4 x 4 spiral
        grid = [(0, 0), (.5, .5), (-.5, .5), (-.5, -.5), (.5, -.5), (1.5, -.5), (1.5, .5), (1.5, 1.5), (.5, 1.5),
                (-.5, 1.5), (-1.5, 1.5), (-1.5, .5), (-1.5, -.5), (-1.5, -1.5), (-.5, -1.5), (.5, -1.5), (1.5, -1.5)]
    else:
        step, redo_at, nc, want_mag, c2 = 1980.0, 300.0, 1536, 20000, 0.39
        sm = 0.7 if lo < 15 else 0.9
        grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]

    m.detectors.screen.retract()
    mags = list(mag.available_values)
    mag.value = mags[int(np.argmin([abs(v.nominal - want_mag) for v in mags]))]
    m.optics.intensity = c2

    def grab(df):
        foc.defocus = state["f0"] + df * 1e-6
        while True:
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, NPX, state["e"])
            a = np.asarray(im.data).astype(float)
            b = float(np.percentile(a, 99.9))
            if b > LIMIT and state["e"] > 0.02:
                state["e"] *= 0.6
                continue
            state["bright"] = b
            return a, im.metadata.binary_result.pixel_size.x * 1e9

    def more(a, df):
        """Add further frames at the same defocus (the sum is normalised later)."""
        for _ in range(navg - 1):
            a = a + grab(df)[0]
        return a

    # exposure from a short frame, then focus from three frames
    A, px = grab(-DF)
    blocks = A.reshape(8, 128, 8, 128).mean((1, 3))
    even = blocks.min() / blocks.max()
    if even < 0.5:
        m.optics.intensity = 0.35
        A, px = grab(-DF)
    state["e"] = float(np.clip(state["e"] * AIM / max(state["bright"], 1.0), 0.02, 8.0))

    def rough(a):
        return ndi.laplace(ndi.gaussian_filter(a / np.median(a), 1))[8:-8, 8:-8].var()

    A, px = grab(-DF)
    Z, _ = grab(0.0)
    B, _ = grab(DF)
    l1, l2, l3 = rough(A), rough(Z), rough(B)
    curv = (l1 + l3 - 2 * l2) / (2 * DF ** 2)
    vert = -(l3 - l1) / (2 * DF) / (2 * curv) if curv > 0 else (DF if l3 < l1 else -DF)
    vert = float(np.clip(vert, -6, 6))
    if abs(vert) > 0.7:
        state["f0"] += vert * 1e-6
        A, px = grab(-DF)
        B, _ = grab(DF)
    A = more(A, -DF)
    B = more(B, DF)
    print("exp %.2f bright %.0f even %.2f focus %.2f um px %.3f" % (state["e"], state["bright"], even, vert, px))

    canvas = Canvas(px, nc)
    pos = np.zeros(2)          # real tile centre, nm in image axes from the start
    tiles, dets, log = [], [], []

    def move(target, gain):
        want = target - pos
        q = stage.position
        d = M @ want * gain * 1e-9
        stage.absolute_move(StagePosition(x=q.x + d[0], y=q.y + d[1]))
        return pos + 0.9 * want

    for i, gxy in enumerate(grid):
        if time.time() - t0 > 200:
            print("time guard, tiles done", len(tiles))
            break
        if i:
            target = np.array(gxy, float) * step
            guess = move(target, 1.12)
            A, _ = grab(-DF)
            f = feature(A)
            found, z = canvas.locate(f, guess)
            pos = found if z >= 6 else guess
            redo = ""
            if z >= 6 and np.abs(pos - target).max() > redo_at:
                guess = move(target, 1.1)
                A, _ = grab(-DF)
                f = feature(A)
                found, z = canvas.locate(f, guess)
                pos = found if z >= 6 else guess
                redo = "r"
            log.append("%d%s:%.0f,%.0f z%.0f" % (i, redo, pos[0] - target[0], pos[1] - target[1], z))
            if z < 6:
                continue
            A = more(A, -DF)
            B, _ = grab(DF)
            B = more(B, DF)
        else:
            f = feature(A)
        canvas.add(f, pos)
        d, sig = detect(phase_map(A, B, px, 2000.0 * DF), px, sm)
        g = (d[:, :2] - MID) * px + pos
        tiles.append(pos.copy())
        dets.append(np.c_[g, d[:, 2:], np.full(len(d), len(tiles) - 1)])
        if i == 0:
            print("sig %.3f det %d" % (sig, len(d)))
    print(" ".join(log))

    foc.defocus = f_start
    m.optics.intensity = c2_start
    mag.value = mag_start
    stage.absolute_move(StagePosition(x=p0.x, y=p0.y))

    # each place belongs to the tile whose centre is nearest; small margin, then remove doubles
    D = np.concatenate(dets)
    if len(D) == 0:
        print("nothing detected")
        return {"positions_nm": []}
    C = np.array(tiles)
    cheb = np.abs(D[:, None, :2] - C[None]).max(2)
    own = cheb[np.arange(len(D)), D[:, 4].astype(int)]
    D = D[own <= cheb.min(1) + 10]
    xy = D[:, :2] @ M.T + c0
    inside = np.abs(xy - c0).max(1) <= 3000
    D, xy = D[inside], xy[inside]
    nd = D[:, 3] >= 2.2

    # share of the requested area that the tiles really cover
    gx = np.linspace(-2990, 2990, 60)
    G = np.stack(np.meshgrid(gx, gx), -1).reshape(-1, 2) @ np.linalg.inv(M).T
    cover = (np.abs(G[:, None] - C[None]).max(2).min(1) < NPX / 2 * px).mean()
    print("cover %.3f all %d" % (cover, len(D)),
          " ".join("%d%s:%d" % (a, "N" if k else "R", int(((D[:, 2] >= a) & (D[:, 2] <= 3 * a) & (nd == k)).sum()))
                   for a in (10, 20, 40) for k in (False, True)))
    if len(D):
        print("round d hist 0-120 by 10:", np.histogram(D[~nd, 2], np.arange(0, 121, 10))[0].tolist())

    low = 0.90 if fine else 0.95
    sel = (D[:, 2] >= low * lo) & (D[:, 2] <= 1.05 * hi) & (nd == needle)
    D, xy = D[sel], xy[sel]
    keep = []
    for j in np.argsort(-D[:, 2]):
        if all(np.hypot(*(xy[j] - xy[k])) > max(6.0, 0.35 * D[k, 2]) for k in keep):
            keep.append(j)
    print("size", size, "aspect", aspect, "tiles", len(tiles), "returned", len(keep), "t %.0f" % (time.time() - t0))
    return {"positions_nm": [[float(xy[j, 0]), float(xy[j, 1])] for j in keep]}
