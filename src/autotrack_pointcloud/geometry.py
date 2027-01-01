# SPDX-License-Identifier: GPL-3.0-or-later
"""Numerical helpers for AutoTrack Point Cloud (NumPy only, no bpy)."""

import math

import numpy as np


# ---------------------------------------------------------------------------
# Two-view geometry
# ---------------------------------------------------------------------------

def normalize_points(p):
    """Hartley normalisation. Returns the normalised points and the 3x3 transform."""
    c = p.mean(axis=0)
    d = np.sqrt(((p - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / d if np.isfinite(d) and d > 1e-12 else 1.0
    t = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
    return (p - c) * s, t


def _finite_pairs(p1, p2):
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    good = np.isfinite(p1).all(axis=1) & np.isfinite(p2).all(axis=1)
    return p1, p2, good


def _is_collinear(p):
    c = np.asarray(p, dtype=np.float64)
    c = c - c.mean(axis=0)
    if len(c) < 2:
        return True
    s = np.linalg.svd(c, compute_uv=False)
    return not (np.isfinite(s[0]) and s[0] > 1e-12 and s[1] > 1e-6 * s[0])


def eight_point(x1, x2):
    """Fundamental matrix from normalised correspondences.

    x1, x2: (..., n, 2) with n >= 8. Returns (..., 3, 3) rank-2 matrices such
    that x2^T F x1 = 0.
    """
    u1, v1 = x1[..., 0], x1[..., 1]
    u2, v2 = x2[..., 0], x2[..., 1]
    one = np.ones_like(u1)
    a = np.stack([u2 * u1, u2 * v1, u2, v2 * u1, v2 * v1, v2, u1, v1, one], axis=-1)
    full = a.shape[-2] < 9
    _, _, vt = np.linalg.svd(a, full_matrices=full)
    f = vt[..., -1, :].reshape(a.shape[:-2] + (3, 3))
    u, s, vt2 = np.linalg.svd(f)
    s[..., 2] = 0.0
    return (u * s[..., None, :]) @ vt2


def sampson_sq(f, x1h, x2h):
    """Squared Sampson distance. f: (..., 3, 3); x1h, x2h: (n, 3). Returns (..., n)."""
    fx1 = x1h @ np.swapaxes(f, -1, -2)
    ftx2 = x2h @ f
    num = (x2h * fx1).sum(axis=-1) ** 2
    den = fx1[..., 0] ** 2 + fx1[..., 1] ** 2 + ftx2[..., 0] ** 2 + ftx2[..., 1] ** 2
    return num / np.maximum(den, 1e-20)


def fundamental_ransac(p1, p2, thresh, iters=300, rng=None):
    """Robust fundamental matrix between two sets of pixel coordinates.

    Returns (F, distances, inlier_mask) or None when there is not enough data.
    `distances` are Sampson distances in pixels for every correspondence.
    """
    n = len(p1)
    if n < 12:
        return None
    rng = rng or np.random.default_rng(0)
    p1, p2, good = _finite_pairs(p1, p2)
    if int(good.sum()) < 12:
        return None
    p1g = p1[good]
    p2g = p2[good]
    if _is_collinear(p1g) or _is_collinear(p2g):
        return None
    ng = len(p1g)
    x1, t1 = normalize_points(p1g)
    x2, t2 = normalize_points(p2g)
    idx = np.argsort(rng.random((iters, ng)), axis=1)[:, :8]
    fn = eight_point(x1[idx], x2[idx])
    f = t2.T @ fn @ t1
    ones = np.ones((ng, 1))
    x1h = np.hstack([p1g, ones])
    x2h = np.hstack([p2g, ones])
    d2 = sampson_sq(f, x1h, x2h)
    inl = d2 < thresh * thresh
    best = int(inl.sum(axis=1).argmax())
    mask = inl[best]
    f_best = f[best]
    d2_best = d2[best]
    for _ in range(3):
        if mask.sum() < 9:
            break
        f_new = t2.T @ eight_point(x1[mask], x2[mask]) @ t1
        d2_new = sampson_sq(f_new, x1h, x2h)
        mask_new = d2_new < thresh * thresh
        if mask_new.sum() < mask.sum():
            break
        converged = bool((mask_new == mask).all())
        mask, f_best, d2_best = mask_new, f_new, d2_new
        if converged:
            break
    full_mask = np.zeros(n, dtype=bool)
    full_d2 = np.full(n, np.inf, dtype=np.float64)
    full_mask[good] = mask
    full_d2[good] = d2_best
    return f_best, np.sqrt(full_d2), full_mask


def epipolar_outliers(positions, width, thresh, rng=None, max_pairs=64, progress=None):
    """Find tracks that do not move like the static scene.

    positions: (tracks, frames, 2) pixel coordinates with NaN where a track
    has no marker. Pairs of frames are tested against a RANSAC fundamental
    matrix; a track that violates the epipolar constraint in most of the pairs
    it takes part in is reported.

    Returns a boolean mask over tracks.
    """
    rng = rng or np.random.default_rng(0)
    n_tracks, n_frames, _ = positions.shape
    valid = ~np.isnan(positions[..., 0])
    tested = np.zeros(n_tracks, dtype=np.int32)
    bad = np.zeros(n_tracks, dtype=np.int32)
    if n_tracks < 16 or n_frames < 3:
        return np.zeros(n_tracks, dtype=bool)

    stride = max(1, n_frames // max_pairs)
    min_disp = 0.012 * width
    gaps = (4, 8, 16, 32, 64)
    anchors = list(range(0, n_frames, stride))
    for count, a in enumerate(anchors):
        chosen = None
        for direction in (1, -1):
            for g in gaps:
                b = a + direction * g
                if b < 0 or b >= n_frames:
                    break
                common = valid[:, a] & valid[:, b]
                if common.sum() < 16:
                    break
                disp = np.median(np.linalg.norm(positions[common, b] - positions[common, a], axis=1))
                chosen = (b, common)
                if disp >= min_disp:
                    break
            if chosen is not None:
                break
        if chosen is None:
            continue
        b, common = chosen
        res = fundamental_ransac(positions[common, a], positions[common, b], thresh, rng=rng)
        if res is None:
            continue
        _, dist, mask = res
        if mask.mean() < 0.5:
            # No dominant rigid motion in this pair: do not trust it.
            continue
        sigma = 1.4826 * np.median(dist[mask]) if mask.any() else 0.0
        limit = max(thresh, 5.0 * sigma)
        outl = dist > limit
        ids = np.nonzero(common)[0]
        tested[ids] += 1
        bad[ids[outl]] += 1
        if progress is not None:
            progress((count + 1) / len(anchors))
    return (tested >= 2) & (bad > 0.5 * tested)


def homography_dlt(p1, p2):
    """Least squares homography p2 ~ H p1 (pixel coordinates)."""
    p1, p2, good = _finite_pairs(p1, p2)
    p1 = p1[good]
    p2 = p2[good]
    n = len(p1)
    if n < 4:
        return None
    x1, t1 = normalize_points(p1)
    x2, t2 = normalize_points(p2)
    a = np.zeros((2 * n, 9))
    a[0::2, 0:2] = x1
    a[0::2, 2] = 1.0
    a[0::2, 6:8] = -x2[:, 0:1] * x1
    a[0::2, 8] = -x2[:, 0]
    a[1::2, 3:5] = x1
    a[1::2, 5] = 1.0
    a[1::2, 6:8] = -x2[:, 1:2] * x1
    a[1::2, 8] = -x2[:, 1]
    _, _, vt = np.linalg.svd(a, full_matrices=False)
    hn = vt[-1].reshape(3, 3)
    return np.linalg.inv(t2) @ hn @ t1


def homography_error(h, p1, p2):
    """Transfer error (pixels) of p1 mapped through h against p2."""
    q = np.hstack([p1, np.ones((len(p1), 1))]) @ h.T
    w = q[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return np.linalg.norm(q[:, :2] / w - p2, axis=1)


def suggest_keyframes(positions, width, count=3, rng=None):
    """Suggest (a, b) frame index pairs with many common tracks and strong parallax.

    The parallax measure is the part of the motion a single homography cannot
    explain, so pure rotations and tiny baselines score low. Pairs in which
    many tracks break the epipolar geometry (moving objects, slipped tracks)
    are penalised heavily: the solver starts from a non-robust two view
    reconstruction of exactly these two frames.
    """
    rng = rng or np.random.default_rng(7)
    n_tracks, n_frames, _ = positions.shape
    valid = ~np.isnan(positions[..., 0])
    per_frame = valid.sum(axis=0)
    thresh = max(1.0, 2.5 * width / 1920.0)
    cands = []
    anchors = sorted({0, n_frames // 6, n_frames // 3, n_frames // 2})
    gaps = sorted({max(2, int(round(n_frames * k))) for k in (0.05, 0.1, 0.18, 0.3, 0.45, 0.65, 0.95)})
    for a in anchors:
        if per_frame[a] < 16:
            continue
        for g in gaps:
            b = a + g
            if b >= n_frames:
                break
            common = valid[:, a] & valid[:, b]
            c = int(common.sum())
            if c < max(16, 0.3 * min(per_frame[a], per_frame[b])):
                break
            p1 = positions[common, a].astype(np.float64)
            p2 = positions[common, b].astype(np.float64)
            try:
                h = homography_dlt(p1, p2)
                if h is None:
                    raise np.linalg.LinAlgError("degenerate homography")
                par = float(np.median(homography_error(h, p1, p2)))
            except np.linalg.LinAlgError:
                par = 0.0
            disp = float(np.median(np.linalg.norm(p2 - p1, axis=1)))
            score = (min(par, 0.05 * width) + 0.05 * min(disp, 0.25 * width)) * np.sqrt(c)
            res = fundamental_ransac(p1, p2, thresh, iters=200, rng=rng)
            if res is not None:
                score *= float(res[2].mean()) ** 4
            cands.append((score, a, b))
    cands.sort(reverse=True)
    out = []
    for _, a, b in cands:
        if all(abs(a - oa) + abs(b - ob) > max(2, n_frames // 20) for oa, ob in out):
            out.append((a, b))
        if len(out) >= count:
            break
    return out


# ---------------------------------------------------------------------------
# Plane / floor detection
# ---------------------------------------------------------------------------

def fit_plane_ransac(points, tolerance, iters=500, rng=None):
    """RANSAC plane fit with a per-point distance tolerance.

    Returns (normal, d, inlier_mask) with normal . x + d = 0, or None.
    """
    n = len(points)
    if n < 6:
        return None
    rng = rng or np.random.default_rng(0)
    idx = rng.integers(0, n, size=(iters, 3))
    a = points[idx[:, 0]]
    nrm = np.cross(points[idx[:, 1]] - a, points[idx[:, 2]] - a)
    length = np.linalg.norm(nrm, axis=1)
    good = length > 1e-12
    if not good.any():
        return None
    nrm[good] /= length[good, None]
    d = -(nrm * a).sum(axis=1)
    dist = np.abs(points @ nrm.T + d)
    inl = dist < tolerance[:, None]
    score = inl.sum(axis=0)
    score[~good] = -1
    k = int(score.argmax())
    mask = inl[:, k]
    normal, off = nrm[k], float(d[k])
    # Refine on the consensus set while tightening the tolerance to the actual
    # spread of the points on the plane. Points that merely lie close to the
    # plane (the lower part of objects standing on a floor) would otherwise
    # tilt it.
    limit = tolerance
    for _ in range(6):
        if mask.sum() < 3:
            break
        sel = points[mask]
        cen = sel.mean(axis=0)
        _, _, vt = np.linalg.svd(sel - cen, full_matrices=False)
        normal = vt[-1]
        off = -float(normal @ cen)
        resid = points @ normal + off
        center = float(np.median(resid[mask]))
        sigma = 1.4826 * float(np.median(np.abs(resid[mask] - center)))
        limit = np.minimum(tolerance, np.maximum(3.0 * sigma, 0.1 * tolerance))
        new_mask = np.abs(resid - center) < limit
        if new_mask.sum() < 3:
            break
        same = bool((new_mask == mask).all())
        mask = new_mask
        off -= center
        if same:
            break
    return normal, off, mask


# A level-held phone keeps the side of its frame horizontal. Hand roll measured on real footage is 1-2
# degrees RMS; well above that (or a frame turned by 90 degrees mid-shot) the assumption does not hold.
MAX_SIDE_ROLL = math.radians(5.0)
# The vertical is only observable if the side direction turns. This is the spread (second eigenvalue) of
# a uniform 30 degree pan, (1 - sin(a) / a) / 2, about three times the largest accepted roll energy.
MIN_SIDE_SPREAD = 0.5 * (1.0 - math.sin(math.radians(30.0)) / math.radians(30.0))
# The vertical may be at most this far from the mean camera up (cosine, about 70 degrees).
MIN_COS_UP = 0.35

# A table top or bed can hold more points than the floor under it. A plane lower than the best floor
# takes over if it is nearly parallel to it (measured on real footage: 2-3 degrees, doubled for noisy
# fits) and holds at least this share of its points (real floors: 0.37; weak glossy reflections: < 0.2).
MAX_FLOOR_TILT = math.radians(6.0)
MIN_LOWER_FLOOR_SHARE = 0.25
# A lower plane takes over only if it is this much farther below the cameras, so noise cannot sink the floor.
MIN_LOWER_FLOOR_DROP = 0.10


def level_vertical(cam_up, cam_fwd):
    """Scene vertical from the frame sides (forward x up) of a level-held camera.

    The vertical is the direction most nearly perpendicular to all sides. Returns
    (vertical, reliable); vertical is None when there are too few usable frames.
    """
    side = np.cross(np.asarray(cam_fwd, dtype=np.float64), np.asarray(cam_up, dtype=np.float64))
    length = np.linalg.norm(side, axis=1)
    good = np.isfinite(length) & (length > 1e-9)
    if good.sum() < 10:
        return None, False
    side = side[good] / length[good, None]
    values, vectors = np.linalg.eigh(side.T @ side / len(side))
    vertical = vectors[:, 0]
    mean_up = np.asarray(cam_up, dtype=np.float64)[good].mean(axis=0)
    agree = float(vertical @ mean_up) / max(float(np.linalg.norm(mean_up)), 1e-9)
    if agree < 0.0:
        vertical, agree = -vertical, -agree
    # values[0] is the mean squared sine of the roll left over.
    reliable = (values[0] <= math.sin(MAX_SIDE_ROLL) ** 2 and values[1] >= MIN_SIDE_SPREAD
                and agree > MIN_COS_UP)
    return vertical, bool(reliable)


def find_floor(points, cam_pos, cam_up, cam_fwd, rng=None, rel_tolerance=0.012):
    """Guess the floor plane of a reconstruction.

    Candidate planes are scored by how many points they hold and by how well
    their normal agrees with the average camera "up" direction. Top-down shots
    (cameras staring at one dominant plane) are accepted too.

    Returns a dict(normal, d, mask, fraction) with the normal pointing towards
    the cameras, or None.
    """
    n_orig = len(points)
    n = n_orig
    if n < 12 or len(cam_pos) == 0:
        return None
    valid = np.all(np.isfinite(points), axis=1)
    if not valid.all():
        idx_map = np.nonzero(valid)[0]
        points = points[idx_map]
    else:
        idx_map = None
    n = len(points)
    if n < 12 or len(cam_pos) == 0:
        return None
    rng = rng or np.random.default_rng(0)
    up = cam_up.mean(axis=0)
    up_len = np.linalg.norm(up)
    up = up / up_len if up_len > 1e-9 else np.array([0.0, 1.0, 0.0])
    center = cam_pos.mean(axis=0)
    depth = np.linalg.norm(points - center, axis=1)
    tol = np.maximum(rel_tolerance * np.minimum(depth, 10.0 * np.median(depth)), 1e-9)

    remaining = np.ones(n, dtype=bool)
    floors, top_down = [], None
    for _ in range(4):
        ids = np.nonzero(remaining)[0]
        if len(ids) < 12:
            break
        res = fit_plane_ransac(points[ids], tol[ids], rng=rng)
        if res is None:
            break
        normal, off, sub = res
        count = int(sub.sum())
        if count < max(8, 0.04 * n):
            break
        side = cam_pos @ normal + off
        if np.median(side) < 0.0:
            normal, off, side = -normal, -off, -side
        one_side = float((side > 0.0).mean()) > 0.95
        frac = count / n
        cos_up = float(normal @ up)
        look = float((cam_fwd @ -normal).mean())
        score, kind = 0.0, -1
        if one_side:
            if cos_up > 0.35:
                score, kind = frac * (0.25 + cos_up), 1
            elif look > 0.75 and frac > 0.5:
                score, kind = frac * 0.5, 0
        if score > 0.0:
            mask = np.zeros(n_orig, dtype=bool)
            if idx_map is not None:
                mask[idx_map[ids[sub]]] = True
            else:
                mask[ids[sub]] = True
            plane = {"normal": normal, "d": off, "mask": mask, "fraction": frac, "score": score,
                     "height": float(np.median(side))}
            if kind == 1:
                # Share of all points clearly beyond the plane (not between it and the cameras).
                plane["beyond"] = float(((points @ normal + off) < -3.0 * tol).mean())
                floors.append(plane)
            else:
                top_down = plane  # holds more than half of the points: there is at most one
        # Drop everything near this plane before looking for the next one.
        near = np.abs(points[ids] @ normal + off) < tol[ids]
        remaining[ids[near | sub]] = False
    # A plane facing the cameras' up direction is a floor; the best one wins. A dominant plane the cameras
    # stare at (top-down shots) wins over the floors that score lower, except a floor standing across it that
    # carries the scene: in a dense cloud a wall in front of level cameras can hold most of the points, while
    # from a drone looking down a roof or a facade facing the top of the frame cuts through the ground.
    candidates = floors
    if top_down is not None:
        floors = [f for f in floors if f["score"] > top_down["score"] or (
            abs(float(f["normal"] @ top_down["normal"])) < 0.5 and f["beyond"] <= max(0.05, 0.5 * f["fraction"]))]
    for plane in candidates:
        del plane["beyond"]
    if not floors:
        return top_down
    best = max(floors, key=lambda f: f["score"])
    lower = [f for f in candidates if f["height"] > (1.0 + MIN_LOWER_FLOOR_DROP) * best["height"]
             and float(f["normal"] @ best["normal"]) >= math.cos(MAX_FLOOR_TILT)
             and f["fraction"] >= MIN_LOWER_FLOOR_SHARE * best["fraction"]]
    return max(lower, key=lambda f: f["height"]) if lower else best


def orientation_matrix(z_axis, forward, origin, scale=1.0):
    """4x4 matrix mapping reconstruction space to an upright Z-up world.

    z_axis becomes +Z, the horizontal part of `forward` becomes +Y and
    `origin` lands on the world origin.
    """
    z = np.asarray(z_axis, dtype=np.float64)
    z = z / np.linalg.norm(z)
    f = np.asarray(forward, dtype=np.float64)
    y = f - z * float(f @ z)
    if np.linalg.norm(y) < 1e-6:
        helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        y = helper - z * float(helper @ z)
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    rot = np.stack([x, y, z])
    m = np.eye(4)
    m[:3, :3] = scale * rot
    m[:3, 3] = -scale * (rot @ np.asarray(origin, dtype=np.float64))
    return m


# ---------------------------------------------------------------------------
# Camera model and triangulation
# ---------------------------------------------------------------------------

class CameraModel:
    """Pinhole camera with the polynomial radial distortion model of Blender.

    Pixel coordinates have their origin in the bottom-left corner of the
    image, like tracking markers. Camera space follows Blender: the camera
    looks along -Z with +Y up.
    """

    def __init__(self, focal, center, k=(0.0, 0.0, 0.0), aspect=1.0):
        self.focal = float(focal)
        self.center = np.asarray(center, dtype=np.float64)
        self.k = tuple(float(v) for v in k)
        self.aspect = float(aspect)

    def _factor(self, r2):
        k1, k2, k3 = self.k
        return 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))

    def distort(self, xy):
        r2 = (xy * xy).sum(axis=-1, keepdims=True)
        return xy * self._factor(r2)

    def undistort(self, xy):
        if not any(self.k):
            return xy
        out = xy.copy()
        for _ in range(25):
            r2 = (out * out).sum(axis=-1, keepdims=True)
            out = xy / self._factor(r2)
        return out

    def pixel_to_normalized(self, px):
        """Pixels to undistorted normalised image coordinates."""
        xy = (np.asarray(px, dtype=np.float64) - self.center) / self.focal
        xy[..., 1] *= self.aspect
        return self.undistort(xy)

    def undistort_pixels(self, px):
        """Where the pixels would be if the lens had no distortion."""
        xy = self.pixel_to_normalized(px)
        xy[..., 1] /= self.aspect
        return xy * self.focal + self.center

    def rays(self, px):
        """Unit view directions in camera space for pixel positions."""
        xy = self.pixel_to_normalized(px)
        d = np.concatenate([xy, -np.ones(xy.shape[:-1] + (1,))], axis=-1)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def project(self, pc):
        """Camera space points (..., 3) to pixels (..., 2). Also returns the depth."""
        depth = -pc[..., 2]
        safe = np.where(np.abs(depth) < 1e-12, 1e-12, depth)
        xy = self.distort(pc[..., :2] / safe[..., None])
        xy[..., 1] /= self.aspect
        return xy * self.focal + self.center, depth


def reproject(points, cam_rot, cam_pos, model):
    """Project points (t, 3) into every camera. Returns pixels (t, f, 2) and depth (t, f).

    cam_rot: (f, 3, 3) camera-to-world rotations, cam_pos: (f, 3).
    """
    rel = points[:, None, :] - cam_pos[None, :, :]
    pc = np.einsum('fji,tfj->tfi', cam_rot, rel)
    return model.project(pc)


def triangulate_tracks(pixels, cam_rot, cam_pos, model, iters=3):
    """Triangulate many 2D tracks with known cameras.

    pixels: (t, f, 2) marker positions with NaN where a track has no marker;
    cam_rot: (f, 3, 3), cam_pos: (f, 3) for the same f frames.

    Returns a dict with
        points  (t, 3)  positions in the space of the cameras
        error   (t,)    mean reprojection error in pixels
        angle   (t,)    largest angle (degrees) under which the point is seen
        count   (t,)    number of observations
        ok      (t,)    False for points behind a camera or badly conditioned
    """
    n_tracks = pixels.shape[0]
    valid = ~np.isnan(pixels[..., 0])
    count = valid.sum(axis=1)
    safe_px = np.where(valid[..., None], pixels, 0.0).astype(np.float64)
    dirs_cam = model.rays(safe_px)
    dirs = np.einsum('fij,tfj->tfi', cam_rot, dirs_cam)
    origins = np.broadcast_to(cam_pos[None, :, :], dirs.shape)
    base = valid.astype(np.float64)
    weights = base.copy()
    eye = np.eye(3)
    points = np.zeros((n_tracks, 3))
    ok = count >= 2
    od = (origins * dirs).sum(axis=-1)
    for _ in range(max(1, iters)):
        total = weights.sum(axis=1)
        a = eye[None] * total[:, None, None] - np.einsum('tf,tfi,tfj->tij', weights, dirs, dirs)
        b = np.einsum('tf,tfi->ti', weights, origins) - np.einsum('tf,tf,tfi->ti', weights, od, dirs)
        det = np.linalg.det(a)
        good = det > 1e-12 * np.maximum(total, 1e-30) ** 3
        ok &= good
        a[~good] = eye
        points = np.linalg.solve(a, b[..., None])[..., 0]
        dist2 = ((points[:, None, :] - origins) ** 2).sum(axis=-1)
        weights = base / np.maximum(dist2, 1e-12)
        weights /= np.maximum(weights.max(axis=1, keepdims=True), 1e-30)

    proj, depth = reproject(points, cam_rot, cam_pos, model)
    err = np.linalg.norm(proj - safe_px, axis=-1)
    err = np.where(valid, err, 0.0)
    error = err.sum(axis=1) / np.maximum(count, 1)
    ok &= np.where(valid, depth > 0.0, True).all(axis=1)

    # Largest angle between two rays to the point ("double sweep" estimate).
    to_cam = origins - points[:, None, :]
    to_cam = to_cam / np.maximum(np.linalg.norm(to_cam, axis=-1, keepdims=True), 1e-12)
    rows = np.arange(n_tracks)
    first = np.argmax(valid, axis=1)
    cos = (to_cam * to_cam[rows, first][:, None, :]).sum(axis=-1)
    cos = np.where(valid, cos, 2.0)
    far = np.argmin(cos, axis=1)
    cos = (to_cam * to_cam[rows, far][:, None, :]).sum(axis=-1)
    cos = np.where(valid, cos, 2.0)
    angle = np.degrees(np.arccos(np.clip(cos.min(axis=1), -1.0, 1.0)))
    angle = np.where(count >= 2, angle, 0.0)
    return {"points": points, "error": error, "angle": angle, "count": count, "ok": ok}


# ---------------------------------------------------------------------------
# Corner detection
# ---------------------------------------------------------------------------

def _box_sum(a, radius):
    """Sum of every (2 radius + 1)^2 window of a 2D array, same shape (zero padded)."""
    h, w = a.shape
    integral = np.zeros((h + 1, w + 1), dtype=np.float64)
    np.cumsum(np.cumsum(a, axis=0, dtype=np.float64), axis=1, out=integral[1:, 1:])
    y0 = np.clip(np.arange(h) - radius, 0, h)
    y1 = np.clip(np.arange(h) + radius + 1, 0, h)
    x0 = np.clip(np.arange(w) - radius, 0, w)
    x1 = np.clip(np.arange(w) + radius + 1, 0, w)
    return (integral[y1][:, x1] - integral[y0][:, x1] - integral[y1][:, x0] + integral[y0][:, x0]).astype(np.float32)


def detect_corners(gray, spacing, margin, covered=None, strength=0.04):
    """Find well spread corner features in a grey image.

    gray: (h, w) float image, row 0 at the bottom (Blender order).
    spacing: wanted distance between features in pixels (one per grid cell).
    margin: no features closer than this to the image border.
    covered: (n, 2) pixel positions near which no feature is wanted.
    strength: a cell needs a corner at least this strong, relative to the
        strong corners of the image, otherwise it stays empty (sky, walls).

    Returns (m, 2) pixel positions (x, y), origin in the bottom-left corner.
    """
    gray = np.asarray(gray, dtype=np.float32)
    h, w = gray.shape
    cell = max(4, int(round(spacing)))
    if h < 3 * cell or w < 3 * cell:
        return np.zeros((0, 2), dtype=np.float32)
    smooth = _box_sum(gray, 1) / 9.0
    ix = np.zeros_like(smooth)
    iy = np.zeros_like(smooth)
    ix[:, 1:-1] = (smooth[:, 2:] - smooth[:, :-2]) * 0.5
    iy[1:-1, :] = (smooth[2:, :] - smooth[:-2, :]) * 0.5
    radius = 3
    ixx = _box_sum(ix * ix, radius)
    iyy = _box_sum(iy * iy, radius)
    ixy = _box_sum(ix * iy, radius)
    trace = ixx + iyy
    det = ixx * iyy - ixy * ixy
    # Smaller eigenvalue of the structure tensor (Shi-Tomasi corner measure).
    response = 0.5 * (trace - np.sqrt(np.maximum(trace * trace - 4.0 * det, 0.0)))
    border = max(int(margin), radius + 2)
    response[:border, :] = 0.0
    response[h - border:, :] = 0.0
    response[:, :border] = 0.0
    response[:, w - border:] = 0.0

    rows, cols = h // cell, w // cell
    blocks = response[:rows * cell, :cols * cell].reshape(rows, cell, cols, cell).transpose(0, 2, 1, 3)
    blocks = blocks.reshape(rows, cols, cell * cell)
    best = blocks.argmax(axis=2)
    value = np.take_along_axis(blocks, best[..., None], axis=2)[..., 0]
    ys = (np.arange(rows)[:, None] * cell + best // cell).astype(np.float32) + 0.5
    xs = (np.arange(cols)[None, :] * cell + best % cell).astype(np.float32) + 0.5

    positive = value[value > 0.0]
    if positive.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    keep = value >= strength * float(np.percentile(positive, 90.0))

    if covered is not None and len(covered):
        # Occupancy grid at a third of the spacing, grown by one cell: rejects
        # candidates within roughly half the spacing of a covered position.
        half = max(2, cell // 3)
        occ_rows, occ_cols = h // half + 2, w // half + 2
        occupied = np.zeros((occ_rows, occ_cols), dtype=bool)
        cov = np.asarray(covered, dtype=np.float32)
        cov = cov[~np.isnan(cov[:, 0])]
        cy = np.clip((cov[:, 1] // half).astype(np.int64), 0, occ_rows - 1)
        cx = np.clip((cov[:, 0] // half).astype(np.int64), 0, occ_cols - 1)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                occupied[np.clip(cy + dy, 0, occ_rows - 1), np.clip(cx + dx, 0, occ_cols - 1)] = True
        oy = np.clip((ys // half).astype(np.int64), 0, occ_rows - 1)
        ox = np.clip((xs // half).astype(np.int64), 0, occ_cols - 1)
        keep &= ~occupied[oy, ox]
    return np.stack([xs[keep], ys[keep]], axis=1)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def stab_intervals(first, last):
    """Pick a small set of frames so every [first, last] interval contains one.

    Returns (frames, assignment) where assignment[i] is the frame chosen for
    interval i. Classic greedy interval stabbing, biased away from track ends.
    """
    first = np.asarray(first, dtype=np.int64)
    last = np.asarray(last, dtype=np.int64)
    length = last - first
    inset = np.minimum(2, length // 4)
    lo = first + inset
    hi = last - inset
    order = np.argsort(hi, kind="stable")
    assignment = np.zeros(len(first), dtype=np.int64)
    frames = []
    current = None
    for i in order:
        if current is None or lo[i] > current:
            current = int(hi[i])
            frames.append(current)
        assignment[i] = current
    return frames, assignment


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0.0) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(np.float32)


def gradient(t, stops):
    """Piecewise linear colour ramp. t: (n,) in 0..1, stops: list of rgb tuples."""
    t = np.clip(np.asarray(t, dtype=np.float32), 0.0, 1.0)
    stops = np.asarray(stops, dtype=np.float32)
    x = t * (len(stops) - 1)
    i = np.minimum(x.astype(np.int32), len(stops) - 2)
    w = (x - i)[:, None]
    return stops[i] * (1.0 - w) + stops[i + 1] * w


ERROR_STOPS = [(0.15, 0.95, 0.3), (1.0, 0.9, 0.1), (1.0, 0.15, 0.1)]
HEIGHT_STOPS = [(0.19, 0.07, 0.55), (0.1, 0.5, 0.95), (0.1, 0.85, 0.6), (0.95, 0.9, 0.15), (0.95, 0.25, 0.1)]
