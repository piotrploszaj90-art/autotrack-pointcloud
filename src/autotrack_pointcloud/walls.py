# SPDX-License-Identifier: GPL-3.0-or-later
"""Finding floor, ceiling and walls in a room point cloud (NumPy only, no bpy).

Large arrays are always processed component by component (no ``@``, ``np.dot``,
``np.linalg.svd`` or ``np.linalg.lstsq``) so that Blender's Python stays fast.
"""

import math

import numpy as np

MAX_TILT = 12.0  # degrees a floor or ceiling may lean (a solved scene is rarely exactly upright)
MAX_WALL_TILT = 15.0  # ...and a wall: depth seen from below or above bends it further
MAX_FLOOR_TILT = 20.0  # a little visible floor may come out bent further: it still is the floor, but is laid level
_COS_CLASS = math.cos(math.radians(25.0))  # horizontal: |n.up| > cos(25 deg): the tilt and noise of the normals
_SIN_CLASS = math.sin(math.radians(25.0))  # vertical:   |n.up| <= sin(25 deg)
_COS_NEAR = math.cos(math.radians(25.0))   # normals of the points of one surface against its plane
_COS_8 = math.cos(math.radians(8.0))
_GROW_STEPS = 12
_SNAP_SHARE = 0.97   # an exactly upright plane is used when it keeps this share of the points
_MAX_BINS = 100000
_COS_ALONG = math.cos(math.radians(12.0))  # walls this close to parallel...
_SIN_ALONG = math.sin(math.radians(12.0))  # ...or to a right angle share one direction
_SHARED = 0.3        # a wall with more of its points on a larger wall is that wall again
_FLOOR_SHARE = 0.02  # a floor mostly hidden by furniture still counts from this share on ...
_BELOW_FLOOR = 0.03  # ... and a surface with more of the scene below it is a table top
_WEAK_SHARE = 0.4      # a wall may hold this part of the usual minimum of points if it is...
_WEAK_WIDTH_H = 0.4    # ...this wide (share of scene height),
_WEAK_GRID = 6         # ...and of this many by this many cells of its rectangle
_WEAK_FILL = 0.85      # ...this share has points
_FRONT_GAP_H = 0.08     # front offset before wall as a share of scene height (for 2.5 m: 0.20 m)
_FRONT_DEPTH_H = 0.8    # a wall farther behind than this share of scene height is not a front's background
_FRONT_MARGIN_H = 0.06  # wall area margin as a share of scene height (for 2.5 m: 0.15 m)
_FRONT_MIN_TOL = 3.0    # dolna granica obu progow: kilka tolerancji, zeby grubosc szumu nie robila frontow
_FRONT_COVER = 0.60     # share of front points projecting onto the wall behind (front is on its background)
_BEHIND_FRONT = 0.10    # a smaller wall behind: at most this share of its points inside the front's outline


def _unit(v):
    v = np.asarray(v, dtype=np.float64).reshape(3)
    length = math.sqrt(float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
    if not math.isfinite(length) or length < 1e-12:
        return None
    return v / length


def _dot(a, b):
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def _cross(a, b):
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        dtype=np.float64,
    )


def _perpendicular_basis(up):
    """Two unit vectors e1, e2 perpendicular to up (right handed with up)."""
    ax = np.array([1.0, 0.0, 0.0])
    if abs(float(up[0])) > 0.9:
        ax = np.array([0.0, 1.0, 0.0])
    e1 = ax - up * _dot(ax, up)
    e1 = e1 / math.sqrt(float(_dot(e1, e1)))
    e2 = _cross(up, e1)
    e2 = e2 / math.sqrt(float(_dot(e2, e2)))
    return e1, e2


def _clusters(values, step, min_count):
    """Cluster 1D values with a histogram of bin width ``step``.

    Returns a list of (center, count) sorted by center.
    """
    if values.size == 0 or step <= 0.0:
        return []
    lo = float(values.min())
    step = max(step, (float(values.max()) - lo) / _MAX_BINS)
    idx = np.floor((values - lo) / step).astype(np.int64)
    idx = np.maximum(idx, 0)
    counts = np.bincount(idx).astype(np.float64)
    k = counts.size
    if k == 0:
        return []
    smooth = counts.copy()
    if k > 1:
        smooth[1:] += counts[:-1]
        smooth[:-1] += counts[1:]
    peaks = []
    for i in range(k):
        c = float(smooth[i])
        if c < min_count:
            continue
        left = float(smooth[i - 1]) if i > 0 else -1.0
        right = float(smooth[i + 1]) if i + 1 < k else -1.0
        if c >= left and c > right:
            peaks.append((c, i))
    peaks.sort(key=lambda item: item[0], reverse=True)

    clusters = []
    for _, i in peaks:
        # Start from everything the peak counted: a flat surface fills one bin, and
        # its peak may be the empty bin beside it.
        center = lo + (i + 0.5) * step
        center = float(np.median(values[np.abs(values - center) <= 1.51 * step]))
        for _ in range(2):
            mask = np.abs(values - center) <= step
            if not mask.any():
                break
            center = float(np.median(values[mask]))
        if any(abs(center - c0) < 1.5 * step for c0, _ in clusters):
            continue
        mask = np.abs(values - center) <= step
        count = int(mask.sum())
        if count < min_count:
            continue
        clusters.append((center, count))
    clusters.sort(key=lambda item: item[0])
    return clusters


def _fit_plane(px, py, pz):
    """Covariance plane fit. Returns (normal, d, mean) or None."""
    n = px.size
    if n < 3:
        return None
    mx = float(px.mean())
    my = float(py.mean())
    mz = float(pz.mean())
    cx = px - mx
    cy = py - my
    cz = pz - mz
    sxx = float((cx * cx).sum())
    syy = float((cy * cy).sum())
    szz = float((cz * cz).sum())
    sxy = float((cx * cy).sum())
    sxz = float((cx * cz).sum())
    syz = float((cy * cz).sum())
    cov = np.array(
        [[sxx, sxy, sxz], [sxy, syy, syz], [sxz, syz, szz]], dtype=np.float64
    )
    try:
        values, vectors = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return None
    normal = vectors[:, int(np.argmin(values))]
    normal = _unit(normal)
    if normal is None:
        return None
    mean = np.array([mx, my, mz], dtype=np.float64)
    d = -_dot(normal, mean)
    return normal, d, mean


class _Cloud:
    """Points and unit normals by component."""

    def __init__(self, p, n):
        self.p = p
        self.n = n
        self.size = p[0].size

    def distance(self, idx, normal, d):
        x, y, z = self.p
        return x[idx] * normal[0] + y[idx] * normal[1] + z[idx] * normal[2] + d

    def facing(self, idx, normal):
        x, y, z = self.n
        return x[idx] * normal[0] + y[idx] * normal[1] + z[idx] * normal[2]

    def fit(self, idx):
        return _fit_plane(self.p[0][idx], self.p[1][idx], self.p[2][idx])

    def on_plane(self, idx, normal, d, tol):
        idx = idx[np.abs(self.distance(idx, normal, d)) <= tol]
        return idx[np.abs(self.facing(idx, normal)) >= _COS_NEAR]


def _grow(cloud, idx, normal, d, tol):
    """Fit a plane to its own points among ``idx``, again and again while it finds more of them.

    A leaning surface first gives only the strip where it crosses the start
    plane; each fit turns the plane towards the surface. Returns a dict or None.
    """
    best = None
    for _ in range(_GROW_STEPS):
        inliers = cloud.on_plane(idx, normal, d, tol)
        # The fitted plane replaces the start plane also when both hold the same points.
        if inliers.size < 3 or (best is not None and inliers.size < 0.998 * best["inliers"].size):
            break
        done = best is not None and inliers.size <= 1.002 * best["inliers"].size
        best = {"normal": normal, "d": d, "inliers": inliers}
        fitted = None if done else cloud.fit(inliers)
        if fitted is None:
            break
        sign = 1.0 if _dot(fitted[0], normal) >= 0.0 else -1.0
        normal, d = sign * fitted[0], sign * fitted[1]
    return best


def _is_flat_area(cloud, idx, tol):
    """False for points along one line, which fit any plane through it."""
    x, y, z = (c[idx] for c in cloud.p)
    x, y, z = x - x.mean(), y - y.mean(), z - z.mean()
    xy, xz, yz = float((x * y).mean()), float((x * z).mean()), float((y * z).mean())
    cov = np.array([[float((x * x).mean()), xy, xz], [xy, float((y * y).mean()), yz], [xz, yz, float((z * z).mean())]])
    return math.sqrt(max(0.0, float(np.linalg.eigvalsh(cov)[1]))) > tol


def _snap(cloud, idx, surface, exact, tol):
    """The surface with the normal ``exact`` where that keeps its points, else as fitted."""
    if exact is None:
        return surface
    inliers = surface["inliers"]
    if _dot(exact, surface["normal"]) < 0.0:
        exact = -exact
    d = -float(np.median(cloud.distance(inliers, exact, 0.0)))
    kept = cloud.on_plane(idx, exact, d, tol)
    if kept.size < _SNAP_SHARE * inliers.size:
        return surface
    return {"normal": exact, "d": d, "inliers": kept}


def _same_surface(cloud, a, b, tol):
    """Whether two planes are one surface: nearly parallel and close where their points are."""
    if abs(_dot(a["normal"], b["normal"])) <= _COS_8:
        return False
    ab = float(np.median(np.abs(cloud.distance(b["inliers"], a["normal"], a["d"]))))
    ba = float(np.median(np.abs(cloud.distance(a["inliers"], b["normal"], b["d"]))))
    return min(ab, ba) < 3.0 * tol and max(ab, ba) < 6.0 * tol


def _merge(cloud, idx, surfaces, tol):
    """One surface for each group of planes found on the same surface, largest first."""
    out = []
    for surface in sorted(surfaces, key=lambda s: s["inliers"].size, reverse=True):
        for k, other in enumerate(out):
            if not _same_surface(cloud, other, surface, tol):
                continue
            fitted = cloud.fit(np.union1d(other["inliers"], surface["inliers"]))
            if fitted is not None:
                joined = _grow(cloud, idx, fitted[0], fitted[1], tol)
                if joined is not None and joined["inliers"].size > other["inliers"].size:
                    out[k] = joined
            break
        else:
            out.append(surface)
    return out


def _horizontal_surfaces(cloud, idx, up, tol, min_count):
    """Floors, table tops and ceilings: planes within MAX_TILT of horizontal, with their
    height ``h`` on the vertical line through the middle of the scene. Planes that lean
    up to MAX_FLOOR_TILT are returned level (``level``), through the middle of their points."""
    if idx.size == 0:
        return []
    facing = cloud.facing(idx, up)
    sign = np.where(facing < 0.0, -1.0, 1.0)
    lean = _unit([float(np.median(c[idx] * sign)) for c in cloud.n])
    found = []
    for start in (up, lean):
        if start is None:
            continue
        for center, _ in _clusters(cloud.distance(idx, start, 0.0), tol, 0.5 * min_count):
            surface = _grow(cloud, idx, start, -center, tol)
            if surface is not None and surface["inliers"].size >= 0.5 * min_count:
                found.append(surface)
    middle = np.array([float(np.median(c)) for c in cloud.p])
    out = []
    for surface in _merge(cloud, idx, found, tol):
        if _dot(surface["normal"], up) < 0.0:
            surface["normal"], surface["d"] = -surface["normal"], -surface["d"]
        fitted = surface["normal"]
        surface = dict(_snap(cloud, idx, surface, up, tol), fitted=fitted, level=False)
        rise = _dot(surface["normal"], up)
        if surface["inliers"].size < min_count or rise < math.cos(math.radians(MAX_FLOOR_TILT)):
            continue
        if rise < math.cos(math.radians(MAX_TILT)):
            level = -float(np.median(cloud.distance(surface["inliers"], up, 0.0)))
            surface.update(normal=up, d=level, level=True, leaning_d=surface["d"])
            rise = 1.0
        if not _is_flat_area(cloud, surface["inliers"], tol):
            continue
        surface["h"] = _dot(middle, up) - (_dot(surface["normal"], middle) + surface["d"]) / rise
        out.append(surface)
    out.sort(key=lambda s: s["h"])
    return out


def _wall_directions(angles, min_count, max_dirs):
    """Main directions (degrees, 0-180) of the normals of the vertical points."""
    bins = np.clip(np.floor(angles / 2.0).astype(np.int64), 0, 89)
    counts = np.bincount(bins, minlength=90).astype(np.float64)
    smooth = counts + np.roll(counts, 1) + np.roll(counts, -1)
    peaks = []
    for i in range(90):
        c = float(smooth[i])
        if c >= min_count and c >= float(smooth[i - 1]) and c > float(smooth[(i + 1) % 90]):
            peaks.append((c, (i + 0.5) * 2.0))
    peaks.sort(key=lambda item: item[0], reverse=True)
    chosen = []
    for _, theta in peaks:
        if all(min(abs(theta - t), 180.0 - abs(theta - t)) >= 10.0 for t in chosen):
            chosen.append(theta)
            if len(chosen) >= max_dirs:
                break
    return chosen


def _is_covered(cloud, surface, heights, up, min_width):
    """Wide enough, and points all over its rectangle, not only in a few places."""
    idx = surface["inliers"]
    along = _unit(_cross(up, surface["normal"]))
    if along is None:
        return False
    a = cloud.distance(idx, along, 0.0)
    h = heights[idx]
    box = [tuple(np.percentile(c, [2.0, 98.0])) for c in (a, h)]
    if box[0][1] - box[0][0] < min_width or box[1][1] <= box[1][0]:
        return False
    cells = np.histogram2d(a, h, bins=_WEAK_GRID, range=box)[0]
    return float((cells > 0).mean()) >= _WEAK_FILL


def _wall_surfaces(cloud, idx, up, tol, min_count, max_walls):
    """Planes within MAX_WALL_TILT of vertical. The lean of a wall is measured, not taken as zero."""
    e1, e2 = _perpendicular_basis(up)
    angles = np.degrees(np.arctan2(cloud.facing(idx, e2), cloud.facing(idx, e1))) % 180.0
    found = []
    for theta in _wall_directions(angles, max(3.0, 0.25 * min_count), max(2 * max_walls, 8)):
        diff = np.abs(angles - theta)
        band = idx[np.minimum(diff, 180.0 - diff) <= 10.0]
        if band.size < 3:
            continue
        level = math.cos(math.radians(theta)) * e1 + math.sin(math.radians(theta)) * e2
        sign = np.where(cloud.facing(band, level) < 0.0, -1.0, 1.0)
        start = _unit(level + up * float(np.median(cloud.facing(band, up) * sign)))
        for center, _ in _clusters(cloud.distance(band, start, 0.0), tol, max(3.0, 0.5 * min_count)):
            surface = _grow(cloud, idx, start, -center, tol)
            if surface is not None and surface["inliers"].size >= 0.5 * min_count:
                found.append(surface)
    out = []
    for surface in _merge(cloud, idx, found, tol):
        normal = surface["normal"]
        surface = dict(_snap(cloud, idx, surface, _unit(normal - up * _dot(normal, up)), tol), fitted=normal)
        if surface["inliers"].size < min_count or not _is_flat_area(cloud, surface["inliers"], tol):
            continue
        if abs(_dot(surface["normal"], up)) <= math.sin(math.radians(MAX_WALL_TILT)):
            out.append(surface)
    return out


def _corners(points_idx, px, py, pz, normal, d, u, v):
    """Rectangle corners from 2nd and 98th percentiles of surface points."""
    xs = px[points_idx]
    ys = py[points_idx]
    zs = pz[points_idx]
    pu = xs * u[0] + ys * u[1] + zs * u[2]
    pv = xs * v[0] + ys * v[1] + zs * v[2]
    u_lo, u_hi = np.percentile(pu, [2.0, 98.0])
    v_lo, v_hi = np.percentile(pv, [2.0, 98.0])
    origin = -d * normal
    c1 = origin + u_lo * u + v_lo * v
    c2 = origin + u_hi * u + v_lo * v
    c3 = origin + u_hi * u + v_hi * v
    c4 = origin + u_lo * u + v_hi * v
    return np.stack([c1, c2, c3, c4], axis=0)


def _front_cover(cloud, front, back, margin):
    """Fraction of front points whose projection in the ``back`` plane fits
    within its area (percentiles 1-99 + margin). Front and wall are parallel,
    so shift along the normal does not change coordinates in the plane."""
    n = back["normal"]
    ref = np.array([0.0, 0.0, 1.0]) if abs(float(n[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = _unit(_cross(n, ref))
    v = _unit(_cross(n, u))
    x, y, z = cloud.p

    def uv(idx):
        return (x[idx] * u[0] + y[idx] * u[1] + z[idx] * u[2],
                x[idx] * v[0] + y[idx] * v[1] + z[idx] * v[2])

    fu, fv = uv(front["inliers"])
    bu, bv = uv(back["inliers"])
    if fu.size == 0 or bu.size == 0:
        return 0.0
    u0, u1 = np.percentile(bu, [1.0, 99.0])
    v0, v1 = np.percentile(bv, [1.0, 99.0])
    inside = ((fu >= u0 - margin) & (fu <= u1 + margin)
              & (fv >= v0 - margin) & (fv <= v1 + margin))
    return float(inside.mean())


def _mark_fronts(walls, cloud, scene_h, tol):
    """Marks kind="front" for vertical planes that are cabinet/door fronts:
    parallel (matching normal after orienting towards interior) to a wall,
    clearly before it (but no farther than _FRONT_DEPTH_H: the far side of a
    U-shaped room is no background) and largely on its background. A wall with fewer points
    (a furniture front is often the denser one) counts only if it is hardly seen
    inside the front's outline: through a doorway it is seen inside.
    Everything uncertain remains wall.
    Changes only the flag on the plane dictionary, does not remove or shift anything.

    Distance and margin thresholds are relative to scene height (film scale not
    always metric), with a lower limit of a few fit tolerances."""
    gap = max(_FRONT_GAP_H * scene_h, _FRONT_MIN_TOL * tol)
    margin = max(_FRONT_MARGIN_H * scene_h, _FRONT_MIN_TOL * tol)
    x, y, z = cloud.p
    for front in walls:
        nf = front["normal"]
        for back in walls:
            if back is front:
                continue
            nb = back["normal"]
            # Matching orientation (same side of interior): rejects opposite
            # corridor walls (opposite normals) and perpendicular walls.
            if _dot(nf, nb) < _COS_CLASS:
                continue
            # Signed distance of larger wall points to the front plane.
            # Negative median: wall lies behind front, front is closer to interior.
            signed = (x[back["inliers"]] * nf[0]
                      + y[back["inliers"]] * nf[1]
                      + z[back["inliers"]] * nf[2] + front["d"])
            offset = float(np.median(signed))
            if offset >= -gap or offset < -_FRONT_DEPTH_H * scene_h:
                continue
            if _front_cover(cloud, front, back, margin) < _FRONT_COVER:
                continue
            # A negative margin shrinks the front's outline.
            if (back["inliers"].size <= front["inliers"].size
                    and _front_cover(cloud, back, front, -margin) > _BEHIND_FRONT):
                continue
            front["front"] = True
            break


def find_surfaces(points, normals, up=(0, 0, 1), tolerance=None, min_share=0.02, max_walls=12):
    """Find floor, ceiling and walls as simple rectangles in a 3D point cloud.

    Returns a list of dicts: floor first, then ceiling, then walls from largest:
    {"kind", "normal", "d", "corners", "share"} with normal . x + d = 0.

    "fitted" is the normal its points give, before it was set upright or level.

    Surfaces lean as their points do, up to MAX_TILT; they are exactly
    horizontal or vertical when that loses (almost) no points.
    """
    p = np.asarray(points, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or n.ndim != 2 or n.shape[1] != 3:
        return []
    if p.shape[0] == 0 or n.shape[0] == 0:
        return []
    count = min(p.shape[0], n.shape[0])
    p = p[:count]
    n = n[:count]

    up_vec = _unit(up)
    if up_vec is None:
        return []

    px_raw = p[:, 0]
    py_raw = p[:, 1]
    pz_raw = p[:, 2]
    nx_raw = n[:, 0]
    ny_raw = n[:, 1]
    nz_raw = n[:, 2]

    good_p = np.isfinite(px_raw) & np.isfinite(py_raw) & np.isfinite(pz_raw)
    good_n = np.isfinite(nx_raw) & np.isfinite(ny_raw) & np.isfinite(nz_raw)
    lengths = np.sqrt(nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw)
    good = good_p & good_n & np.isfinite(lengths) & (lengths > 1e-8)
    total = int(good.sum())
    if total < 100:
        return []
    px = px_raw[good].copy()
    py = py_raw[good].copy()
    pz = pz_raw[good].copy()
    nx = nx_raw[good] / lengths[good]
    ny = ny_raw[good] / lengths[good]
    nz = nz_raw[good] / lengths[good]
    del p, n, good_p, good_n, lengths

    ranges = [tuple(np.percentile(c, [2.0, 98.0])) for c in (px, py, pz)]
    diagonal = math.sqrt(sum(float(hi - lo) ** 2 for lo, hi in ranges))
    if tolerance is None:
        tol = 0.01 * diagonal
    else:
        try:
            tol = float(tolerance)
        except (TypeError, ValueError):
            return []
    if not math.isfinite(tol) or tol <= 0.0:
        return []

    # A few points far away (a wrong depth) would only stretch the search.
    reach = max(3.0 * diagonal, 10.0 * tol)
    near = np.ones(total, dtype=bool)
    for values, (lo, hi) in zip((px, py, pz), ranges):
        near &= (values >= lo - reach) & (values <= hi + reach)
    if not near.all():
        px, py, pz, nx, ny, nz = (c[near] for c in (px, py, pz, nx, ny, nz))
        total = px.size
        if total < 100:
            return []

    N = float(total)
    cloud = _Cloud((px, py, pz), (nx, ny, nz))
    everything = np.arange(total)
    heights = cloud.distance(everything, up_vec, 0.0)
    h2, h98 = np.percentile(heights, [2.0, 98.0])
    scene_h = float(h98 - h2)
    upright = np.abs(cloud.facing(everything, up_vec))
    min_count = max(3.0, min_share * N)

    # --- Floor and ceiling -------------------------------------------------
    floor_info = ceiling_info = None
    levels = _horizontal_surfaces(cloud, np.nonzero(upright > _COS_CLASS)[0], up_vec, tol,
                                  min(min_count, max(3.0, _FLOOR_SHARE * N)))
    if levels:
        low = levels[0]
        top = levels[-1]  # a ceiling is found by its own lean, so a levelled plane is none
        only_one = len(levels) == 1

        def _normal_mostly(points_idx, direction, share=0.8):
            if points_idx.size == 0:
                return False
            dots = cloud.facing(points_idx, direction)
            return float((dots > 0.0).sum()) >= share * points_idx.size

        # One level: point normals decide if it is ceiling or floor.
        # Doubt (< 80%) leaves previous behavior (try floor first).
        treat_as_floor = True
        clearly_ceiling = False
        if only_one:
            if _normal_mostly(low["inliers"], -up_vec):
                treat_as_floor = False
                clearly_ceiling = True
            elif _normal_mostly(low["inliers"], up_vec):
                treat_as_floor = True
            # mieszane: treat_as_floor zostaje True (dawne zachowanie)

        if treat_as_floor:
            below = int((cloud.distance(everything, low["normal"], low["d"]) < -3.0 * tol).sum())
            if low["level"]:  # in a room that leans as a whole its corners lie below the level plane
                below = min(below, int((cloud.distance(everything, low["fitted"], low["leaning_d"]) < -3.0 * tol).sum()))
            floor_info = low if below <= _BELOW_FLOOR * N else None

        above = int((cloud.distance(everything, top["normal"], top["d"]) > tol).sum())
        # Without floor, ceiling height is related to the bottom edge of cloud (h2): table
        # top falls off due to "above" and lack of required height above that edge.
        base_h = floor_info["h"] if floor_info is not None else h2
        ceiling_ok = (not top["level"] and top["inliers"].size >= min_count and above < 0.02 * N
                      and not (only_one and floor_info is not None))
        if ceiling_ok:
            high_enough = top["h"] - base_h >= max(0.4 * scene_h, 0.5 * tol)
            # Only ceiling (normals downwards): no other geometry, so check only direction and "above".
            if high_enough or clearly_ceiling:
                ceiling_info = dict(top, normal=-top["normal"], d=-top["d"])

    # --- Walls -------------------------------------------------------------
    walls = []
    v_idx = np.nonzero(upright <= _SIN_CLASS)[0]
    if v_idx.size >= 3 and max_walls > 0:
        middle = [float(np.median(c)) for c in cloud.p]
        weak_count = max(3.0, _WEAK_SHARE * min_count)
        candidates = _wall_surfaces(cloud, v_idx, up_vec, tol, weak_count, max_walls)
        # A weak wall must also run along, or at a right angle to, a wall with enough points.
        strong = [_unit(_cross(up_vec, w["normal"])) for w in candidates if w["inliers"].size >= min_count]
        for wall in candidates:
            w2, w98 = np.percentile(heights[wall["inliers"]], [2.0, 98.0])
            if float(w98 - w2) < 0.4 * scene_h:
                continue
            if wall["inliers"].size < min_count:
                own = _unit(_cross(up_vec, wall["normal"]))
                turns = [abs(_dot(own, other)) for other in strong]
                if not (any(c >= _COS_ALONG or c <= _SIN_ALONG for c in turns)
                        and _is_covered(cloud, wall, heights, up_vec, _WEAK_WIDTH_H * scene_h)):
                    continue
            # Towards the interior: the side the wall's own normals face (free space). The middle of all points
            # decides only when they disagree; in an L-shaped room it can lie behind a wall.
            facing = float((cloud.facing(wall["inliers"], wall["normal"]) > 0.0).mean())
            if facing <= 0.2 or (facing < 0.8 and _dot(wall["normal"], middle) + wall["d"] < 0.0):
                wall = dict(wall, normal=-wall["normal"], d=-wall["d"])
            walls.append(wall)
        walls.sort(key=lambda item: item["inliers"].size, reverse=True)
        taken = np.zeros(total, dtype=bool)
        separate = []
        for wall in walls:  # an uneven wall fits several crossing planes: the largest stays
            if int(taken[wall["inliers"]].sum()) <= _SHARED * wall["inliers"].size:
                separate.append(wall)
                taken[wall["inliers"]] = True
        walls = separate[: int(max_walls)]
        _mark_fronts(walls, cloud, scene_h, tol)

    # --- Corners -----------------------------------------------------------
    # Along the walls that most wall points agree on; the largest wall alone may be a slanted one.
    along = [_unit(_cross(up_vec, wall["normal"])) for wall in walls]

    def _support(direction):
        turns = [abs(_dot(direction, other)) for other in along]
        return sum(wall["inliers"].size for wall, c in zip(walls, turns)
                   if c >= _COS_ALONG or c <= _SIN_ALONG)

    side = max(along, key=_support) if walls else None
    if side is None:
        side = _perpendicular_basis(up_vec)[0]
    result = []

    def add_plane(kind, info):
        normal, d = info["normal"], float(info["d"])
        if kind in ("wall", "front"):
            u = _unit(_cross(up_vec, normal))
            v = _unit(_cross(normal, u))  # up along the wall
        else:
            u = _unit(side - normal * _dot(side, normal))
            v = _unit(_cross(up_vec, u))
            v = _unit(v - normal * _dot(v, normal))
        result.append(
            {
                "kind": kind,
                "normal": np.array(normal, dtype=np.float64),
                "d": d,
                "corners": _corners(info["inliers"], px, py, pz, normal, d, u, v),
                "share": info["inliers"].size / N,
                "fitted": np.array(info["fitted"], dtype=np.float64),
            }
        )

    if floor_info is not None:
        add_plane("floor", floor_info)
    if ceiling_info is not None:
        add_plane("ceiling", ceiling_info)
    for wall in walls:
        add_plane("front" if wall.get("front") else "wall", wall)
    return result
