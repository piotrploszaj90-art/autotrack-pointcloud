"""Check whether the camera really moved between frames.

A small camera movement produces almost no parallax: every point is seen
along nearly the same ray in all frames, so depth is unreliable and walls
cannot be found. For each point we take the largest angle between the rays
from that point to the cameras which see it, then look at the median angle.

Only numpy is used, and without matrix products (``@`` / ``np.dot``), which
are very slow in Blender's Python.
"""

import numpy as np

MIN_PARALLAX_DEGREES = 2.0
MAX_SAMPLE_POINTS = 5000
SAMPLE_SEED = 12345
MIN_USABLE_POINTS = 20


def _camera_indices(track, camera_count):
    """Unique valid camera indices from one point's track."""
    if track is None:
        return []
    try:
        values = np.asarray(track).reshape(-1)
    except Exception:
        return []
    found = []
    seen = set()
    for value in values:
        try:
            index = int(value)
        except Exception:
            continue
        if 0 <= index < camera_count and index not in seen:
            seen.add(index)
            found.append(index)
    return found


def view_angles(points, cam_pos, tracks_frames):
    """Largest angle in degrees between rays from each point to its cameras.

    ``points`` is an (n, 3) array of 3D points, ``cam_pos`` an (m, 3) array
    of camera positions, and ``tracks_frames`` a sequence with one item per
    point: camera indices (rows of ``cam_pos``) that see the point.

    Returns a 1D array with one angle per usable point (at least two valid
    cameras). Points with fewer cameras are skipped.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cams = np.asarray(cam_pos, dtype=np.float64).reshape(-1, 3)
    camera_count = len(cams)
    angles = []
    if tracks_frames is None:
        return np.asarray(angles, dtype=np.float64)
    for point, track in zip(pts, tracks_frames):
        indices = _camera_indices(track, camera_count)
        if len(indices) < 2:
            continue
        rays = point - cams[indices]
        lengths = np.sqrt(np.sum(rays * rays, axis=1))
        good = np.isfinite(lengths) & (lengths > 1e-12)
        if int(np.count_nonzero(good)) < 2:
            continue
        unit = rays[good] / lengths[good, None]
        best = 0.0
        for first in range(len(unit) - 1):
            # Product of unit vectors summed by hand: no np.dot and no @.
            cosines = np.clip(np.sum(unit[first + 1:] * unit[first], axis=1), -1.0, 1.0)
            cosine = float(np.min(cosines))
            angle = float(np.degrees(np.arccos(cosine)))
            if angle > best:
                best = angle
        angles.append(best)
    return np.asarray(angles, dtype=np.float64)


def _sample(items, indices):
    if isinstance(items, np.ndarray):
        return items[indices]
    return [items[int(index)] for index in indices]


def enough_parallax(points, cam_pos, tracks_frames, min_degrees=MIN_PARALLAX_DEGREES,
                    max_points=MAX_SAMPLE_POINTS, seed=SAMPLE_SEED):
    """Return (ok, median angle in degrees) for the camera movement.

    ``ok`` is True when the median maximum viewing angle is at least
    ``min_degrees`` (2 degrees by default). Above ``max_points`` points a
    random sample with a fixed seed is used.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    total = len(pts)
    if total == 0 or tracks_frames is None:
        return (False, 0.0)
    if isinstance(tracks_frames, np.ndarray):
        if len(tracks_frames) < total:
            total = len(tracks_frames)
        tracks = tracks_frames
    else:
        total = min(total, len(tracks_frames))
        tracks = tracks_frames
    if total <= 0:
        return (False, 0.0)
    if total > max_points:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(total, size=max_points, replace=False))
        pts = pts[indices]
        tracks = _sample(tracks, indices)
    angles = view_angles(pts, cam_pos, tracks)
    if len(angles) < MIN_USABLE_POINTS:
        return (False, 0.0)
    median = float(np.median(angles))
    return (median >= min_degrees, median)
