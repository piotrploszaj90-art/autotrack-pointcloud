# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene vertical from floor, ceiling, and walls found in the grid (NumPy only, no bpy).

The goal is a direction where floor and ceiling are perpendicular, and walls
parallel. The depth grid is distorted: in the classroom video, its surfaces
deviated from the image vertical by 2-15 degrees, each differently,
while the camera path vertical only by 2-3. Thus, surface consistency counts:
confidence is high only if all point to the same vertical and there are more
than needed for its calculation.
"""

import math

import numpy as np

_WORST = 6.0        # degrees: at this surface discrepancy, confidence drops to 0
_ENOUGH_SHARE = 0.3  # share of the grid surfaces must cover
_MIN_GAP = 0.02     # below this, direction is not determined (e.g., only parallel walls)
_PASSES = 4
_UNSURE = 0.4       # highest confidence without an extra surface for verification
_SAME_DEG = 10.0    # degrees: planes closer than this indicate the same vertical angle
_SAME_COS = math.cos(math.radians(_SAME_DEG))


def _unit(v):
    v = np.asarray(v, dtype=np.float64).reshape(3)
    length = float(np.sqrt(np.sum(v * v)))
    return v / length if math.isfinite(length) and length > 1e-12 else np.array([0.0, 0.0, 1.0])


def _fitted_normal(surface):
    """Direction of the `fitted` normal; `None` if zero, NaN, or infinite."""
    v = np.asarray(surface["fitted"], dtype=np.float64).reshape(3)
    if not bool(np.all(np.isfinite(v))):
        return None
    length = float(np.sqrt(np.sum(v * v)))
    return v / length if length > 1e-12 else None


def angle(a, b):
    """Angle between directions in degrees."""
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.sum(_unit(a) * _unit(b)))))))


def aligned_share(normals, areas, up, tolerance=5.0):
    """Area share of the faces that stand vertical or horizontal (within `tolerance` degrees) for `up`.

    `normals` are unit face normals in the same frame as `up`.
    """
    areas = np.asarray(areas, dtype=np.float64)
    total = float(areas.sum())
    if total <= 0.0:
        return 0.0
    cos = np.abs(np.asarray(normals, dtype=np.float64) @ _unit(up))
    slack = math.radians(tolerance)
    return float(areas[(cos >= math.cos(slack)) | (cos <= math.sin(slack))].sum()) / total


def up_from_surfaces(surfaces, up=(0.0, 0.0, 1.0)):
    """`(vertical, confidence 0-1)` best matching the `walls.find_surfaces` result."""
    base = _unit(up)
    used = [s for s in surfaces if _fitted_normal(s) is not None]
    total = sum(float(s["share"]) for s in used)
    if total <= 0.0:
        return base, 0.0
    matrix = np.zeros((3, 3))
    checks = 0
    flats = []  # axes of calculated horizontal planes: floor and ceiling as one
    for s in used:
        n = _fitted_normal(s)
        wall = s["kind"] in ("wall", "front")
        matrix += (1.0 if wall else -1.0) * float(s["share"]) / total * np.outer(n, n)
        if wall:
            checks += 1
        elif all(abs(float(np.sum(n * k))) < _SAME_COS for k in flats):
            flats.append(n)
            checks += 2
    values, vectors = np.linalg.eigh(matrix)
    if values[1] - values[0] < _MIN_GAP:
        return base, 0.0
    result = _unit(vectors[:, 0])
    if float(np.sum(result * base)) < 0.0:
        result = -result
    worst = 0.0
    for s in used:
        off = angle(s["fitted"], result)
        worst = max(worst, abs(90.0 - off) if s["kind"] in ("wall", "front") else min(off, 180.0 - off))
    confidence = max(0.0, 1.0 - worst / _WORST) * min(1.0, total / _ENOUGH_SHARE)
    # Two vertical angles: two walls or the floor alone always fit, confirming nothing.
    return result, confidence if checks >= 3 else min(confidence, _UNSURE)


def estimate_up(find, up=(0.0, 0.0, 1.0), max_tilt=20.0):
    """`(vertical, confidence 0-1)` of the scene; returns `up` and 0 if no result.

    ``find(up)`` returns the surfaces of ``walls.find_surfaces`` for the given vertical.
    After correcting the vertical, they are searched again, as heavily tilted ones
    could have been skipped the first time.
    """
    base = _unit(up)
    current, confidence = base, 0.0
    for _ in range(_PASSES):
        found, confidence = up_from_surfaces(find(current), current)
        if angle(found, base) > max_tilt:
            return base, 0.0
        moved = angle(found, current)
        current = found
        if moved < 0.2:
            break
    return (current, confidence) if confidence > 0.0 else (base, 0.0)
