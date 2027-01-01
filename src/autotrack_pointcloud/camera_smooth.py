# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera motion smoothing (NumPy only, no bpy).

``smooth_path`` removes frame-to-frame jitter: at every position it fits
a parabola to the neighboring frames by their frame numbers. The fit is robust:
a single bad frame does not pull its neighbors and returns to the path itself, while
a quick turn and a start-stop stay, because the path is then taken from one side of the change.
Before that, a short jerk (several frames that leave the path and come back) is bridged.

Shifting the camera alone would displace the point cloud relative to the image. ``hold_view``
therefore rotates the moved camera so that the points land in their places again.
"""

import numpy as np

_MIN_SEGMENT = 5
_MIN_GAP = 8          # a gap in frame numbers that is still always bridged
_GAP_STEPS = 4.0      # ... and the same threshold in typical frame intervals
_ITERATIONS = 6
_OUTLIER = 4.5        # deviations larger than this many medians do not count in the fit
_ONE_SIDED = 0.3      # the path error from one side must be below this share of the error from both sides
_BAD_FRAME = 4.0      # how much more strongly a frame lying off the path is corrected
_JERK_NOISE = 7.0     # a jerk lies off the path by more than this many deviations of the frames around it
_JERK_TURN = 1.5      # ... and by this many times what a change of motion in its place could explain
_JERK_EDGE = 0.5      # ... and jumps off it and back by this share of its size, each time between two frames
_JERK_PASSES = 3      # a jerk next to another one shows only when that one is gone
_ZIGZAG_TURNS = 3     # this many reversals from frame to frame in a row are a zigzag
_ZIGZAG_SIZE = 3.0    # ... when its frames lie off the path by more than this many typical offsets


def _unit_quats(q):
    norm = np.linalg.norm(q, axis=1)
    bad = ~np.isfinite(norm) | (norm < 1e-12)
    out = q / np.where(bad, 1.0, norm)[:, None]
    out[bad] = (1.0, 0.0, 0.0, 0.0)
    # Sign consistent with previous frame: q and -q are the same rotation.
    for i in range(1, len(out)):
        if out[i] @ out[i - 1] < 0.0:
            out[i] = -out[i]
    return out


def _segments(frames):
    """Ranges (start, end) of frames without large gap in frame numbers."""
    if len(frames) < 2:
        return [(0, len(frames))]
    steps = np.diff(frames)
    limit = max(_MIN_GAP, _GAP_STEPS * float(np.median(steps)))
    cuts = [0] + [int(i) + 1 for i in np.nonzero(steps > limit)[0]] + [len(frames)]
    return list(zip(cuts[:-1], cuts[1:]))


def _robust_fit(basis, values, kernel, start):
    """(value at t=0, robust weights, cost) parabola fitted with outlier exclusion."""
    weights = kernel * start
    for _ in range(_ITERATIONS):
        root = np.sqrt(weights + 1e-9 * kernel)[:, None]
        coef = np.linalg.lstsq(basis * root, values * root, rcond=None)[0]
        residual = np.linalg.norm(values - basis @ coef, axis=1)
        limit = _OUTLIER * float(np.median(residual[weights > 1e-6 * kernel])) + 1e-12
        robust = np.maximum(0.0, 1.0 - (residual / limit) ** 2) ** 2
        weights = kernel * robust
    return coef[2], robust, residual


def _best_half(residual):
    """Mean deviation of better-fitting half of frames."""
    return float(np.mean(np.sort(residual)[:(len(residual) + 1) // 2]))


def _jerk_candidates(frames, values, length, arm):
    """(score, start, bridge) of the runs of `length` frames that leave the path and come back to it.

    The path is the parabola through `arm` frames on each side. A corner, a stop or a step also
    leaves it, but there the motion before and after does not meet, and that explains the offset.
    """
    starts = np.arange(arm, len(frames) - arm - length + 1)
    if not len(starts):
        return []
    inside = starts[:, None] + np.arange(length)
    before = starts[:, None] + np.arange(-arm, 0)
    after = starts[:, None] + np.arange(length, length + arm)
    near = np.hstack([before, after])
    middle = 0.5 * (frames[before[:, -1]] + frames[after[:, 0]])[:, None]
    gap = (frames[after[:, 0]] - frames[before[:, -1]]).astype(np.float64)
    scale = (frames[near] - middle).max(axis=1, keepdims=True)

    def basis(index):
        t = (frames[index] - middle) / scale
        return np.stack([t * t, t, np.ones_like(t)], axis=2)

    coef = np.linalg.pinv(basis(near)) @ values[near]
    left = values[near] - basis(near) @ coef
    noise = np.sqrt(np.sum(left ** 2, axis=(1, 2)) / (2 * arm - 3))
    bridge = basis(inside) @ coef
    off = np.linalg.norm(values[inside] - bridge, axis=2)
    # Real motion, even a quick one, leaves the path over several frames.
    leave = np.linalg.norm(values[inside[:, 0]] - bridge[:, 0] - left[:, arm - 1], axis=1)
    back = np.linalg.norm(values[inside[:, -1]] - bridge[:, -1] - left[:, arm], axis=1)
    sudden = np.minimum(leave, back) > _JERK_EDGE * np.sqrt(np.mean(off ** 2, axis=1))

    def line(index):
        """(speed, place in the middle of the gap) of the straight motion on one side."""
        t = (frames[index] - middle).astype(np.float64)
        mean_t, mean = t.mean(axis=1, keepdims=True), values[index].mean(axis=1)
        t0 = t - mean_t
        speed = np.einsum("ij,ijk->ik", t0, values[index]) / np.sum(t0 * t0, axis=1, keepdims=True)
        return speed, mean - speed * mean_t

    (speed_a, place_a), (speed_b, place_b) = line(before), line(after)
    turn, step = np.linalg.norm(speed_b - speed_a, axis=1), np.linalg.norm(place_b - place_a, axis=1)
    out = {}

    def check(size, explained):
        limit = np.maximum(_JERK_NOISE * noise, _JERK_TURN * explained) + 1e-9
        # Both ends must be off the path too, otherwise a shorter run describes the jerk.
        found = sudden & (size > limit) & (np.minimum(off[:, 0], off[:, -1]) > 0.5 * _JERK_NOISE * noise)
        for k in np.flatnonzero(found):
            out[k] = max(out.get(k, 0.0), size[k] / limit[k])

    check(np.sqrt(np.mean(off ** 2, axis=1)), turn * gap / 4.0 + step)
    if length >= _ZIGZAG_TURNS:
        # A corner bends the path, it does not shake it: a zigzag shows in the steps from frame to frame.
        shake = np.linalg.norm(np.diff(values[inside] - bridge, axis=1), axis=2)
        check(0.5 * np.median(shake, axis=1), turn * gap / (length + 1) + step)
    return [(score, int(starts[k]), bridge[k]) for k, score in out.items()]


def _bridge_jerks(frames, values, half):
    """(values with the short jerks replaced by the path across them, mask of the replaced frames)."""
    values = values.copy()
    jerk = np.zeros(len(frames), dtype=bool)
    arm = max(_MIN_SEGMENT, half)
    for _ in range(_JERK_PASSES):
        found = [c for length in range(1, 2 * half + 2) for c in _jerk_candidates(frames, values, length, arm)]
        changed = np.zeros(len(frames), dtype=bool)
        for _score, start, bridge in sorted(found, key=lambda c: -c[0]):
            run = slice(start, start + len(bridge))
            # The fit of a run next to one already replaced in this pass is out of date.
            if not changed[max(0, start - arm):run.stop + arm].any():
                values[run], changed[run] = bridge, True
        if not changed.any():
            break
        jerk |= changed
    return values, jerk


def zigzag_frames(offsets):
    """Mask of the frames where the camera jumps to and fro across its path, far more than it usually shakes.

    ``offsets`` are the solved positions minus the smooth ones. A camera has mass: one jolt can be
    real, but a strong reversal at every frame is a solve that cannot decide between two places.
    """
    offsets = np.asarray(offsets, dtype=np.float64).reshape(-1, 3)
    size = np.linalg.norm(offsets, axis=1)
    out = np.zeros(len(offsets), dtype=bool)
    if len(offsets) <= _ZIGZAG_TURNS:
        return out
    large = size > _ZIGZAG_SIZE * float(np.median(size))
    turns = (np.sum(offsets[1:] * offsets[:-1], axis=1) < 0.0) & large[1:] & large[:-1]
    edges = np.flatnonzero(np.diff(np.concatenate([[0], turns.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= _ZIGZAG_TURNS:
            out[a:b + 1] = True
    return out


def _smooth(frames, values, counts, strength, half):
    n = len(frames)
    out = values.copy()
    values, jerk = _bridge_jerks(frames, values, half)
    typical = max(1.0, float(np.median(counts)))
    share = np.clip(counts / typical, 0.05, 1.0)
    size = min(n, 2 * half + 1)
    for i in range(n):
        lo = max(0, min(i - half, n - size))
        near = slice(lo, lo + size)
        t = (frames[near] - frames[i]).astype(np.float64)
        t /= np.abs(t).max() + 1.0
        kernel = (1.0 - np.abs(t) ** 3) ** 3 * share[near]
        basis = np.column_stack([t * t, t, np.ones(size)])
        fit, robust, residual = _robust_fit(basis, values[near], kernel, np.ones(size))
        # At a sudden change of motion the path from one side of it fits better.
        cost = _ONE_SIDED * _best_half(residual)
        for side in (t <= 0.0, t >= 0.0):
            if side.sum() < _MIN_SEGMENT:
                continue
            fit_s, robust_s, residual_s = _robust_fit(basis, values[near], kernel, side.astype(np.float64))
            if _best_half(residual_s) < cost:
                fit, robust, cost = fit_s, robust_s, _best_half(residual_s)
        # With a typical number of points a frame moves `strength` of the way to the path, with more points less.
        power = typical / max(float(counts[i]), 1.0) * (
            1.0 + _BAD_FRAME * (1.0 if jerk[i] else 1.0 - robust[i - lo]))
        out[i] += (1.0 - (1.0 - strength) ** power) * (fit - out[i])
    return out


def smooth_path(frames, positions, quaternions, counts, strength=0.5, half=7):
    """Smoothed (positions, quaternions) in input order.

    ``strength`` 0 leaves the data unchanged, 1 puts the frames on the smoothed
    path. ``half`` is the number of neighboring frames taken from each side.
    """
    frames = np.asarray(frames).reshape(-1)
    positions = np.array(positions, dtype=np.float64).reshape(-1, 3)
    quaternions = np.array(quaternions, dtype=np.float64).reshape(-1, 4)
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    if len(positions) == 0 or not np.isfinite(strength) or strength <= 0.0:
        return positions, quaternions
    strength = min(1.0, float(strength))
    half = max(2, int(half))

    order = np.argsort(frames, kind="stable")
    fr, pos, cnt = frames[order], positions[order], counts[order]
    quat = _unit_quats(quaternions[order])
    for a, b in _segments(fr):
        if b - a < _MIN_SEGMENT:
            continue
        pos[a:b] = _smooth(fr[a:b], pos[a:b], cnt[a:b], strength, half)
        quat[a:b] = _smooth(fr[a:b], quat[a:b], cnt[a:b], strength, half)
    positions[order] = pos
    quaternions[order] = _unit_quats(quat)
    return positions, quaternions


def _project(lens, rotation, position, xyz):
    f, cx, cy, k1, k2 = lens
    local = (xyz - position) @ rotation.T
    flat = local[:, :2] / local[:, 2:]
    r2 = np.sum(flat * flat, axis=1, keepdims=True)
    return flat, f * flat * (1.0 + r2 * (k1 + k2 * r2)) + (cx, cy)


def view_error(lens, rotation, position, xyz, xy):
    """Average distance (px) of point projections from their image locations."""
    return float(np.mean(np.linalg.norm(_project(lens, rotation, position, xyz)[1] - xy, axis=1)))


def hold_view(lens, rotation, position, xyz, xy, iterations=4):
    """Rotation (world->camera, COLMAP axes), for which points `xyz` seen from `position` land in `xy`.

    ``lens`` is (focal px, cx, cy, k1, k2), ``rotation`` is the initial rotation.
    """
    f = lens[0]
    for _ in range(iterations):
        flat, shown = _project(lens, rotation, position, xyz)
        miss = shown - xy
        weight = 1.0 / np.maximum(np.linalg.norm(miss, axis=1), 1.0)
        a, b = flat[:, 0], flat[:, 1]
        ja = f * np.column_stack([-a * b, 1.0 + a * a, -b])
        jb = f * np.column_stack([-1.0 - b * b, a * b, a])
        normal = (ja * weight[:, None]).T @ ja + (jb * weight[:, None]).T @ jb
        slope = ja.T @ (weight * miss[:, 0]) + jb.T @ (weight * miss[:, 1])
        turn = -np.linalg.solve(normal, slope)
        angle = float(np.linalg.norm(turn))
        if angle < 1e-10:
            break
        x, y, z = turn / angle
        cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        rotation = (np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross) @ rotation
    return rotation
