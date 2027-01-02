# SPDX-License-Identifier: GPL-3.0-or-later
"""Lasting change of the scale of a camera solve: found and taken out (NumPy only, no bpy).

While the camera turns on the spot few points connect what it saw before with what it sees
after. The solve can come out of such a turn with another scale: each half fits the footage,
but the path and the points of one half are too big for the other. The depth model shows it,
because the depths of neighbouring key frames then disagree at the places both of them see.

``find_jumps`` decides from those depth scales, ``rescale`` scales the path and the points
of one side, gradually over the turn, and fits the points and the camera directions so that
every point stays at its place in the picture.
"""

import numpy as np

STEP = 0.045          # change of the scale (log) between neighbouring key frames that belongs to a transition
MIN_JUMP = 0.18       # smaller lasting changes (log, 20 %) are left alone
MIN_SIDE = 4          # key frames with a steady scale needed on both sides
MIN_POINTS = 150      # solved points a key frame of a side needs (median)
CLEAR = 5.0           # the change must be this many times the spread of the scale on the sides
SIDE = 6              # key frames next to the transition that tell the scale of a side
MAX_SHARED = 0.1      # share of the points that may be seen on both ends of a transition
ROUNDS = (8, 5, 5)    # Gauss-Newton steps; after each round the points that contradict the steady scale go
MAX_OFF = 0.5         # px a point may be off its old place, on average over its frames
MAX_DROPPED = 0.25    # share of the points that connect the sides that may go that way
MAX_ERROR = 0.35      # px, solve error the corrected solve may have
FIT_POINTS = 3000     # points that place the cameras of a transition; the others follow them
FIT_VIEWS = 16        # cameras of each of them


def _spread(values):
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def find_jumps(scales, counts):
    """(accepted, rejected): transitions of the log scale of the key frames.

    Each is a dict with "first" and "last" (key frames the change lies between), "jump" (log)
    and, for the rejected ones, "why". `counts` are the solved points the key frames see.
    """
    scales, counts = np.asarray(scales, np.float64), np.asarray(counts, np.float64)
    n = len(scales)
    steps = np.diff(scales)
    moves = []
    for k in np.nonzero(np.abs(steps) > STEP)[0]:
        if moves and k == moves[-1][1] and steps[k] * steps[k - 1] > 0.0:
            moves[-1][1] = int(k) + 1
        else:
            moves.append([int(k), int(k) + 1])
    accepted, rejected = [], []
    for i, (a, b) in enumerate(moves):
        start = moves[i - 1][1] if i else 0
        end = moves[i + 1][0] if i + 1 < len(moves) else n - 1
        before, after = slice(max(start, a - SIDE + 1), a + 1), slice(b, min(end, b + SIDE - 1) + 1)
        jump = float(np.median(scales[after]) - np.median(scales[before]))
        if abs(jump) < MIN_JUMP:
            continue
        found = {"first": a, "last": b, "jump": jump}
        sides = (scales[before], scales[after])
        if min(len(side) for side in sides) < MIN_SIDE:
            found["why"] = "the scale is not steady long enough on both sides"
        elif min(np.median(counts[before]), np.median(counts[after])) < MIN_POINTS:
            found["why"] = "too few solved points"
        elif abs(jump) < CLEAR * max(_spread(side) for side in sides):
            found["why"] = "the scale is too uncertain"
        elif abs(np.median(scales[b:]) - np.median(scales[:a + 1])) < 0.5 * abs(jump):
            found["why"] = "the scale comes back later"
        (rejected if "why" in found else accepted).append(found)
    return accepted, rejected


def loosely_tied(ranges, before, after):
    """Few points connect the frames `before` and `after` a transition: the second sign of a jump."""
    seen = [int(((ranges[:, 0] <= f) & (f <= ranges[:, 1])).sum()) for f in (before, after)]
    both = int(((ranges[:, 0] <= before) & (after <= ranges[:, 1])).sum())
    return both <= MAX_SHARED * min(seen)


def correction(scales, counts, jumps):
    """Log factor for the key frames that takes the accepted jumps out: constant outside the transitions.

    The side with more solved points keeps its size.
    """
    scales = np.asarray(scales, np.float64)
    out = np.zeros(len(scales))
    for jump in jumps:
        a, b = jump["first"], jump["last"]
        low = float(np.median(scales[max(0, a - SIDE + 1):a + 1]))
        share = np.clip((scales[a:b + 1] - low) / jump["jump"], 0.0, 1.0)
        curve = np.r_[np.zeros(a), share, np.ones(len(scales) - b - 1)]
        curve[a], curve[b] = 0.0, 1.0
        out -= jump["jump"] * np.maximum.accumulate(curve)
    out = out.round(9)
    levels, where = np.unique(out, return_inverse=True)
    weight = np.bincount(where.ravel(), np.asarray(counts, np.float64))
    return out - levels[int(np.argmax(weight))]


def _observations(frames, ranges, limit):
    """(camera, point) pairs: every point in up to `limit` cameras spread over its range."""
    first = np.searchsorted(frames, ranges[:, 0])
    last = np.searchsorted(frames, ranges[:, 1], side="right") - 1
    count = np.clip(last - first + 1, 0, limit)
    point = np.repeat(np.arange(len(ranges)), count)
    nth = np.arange(len(point)) - np.repeat(np.cumsum(count) - count, count)
    spread = np.repeat((last - first) / np.maximum(count - 1, 1), count)
    return (np.repeat(first, count) + np.round(nth * spread)).astype(np.int64), point


def _sum(index, values, size):
    flat = values.reshape(len(values), -1)
    return np.stack([np.bincount(index, flat[:, k], size) for k in range(flat.shape[1])], 1).reshape(
        (size,) + values.shape[1:])


def _cross(vectors):
    x, y, z = vectors.T
    zero = np.zeros(len(vectors))
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], 1).reshape(-1, 3, 3)


def _turns(vectors):
    """Rotation matrices of rotation vectors."""
    angle = np.linalg.norm(vectors, axis=1)
    cross = _cross(vectors / np.maximum(angle, 1e-30)[:, None])
    return np.eye(3) + np.sin(angle)[:, None, None] * cross + (1.0 - np.cos(angle))[:, None, None] * cross @ cross


def _bodies(log_factor):
    """Body of every camera: -1 for those that keep their place, one number for the cameras on
    the same side of a transition (they move as one piece), one for each camera inside a transition."""
    body = np.cumsum(np.r_[True, np.diff(log_factor) != 0.0]) - 1
    fixed = np.bincount(body[log_factor == 0.0]).argmax()
    return np.where(body == fixed, -1, body - (body > fixed))


def rescale(frames, rot, centers, points, ranges, log_factor, focal, error):
    """The solve scaled by exp(log_factor), given for every camera; None when the footage forbids it.

    `rot` are world-to-camera rotations (z forward), `ranges` the first and last frame of the
    points, `error` the solve error (px). Gauss-Newton on the cameras of the transitions, the
    sides as rigid pieces and the points that connect them: every point has to stay at its
    place in the picture while the sides keep their new size. The few points that cannot are
    what bent the scale in the solve: they are dropped.
    Returns a dict: rot, centers, points, keep (bool per point), error (px, expected).
    """
    frames, centers, points = np.asarray(frames), np.asarray(centers, np.float64), np.asarray(points, np.float64)
    factor = np.exp(log_factor)
    body = _bodies(log_factor)
    steps = np.diff(centers, axis=0) * np.sqrt(factor[1:] * factor[:-1])[:, None]
    path = np.r_[np.zeros((1, 3)), np.cumsum(steps, axis=0)]
    fixed = int(np.nonzero(body < 0)[0][0])
    path += centers[fixed] - path[fixed]
    source, rot = np.asarray(rot, np.float64), np.array(rot, np.float64)
    first = np.clip(np.searchsorted(frames, ranges[:, 0]), 0, len(frames) - 1)
    last = np.clip(np.searchsorted(frames, ranges[:, 1], side="right") - 1, 0, len(frames) - 1)
    middle = (first + last) // 2
    new = path[middle] + (points - centers[middle]) * factor[middle][:, None]

    def observations(which, limit):
        """Cameras and points of the observations, and where the points were in the picture (x/z, y/z)."""
        cam, pt = _observations(frames, ranges[which], limit)
        pt = which[pt]
        local = np.einsum("nij,nj->ni", source[cam], points[pt] - centers[cam])
        ok = local[:, 2] > 1e-6
        return cam[ok], pt[ok], local[ok, :2] / local[ok, 2:]

    def linear(cam, pt, goal):
        """Miss, weight and its derivative by the place of the point, for the observations."""
        local = np.einsum("nij,nj->ni", rot[cam], new[pt] - path[cam])
        good = local[:, 2] > 1e-9
        depth = np.where(good, local[:, 2], 1.0)
        at = np.where(good[:, None], local[:, :2] / depth[:, None], goal)
        off = at - goal
        weight = good / np.maximum(np.linalg.norm(off, axis=1) * focal, 1.0)
        one, zero = np.ones(len(at)), np.zeros(len(at))
        jac = np.stack([one, zero, -at[:, 0], zero, one, -at[:, 1]], 1).reshape(-1, 2, 3)
        return off, weight[:, None, None], jac / depth[:, None, None] @ rot[cam]

    def normals(index, size, off, weight, jac):
        normal = _sum(index, np.einsum("nki,nkj->nij", jac * weight, jac), size)
        normal += np.eye(3) * (1e-6 * np.trace(normal, axis1=1, axis2=2)[:, None, None] + 1e-12)
        return normal, _sum(index, np.einsum("nki,nk->ni", jac * weight, off), size)

    # A point seen by one body only moves with it and stays in its place: nothing to fit there.
    loose = body[first] != body[last]
    if loose.sum() < MIN_POINTS:
        return None
    keep = np.ones(len(points), bool)
    everything = observations(np.arange(len(points)), 2 * FIT_VIEWS)
    for count in ROUNDS:
        used = np.nonzero(loose & keep)[0]
        picked = used[np.linspace(0, len(used) - 1, min(len(used), FIT_POINTS)).astype(np.int64)]
        number = np.zeros(len(points), np.int64)
        number[picked] = np.arange(len(picked))
        cam, pt, goal = observations(picked, FIT_VIEWS)
        own = number[pt]
        moving = np.nonzero(body[cam] >= 0)[0]
        index, nb, n3 = body[cam[moving]], int(body.max()) + 1, len(picked)
        # Pairs of moving observations of the same point: they tie the bodies together.
        start = np.searchsorted(own[moving], np.arange(n3 + 1))
        many = np.diff(start)[own[moving]]
        one_of = np.repeat(np.arange(len(moving)), many)
        other = np.arange(len(one_of)) - np.repeat(np.cumsum(many) - many, many) + start[own[moving]][one_of]
        pair = index[one_of] * nb + index[other]
        for _ in range(count):
            middle_of = path[body >= 0].mean(axis=0)
            unit = float(np.median(np.linalg.norm(new[picked] - middle_of, axis=1)))
            off, weight, jac = linear(cam, pt, goal)
            jac = jac * unit
            # A body turned and moved in the world is the point turned and moved the other way.
            turned = jac[moving] @ _cross((new[pt[moving]] - middle_of) / unit)
            jac_b = np.concatenate([turned, -jac[moving]], axis=2)
            normal, slope = normals(own, n3, off, weight, jac)
            inverse = np.linalg.inv(normal)
            weighted = jac_b * weight[moving]
            block = _sum(index, np.einsum("nki,nkj->nij", weighted, jac_b), nb)
            rhs = _sum(index, np.einsum("nki,nk->ni", weighted, off[moving]), nb)
            link = np.einsum("nki,nkj->nij", weighted, jac[moving])
            reduced = np.einsum("nij,njk->nik", link, inverse[own[moving]])
            rhs -= _sum(index, np.einsum("nij,nj->ni", reduced, slope[own[moving]]), nb)
            system = np.zeros((nb * nb, 6, 6))
            for r in range(6):
                for c in range(6):
                    part = np.einsum("nk,nk->n", reduced[one_of, r], link[other, c])
                    system[:, r, c] = -np.bincount(pair, part, nb * nb)
            block += np.eye(6) * (1e-6 * np.trace(block, axis1=1, axis2=2)[:, None, None] + 1e-12)
            system[np.arange(nb) * (nb + 1)] += block
            system = system.reshape(nb, nb, 6, 6).transpose(0, 2, 1, 3).reshape(6 * nb, 6 * nb)
            move = -np.linalg.solve(system, rhs.ravel()).reshape(-1, 6)
            back = _sum(own[moving], np.einsum("nij,ni->nj", link, move[index]), n3)
            step = -np.einsum("nij,nj->ni", inverse, slope + back)
            new[picked] += step * unit
            turns = _turns(move[:, :3])
            for k, part in ((body, path), (np.where(loose, -1, body[first]), new)):
                some = k >= 0
                part[some] = middle_of + move[k[some], 3:] * unit + np.einsum(
                    "nij,nj->ni", turns[k[some]], part[some] - middle_of)
            some = body >= 0
            rot[some] = rot[some] @ np.transpose(turns[body[some]], (0, 2, 1))
            if np.abs(move).max() < 1e-7:
                break
        # The remaining points that connect the sides, seen from the cameras found.
        rest = np.setdiff1d(used, picked)
        if len(rest):
            number[rest] = np.arange(len(rest))
            cam, pt, goal = observations(rest, 2 * FIT_VIEWS)
            for _ in range(count):
                normal, slope = normals(number[pt], len(rest), *linear(cam, pt, goal))
                new[rest] -= np.linalg.solve(normal, slope[:, :, None])[:, :, 0]
        cam, pt, goal = everything
        off, weight, _ = linear(cam, pt, goal)
        moved = np.where(weight[:, 0, 0] > 0.0, np.linalg.norm(off, axis=1) * focal, 1e3)
        seen = np.maximum(np.bincount(pt, minlength=len(points)), 1)
        bad = keep & (np.bincount(pt, moved, len(points)) > MAX_OFF * seen)
        keep &= ~bad
        if (loose & ~keep).sum() > MAX_DROPPED * loose.sum():
            return None
        if not bad.any():
            break
    # The old misses and the new ones are independent. A long track counts by its length.
    share = keep[pt] * ((last - first + 1) / seen)[pt]
    error = float((np.hypot(error, moved) * share).sum() / share.sum())
    if error > MAX_ERROR:
        return None
    return {"rot": rot, "centers": path, "points": new, "keep": keep, "error": error}
