# SPDX-License-Identifier: GPL-3.0-or-later
"""Fitting detected walls into a rectangular room (NumPy only, no bpy).

All length thresholds are fractions of the room height, because the film scale is not always metric.
"""

import math

import numpy as np

from .walls import _cross, _dot, _perpendicular_basis, _unit

_SNAP_ANGLE = math.radians(12.0)   # a wall close enough to the main direction snaps exactly to it
_MERGE_ANGLE = math.radians(8.0)   # the largest angle between pieces of one slanted wall
_AGREE_ANGLE = math.radians(4.0)   # walls this close to one of them agree on a direction
_CORNER_ANGLE = math.radians(15.0)  # walls too close to parallel have no shared corner
_MERGE_GAP_H = 0.08    # gap between the planes of one wall; larger means a front or a step (like _FRONT_GAP_H)
_MERGE_ALONG_H = 0.20  # gap along the wall that may be covered up (narrower than a door)
_CORNER_H = 0.22       # how far a wall end may be moved at most to the corner (a door is about 0.35)
_FLOOR_H = 0.30        # how far past the walls a floor or ceiling is still trimmed to them
_PASS_H = 0.15         # a wall sticking out farther past the intersection runs on: the other only reaches it
_FRONT_DROP_H = 0.25   # a front starting lower above the floor reaches it
_MIN_KEPT = 0.5        # a corner may take no more than half of a wall's length


def _valid(surface):
    """Copy of the surface with NumPy arrays, or None when the data is broken."""
    try:
        normal = _unit(surface["normal"])
        corners = np.array(surface["corners"], dtype=np.float64)
        share = float(surface.get("share", 0.0))
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if normal is None or corners.shape != (4, 3) or not np.isfinite(corners).all():
        return None
    out = dict(surface, normal=normal, corners=corners,
               share=share if math.isfinite(share) and share > 0.0 else 0.0)
    if out.get("fitted") is not None:
        out["fitted"] = np.array(out["fitted"], dtype=np.float64)
    return out


def _turn(a, b, period=2.0 * math.pi):
    """Shortest rotation from angle b to angle a, modulo the period."""
    return (a - b + 0.5 * period) % period - 0.5 * period


def _main_direction(pieces):
    """Direction (mod 90 degrees) at which most walls lie, weighted by their share.

    The heaviest group of agreeing walls near that direction defines it instead, if it
    has at least 3 walls or at least half the weight of the walls behind that direction.
    """
    quarter = 0.5 * math.pi

    def groups(reach):
        """(weight, mean direction, size) of the walls within reach of each wall."""
        for start in pieces:
            turns = [(p["weight"], _turn(p["angle"], start["angle"], quarter)) for p in pieces]
            near = [(w, t) for w, t in turns if abs(t) <= reach]
            total = sum(w for w, _ in near)
            yield total, start["angle"] + sum(w * t for w, t in near) / total, len(near)

    weight, main, _ = max(groups(_SNAP_ANGLE), key=lambda g: g[0])
    agreeing = [g for g in groups(_AGREE_ANGLE)
                if g[2] >= 2 and abs(_turn(g[1], main, quarter)) <= _SNAP_ANGLE]
    if agreeing:
        agreed_weight, agreed, size = max(agreeing, key=lambda g: g[0])
        if size >= 3 or agreed_weight >= 0.5 * weight:
            return agreed
    return main


def _common_level(values, weights):
    """Weighted median; with at least 3 walls no single value holds a majority."""
    weights = list(weights)
    if len(values) >= 3:
        total = sum(weights)
        weights = [min(w, 0.99 * (total - w)) for w in weights]
    half, seen = 0.5 * sum(weights), 0.0
    for value, weight in sorted(zip(values, weights)):
        seen += weight
        if seen >= half:
            return value
    return max(values)


def _axes(piece):
    """Normal and along-wall direction in a top-down projection (u = up x n)."""
    c, s = math.cos(piece["angle"]), math.sin(piece["angle"])
    return np.array([c, s]), np.array([-s, c])


def _set_line(piece, center, half):
    n, u = _axes(piece)
    along = float(center[0] * u[0] + center[1] * u[1])
    piece["offset"] = float(center[0] * n[0] + center[1] * n[1])
    piece["lo"], piece["hi"] = along - half, along + half


def _center(piece):
    n, u = _axes(piece)
    return piece["offset"] * n + 0.5 * (piece["lo"] + piece["hi"]) * u


def _merge_gap(a, b, height):
    """Gap between the planes of two pieces of one wall, or None when they are different walls."""
    if a["kind"] != b["kind"] or abs(_turn(a["angle"], b["angle"])) > _MERGE_ANGLE:
        return None
    (na, ua), (nb, _) = _axes(a), _axes(b)
    ca, cb = _center(a), _center(b)
    gap = max(abs(float((cb * na).sum()) - a["offset"]), abs(float((ca * nb).sum()) - b["offset"]))
    along = abs(float(((cb - ca) * ua).sum())) - 0.5 * (a["hi"] - a["lo"] + b["hi"] - b["lo"])
    if gap > _MERGE_GAP_H * height or along > _MERGE_ALONG_H * height:
        return None
    return gap


def _joined(a, b):
    if (b["snapped"], b["weight"]) > (a["snapped"], a["weight"]):
        a, b = b, a
    total = a["weight"] + b["weight"]
    out = dict(a, weight=total, z0=min(a["z0"], b["z0"]), z1=max(a["z1"], b["z1"]),
               source=max(a["source"], b["source"], key=lambda s: s["share"]),
               share=a["share"] + b["share"])
    if not a["snapped"]:
        out["angle"] = a["angle"] + b["weight"] / total * _turn(b["angle"], a["angle"])
    n, u = _axes(out)
    out["offset"] = sum(p["weight"] * float((_center(p) * n).sum()) for p in (a, b)) / total
    ends = []
    for p in (a, b):
        middle, half = float((_center(p) * u).sum()), 0.5 * (p["hi"] - p["lo"])
        ends += [middle - half, middle + half]
    out["lo"], out["hi"] = min(ends), max(ends)
    return out


def _merge(pieces, height):
    """Merges pieces of the same wall, starting with the closest pair."""
    pieces = list(pieces)
    while True:
        best = None
        for i, a in enumerate(pieces):
            for j in range(i):
                gap = _merge_gap(a, pieces[j], height)
                if gap is not None and (best is None or gap < best[0]):
                    best = (gap, j, i)
        if best is None:
            return pieces
        _, j, i = best
        pieces[j] = _joined(pieces[j], pieces.pop(i))


def _join_corners(walls, height):
    """Extends or trims the ends of adjacent walls to the line of their intersection.

    When one wall runs far past the intersection, it stays whole and only the
    end of the other moves."""
    reach = _CORNER_H * height
    found = []
    for i, a in enumerate(walls):
        na, ua = _axes(a)
        for j in range(i):
            b = walls[j]
            nb, ub = _axes(b)
            det = float(na[0] * nb[1] - na[1] * nb[0])
            if abs(det) < math.sin(_CORNER_ANGLE):
                continue
            x = np.array([a["offset"] * nb[1] - b["offset"] * na[1],
                          b["offset"] * na[0] - a["offset"] * nb[0]]) / det
            ends = []
            for k, wall, u in ((i, a, ua), (j, b, ub)):
                at = float((x * u).sum())
                end = min(("lo", "hi"), key=lambda e: abs(wall[e] - at))
                past = wall["hi"] - at if end == "hi" else at - wall["lo"]
                if past <= _PASS_H * height:
                    ends.append((abs(past), k, end, at))
            if ends and max(ends)[0] <= reach:
                found.append((max(ends)[0], ends))
    lengths = [w["hi"] - w["lo"] for w in walls]
    used = set()
    for _, ends in sorted(found, key=lambda item: item[0]):
        if any((k, end) in used for _, k, end, _ in ends):
            continue
        fits = True
        for _, k, end, at in ends:
            left = at - walls[k]["lo"] if end == "hi" else walls[k]["hi"] - at
            fits = fits and left > 0.0 and left >= _MIN_KEPT * lengths[k]
        if fits:
            for _, k, end, at in ends:
                walls[k][end] = at
                used.add((k, end))


def tidy_room(surfaces, up=(0, 0, 1)):
    """Arranges surfaces from ``walls.find_surfaces`` into a rectangular room.

    Returns a new list in the same format: floor, ceiling, then walls and
    fronts from largest. Does not modify the inputs; skips broken surfaces (NaN).
    Adds no floor or ceiling that was not detected.
    """
    checked = [s for s in (_valid(s) for s in (surfaces if surfaces is not None else ())) if s is not None]
    up = _unit(up)
    if up is None:
        return checked
    e1, e2 = _perpendicular_basis(up)

    def local(points):
        return np.stack([points[:, 0] * e[0] + points[:, 1] * e[1] + points[:, 2] * e[2]
                         for e in (e1, e2, up)], axis=1)

    def world(rows):
        return np.stack([a * e1 + b * e2 + h * up for a, b, h in rows], axis=0)

    flats, pieces = [], []
    for s in checked:
        c = local(s["corners"])
        if s["kind"] not in ("wall", "front"):
            flats.append((s, c))
            continue
        x, y = _dot(s["normal"], e1), _dot(s["normal"], e2)
        if math.hypot(x, y) < 0.5:  # this is not a vertical surface
            continue
        piece = {"kind": s["kind"], "angle": math.atan2(y, x), "snapped": False, "source": s,
                 "share": s["share"], "weight": max(s["share"], 1e-9),
                 "z0": float(c[:, 2].min()), "z1": float(c[:, 2].max())}
        along = c[:, :2] @ _axes(piece)[1]
        _set_line(piece, c[:, :2].mean(axis=0), 0.5 * float(along.max() - along.min()))
        pieces.append(piece)

    # --- Pieces of one wall merged before snapping --------------------------------
    measured = [p for p in pieces if p["kind"] == "wall"] or pieces
    weights = [p["weight"] for p in measured]
    if pieces:
        pieces = _merge(pieces, float(np.median([p["z1"] - p["z0"] for p in pieces])))

    # --- Main direction of the room ----------------------------------------------
    main = None
    if pieces:
        main = _main_direction(pieces)
        for p in pieces:
            turn = _turn(p["angle"], main, 0.5 * math.pi)
            if abs(turn) <= _SNAP_ANGLE:
                center, half = _center(p), 0.5 * (p["hi"] - p["lo"])
                p["angle"], p["snapped"] = p["angle"] - turn, True
                _set_line(p, center, half)

    # --- Common height ----------------------------------------------------------
    levels = {}
    for s, c in flats:
        levels.setdefault(s["kind"], float(c[:, 2].mean()))
    floor, ceiling = levels.get("floor"), levels.get("ceiling")
    bottom = top = height = None
    if measured:  # from pieces before merging; a merged wall would take the extreme heights
        bottom = floor if floor is not None else _common_level([p["z0"] for p in measured], weights)
        tops = [p["z1"] for p in measured]
        top = ceiling if ceiling is not None else (max(tops) if len(tops) < 3 else _common_level(tops, weights))
        height = top - bottom
        own = float(np.median([p["z1"] - p["z0"] for p in measured]))
        if height < 0.5 * own:  # contradictory levels: walls keep their own heights
            bottom = top = None
            height = own

    # --- Walls ----------------------------------------------------------------
    if pieces:
        pieces = _merge(pieces, height)
        _join_corners([p for p in pieces if p["kind"] == "wall"], height)
        pieces.sort(key=lambda p: p["share"], reverse=True)
    uprights, outline = [], []
    for p in pieces:
        z0, z1 = p["z0"], p["z1"]
        if bottom is not None:
            if p["kind"] == "wall":
                z0, z1 = bottom, top
            else:
                if z0 - bottom <= _FRONT_DROP_H * height and z1 > bottom:
                    z0 = bottom
                if z0 < top:
                    z1 = min(z1, top)
        n, u = _axes(p)
        a, b = (p["offset"] * n + p[end] * u for end in ("lo", "hi"))
        outline += [a, b]
        normal = n[0] * e1 + n[1] * e2
        uprights.append(dict(
            p["source"], normal=normal, d=-p["offset"], share=p["share"],
            corners=world([(a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)])))

    # --- Floor and ceiling ------------------------------------------------------
    result = []
    for s, c in sorted(flats, key=lambda item: {"floor": 0, "ceiling": 1}.get(item[0]["kind"], 2)):
        level = float(c[:, 2].mean())
        angle = main
        if angle is None:
            edge = c[1] - c[0]
            angle = math.atan2(edge[1], edge[0])
        u = np.array([math.cos(angle), math.sin(angle)])
        v = np.array([-u[1], u[0]])
        sides = []
        for axis in (u, v):
            own = c[:, :2] @ axis
            lo, hi = float(own.min()), float(own.max())
            if outline:
                walls_at = np.array(outline) @ axis
                w_lo, w_hi = float(walls_at.min()), float(walls_at.max())
                # A bit past the wall is noise; farther is a real floor, e.g. beyond the door.
                if w_hi - w_lo > _FLOOR_H * height:
                    lo = w_lo if lo >= w_lo - _FLOOR_H * height else lo
                    hi = w_hi if hi <= w_hi + _FLOOR_H * height else hi
            sides.append((lo, hi))
        (u0, u1), (v0, v1) = sides
        rows = [(*(a * u + b * v), level) for a, b in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
        sign = 1.0 if _dot(s["normal"], up) >= 0.0 else -1.0
        result.append(dict(s, normal=sign * up, d=-sign * level, corners=world(rows)))
    return result + uprights
