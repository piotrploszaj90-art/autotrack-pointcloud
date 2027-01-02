# SPDX-License-Identifier: GPL-3.0-or-later
"""Walls and what the camera sees.

The camera cannot pass through real walls, nor see through them. Any wall
that contradicts this is trimmed to parts supported by its own points;
a hole remains in the passage. NumPy only.
"""
import numpy as np

_MIN_FRAMES = 5        # fewer distinct camera positions than this prove nothing
_MIN_RAYS = 1000       # ...and neither do fewer rays than this
_CELLS = 48            # depth buffer cells along the longer side of the frame
_SAME_DEPTH = 1.1      # a point this many times farther than the nearest one in its cell is hidden
_MAX_POINTS = 60000    # rays are cast from at most this many points (the buffer uses all of them)
_MARGIN = 0.03         # a point closer to the plane than this (share of scene size) belongs to the wall
_MAX_BLOCKED = 0.10    # a wall may block at most this share of rays from the frames that see it
_ROWS = 12             # wall cells along its height
_THROUGH = 2.0         # a column of cells is empty when this many times more rays pierce it than end in it
_LEAK = 4.0            # in a single cell up to this many times more rays may slip between the points of a solid wall
_SUPPORT = 0.25        # a column is supported from this share of the average number of own points
_SUPPORT_ROWS = 3      # ...lying in at least this many rows (a skirting board or bed edge is not a wall)
_FILLED_ROWS = 10      # a column hardly seen by the camera still counts with points in this many rows
_SAME_COS = 0.94       # straightening rotates a wall by less than 20 degrees
_MIN_COLUMNS = 3       # a narrower gap is closed; also the width of the block that marks a window (a quarter of the height)
_MIN_PIECE_COLUMNS = 2  # a narrower piece of wall is dropped; lower, to keep the wall between a door and a window
                        # (only next to a piece at least _MIN_COLUMNS wide, so a lone stub still goes)
_BINS = 4              # slices of a cell in which the exact edge of an opening is looked for


def visible_rays(points, cameras):
    """Points visible from each camera: list (camera pos, N x 3 points).

    `cameras`: tuples (pos, 3x3 rotation, frame); camera looks along its -Z axis,
    and frame is (x0, x1, y0, y1) at distance 1 from it.
    """
    points = np.asarray(points, dtype=np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return []
    near = 0.01 * _scene_size(points)
    chosen = np.zeros(len(points), dtype=bool)
    chosen[::max(1, -(-len(points) // _MAX_POINTS))] = True
    rays = []
    for position, rotation, (x0, x1, y0, y1) in cameras:
        local = (points - position) @ rotation
        depth = -local[:, 2]
        index = np.flatnonzero(depth > near)
        depth = depth[index]
        x = (local[index, 0] / depth - x0) / (x1 - x0)
        y = (local[index, 1] / depth - y0) / (y1 - y0)
        inside = (x >= 0.0) & (x < 1.0) & (y >= 0.0) & (y < 1.0)
        index, depth, x, y = index[inside], depth[inside], x[inside], y[inside]
        cell = max(x1 - x0, y1 - y0) / _CELLS
        columns, rows = (max(1, int(np.ceil(side / cell))) for side in (x1 - x0, y1 - y0))
        key = (x * columns).astype(np.int64) * rows + (y * rows).astype(np.int64)
        nearest = np.full(columns * rows, np.inf)
        np.minimum.at(nearest, key, depth)
        seen = (depth <= _SAME_DEPTH * nearest[key]) & chosen[index]
        rays.append((np.asarray(position, dtype=np.float64), points[index[seen]]))
    return rays

def _scene_size(points):
    low, high = np.percentile(points, [2.0, 98.0], axis=0)
    return float(np.linalg.norm(high - low))


def _hits(surface, start, end, margin):
    """Where segments start -> end hit a rectangle: (pierced, own, u, v), u and v from 0 to 1.

    A segment of its own ends at the wall, a pierced one clearly behind it.
    """
    corners = np.asarray(surface["corners"], dtype=np.float64)
    origin, along, upward = corners[0], corners[1] - corners[0], corners[3] - corners[0]
    normal, d = surface["normal"], surface["d"]
    a, b = start @ normal + d, end @ normal + d
    own = np.abs(b) <= margin
    through = (a * b < 0.0) & ~own
    t = np.where(through, a / np.where(through, a - b, 1.0), 1.0)
    at = start + t[:, None] * (end - start) - origin
    u, v = at @ along / (along @ along), at @ upward / (upward @ upward)
    inside = (u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < 1.0)
    return through & inside, own & inside, u, v


def _sources(surface, found, margin):
    """Surfaces before straightening from which the wall was created.

    Straightening moves a tilted wall away from its own points, so these points
    must be recognized by the old plane: they do not testify that something is visible behind the wall.
    """
    return [s for s in found if s["kind"] == surface["kind"] and s is not surface
            and float(s["normal"] @ surface["normal"]) >= _SAME_COS
            and abs(float(np.mean(s["corners"], axis=0) @ surface["normal"]) + surface["d"]) <= margin]


def _measure(surface, rays, margin, sources=()):
    """Rays piercing the wall and ending on it in its cells, camera crossing points
    and the number of rays from frames in which the wall is visible."""
    corners = np.asarray(surface["corners"], dtype=np.float64)
    width, height = (float(np.linalg.norm(corners[i] - corners[0])) for i in (1, 3))
    columns = max(1, int(np.ceil(_ROWS * width / height - 1e-6)))
    through, own = np.zeros((2, _ROWS, columns))
    total = 0
    for position, points in rays:
        crossed, landed, u, v = _hits(surface, position[None], points, margin)
        for source in sources:
            mine = crossed & _hits(source, position[None], points, margin)[1]
            crossed, landed = crossed & ~mine, landed | mine
        if crossed.any() or landed.any():
            total += len(points)
        for counts, chosen in ((through, crossed), (own, landed)):
            np.add.at(counts, ((v[chosen] * _ROWS).astype(int), (u[chosen] * columns).astype(int)), 1.0)
    path = np.array([position for position, _points in rays])
    passed, _own, u, _v = _hits(surface, path[:-1], path[1:], 0.0)
    return through, own, (u[passed] * columns).astype(int), total


def blocked_share(surface, rays, margin, sources=()):
    """What share of rays from frames in which the wall is visible pierces it."""
    through, _own, _passed, total = _measure(surface, rays, margin, sources)
    return float(through.sum()) / max(1, total)


def _runs(mask):
    """Runs [start, end) of consecutive True values."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(int)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _piece(surface, columns, rows, grid, own):
    """Wall fragment from the given cells."""
    corners = np.asarray(surface["corners"], dtype=np.float64)
    along, upward = corners[1] - corners[0], corners[3] - corners[0]
    (u0, u1), (v0, v1) = (np.array(columns) / grid[1], np.array(rows) / grid[0])
    (c0, c1), (r0, r1) = (np.rint(x).astype(int) for x in (columns, rows))  # edges may lie inside a cell
    part = own[r0:r1, c0:c1].sum() / max(own.sum(), 1.0)
    return dict(surface, share=surface["share"] * float(part), corners=np.array(
        [corners[0] + u * along + v * upward for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]))


def _open_cells(through, own):
    """Rays piercing each cell, without the ones that slipped between the points of a solid wall.

    A sparse cloud does not stop every ray, so a cell with enough points of its own is solid.
    """
    return np.where(through > _LEAK * own, through, 0.0)


def _plane_points(surface, points, margin, grid):
    """Column and row coordinates (in cells, fractional) of the points on the wall."""
    corners = np.asarray(surface["corners"], dtype=np.float64)
    along, upward = corners[1] - corners[0], corners[3] - corners[0]
    at = points[np.abs(points @ surface["normal"] + surface["d"]) <= margin] - corners[0]
    u, v = at @ along / (along @ along), at @ upward / (upward @ upward)
    inside = (u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < 1.0)
    return u[inside] * grid[1], v[inside] * grid[0]


def _filled_columns(at, grid):
    """Columns with points of the cloud in most rows: a wall, even where the camera hardly saw it."""
    filled = np.zeros(grid, dtype=bool)
    filled[at[1].astype(int), at[0].astype(int)] = True
    return filled.sum(axis=0) >= _FILLED_ROWS


def _edge(into, side, edge, span):
    """Exact place where the wall ends, near the cell boundary `edge`.

    `into` grows from the wall into the opening and `side` runs along the edge, both in cells;
    only `side` within `span` counts. Without a clear end of the points, `edge` stays.
    """
    start, step = edge - 1.5, 1.0 / _BINS
    chosen = (into >= start) & (into < edge + 2.0) & (side >= span[0]) & (side < span[1])
    into, side = into[chosen], side[chosen]
    at = ((into - start) * _BINS).astype(int)
    seen = np.zeros((int(3.5 * _BINS) + 1, span[1] - span[0]), dtype=bool)
    seen[at, side.astype(int) - span[0]] = True
    wall = seen.mean(axis=1) >= 0.5  # wall along at least half of the edge, not a stray object
    for first, end in _runs(~wall):
        if end - first >= _BINS // 2:  # half a cell without wall: the opening
            return float(into[at < first].max()) + 0.1 * step if wall[:first].any() else edge
    return edge


def _cut(surface, rays, margin, sources, points):
    """Wall pieces that have their own points and don't block anything."""
    through, own, passed, total = _measure(surface, rays, margin, sources)
    if not len(passed) and through.sum() <= _MAX_BLOCKED * total:
        return [surface]
    grid = own.shape
    through = _open_cells(through, own)
    at = _plane_points(surface, points, margin, grid)
    solid = _filled_columns(at, grid)
    # points above a door must not hide the opening below them, hence also the count of open cells
    empty = (through.sum(axis=0) > _THROUGH * own.sum(axis=0)) | ((through > 0).sum(axis=0) > _ROWS / 2)
    if grid[1] >= _MIN_COLUMNS:  # a window: a compact open block, though most of its columns is solid
        block = np.lib.stride_tricks.sliding_window_view(through > 0, (_SUPPORT_ROWS, _MIN_COLUMNS))
        for column in np.flatnonzero(block.all(axis=(2, 3)).any(axis=0)):
            # a column only partly inside the window has points over nearly its whole height
            empty[column:column + _MIN_COLUMNS] |= ~solid[column:column + _MIN_COLUMNS]
    closed = empty.copy()
    for start, end in _runs(empty):
        if end - start < _MIN_COLUMNS and start > 0 and end < grid[1]:
            closed[start:end] = False
    # a narrow gap (door ajar) stays open if closing it would make the whole wall block too much
    if through[:, ~closed].sum() <= _MAX_BLOCKED * total:
        empty = closed
    for column in passed:  # the person with the camera walked through here
        empty[max(0, column - 1):column + 2] = True
    supported = ~empty & (own.sum(axis=0) >= _SUPPORT * own.sum() / grid[1]) & ((own > 0).sum(axis=0) >= _SUPPORT_ROWS)
    filled = supported | (~empty & solid)
    runs = []
    for start, end in _runs(~empty):
        columns = np.flatnonzero(filled[start:end])
        if supported[start:end].any() and columns[-1] + 1 - columns[0] >= _MIN_PIECE_COLUMNS:
            runs.append((start + int(columns[0]), start + int(columns[-1]) + 1))
    if not any(end - start >= _MIN_COLUMNS for start, end in runs):
        runs = []
    lintels = []
    for index in range(len(runs) - 1):  # the wall stays above a door and below a window
        left, right = runs[index][1], runs[index + 1][0]
        rows = np.flatnonzero(through[:, left:right].sum(axis=1) > 0.01 * through[:, left:right].sum())
        if not len(rows):
            continue
        low, high = int(rows[0]), int(rows[-1]) + 1
        span = (max(1, low), high - 1)  # row 0 holds floor points, the top row may hold the lintel
        if span[1] > span[0]:  # move the jambs from cell boundaries to where the points end
            left = _edge(at[0], at[1], left, span)
            right = -_edge(-at[0], at[1], -right, span)
            runs[index] = (runs[index][0], left)
            runs[index + 1] = (right, runs[index + 1][1])
        inner = (int(np.ceil(left)), int(right))  # whole columns of the opening
        for band in ((0, low), (high, grid[0])):
            # floor points along the foot of the wall are not a sill, nor ceiling points at its top a lintel
            bottom, top = (1.0 / _BINS, band[1]) if band[0] == 0 else (band[0], grid[0] - 1.0 / _BINS)
            body = (at[1] >= bottom) & (at[1] < top)
            part = at[0][body & (at[0] >= inner[0]) & (at[0] < inner[1])]
            if len(np.unique(part.astype(int))) >= 0.5 * max(1, inner[1] - inner[0]):
                # rays may cover only a part of the opening: pull the band back to where its points begin
                wide = body & (at[0] >= inner[0]) & (at[0] < inner[1])
                full = [row for row in range(*band)  # points in at least half of the half-columns
                        if len(np.unique((2 * at[0][wide & (at[1].astype(int) == row)]).astype(int)))
                        >= inner[1] - inner[0] > 0]
                if full:
                    band = (full[0], band[1]) if band[1] == grid[0] else (band[0], full[-1] + 1)
                if band[1] == grid[0] and inner[1] > inner[0]:
                    band = (-_edge(-at[1], at[0], -band[0], inner), band[1])
                lintels.append(((left, right), band))
    pieces = [_piece(surface, run, (0, grid[0]), grid, own) for run in runs]
    pieces += [_piece(surface, columns, band, grid, own) for columns, band in lintels]
    kept = []
    for piece in pieces:
        through, own, passed, total = _measure(piece, rays, margin, sources)
        through = _open_cells(through, own)
        if not len(passed) and through.sum() <= _MAX_BLOCKED * total and through.sum() <= _THROUGH * own.sum():
            kept.append(piece)
    return sorted(kept, key=lambda piece: piece["share"], reverse=True)


def open_walls(surfaces, points, cameras, found=()):
    """Trims or removes walls the camera passed through or saw a large part of the scene through.

    `found`: same surfaces before straightening. Floors, ceilings, and fronts are left alone.
    If there are too few cameras or rays, returns input.
    """
    if len({tuple(np.round(position, 6)) for position, _rotation, _frame in cameras}) < _MIN_FRAMES:
        return surfaces
    rays = visible_rays(points, cameras)
    if sum(len(seen) for _position, seen in rays) < _MIN_RAYS:
        return surfaces
    margin = scene_margin(points)
    points = np.asarray(points, dtype=np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    result = []
    for surface in surfaces:
        result += _cut(surface, rays, margin, _sources(surface, found, margin), points) if surface["kind"] == "wall" else [surface]
    return result


def scene_margin(points):
    """Distance from the wall plane to which a point still belongs."""
    points = np.asarray(points, dtype=np.float64)
    return _MARGIN * _scene_size(points[np.isfinite(points).all(axis=1)])
