# SPDX-License-Identifier: GPL-3.0-or-later
"""Ściany a to, co widziała kamera.

Przez prawdziwą ścianę kamera nie przechodzi i nie widać przez nią innych rzeczy.
Ścianę, która temu przeczy, ten moduł przycina do kawałków popartych jej własnymi
punktami; w przejściu zostaje otwór. Sam numpy.
"""

import numpy as np

_MIN_FRAMES = 5        # z mniejszej liczby różnych położeń kamery nic nie wynika
_MIN_RAYS = 1000       # ...i z mniejszej liczby promieni też
_CELLS = 48            # oczka bufora głębokości na dłuższym boku kadru
_SAME_DEPTH = 1.1      # punkt tyle razy dalej niż najbliższy w oczku jest zasłonięty
_MAX_POINTS = 60000    # z tylu punktów biegną promienie (bufor liczy się ze wszystkich)
_MARGIN = 0.03         # bliżej płaszczyzny (część rozmiaru sceny) punkt należy do ściany
_MAX_BLOCKED = 0.10    # ściana może zasłonić najwyżej taką część promieni z klatek, w których ją widać
_ROWS = 12             # oczka ściany na jej wysokość
_THROUGH = 2.0         # słup oczek jest pusty, gdy tyle razy więcej promieni go przebija niż w nim kończy
_SUPPORT = 0.25        # słup jest poparty od takiej części średniej liczby własnych punktów
_SUPPORT_ROWS = 3      # ...leżących na takiej części wysokości (listwa czy brzeg łóżka to nie ściana)
_SAME_COS = 0.94       # ściana przed prostowaniem jest obrócona o mniej niż 20 stopni
_MIN_COLUMNS = 3       # węższy kawałek ściany odpada, a węższa szczelina się zasklepia (ćwierć wysokości)


def visible_rays(points, cameras):
    """Punkty widoczne z każdej kamery: lista (położenie kamery, punkty N x 3).

    ``cameras``: krotki (położenie, obrót 3x3, kadr); kamera patrzy wzdłuż swojej osi -Z,
    a kadr to (x0, x1, y0, y1) w odległości 1 od niej.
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
    """Gdzie odcinki start -> end trafiają w prostokąt: (przebite, własne, u, v), u i v od 0 do 1.

    Własny odcinek kończy się na ścianie, przebity wyraźnie za nią.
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
    """Powierzchnie przed prostowaniem, z których powstała ściana.

    Prostowanie odsuwa pochyloną ścianę od jej własnych punktów, więc te punkty
    trzeba poznać po dawnej płaszczyźnie: nie świadczą, że widać coś za ścianą.
    """
    return [s for s in found if s["kind"] == surface["kind"] and s is not surface
            and float(s["normal"] @ surface["normal"]) >= _SAME_COS
            and abs(float(np.mean(s["corners"], axis=0) @ surface["normal"]) + surface["d"]) <= margin]


def _measure(surface, rays, margin, sources=()):
    """Promienie przebijające ścianę i kończące się na niej w jej oczkach, miejsca przejścia
    kamery i liczba promieni z klatek, w których ścianę widać."""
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
    """Jaka część promieni z klatek, w których widać ścianę, ją przebija."""
    through, _own, _passed, total = _measure(surface, rays, margin, sources)
    return float(through.sum()) / max(1, total)


def _runs(mask):
    """Odcinki [początek, koniec) samych prawd."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(int)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _piece(surface, columns, rows, grid, own):
    """Fragment ściany z podanych oczek."""
    corners = np.asarray(surface["corners"], dtype=np.float64)
    along, upward = corners[1] - corners[0], corners[3] - corners[0]
    (u0, u1), (v0, v1) = (np.array(columns) / grid[1], np.array(rows) / grid[0])
    part = own[rows[0]:rows[1], columns[0]:columns[1]].sum() / max(own.sum(), 1.0)
    return dict(surface, share=surface["share"] * float(part), corners=np.array(
        [corners[0] + u * along + v * upward for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]))


def _cut(surface, rays, margin, sources):
    """Kawałki ściany, które mają własne punkty i niczego nie zasłaniają."""
    through, own, passed, total = _measure(surface, rays, margin, sources)
    if not len(passed) and through.sum() <= _MAX_BLOCKED * total:
        return [surface]
    grid = own.shape
    empty = through.sum(axis=0) > _THROUGH * own.sum(axis=0)
    for start, end in _runs(empty):
        if end - start < _MIN_COLUMNS and start > 0 and end < grid[1]:
            empty[start:end] = False
    for column in passed:  # tędy przeszedł człowiek z kamerą
        empty[max(0, column - 1):column + 2] = True
    supported = ~empty & (own.sum(axis=0) >= _SUPPORT * own.sum() / grid[1]) & ((own > 0).sum(axis=0) >= _SUPPORT_ROWS)
    runs = []
    for start, end in _runs(~empty):
        columns = np.flatnonzero(supported[start:end])
        if len(columns) and columns[-1] + 1 - columns[0] >= _MIN_COLUMNS:
            runs.append((start + int(columns[0]), start + int(columns[-1]) + 1))
    pieces = [_piece(surface, run, (0, grid[0]), grid, own) for run in runs]
    for (_start, left), (right, _end) in zip(runs, runs[1:]):  # nad drzwiami i pod oknem ściana zostaje
        rows = np.flatnonzero(through[:, left:right].sum(axis=1) > 0.01 * through[:, left:right].sum())
        if not len(rows):
            continue
        for band in ((0, int(rows[0])), (int(rows[-1]) + 1, grid[0])):
            if (own[band[0]:band[1], left:right].sum(axis=0) > 0).mean() >= 0.5:
                pieces.append(_piece(surface, (left, right), band, grid, own))
    kept = []
    for piece in pieces:
        through, own, passed, total = _measure(piece, rays, margin, sources)
        if not len(passed) and through.sum() <= _MAX_BLOCKED * total and through.sum() <= _THROUGH * own.sum():
            kept.append(piece)
    return sorted(kept, key=lambda piece: piece["share"], reverse=True)


def open_walls(surfaces, points, cameras, found=()):
    """Przycina albo usuwa ściany, przez które kamera przeszła lub widziała dużą część sceny.

    ``found``: te same powierzchnie przed prostowaniem. Podłogi, sufitu i frontów nie rusza.
    Gdy kamer lub promieni jest za mało, zwraca wejście.
    """
    if len({tuple(np.round(position, 6)) for position, _rotation, _frame in cameras}) < _MIN_FRAMES:
        return surfaces
    rays = visible_rays(points, cameras)
    if sum(len(seen) for _position, seen in rays) < _MIN_RAYS:
        return surfaces
    margin = scene_margin(points)
    result = []
    for surface in surfaces:
        result += _cut(surface, rays, margin, _sources(surface, found, margin)) if surface["kind"] == "wall" else [surface]
    return result


def scene_margin(points):
    """Odległość od płaszczyzny ściany, do której punkt jeszcze do niej należy."""
    points = np.asarray(points, dtype=np.float64)
    return _MARGIN * _scene_size(points[np.isfinite(points).all(axis=1)])
