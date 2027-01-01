# SPDX-License-Identifier: GPL-3.0-or-later
"""Układanie wykrytych ścian w równy pokój (tylko NumPy, bez bpy).

Wszystkie progi długości są ułamkami wysokości pokoju, bo skala filmu nie
zawsze jest metrowa.
"""

import math

import numpy as np

from .walls import _cross, _dot, _perpendicular_basis, _unit

_SNAP_ANGLE = math.radians(12.0)   # ściana tak blisko głównego kierunku ustawia się dokładnie w nim
_MERGE_ANGLE = math.radians(8.0)   # największy kąt między kawałkami jednej skośnej ściany
_CORNER_ANGLE = math.radians(15.0)  # ściany bliższe równoległości nie mają wspólnego rogu
_MERGE_GAP_H = 0.08    # odstęp płaszczyzn jednej ściany; większy to front albo uskok (jak _FRONT_GAP_H)
_MERGE_ALONG_H = 0.20  # przerwa wzdłuż ściany, którą wolno zasłonić (węższa niż drzwi)
_CORNER_H = 0.22       # o tyle najwyżej przesuwa się koniec ściany do rogu (drzwi to ok. 0,35)
_FLOOR_H = 0.30        # o tyle podłoga/sufit można opuścić pod ścianę bez doklejania
_PASS_H = 0.15         # ściana wystająca dalej za przecięcie biegnie dalej: druga tylko do niej dochodzi
_FRONT_DROP_H = 0.25   # front zaczynający się niżej nad podłogą sięga do niej
_MIN_KEPT = 0.5        # róg nie może zabrać ścianie więcej niż połowy długości


def _valid(surface):
    """Kopia powierzchni z tablicami NumPy albo None, gdy dane są uszkodzone."""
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
    """Najkrótszy obrót od kąta b do a, z dokładnością do okresu."""
    return (a - b + 0.5 * period) % period - 0.5 * period


def _main_direction(pieces):
    """Kierunek (mod 90 stopni), przy którym leży najwięcej ścian, ważony ich udziałem."""
    quarter = 0.5 * math.pi
    best = None
    for start in pieces:
        near = [(p["weight"], _turn(p["angle"], start["angle"], quarter)) for p in pieces]
        near = [(w, t) for w, t in near if abs(t) <= _SNAP_ANGLE]
        total = sum(w for w, _ in near)
        if best is None or total > best[0]:
            best = (total, start["angle"] + sum(w * t for w, t in near) / total)
    return best[1]


def _common_level(values, weights):
    """Mediana ważona; przy co najmniej 3 ścianach żadna sama nie ma większości."""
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
    """Normalna i kierunek wzdłuż ściany w rzucie z góry (u = up x n)."""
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
    """Odstęp płaszczyzn dwóch kawałków jednej ściany albo None, gdy to różne ściany."""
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
    """Łączy kawałki tej samej ściany, zaczynając od najbliższych sobie."""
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
    """Dociąga lub przycina końce sąsiednich ścian do linii ich przecięcia.

    Gdy jedna ze ścian biegnie daleko za przecięcie, zostaje cała, a rusza się
    tylko koniec drugiej."""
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
    """Układa powierzchnie z ``walls.find_surfaces`` w równy pokój.

    Zwraca nową listę w tym samym formacie: podłoga, sufit, potem ściany i
    fronty od największych. Wejścia nie zmienia; uszkodzone powierzchnie (NaN)
    pomija. Podłogi ani sufitu, których nie wykryto, nie dodaje.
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
        if math.hypot(x, y) < 0.5:  # to nie jest pionowa powierzchnia
            continue
        piece = {"kind": s["kind"], "angle": math.atan2(y, x), "snapped": False, "source": s,
                 "share": s["share"], "weight": max(s["share"], 1e-9),
                 "z0": float(c[:, 2].min()), "z1": float(c[:, 2].max())}
        along = c[:, :2] @ _axes(piece)[1]
        _set_line(piece, c[:, :2].mean(axis=0), 0.5 * float(along.max() - along.min()))
        pieces.append(piece)

    # --- Kawałki jednej ściany łączone przed ustawieniem ----------------------
    measured = [p for p in pieces if p["kind"] == "wall"] or pieces
    weights = [p["weight"] for p in measured]
    if pieces:
        pieces = _merge(pieces, float(np.median([p["z1"] - p["z0"] for p in pieces])))

    # --- Główny kierunek pokoju ---------------------------------------------
    main = None
    if pieces:
        main = _main_direction(pieces)
        for p in pieces:
            turn = _turn(p["angle"], main, 0.5 * math.pi)
            if abs(turn) <= _SNAP_ANGLE:
                center, half = _center(p), 0.5 * (p["hi"] - p["lo"])
                p["angle"], p["snapped"] = p["angle"] - turn, True
                _set_line(p, center, half)

    # --- Wspólna wysokość ---------------------------------------------------
    levels = {}
    for s, c in flats:
        levels.setdefault(s["kind"], float(c[:, 2].mean()))
    floor, ceiling = levels.get("floor"), levels.get("ceiling")
    bottom = top = height = None
    if measured:  # z kawałków przed łączeniem: połączona ściana przejęłaby ich skrajne wysokości
        bottom = floor if floor is not None else _common_level([p["z0"] for p in measured], weights)
        tops = [p["z1"] for p in measured]
        top = ceiling if ceiling is not None else (max(tops) if len(tops) < 3 else _common_level(tops, weights))
        height = top - bottom
        own = float(np.median([p["z1"] - p["z0"] for p in measured]))
        if height < 0.5 * own:  # sprzeczne poziomy: ściany zostają przy swoich wysokościach
            bottom = top = None
            height = own

    # --- Ściany -------------------------------------------------------------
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

    # --- Podłoga i sufit ----------------------------------------------------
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
                # Trochę za ścianą to szum; dalej to prawdziwa podłoga, np. za drzwiami.
                if w_hi - w_lo > _FLOOR_H * height:
                    lo = w_lo if lo >= w_lo - _FLOOR_H * height else lo
                    hi = w_hi if hi <= w_hi + _FLOOR_H * height else hi
            sides.append((lo, hi))
        (u0, u1), (v0, v1) = sides
        rows = [(*(a * u + b * v), level) for a, b in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
        sign = 1.0 if _dot(s["normal"], up) >= 0.0 else -1.0
        result.append(dict(s, normal=sign * up, d=-sign * level, corners=world(rows)))
    return result + uprights
