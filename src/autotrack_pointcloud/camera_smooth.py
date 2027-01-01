# SPDX-License-Identifier: GPL-3.0-or-later
"""Wygładzanie ruchu kamery (sam NumPy, bez bpy).

``smooth_path`` usuwa drganie klatka do klatki: w każdym miejscu dopasowuje
parabolę do sąsiednich klatek względem ich numerów. Dopasowanie jest odporne:
pojedyncza zła klatka nie ciągnie sąsiadów i sama wraca na tor, a szybki zwrot
i start-stop zostają, bo tor jest wtedy brany z jednej strony zmiany.

Samo przesunięcie kamery rozjechałoby chmurę punktów z obrazem. ``hold_view``
obraca więc przesuniętą kamerę tak, żeby punkty znów trafiały w swoje miejsca.
"""

import numpy as np

_MIN_SEGMENT = 5
_MIN_GAP = 8          # przerwa w numerach klatek, która zawsze jest jeszcze łączona
_GAP_STEPS = 4.0      # ... i ta sama granica w typowych odstępach klatek
_ITERATIONS = 6
_OUTLIER = 4.5        # odchyłki większe od tylu median nie liczą się w dopasowaniu
_ONE_SIDED = 0.3      # błąd toru z jednej strony musi być mniejszy od tej części błędu z obu
_BAD_FRAME = 4.0      # o ile mocniej poprawiana jest klatka leżąca poza torem


def _unit_quats(q):
    norm = np.linalg.norm(q, axis=1)
    bad = ~np.isfinite(norm) | (norm < 1e-12)
    out = q / np.where(bad, 1.0, norm)[:, None]
    out[bad] = (1.0, 0.0, 0.0, 0.0)
    # Znak zgodny z poprzednią klatką: q i -q to ten sam obrót.
    for i in range(1, len(out)):
        if out[i] @ out[i - 1] < 0.0:
            out[i] = -out[i]
    return out


def _segments(frames):
    """Zakresy (od, do) klatek bez dużej przerwy w numerach."""
    if len(frames) < 2:
        return [(0, len(frames))]
    steps = np.diff(frames)
    limit = max(_MIN_GAP, _GAP_STEPS * float(np.median(steps)))
    cuts = [0] + [int(i) + 1 for i in np.nonzero(steps > limit)[0]] + [len(frames)]
    return list(zip(cuts[:-1], cuts[1:]))


def _robust_fit(basis, values, kernel, start):
    """(wartość w t = 0, wagi odporne, koszt) paraboli dopasowanej z pominięciem odstających klatek."""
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
    """Średnia odchyłka lepiej pasującej połowy klatek."""
    return float(np.mean(np.sort(residual)[:(len(residual) + 1) // 2]))


def _smooth(frames, values, counts, strength, half):
    n = len(frames)
    out = values.copy()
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
        # Przy nagłej zmianie ruchu lepiej pasuje tor z jednej jej strony.
        cost = _ONE_SIDED * _best_half(residual)
        for side in (t <= 0.0, t >= 0.0):
            if side.sum() < _MIN_SEGMENT:
                continue
            fit_s, robust_s, residual_s = _robust_fit(basis, values[near], kernel, side.astype(np.float64))
            if _best_half(residual_s) < cost:
                fit, robust, cost = fit_s, robust_s, _best_half(residual_s)
        # Przy typowej liczbie punktów klatka przesuwa się o `strength` drogi do toru, przy większej mniej.
        power = typical / max(float(counts[i]), 1.0) * (1.0 + _BAD_FRAME * (1.0 - robust[i - lo]))
        out[i] += (1.0 - (1.0 - strength) ** power) * (fit - out[i])
    return out


def smooth_path(frames, positions, quaternions, counts, strength=0.5, half=7):
    """Wygładzone (pozycje, kwaterniony) w kolejności wejścia.

    ``strength`` 0 zostawia dane bez zmian, 1 kładzie klatki na wygładzonym
    torze. ``half`` to liczba sąsiednich klatek branych z każdej strony.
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
    """Średnia odległość (px) rzutów punktów od ich miejsc w obrazie."""
    return float(np.mean(np.linalg.norm(_project(lens, rotation, position, xyz)[1] - xy, axis=1)))


def hold_view(lens, rotation, position, xyz, xy, iterations=4):
    """Obrót (świat -> kamera, osie COLMAP-a), przy którym punkty `xyz` widziane z `position` trafiają w `xy`.

    ``lens`` to (ogniskowa px, cx, cy, k1, k2), ``rotation`` to obrót początkowy.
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
