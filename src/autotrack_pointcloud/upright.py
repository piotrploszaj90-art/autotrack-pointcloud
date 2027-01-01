# SPDX-License-Identifier: GPL-3.0-or-later
"""Pion sceny z podłogi, sufitu i ścian znalezionych w siatce (sam NumPy, bez bpy).

Szukany jest kierunek, do którego podłoga i sufit są prostopadłe, a ściany
równoległe. Siatka głębi bywa wygięta: na filmie sali lekcyjnej jej blaty
i ściany odbiegały od pionu widocznego w obrazie o 2-15 stopni, każde inaczej,
a pion toru kamery tylko o 2-3. Dlatego liczy się zgodność powierzchni: pewność
jest duża tylko wtedy, gdy wszystkie wskazują ten sam pion i jest ich więcej,
niż potrzeba do jego wyliczenia.
"""

import math

import numpy as np

_WORST = 6.0        # stopnie: przy takiej niezgodności jednej powierzchni pewność spada do 0
_ENOUGH_SHARE = 0.3  # część siatki, którą powierzchnie mają pokrywać
_MIN_GAP = 0.02     # poniżej tego kierunek nie jest wyznaczony (np. same ściany równoległe)
_PASSES = 4
_UNSURE = 0.4       # najwyższa pewność bez nadmiarowej powierzchni do sprawdzenia
_SAME_DEG = 10.0    # stopnie: płaszczyzny bliżej niż to wskazują ten sam kąt pionu
_SAME_COS = math.cos(math.radians(_SAME_DEG))


def _unit(v):
    v = np.asarray(v, dtype=np.float64).reshape(3)
    length = float(np.sqrt(np.sum(v * v)))
    return v / length if math.isfinite(length) and length > 1e-12 else np.array([0.0, 0.0, 1.0])


def _fitted_normal(surface):
    """Kierunek normalnej ``fitted``; ``None``, gdy jest zerowa, NaN-owa albo nieskończona."""
    v = np.asarray(surface["fitted"], dtype=np.float64).reshape(3)
    if not bool(np.all(np.isfinite(v))):
        return None
    length = float(np.sqrt(np.sum(v * v)))
    return v / length if length > 1e-12 else None


def angle(a, b):
    """Kąt między kierunkami w stopniach."""
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.sum(_unit(a) * _unit(b)))))))


def up_from_surfaces(surfaces, up=(0.0, 0.0, 1.0)):
    """``(pion, pewność 0-1)`` najlepiej pasujący do wyniku ``walls.find_surfaces``."""
    base = _unit(up)
    used = [s for s in surfaces if _fitted_normal(s) is not None]
    total = sum(float(s["share"]) for s in used)
    if total <= 0.0:
        return base, 0.0
    matrix = np.zeros((3, 3))
    checks = 0
    flats = []  # osie policzonych płaszczyzn poziomych: podłoga i sufit w jednej osi to jedno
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
    # Dwa kąty pionu: dwie ściany albo sama podłoga pasują zawsze, więc niczego nie potwierdzają.
    return result, confidence if checks >= 3 else min(confidence, _UNSURE)


def estimate_up(find, up=(0.0, 0.0, 1.0), max_tilt=20.0):
    """``(pion, pewność 0-1)`` sceny; bez wyniku zwraca ``up`` i 0.

    ``find(up)`` zwraca powierzchnie z ``walls.find_surfaces`` dla danego pionu.
    Po poprawieniu pionu szuka się ich jeszcze raz, bo mocno pochylone mogły
    zostać za pierwszym razem pominięte.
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
