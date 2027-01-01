# SPDX-License-Identifier: GPL-3.0-or-later
"""Sprawdza kamerę klatki dopasowaniami par klatek z bazy COLMAP-a (NumPy i sqlite3, bez bpy).

Zweryfikowane dopasowania dwóch klatek nie zależą od punktów 3D, więc mówią, która z dwóch
kamer tej samej klatki lepiej pasuje do obrazu.
"""

import os
import sqlite3
from pathlib import Path

import numpy as np

_MAX_IMAGE_ID = 2147483647
MIN_MATCHES = 8      # mniej dopasowań pary nic nie mówi
MAX_PAIRS = 8        # tyle najbliższych klatek wystarczy
CLEARLY = 1.25       # tyle razy mniejszy błąd to wyraźna różnica


def _rays(lens, xy):
    f, cx, cy, k1, k2 = lens
    seen = (xy - (cx, cy)) / f
    flat = seen.copy()
    for _ in range(15):
        r2 = np.sum(flat * flat, axis=1, keepdims=True)
        flat = seen / (1.0 + r2 * (k1 + k2 * r2))
    return np.column_stack([flat, np.ones(len(flat))])


def epipolar_errors(lens, first, second, xy_first, xy_second):
    """Błąd Sampsona (px) dopasowań między kamerami (obrót świat -> kamera, pozycja), pusty bez ruchu kamery."""
    (ra, pa), (rb, pb) = first, second
    turn, move = rb @ ra.T, rb @ (pa - pb)
    size = np.linalg.norm(move)
    if not size > 1e-12:
        return np.zeros(0)
    x, y, z = move / size
    essential = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]) @ turn
    a, b = _rays(lens, xy_first), _rays(lens, xy_second)
    la, lb = a @ essential.T, b @ essential
    slope = np.sqrt(la[:, 0] ** 2 + la[:, 1] ** 2 + lb[:, 0] ** 2 + lb[:, 1] ** 2)
    return lens[0] * np.abs(np.sum(b * la, axis=1)) / np.maximum(slope, 1e-12)


class PairMatches:
    """Zweryfikowane dopasowania z bazy, otwartej tylko do odczytu."""

    def __init__(self, database):
        if not os.path.isfile(database):
            raise FileNotFoundError(database)
        self._con = sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            self._ids = dict(self._con.execute("SELECT name, image_id FROM images"))
            names = {image_id: name for name, image_id in self._ids.items()}
            self._pairs = {}
            for (pair_id,) in self._con.execute("SELECT pair_id FROM two_view_geometries WHERE rows >= ?",
                                                (MIN_MATCHES,)):
                second = pair_id % _MAX_IMAGE_ID
                first = (pair_id - second) // _MAX_IMAGE_ID
                if first in names and second in names:
                    self._pairs.setdefault(names[first], {})[names[second]] = (pair_id, 0)
                    self._pairs.setdefault(names[second], {})[names[first]] = (pair_id, 1)
        except Exception:
            self._con.close()
            raise

    def close(self):
        self._con.close()

    def partners(self, name):
        return set(self._pairs.get(name, ()))

    def _keypoints(self, name):
        rows, cols, blob = self._con.execute("SELECT rows, cols, data FROM keypoints WHERE image_id = ?",
                                             (self._ids[name],)).fetchone()
        return np.frombuffer(blob, np.float32).reshape(rows, cols)[:, :2].astype(np.float64)

    def between(self, name, other):
        """Piksele tych samych miejsc w klatkach `name` i `other`."""
        pair_id, side = self._pairs[name][other]
        rows, blob = self._con.execute("SELECT rows, data FROM two_view_geometries WHERE pair_id = ?",
                                       (pair_id,)).fetchone()
        index = np.frombuffer(blob, np.uint32).reshape(rows, 2)
        return self._keypoints(name)[index[:, side]], self._keypoints(other)[index[:, 1 - side]]


def compare(pairs, lens, name, solved, filled, others):
    """(mediana błędu kamery `solved`, kamery `filled`, liczba dopasowań); (None, None, 0) bez dopasowań.

    ``others`` to lista (nazwa, kamera) klatek, z którymi porównujemy.
    """
    errors = [], []
    for other, camera in others:
        xy, xy_other = pairs.between(name, other)
        for found, own in zip(errors, (solved, filled)):
            found.append(epipolar_errors(lens, own, camera, xy, xy_other))
    counts = [sum(len(part) for part in found) for found in errors]
    if min(counts) < MIN_MATCHES:
        return None, None, 0
    first, second = (float(np.median(np.concatenate(found))) for found in errors)
    return first, second, min(counts)
