# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks a frame's camera with frame pair matches from the COLMAP database (NumPy and sqlite3, no bpy).

Verified matches of two frames do not depend on 3D points, so they say which of two
cameras of the same frame fits the image better.
"""

import os
import sqlite3
from pathlib import Path

import numpy as np

_MAX_IMAGE_ID = 2147483647
MIN_MATCHES = 8      # a pair with fewer matches tells nothing
MAX_PAIRS = 8        # this many nearest frames are enough
CLEARLY = 1.25       # an error this many times smaller is a clear difference


def _rays(lens, xy):
    f, cx, cy, k1, k2 = lens
    seen = (xy - (cx, cy)) / f
    flat = seen.copy()
    for _ in range(15):
        r2 = np.sum(flat * flat, axis=1, keepdims=True)
        flat = seen / (1.0 + r2 * (k1 + k2 * r2))
    return np.column_stack([flat, np.ones(len(flat))])


def epipolar_errors(lens, first, second, xy_first, xy_second):
    """Sampson error (px) of matches between cameras (world -> camera rotation, position); empty without camera motion."""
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
    """Verified matches from the database, opened read-only."""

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
    """(median error of camera `solved`, of camera `filled`, number of matches); (None, None, 0) without matches.

    ``others`` is a list of (name, camera) of the frames to compare with.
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
