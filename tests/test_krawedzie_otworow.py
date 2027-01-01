"""Edges of door and passage openings cut by visibility.open_walls (NumPy only, no Blender)."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

_PATH = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud" / "visibility.py"
_spec = importlib.util.spec_from_file_location("autotrack_visibility", _PATH)
visibility = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(visibility)

W, H = 4.0, 2.5      # the tested wall
Y, DEPTH = 2.5, 5.0  # the tested wall stands at y = Y, the wall seen through it at y = DEPTH
TOLERANCE = 0.05

# name: (left edge, width, top edge); not multiples of the wall cell size, except for the last one
OPENINGS = {
    "door 0.8": (0.93, 0.80, 2.03),
    "door 0.9": (1.72, 0.90, 2.10),
    "door 1.0": (2.31, 1.00, 1.97),
    "passage 1.23": (0.69, 1.23, 2.07),
    "passage 1.5": (1.47, 1.50, 2.13),
    "door 1.0 on the cells": (1.40, 1.00, 2.08),
}


def _sheet(origin, u, v, step):
    """Points of a rectangle, its edges included."""
    origin, u, v = (np.array(x, dtype=float) for x in (origin, u, v))
    a, b = (np.linspace(0.0, 1.0, int(np.ceil(np.linalg.norm(x) / step)) + 1) for x in (u, v))
    a, b = np.meshgrid(a, b)
    return origin + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v


def _wall():
    corners = np.array([(0, Y, 0), (W, Y, 0), (W, Y, H), (0, Y, H)], dtype=float)
    normal = np.array([0.0, -1.0, 0.0])
    return {"kind": "wall", "normal": normal, "d": Y, "share": 0.1, "fitted": normal, "corners": corners}


def _cameras():
    """Walking sideways in front of the wall, looking at it (+Y)."""
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    return [(np.array((x, 0.5, 1.5)), rotation, (-0.9, 0.9, -0.7, 0.7)) for x in np.linspace(0.6, 3.4, 24)]


def _scene(wall_sheets, step):
    """Floor, a tall wall behind (so that it is seen up to the lintel) and the given parts of the tested wall."""
    return np.concatenate([_sheet((0, 0, 0), (W, 0, 0), (0, DEPTH, 0), step),
                           _sheet((0, DEPTH, 0), (W, 0, 0), (0, 0, 3.5), step)] + wall_sheets)


def _covered(pieces, x, z):
    return any(p["corners"][0][0] <= x <= p["corners"][1][0]
               and p["corners"][0][2] <= z <= p["corners"][2][2] for p in pieces)


class OpeningEdgesTest(unittest.TestCase):
    def test_every_edge_is_within_5_cm(self):
        for name, (left, width, top) in OPENINGS.items():
            with self.subTest(name):
                right, step = left + width, 0.02
                points = _scene([_sheet((0, Y, 0), (left, 0, 0), (0, 0, H), step),
                                 _sheet((right, Y, 0), (W - right, 0, 0), (0, 0, H), step),
                                 _sheet((left, Y, top), (width, 0, 0), (0, 0, H - top), step)], step)
                pieces = visibility.open_walls([_wall()], points, _cameras())
                # measured on a 5 mm raster, so the result does not depend on how the wall is split
                middle = left + width / 2
                xs, zs = np.arange(0.0025, W, 0.005), np.arange(0.0025, H, 0.005)
                across = np.array([_covered(pieces, x, 1.0) for x in xs])
                upward = np.array([_covered(pieces, middle, z) for z in zs])
                self.assertFalse(_covered(pieces, middle, 1.0), "no opening at all")
                self.assertTrue(_covered(pieces, middle, H - 0.02), "no wall above the opening")
                low = zs < 1.0
                found = {"left": xs[across & (xs < middle)].max(), "right": xs[across & (xs > middle)].min(),
                         "top": zs[upward & ~low].min() - 0.0025,
                         # the passage reaches the floor: nothing of the wall may be left in it
                         "bottom": zs[upward & low].max() + 0.0025 if (upward & low).any() else 0.0}
                errors = {edge: float(found[edge] - true) for edge, true in
                          (("left", left), ("right", right), ("top", top), ("bottom", 0.0))}
                report = ", ".join(f"{edge} {100 * error:+.1f} cm" for edge, error in errors.items())
                self.assertLessEqual(max(map(abs, errors.values())), TOLERANCE, report)


class NoFalseOpeningTest(unittest.TestCase):
    """Controls: a solid wall stays solid."""

    def _solid(self, points):
        pieces = visibility.open_walls([_wall()], points, _cameras())
        holes = [(round(float(x), 2), round(float(z), 2)) for x in np.arange(0.1, W, 0.05)
                 for z in np.arange(0.1, H, 0.05) if not _covered(pieces, x, z)]
        self.assertEqual(holes, [])

    def test_full_wall_has_no_opening(self):
        self._solid(_scene([_sheet((0, Y, 0), (W, 0, 0), (0, 0, H), 0.02)], 0.02))

    def test_sparse_wall_gets_no_false_opening(self):
        for step in (0.05, 0.08):
            with self.subTest(step=step):
                self._solid(_scene([_sheet((0, Y, 0), (W, 0, 0), (0, 0, H), step)], step))


if __name__ == "__main__":
    unittest.main()
