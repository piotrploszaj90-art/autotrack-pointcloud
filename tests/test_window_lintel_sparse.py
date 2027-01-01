"""A sparse point cloud must not lose the wall above or below a window (NumPy only, no Blender)."""

import unittest

import numpy as np

from tests.test_krawedzie_otworow import DEPTH, H, W, Y, _cameras, _covered, _sheet, _wall, visibility

SPARSE = (0.06, 0.09)  # range of point spacing, metres
DENSE = (0.02, 0.04)
SEEDS = range(24)


def _case(seed, spacing, open_to_top=False):
    """Window chosen by the seed: its shape and the points of the scene, with a wall behind it."""
    rng = np.random.default_rng(seed)
    step, noise = rng.uniform(*spacing), float(rng.choice([0.0, 0.005]))
    width = rng.uniform(0.7, 1.7)
    left = rng.uniform(0.5, W - width - 0.5)
    sill, top = rng.uniform(0.6, 1.0), rng.uniform(1.8, 2.2)
    if open_to_top:
        top = H
    sheets = [_sheet((0, 0, 0), (W, 0, 0), (0, DEPTH, 0), step),
              _sheet((0, Y, 0), (left, 0, 0), (0, 0, H), step),
              _sheet((left + width, Y, 0), (W - left - width, 0, 0), (0, 0, H), step),
              _sheet((left, Y, 0), (width, 0, 0), (0, 0, sill), step),
              _sheet((0, DEPTH, 0), (W, 0, 0), (0, 0, 3.5), step)]
    if not open_to_top:
        sheets.append(_sheet((left, Y, top), (width, 0, 0), (0, 0, H - top), step))
    points = np.concatenate(sheets)
    points = points + rng.normal(0.0, noise, points.shape)
    shape = f"left {left:.2f}, width {width:.2f}, sill {sill:.2f}, top {top:.2f}, step {step:.3f}, noise {noise}"
    return left + width / 2, width, sill, top, shape, points


def _sides_lost(pieces, middle, z, width):
    """Sides of the opening with no wall halfway between the wall end and the opening edge."""
    left, right = middle - width / 2, middle + width / 2
    return [name for name, x in (("left", left / 2), ("right", (right + W) / 2)) if not _covered(pieces, x, z)]


def _full_wall(seed, spacing):
    """The scene of _case without a window."""
    rng = np.random.default_rng(seed)
    step, noise = rng.uniform(*spacing), float(rng.choice([0.0, 0.005]))
    points = np.concatenate([_sheet((0, 0, 0), (W, 0, 0), (0, DEPTH, 0), step),
                             _sheet((0, Y, 0), (W, 0, 0), (0, 0, H), step),
                             _sheet((0, DEPTH, 0), (W, 0, 0), (0, 0, 3.5), step)])
    return f"step {step:.3f}, noise {noise}", points + rng.normal(0.0, noise, points.shape)


class SparseWindowTest(unittest.TestCase):
    def _check_kept(self, spacing):
        for seed in SEEDS:
            middle, width, sill, top, shape, points = _case(seed, spacing)
            with self.subTest(seed=seed, window=shape):
                pieces = visibility.open_walls([_wall()], points, _cameras())
                missing = [name for name, z in (("below", 0.1), ("above", H - 0.02))
                           if not _covered(pieces, middle, z)]
                self.assertFalse(_covered(pieces, middle, (sill + top) / 2), "no opening at all")
                missing += _sides_lost(pieces, middle, (sill + top) / 2, width)
                self.assertEqual(missing, [], "wall lost around the window")

    def test_sparse_points_keep_wall_above_and_below(self):
        self._check_kept(SPARSE)

    def test_dense_points_keep_wall_above_and_below(self):
        self._check_kept(DENSE)

    def test_opening_up_to_the_top_gets_no_wall_above(self):
        for spacing in (SPARSE, DENSE):
            for seed in SEEDS:
                middle, width, sill, top, shape, points = _case(seed, spacing, open_to_top=True)
                with self.subTest(seed=seed, window=shape):
                    pieces = visibility.open_walls([_wall()], points, _cameras())
                    covered = [z for z in (sill + 0.3, 2.0, 2.3, H - 0.02) if _covered(pieces, middle, z)]
                    self.assertEqual(covered, [], "wall made up above the window")
                    lost = _sides_lost(pieces, middle, (sill + top) / 2, width)
                    if not _covered(pieces, middle, 0.1):
                        lost.append("below")
                    self.assertEqual(lost, [], "wall lost around the opening")

    def test_full_wall_stays_in_one_piece(self):
        for spacing in (SPARSE, DENSE):
            for seed in SEEDS:
                shape, points = _full_wall(seed, spacing)
                with self.subTest(seed=seed, spacing=spacing, wall=shape):
                    self.assertEqual(len(visibility.open_walls([_wall()], points, _cameras())), 1)


if __name__ == "__main__":
    unittest.main()
