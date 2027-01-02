"""A passage from floor to ceiling must not get a false beam under the ceiling."""

import unittest

import numpy as np

from tests.test_visibility import _cameras, _sheet, _surface, visibility


def _open(height, noise=0.0, lintel=False):
    """Pieces of the wall y=3 (6 m wide, passage x 2-4) with the room going on to y=6."""
    sheets = [((0, 0, 0), (6, 0, 0), (0, 6, 0)),
              ((0, 0, height), (6, 0, 0), (0, 6, 0)),
              ((0, 6, 0), (6, 0, 0), (0, 0, height)),
              ((0, 3, 0), (2, 0, 0), (0, 0, height)),
              ((4, 3, 0), (2, 0, 0), (0, 0, height))]
    if lintel:
        sheets.append(((2, 3, 2.1), (2, 0, 0), (0, 0, height - 2.1)))
    points = np.concatenate([_sheet(*sheet) for sheet in sheets])
    points += np.random.default_rng(3).normal(0.0, noise, points.shape)
    wall = _surface("wall", (0, 3, 0), (6, 0, 0), (0, 0, height))
    return visibility.open_walls([wall], points, _cameras((2.6, 0.5, 1.5), (3.4, 0.5, 1.5)))


def _boxes(pieces):
    """(x0, x1, z0, z1) of each piece, left to right."""
    return sorted(tuple(round(float(c), 2) for c in (p["corners"][0][0], p["corners"][1][0],
                                                   p["corners"][0][2], p["corners"][2][2]))
                  for p in pieces)


class FullHeightOpeningTest(unittest.TestCase):
    def _check_two_sides(self, height, noise=0.0):
        boxes = _boxes(_open(height, noise))
        self.assertEqual(len(boxes), 2, boxes)
        self.assertAlmostEqual(boxes[0][1], 2.0, delta=0.2)
        self.assertAlmostEqual(boxes[1][0], 4.0, delta=0.2)

    def test_no_beam_over_full_height_passage(self):
        # Some noise is needed: ceiling points lying exactly on the top edge are not counted.
        self._check_two_sides(2.5, noise=0.003)

    def test_no_beam_with_noise_and_higher_room(self):
        self._check_two_sides(3.0, noise=0.01)

    def test_real_lintel_stays(self):
        boxes = _boxes(_open(2.5, lintel=True))
        self.assertEqual(len(boxes), 3, boxes)
        self.assertAlmostEqual(boxes[1][2], 2.1, delta=0.1)
        self.assertAlmostEqual(boxes[1][3], 2.5, delta=0.1)


if __name__ == "__main__":
    unittest.main()
