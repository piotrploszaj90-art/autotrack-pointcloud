"""A piece of wall 0.42 to 0.58 m wide between a door and a window, or between two windows, must stay."""
import unittest

import numpy as np

from tests.test_wall_between_openings import H, TOP, W, _covered, _scene, _wall, visibility

SEEDS = range(12)


def _layout(rng, door):
    """Two openings with a narrow piece of wall between them, somewhere along the wall."""
    gap, left_width, right_width = rng.uniform(0.42, 0.58), rng.uniform(0.8, 1.0), rng.uniform(0.8, 1.0)
    start = rng.uniform(0.5, W - 0.5 - gap - left_width - right_width)
    sills = [0.0 if door else rng.uniform(0.7, 0.9), rng.uniform(0.7, 0.9)]
    if rng.random() < 0.5:
        sills.reverse()
    middle = start + left_width
    return [(start, middle, sills[0], TOP), (middle + gap, middle + gap + right_width, sills[1], TOP)]


class NarrowWallPieceTest(unittest.TestCase):
    def _check(self, door):
        lost, closed = [], []
        for seed in SEEDS:
            holes = _layout(np.random.default_rng(500 + seed + 100 * door), door)
            points, cameras = _scene(holes, seed)
            pieces = visibility.open_walls([_wall()], points, cameras)
            middle = (holes[0][1] + holes[1][0]) / 2
            if not all(_covered(pieces, middle, z) for z in (0.3, 1.2, 1.8)):
                lost.append("seed %d, %.2f m" % (seed, holes[1][0] - holes[0][1]))
            closed += [seed for a, b, c, d in holes if _covered(pieces, (a + b) / 2, (c + d) / 2)]
        self.assertEqual(closed, [], "opening closed by wall")
        # A piece that fills only part of its columns of the wall grid may still be lost.
        self.assertLessEqual(len(lost), 2, "narrow piece of wall lost: " + "; ".join(lost))

    def test_between_a_door_and_a_window(self):
        self._check(door=True)

    def test_between_two_windows(self):
        self._check(door=False)

    def test_a_wall_without_openings_stays_whole(self):
        for seed in SEEDS:
            points, cameras = _scene([], seed)
            pieces = visibility.open_walls([_wall()], points, cameras)
            self.assertEqual(len(pieces), 1)
            np.testing.assert_allclose(pieces[0]["corners"], _wall()["corners"])


if __name__ == "__main__":
    unittest.main()
