"""A narrow piece of wall between two openings, or between an opening and a corner, must stay (NumPy only)."""

import unittest

import numpy as np

from tests.test_krawedzie_otworow import DEPTH, H, W, Y, _cameras, _covered, _sheet, _wall, visibility

SEEDS = range(6)
HEIGHTS = (0.3, 1.2, 2.3)
TOP = 2.05  # top of every opening


def _inside(x, z, holes):
    mask = np.zeros(x.shape, dtype=bool)
    for a, b, c, d in holes:
        mask |= (x > a) & (x < b) & (z > c) & (z < d)
    return mask


def _scene(holes, seed):
    """Points of a room seen through the openings, only those some camera really sees."""
    rng = np.random.default_rng(seed)
    step = float(rng.choice([0.03, 0.05]))
    front = _sheet((0, Y, 0), (W, 0, 0), (0, 0, H), step)
    front = front[~_inside(front[:, 0], front[:, 2], holes)]
    points = np.concatenate([front, _sheet((-1, 0, 0), (W + 2, 0, 0), (0, DEPTH, 0), step),
                             _sheet((-3, DEPTH, 0), (W + 6, 0, 0), (0, 0, 3.5), step)])
    cameras = _cameras()
    seen = np.zeros(len(points), dtype=bool)
    for position, rotation, (x0, x1, y0, y1) in cameras:
        local = (points - position) @ rotation
        depth = -local[:, 2]
        ray = points - position
        with np.errstate(all="ignore"):
            x, y = local[:, 0] / depth, local[:, 1] / depth
            visible = (depth > 0.1) & (x > x0) & (x < x1) & (y > y0) & (y < y1)
            t = (Y - position[1]) / ray[:, 1]
            at = position + t[:, None] * ray
        hit = (t > 0) & (t < 0.999) & (at[:, 0] > 0) & (at[:, 0] < W) & (at[:, 2] > 0) & (at[:, 2] < H)
        seen |= visible & ~(hit & ~_inside(at[:, 0], at[:, 2], holes))
    points = points[seen]
    return points + rng.normal(0.0, float(rng.choice([0.0, 0.005])), points.shape), cameras


# (cloud seed, openings as (left, right, bottom, top)): door on the left, on the right, various widths
DOOR_AND_WINDOW = (
    (14, [(0.74, 1.54, 0.0, TOP), (2.09, 3.0, 0.88, TOP)]),
    (23, [(0.57, 1.37, 0.0, TOP), (1.89, 2.7, 0.67, TOP)]),
    (32, [(0.55, 1.55, 0.0, TOP), (2.1, 3.16, 0.88, TOP)]),
    (17, [(0.77, 1.72, 0.72, TOP), (2.26, 3.26, 0.0, TOP)]),
)


def _two_windows(rng):
    gap, width, sill = rng.uniform(0.5, 0.7), rng.uniform(0.8, 1.0), rng.uniform(0.7, 0.9)
    left = (W - 2 * width - gap) / 2
    return [(left, left + width, sill, TOP), (left + width + gap, left + 2 * width + gap, sill, TOP)]


class WallBetweenOpeningsTest(unittest.TestCase):
    def _cases(self, layouts):
        """`layouts`: pairs (cloud seed, openings), or a function making openings from a generator."""
        if callable(layouts):
            layouts = [(seed, layouts(np.random.default_rng(100 + seed))) for seed in SEEDS]
        for seed, holes in layouts:
            points, cameras = _scene(holes, seed)
            label = [tuple(round(float(v), 2) for v in h) for h in holes]
            yield f"seed {seed}, openings {label}", holes, visibility.open_walls([_wall()], points, cameras)

    def _check_pieces(self, layouts):
        failures = []
        for shape, holes, pieces in self._cases(layouts):
            edges = [0.0] + [x for h in holes for x in h[:2]] + [W]
            lost = [f"{name} ({b - a:.2f} m) at z={z}"
                    for name, a, b in zip(("left", "middle", "right"), edges[::2], edges[1::2])
                    for z in HEIGHTS if b - a >= 0.5 and not _covered(pieces, (a + b) / 2, z)]
            if lost:
                failures.append(f"{shape}: {', '.join(lost)}")
        self.assertFalse(failures, "wall lost next to the openings:\n" + "\n".join(failures))

    def _check_open(self, layouts):
        for shape, holes, pieces in self._cases(layouts):
            closed = [h for h in holes if _covered(pieces, (h[0] + h[1]) / 2, (h[2] + h[3]) / 2)]
            self.assertEqual(closed, [], f"opening closed by wall, {shape}")

    def test_door_next_to_window_keeps_wall(self):
        self._check_pieces(DOOR_AND_WINDOW)

    def test_two_windows_keep_wall(self):
        self._check_pieces(_two_windows)

    def test_door_and_window_stay_open(self):
        self._check_open(DOOR_AND_WINDOW)

    def test_two_windows_stay_open(self):
        self._check_open(_two_windows)

    def test_full_wall_unchanged(self):
        for shape, _holes, pieces in self._cases(lambda rng: []):
            self.assertEqual(len(pieces), 1, shape)
            np.testing.assert_allclose(pieces[0]["corners"], _wall()["corners"])

    def test_single_window_keeps_wall_around(self):
        for shape, holes, pieces in self._cases(lambda rng: [(1.4, 2.6, 0.8, TOP)]):
            left, right, sill, top = holes[0]
            middle = (left + right) / 2
            self.assertFalse(_covered(pieces, middle, (sill + top) / 2), f"no opening, {shape}")
            spots = [(left / 2, 1.2), ((right + W) / 2, 1.2), (middle, 0.3), (middle, 2.3)]
            self.assertEqual([s for s in spots if not _covered(pieces, *s)], [], f"wall lost around the window, {shape}")


if __name__ == "__main__":
    unittest.main()
