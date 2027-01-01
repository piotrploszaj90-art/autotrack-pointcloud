"""The wall at the inner corner of an L-shaped room is a wall, not a wardrobe front."""
import unittest

import numpy as np

from tests import test_walls  # noqa: F401  (puts the package on the path the same way)
from tests.test_walls_real_like import walls

HEIGHT = 2.5
NOISE = 0.01


def _wall(rng, start, end, normal, count, bottom=0.0, top=HEIGHT):
    """Points on an upright rectangle from `start` to `end` (x, y), with their normals."""
    start, end = np.array(start, float), np.array(end, float)
    xy = start + rng.random((count, 1)) * (end - start)
    points = np.column_stack([xy, rng.uniform(bottom, top, count)])
    normals = np.tile(np.array([*normal, 0.0]), (count, 1))
    return points + normals * rng.normal(0.0, NOISE, (count, 1)), normals


def _floor(rng, low, high, count):
    points = np.column_stack([rng.uniform(low[0], high[0], count), rng.uniform(low[1], high[1], count),
                              rng.normal(0.0, NOISE, count)])
    return points, np.tile([0.0, 0.0, 1.0], (count, 1))


def l_room(seed, turn=0.0, mirror=False):
    """6 x 5 m with the corner x > cut_x, y > cut_y left out. Returns points, normals, the two inner walls."""
    rng = np.random.default_rng(seed)
    cut_x, cut_y = rng.uniform(1.8, 3.6), rng.uniform(1.8, 3.2)
    outline = [(0, 0), (6, 0), (6, cut_y), (cut_x, cut_y), (cut_x, 5), (0, 5)]
    parts = []
    for k, start in enumerate(outline):
        end = outline[(k + 1) % len(outline)]
        along = np.subtract(end, start) / np.linalg.norm(np.subtract(end, start))
        parts.append(_wall(rng, start, end, (-along[1], along[0]), int(350 * np.linalg.norm(np.subtract(end, start)))))
    parts.append(_floor(rng, (0, 0), (6, cut_y), int(200 * 6 * cut_y)))
    parts.append(_floor(rng, (0, cut_y), (cut_x, 5), int(200 * cut_x * (5 - cut_y))))
    points, normals = (np.concatenate(part) for part in zip(*parts))
    c, s = np.cos(turn), np.sin(turn)
    matrix = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([-1.0 if mirror else 1.0, 1.0, 1.0])
    inner = [((cut_x, (cut_y + 5) / 2, HEIGHT / 2), (1.0, 0.0, 0.0)),
             (((cut_x + 6) / 2, cut_y, HEIGHT / 2), (0.0, 1.0, 0.0))]
    inner = [(matrix @ np.array(place), matrix @ np.array(normal)) for place, normal in inner]
    return points @ matrix.T, normals @ matrix.T, inner


def _kinds_at(surfaces, place, normal):
    """Kinds of the upright surfaces that lie in the plane through `place`."""
    return [s["kind"] for s in surfaces if s["kind"] in ("wall", "front")
            and abs(np.dot(s["normal"], normal)) > 0.97 and abs(np.dot(s["normal"], place) + s["d"]) < 0.10]


class RoomCornerWallTest(unittest.TestCase):
    def test_inner_walls_of_an_l_shaped_room_are_walls(self):
        for seed in range(20):
            for turn, mirror in ((0.0, False), (0.6, True)):
                points, normals, inner = l_room(seed, turn, mirror)
                surfaces = walls.find_surfaces(points, normals)
                for number, (place, normal) in enumerate(inner):
                    with self.subTest(seed=seed, turn=turn, mirror=mirror, inner=number):
                        self.assertEqual(_kinds_at(surfaces, place, normal), ["wall"])

    def test_a_wardrobe_before_its_wall_is_still_a_front(self):
        for seed, depth in enumerate((0.45, 0.60, 0.70)):
            rng = np.random.default_rng(100 + seed)
            parts = [_wall(rng, (0, 0), (5, 0), (0, 1), 2000), _wall(rng, (5, 0), (5, 4), (-1, 0), 1500),
                     _wall(rng, (5, 4), (0, 4), (0, -1), 2000), _wall(rng, (0, 4), (0, 0), (1, 0), 1500),
                     _wall(rng, (1.5, depth), (3.3, depth), (0, 1), 1200, 0.0, 2.1),
                     _floor(rng, (0, 0), (5, 4), 3000)]
            points, normals = (np.concatenate(part) for part in zip(*parts))
            surfaces = walls.find_surfaces(points, normals)
            with self.subTest(depth=depth):
                self.assertEqual(_kinds_at(surfaces, np.array([2.4, depth, 1.0]), np.array([0.0, 1.0, 0.0])), ["front"])
                self.assertEqual(_kinds_at(surfaces, np.array([2.4, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])), ["wall"])


if __name__ == "__main__":
    unittest.main()
