"""Tests for visibility.open_walls (NumPy only, no Blender)."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

_PATH = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud" / "visibility.py"
_spec = importlib.util.spec_from_file_location("autotrack_visibility", _PATH)
visibility = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(visibility)

H = 2.5


def _sheet(origin, u, v, step=0.03):
    """Punkty prostokąta."""
    origin, u, v = (np.array(x, dtype=float) for x in (origin, u, v))
    a, b = (np.linspace(0.0, 1.0, int(np.linalg.norm(x) / step) + 1) for x in (u, v))
    a, b = np.meshgrid(a, b)
    return origin + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v


def _surface(kind, origin, u, v):
    origin, u, v = (np.array(x, dtype=float) for x in (origin, u, v))
    normal = np.cross(u, v)
    normal /= np.linalg.norm(normal)
    return {"kind": kind, "normal": normal, "d": -float(normal @ origin), "share": 0.1, "fitted": normal,
            "corners": np.array([origin, origin + u, origin + u + v, origin + v])}


def _cameras(start, end, look=(0.0, 1.0, 0.0), count=12):
    back = -np.array(look, dtype=float) / np.linalg.norm(look)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(back, right), back], axis=1)
    return [(np.array(start) + t * (np.array(end) - np.array(start)), rotation, (-0.9, 0.9, -0.7, 0.7))
            for t in np.linspace(0.0, 1.0, count)]


def _width(surface):
    return float(np.linalg.norm(surface["corners"][1] - surface["corners"][0]))


class OpenWallsTest(unittest.TestCase):
    """Pokój 4 x 5 m: kamera patrzy w stronę +Y na ścianę y = 5."""

    def setUp(self):
        self.floor = _surface("floor", (0, 0, 0), (4, 0, 0), (0, 5, 0))
        self.back = _surface("wall", (0, 5, 0), (4, 0, 0), (0, 0, H))
        self.room = np.concatenate([_sheet((0, 0, 0), (4, 0, 0), (0, 5, 0)),
                                    _sheet((0, 5, 0), (4, 0, 0), (0, 0, H))])
        self.cameras = _cameras((1.0, 0.5, 1.5), (3.0, 0.5, 1.5))

    def _same(self, result, expected):
        self.assertEqual(len(result), len(expected))
        for a, b in zip(result, expected):
            self.assertIs(a, b)

    def test_false_wall_in_front_of_camera_is_removed(self):
        false = _surface("wall", (0, 1.5, 0), (4, 0, 0), (0, 0, H))
        points = np.concatenate([self.room, _sheet((0, 1.5, 0), (0.3, 0, 0), (0, 0, H))])
        result = visibility.open_walls([self.floor, self.back, false], points, self.cameras)
        self._same(result, [self.floor, self.back])

    def test_wall_crossed_by_camera_is_removed(self):
        crossed = _surface("wall", (2, 0, 0), (0, 3, 0), (0, 0, H))
        result = visibility.open_walls([self.back, crossed], self.room, self.cameras)
        self._same(result, [self.back])

    def test_wall_is_trimmed_to_its_own_points(self):
        long = _surface("wall", (0, 2.5, 0), (4, 0, 0), (0, 0, H))
        points = np.concatenate([self.room, _sheet((0, 2.5, 0), (1.5, 0, 0), (0, 0, H))])
        result = visibility.open_walls([self.back, long], points, self.cameras)
        self.assertEqual(len(result), 2)
        self.assertIs(result[0], self.back)
        self.assertAlmostEqual(_width(result[1]), 1.5, delta=0.25)
        self.assertAlmostEqual(result[1]["corners"][0][0], 0.0, delta=0.25)
        self.assertAlmostEqual(result[1]["corners"][2][2], H)
        self.assertAlmostEqual(_width(long), 4.0)  # wejście bez zmian

    def test_door_is_cut_out_and_wall_above_it_stays(self):
        wall = _surface("wall", (0, 2.5, 0), (4, 0, 0), (0, 0, H))
        points = np.concatenate([self.room, _sheet((0, 2.5, 0), (1.3, 0, 0), (0, 0, H)),
                                 _sheet((2.5, 2.5, 0), (1.5, 0, 0), (0, 0, H)),
                                 _sheet((1.3, 2.5, 2.0), (1.2, 0, 0), (0, 0, 0.5))])
        pieces = visibility.open_walls([wall], points, self.cameras)
        self.assertEqual(len(pieces), 3)

        def covered(x, z):
            return any(p["corners"][0][0] <= x <= p["corners"][1][0]
                       and p["corners"][0][2] <= z <= p["corners"][2][2] for p in pieces)

        self.assertFalse(covered(1.9, 1.0))
        self.assertFalse(covered(1.9, 0.1))
        self.assertTrue(covered(1.9, 2.4))
        self.assertTrue(covered(0.7, 1.0))
        self.assertTrue(covered(3.3, 1.0))

    def test_both_sides_of_a_door_stay_in_sparse_and_dense_clouds(self):
        rng = np.random.default_rng(405368341)  # this room used to lose one or both sides at every density
        w, d = rng.uniform(3.0, 6.0, 2)
        rng.uniform(size=2)
        y, door, top = d * rng.uniform(0.60, 0.75), rng.uniform(0.8, 1.0), rng.uniform(2.0, 2.1)
        left = rng.uniform(0.6, w - door - 0.6)
        right, middle = left + door, w / 2 + rng.uniform(-0.2, 0.2)
        cameras = _cameras((middle - 0.4, d * 0.15, 1.5), (middle + 0.4, min(d * 0.45, y - 0.4), 1.5))
        wall = _surface("wall", (0, y, 0), (w, 0, 0), (0, 0, H))
        for step in (0.05, 0.03, 0.02):
            with self.subTest(step=step):
                points = np.concatenate([_sheet(*sheet, step) for sheet in (
                    ((0, 0, 0), (w, 0, 0), (0, d, 0)), ((0, d, 0), (w, 0, 0), (0, 0, H)),
                    ((0, 0, 0), (w, 0, 0), (0, 0, H)), ((0, 0, 0), (0, d, 0), (0, 0, H)),
                    ((w, 0, 0), (0, d, 0), (0, 0, H)), ((0, y, 0), (left, 0, 0), (0, 0, H)),
                    ((right, y, 0), (w - right, 0, 0), (0, 0, H)),
                    ((left, y, top), (door, 0, 0), (0, 0, H - top)))])
                pieces = visibility.open_walls([wall], points, cameras)
                covered = [any(p["corners"][0][0] <= x <= p["corners"][1][0]
                               and p["corners"][0][2] <= 1.0 <= p["corners"][2][2] for p in pieces)
                           for x in (left - 0.35, (left + right) / 2, right + 0.35)]
                self.assertEqual(covered, [True, False, True])

    def test_own_points_of_a_straightened_wall_do_not_count_against_it(self):
        lean = np.radians(13.6)
        upward = H * np.array([0.0, np.sin(lean), np.cos(lean)])
        found = _surface("wall", (0, 5, 0), (4, 0, 0), upward)
        straight = _surface("wall", (0, 5 + 0.5 * upward[1], 0), (4, 0, 0), (0, 0, H))
        points = np.concatenate([_sheet((0, 0, 0), (4, 0, 0), (0, 5, 0)), _sheet((0, 5, 0), (4, 0, 0), upward)])
        margin = visibility.scene_margin(points)
        rays = visibility.visible_rays(points, self.cameras)
        self.assertGreater(visibility.blocked_share(straight, rays, margin), 0.05)
        self.assertLess(visibility.blocked_share(straight, rays, margin, [found]), 0.01)
        self._same(visibility.open_walls([straight], points, self.cameras, [found]), [straight])

    def test_share_is_counted_only_on_frames_that_see_the_wall(self):
        false = _surface("wall", (0, 1.5, 0), (4, 0, 0), (0, 0, H))
        away = _cameras((1.0, 4.0, 1.5), (3.0, 4.0, 1.5), look=(0, -1, 0), count=12)
        behind = [(position + [0, -3, 0], rotation, frame) for position, rotation, frame in away]
        points = np.concatenate([self.room, _sheet((0, 0, 0), (4, 0, 0), (0, 0, H))])
        margin = visibility.scene_margin(points)
        alone, both = (visibility.blocked_share(false, visibility.visible_rays(points, c), margin)
                       for c in (self.cameras, self.cameras + behind))
        self.assertGreater(alone, 0.5)
        self.assertAlmostEqual(alone, both)

    def test_low_strip_of_points_does_not_keep_a_false_wall(self):
        crossed = _surface("wall", (2, 0, 0), (0, 4, 0), (0, 0, H))
        points = np.concatenate([self.room, _sheet((2, 1.5, 0), (0, 2.5, 0), (0, 0, 0.3))])
        self._same(visibility.open_walls([self.back, crossed], points, self.cameras), [self.back])

    def test_furniture_in_front_does_not_remove_the_wall(self):
        wardrobe = _sheet((0.5, 4.0, 0), (3, 0, 0), (0, 0, 2.2))
        surfaces = [self.floor, self.back]
        self._same(visibility.open_walls(surfaces, np.concatenate([self.room, wardrobe]), self.cameras), surfaces)

    def test_floor_ceiling_and_front_are_never_changed(self):
        surfaces = [_surface(kind, (0, 1.5, 0), (4, 0, 0), (0, 0, H)) for kind in ("floor", "ceiling", "front")]
        self._same(visibility.open_walls(surfaces, self.room, self.cameras), surfaces)

    def test_too_few_cameras_or_points_change_nothing(self):
        surfaces = [_surface("wall", (0, 1.5, 0), (4, 0, 0), (0, 0, H))]
        self.assertEqual(visibility.open_walls(surfaces, self.room, self.cameras), [])
        for cameras in ([], self.cameras[:4], self.cameras[:1] * 30):
            self._same(visibility.open_walls(surfaces, self.room, cameras), surfaces)
        for points in (np.zeros((0, 3)), np.full((50, 3), np.nan), self.room[:20]):
            self._same(visibility.open_walls(surfaces, points, self.cameras), surfaces)


if __name__ == "__main__":
    unittest.main()
