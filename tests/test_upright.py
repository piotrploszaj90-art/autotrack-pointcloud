"""Testy pionu z powierzchni siatki (sam NumPy, bez Blendera)."""

import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))
import upright  # noqa: E402
import walls  # noqa: E402

Z = (0.0, 0.0, 1.0)
# (origin, side u, side v, normal) of a 4 x 5 x 2.5 room
FLOOR = ((0, 0, 0), (4, 0, 0), (0, 5, 0), (0, 0, 1))
CEILING = ((0, 0, 2.5), (4, 0, 0), (0, 5, 0), (0, 0, -1))
WALL_X0 = ((0, 0, 0), (0, 5, 0), (0, 0, 2.5), (1, 0, 0))
WALL_X1 = ((4, 0, 0), (0, 5, 0), (0, 0, 2.5), (-1, 0, 0))
WALL_Y0 = ((0, 0, 0), (4, 0, 0), (0, 0, 2.5), (0, 1, 0))
WALL_Y1 = ((0, 5, 0), (4, 0, 0), (0, 0, 2.5), (0, -1, 0))
ROOM = (FLOOR, CEILING, WALL_X0, WALL_X1, WALL_Y0, WALL_Y1)


def tilt(deg, azimuth=37.0):
    """Rotation by ``deg`` around the horizontal axis at angle ``azimuth``."""
    a, t = math.radians(azimuth), math.radians(deg)
    x, y = math.cos(a), math.sin(a)
    k = np.array([[0.0, 0.0, y], [0.0, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(t) * k + (1.0 - math.cos(t)) * k @ k


def scene(surfaces, rotation=None, noise_deg=4.0, count=4000, junk=0, seed=1):
    rng = np.random.default_rng(seed)
    points, normals = [], []
    for origin, u, v, normal in surfaces:
        a, b = rng.random((2, count, 1))
        points.append(np.array(origin) + a * np.array(u) + b * np.array(v) + rng.normal(0, 0.01, (count, 3)))
        normals.append(np.array(normal) + rng.normal(0, math.radians(noise_deg), (count, 3)))
    if junk:
        points.append(rng.uniform((0, 0, 0), (4, 5, 2.5), (junk, 3)))
        normals.append(rng.normal(size=(junk, 3)))
    points, normals = np.concatenate(points), np.concatenate(normals)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    rotation = np.eye(3) if rotation is None else rotation
    return points @ rotation.T, normals @ rotation.T


def estimate(points, normals, up=Z, **options):
    return upright.estimate_up(lambda u: walls.find_surfaces(points, normals, up=u), up, **options)


class UprightTests(unittest.TestCase):
    def check(self, cloud, expected, off=1.0):
        up, confidence = estimate(*cloud)
        self.assertLess(upright.angle(up, expected), off)
        self.assertGreaterEqual(confidence, 0.5)
        self.assertLessEqual(confidence, 1.0)

    def check_unsure(self, cloud):
        up, confidence = estimate(*cloud)
        self.assertLess(confidence, 0.5)
        return up, confidence

    def test_tilted_room(self):
        for deg in (0.0, 1.0, 5.0, 8.0, 12.0, 15.0):
            for azimuth in (0.0, 37.0, 200.0):
                with self.subTest(deg=deg, azimuth=azimuth):
                    rot = tilt(deg, azimuth)
                    self.check(scene(ROOM, rot), rot[:, 2], 0.5)

    def test_noisy_room_with_furniture(self):
        rot = tilt(8.0)
        self.check(scene((FLOOR, WALL_X0, WALL_Y0), rot, noise_deg=12.0, junk=5000), rot[:, 2])

    def test_noisy_walls_without_floor(self):
        rot = tilt(8.0)
        self.check(scene((WALL_X0, WALL_X1, WALL_Y0), rot, noise_deg=12.0, junk=5000), rot[:, 2])

    def test_nothing_to_compare_is_unsure(self):
        """A floor alone and two walls always fit, so they confirm nothing."""
        rot = tilt(8.0)
        for surfaces in ((FLOOR,), (WALL_X0, WALL_Y0)):
            up, _ = self.check_unsure(scene(surfaces, rot))
            self.assertLess(upright.angle(up, rot[:, 2]), 1.0)
        for surfaces in ((WALL_X0,), (WALL_X0, WALL_X1)):
            up, confidence = self.check_unsure(scene(surfaces, rot))
            self.assertEqual((tuple(up), confidence), (Z, 0.0))

    def test_broken_normal_is_skipped(self):
        """A zero, NaN or infinite normal does not confirm the vertical."""
        floor = {"kind": "floor", "share": 0.5, "fitted": np.array([0.0, 0.0, 1.0])}
        for fitted in (np.zeros(3), np.full(3, np.nan), np.array([np.inf, 0.0, 0.0])):
            with self.subTest(fitted=fitted):
                junk = {"kind": "floor", "share": 0.5, "fitted": fitted}
                up, confidence = upright.up_from_surfaces([floor, junk])
                self.assertLess(upright.angle(up, Z), 1.0)
                self.assertLessEqual(confidence, 0.4)
        up, confidence = upright.up_from_surfaces(
            [{"kind": "floor", "share": 1.0, "fitted": np.zeros(3)}])
        self.assertEqual((tuple(up), confidence), (Z, 0.0))

    def test_same_direction_floors_confirm_nothing(self):
        """Two floors in the same direction (like floor and ceiling) are one vertical angle."""
        floor = {"kind": "floor", "share": 0.25, "fitted": np.array([0.0, 0.0, 1.0])}
        for kind, fitted in (("floor", np.array([0.0, 0.0, 1.0])),
                             ("ceiling", np.array([0.0, 0.0, -1.0]))):
            with self.subTest(kind=kind):
                other = {"kind": kind, "share": 0.25, "fitted": fitted}
                up, confidence = upright.up_from_surfaces([floor, other])
                self.assertLess(upright.angle(up, Z), 1.0)
                self.assertLessEqual(confidence, 0.4)

    def test_floor_and_wall_are_two_confirmations(self):
        """A floor and a perpendicular wall are still two independent confirmations."""
        floor = {"kind": "floor", "share": 0.25, "fitted": np.array([0.0, 0.0, 1.0])}
        wall = {"kind": "wall", "share": 0.25, "fitted": np.array([1.0, 0.0, 0.0])}
        up, confidence = upright.up_from_surfaces([floor, wall])
        self.assertLess(upright.angle(up, Z), 1.0)
        self.assertGreaterEqual(confidence, 0.5)

    def test_surfaces_that_disagree_change_nothing(self):
        """Bent mesh as in the classroom: floor and wall point to verticals 10 degrees apart."""
        points, normals = scene((FLOOR, WALL_X0, WALL_Y0))
        rot = tilt(10.0, 0.0)
        points[8000:], normals[8000:] = points[8000:] @ rot.T, normals[8000:] @ rot.T
        self.check_unsure((points, normals))

    def test_random_or_missing_data(self):
        rng = np.random.default_rng(3)
        normals = rng.normal(size=(20000, 3))
        for cloud in ((rng.random((20000, 3)), normals), (np.zeros((0, 3)), np.zeros((0, 3))),
                      (np.full((500, 3), np.nan), np.ones((500, 3)))):
            up, confidence = estimate(*cloud)
            self.assertEqual((tuple(up), confidence), (Z, 0.0))

    def test_max_tilt(self):
        up, confidence = estimate(*scene(ROOM, tilt(10.0)), max_tilt=5.0)
        self.assertEqual((tuple(up), confidence), (Z, 0.0))

    def test_speed_450k(self):
        cloud = scene(ROOM, tilt(5.0), count=75000)
        start = time.perf_counter()
        self.check(cloud, tilt(5.0)[:, 2])
        self.assertLess(time.perf_counter() - start, 5.0)


if __name__ == "__main__":
    unittest.main()
