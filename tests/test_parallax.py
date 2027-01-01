"""Tests for parallax without Blender."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARALLAX_PATH = ROOT / "src" / "autotrack_pointcloud" / "parallax.py"


def _load_parallax():
    spec = importlib.util.spec_from_file_location("parallax", PARALLAX_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parallax = _load_parallax()


class TestParallax(unittest.TestCase):
    def test_sideways_movement(self):
        cams = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        count = 20
        points = np.array([[-2.0, 0.0, 10.0]] * count)
        tracks = [[0, 1, 2] for _ in range(count)]
        ok, median = parallax.enough_parallax(points, cams, tracks)
        self.assertTrue(ok)
        self.assertAlmostEqual(median, 10.989, places=2)

    def test_two_camera_point(self):
        cams = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        count = 20
        points = np.array([[0.0, 0.0, 10.0]] * count)
        tracks = [[0, 1] for _ in range(count)]
        ok, median = parallax.enough_parallax(points, cams, tracks)
        self.assertTrue(ok)
        self.assertAlmostEqual(median, 11.421, places=2)

    def test_pure_rotation(self):
        cams = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        count = 20
        points = np.array([[1.0, 0.0, 10.0]] * count)
        tracks = [[0, 1, 2] for _ in range(count)]
        ok, median = parallax.enough_parallax(points, cams, tracks)
        self.assertFalse(ok)
        self.assertAlmostEqual(median, 0.0, places=6)

    def test_tiny_movement_relative_to_distance(self):
        cams = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]])
        count = 20
        points = np.array([[0.0, 0.0, 100.0]] * (count // 2)
                           + [[5.0, 0.0, 100.0]] * (count // 2))
        tracks = [[0, 1]] * count
        ok, median = parallax.enough_parallax(points, cams, tracks)
        self.assertFalse(ok)
        self.assertLess(median, 0.02)
        self.assertGreater(median, 0.0)

    def test_points_seen_by_one_camera(self):
        cams = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        count = 20
        points = np.array([[0.0, 0.0, 10.0]] * count)
        tracks = [[0] for _ in range(count)]
        ok, median = parallax.enough_parallax(points, cams, tracks)
        self.assertFalse(ok)
        self.assertEqual(median, 0.0)

    def test_no_points(self):
        cams = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        points = np.zeros((0, 3))
        ok, median = parallax.enough_parallax(points, cams, [])
        self.assertFalse(ok)
        self.assertEqual(median, 0.0)
        ok_none, median_none = parallax.enough_parallax(np.zeros((3, 3)), cams, None)
        self.assertFalse(ok_none)
        self.assertEqual(median_none, 0.0)

    def test_large_cloud_uses_fixed_sample(self):
        cams = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        count = 6000
        points = np.column_stack((
            np.linspace(-2.0, 2.0, count),
            np.zeros(count),
            np.full(count, 10.0),
        ))
        tracks = [[0, 1] for _ in range(count)]
        first_ok, first_median = parallax.enough_parallax(points, cams, tracks)
        second_ok, second_median = parallax.enough_parallax(points, cams, tracks)
        self.assertTrue(first_ok)
        self.assertEqual(first_median, second_median)
        self.assertGreater(first_median, 2.0)

    def test_point_count_threshold(self):
        cams = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        for count in (1, 19):
            points = np.array([[0.0, 0.0, 10.0]] * count)
            tracks = [[0, 1, 2] for _ in range(count)]
            ok, median = parallax.enough_parallax(points, cams, tracks)
            self.assertFalse(ok)
            self.assertEqual(median, 0.0)
        count = 20
        points = np.array([[-2.0, 0.0, 10.0]] * count)
        tracks = [[0, 1, 2] for _ in range(count)]
        ok, median = parallax.enough_parallax(points, cams, tracks)
        self.assertTrue(ok)
        self.assertGreater(median, 5.0)

    def test_many_points_only_three_usable(self):
        cams = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        count = 1000
        points = np.zeros((count, 3))
        points[:3, 0] = -2.0
        points[3:, 0] = 0.0
        tracks = []
        for i in range(count):
            if i < 3:
                tracks.append([0, 1])
            else:
                tracks.append([0])
        ok, median = parallax.enough_parallax(points, cams, tracks)
        self.assertFalse(ok)
        self.assertEqual(median, 0.0)


if __name__ == "__main__":
    unittest.main()
