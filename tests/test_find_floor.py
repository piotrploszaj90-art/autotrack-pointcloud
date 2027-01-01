"""Tests for find_floor without Blender."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_PATH = ROOT / "src" / "autotrack_pointcloud" / "geometry.py"


def _load_geometry():
    spec = importlib.util.spec_from_file_location("geometry", GEOMETRY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


geometry = _load_geometry()


def _base_points(n=100, seed=1234):
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(-5.0, 5.0, n),
        rng.uniform(-5.0, 5.0, n),
        np.zeros(n),
    ])


def _cam_inputs():
    cam_pos = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    cam_up = np.array([[0.0, 0.0, 1.0]])
    cam_fwd = np.array([[1.0, 0.0, 0.0]])
    return cam_pos, cam_up, cam_fwd


def _angle_between(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0))))


class TestFindFloor(unittest.TestCase):
    def test_floor_without_nan(self):
        pts = _base_points()
        cam_pos, cam_up, cam_fwd = _cam_inputs()
        res = geometry.find_floor(pts, cam_pos, cam_up, cam_fwd)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(_angle_between(res["normal"], [0.0, 0.0, 1.0]), 0.0, places=1)
        self.assertAlmostEqual(float(res["d"]), 0.0, places=3)
        self.assertEqual(res["mask"].shape[0], len(pts))
        self.assertTrue(res["mask"].all())
        self.assertAlmostEqual(res["fraction"], 1.0, places=3)

    def test_floor_with_nan_and_inf(self):
        pts = _base_points()
        n = len(pts)
        pts[:10, 0] = np.nan
        pts[10:20, 2] = np.inf
        valid = np.all(np.isfinite(pts), axis=1)
        cam_pos, cam_up, cam_fwd = _cam_inputs()
        res = geometry.find_floor(pts, cam_pos, cam_up, cam_fwd)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(_angle_between(res["normal"], [0.0, 0.0, 1.0]), 0.0, places=1)
        self.assertEqual(res["mask"].shape[0], n)
        self.assertTrue(np.all(valid[res["mask"]]))

    def test_all_nan(self):
        pts = np.full((20, 3), np.nan)
        cam_pos, cam_up, cam_fwd = _cam_inputs()
        res = geometry.find_floor(pts, cam_pos, cam_up, cam_fwd)
        self.assertIsNone(res)

    def test_empty(self):
        pts = np.zeros((0, 3))
        cam_pos, cam_up, cam_fwd = _cam_inputs()
        res = geometry.find_floor(pts, cam_pos, cam_up, cam_fwd)
        self.assertIsNone(res)


if __name__ == "__main__":
    unittest.main()
