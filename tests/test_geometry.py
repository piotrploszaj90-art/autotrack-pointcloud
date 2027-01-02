"""Geometry tests (without Blender)."""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_PATH = SRC / "autotrack_pointcloud" / "geometry.py"
_spec = importlib.util.spec_from_file_location("autotrack_geometry_test", _PATH)
geometry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(geometry)


def _two_views(seed=42, n=40):
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(n, 3))
    pts[:, 2] += 5.0

    def proj(pts, tx):
        p = pts.copy()
        p[:, 0] -= tx
        p[:, 2] -= 0.2 * tx
        return p[:, :2] / p[:, 2:3]

    p1 = proj(pts, 0.0) * 500 + np.array([960.0, 540.0])
    p2 = proj(pts, 0.3) * 500 + np.array([960.0, 540.0])
    return p1, p2


class GeometryTests(unittest.TestCase):
    def test_fundamental_ransac_correct_data_stable(self):
        # The same valid data and seed must produce the same result as before the change.
        p1, p2 = _two_views()
        res = geometry.fundamental_ransac(p1, p2, 1.5, rng=np.random.default_rng(0))
        self.assertIsNotNone(res)
        F, dist, mask = res
        self.assertEqual(mask.shape, (40,))
        self.assertEqual(dist.shape, (40,))
        self.assertEqual(mask.sum(), 40)
        self.assertLess(float(np.median(dist[mask])), 1e-6)
        # these elements are numerical zeros: the exact value depends on the numpy version
        self.assertLess(abs(float(F[0, 0])), 1e-15)
        self.assertLess(abs(float(F[2, 2])), 1e-10)

    def test_fundamental_ransac_nan_inf_filtered(self):
        p1, p2 = _two_views()
        p1b = p1.copy()
        p2b = p2.copy()
        p1b[0, 0] = np.nan
        p2b[5, 1] = np.inf
        res = geometry.fundamental_ransac(p1b, p2b, 1.5, rng=np.random.default_rng(0))
        self.assertIsNotNone(res)
        F, dist, mask = res
        # mask has input length; filtered out pairs are False
        self.assertEqual(mask.shape, (40,))
        self.assertEqual(dist.shape, (40,))
        self.assertFalse(mask[0])
        self.assertFalse(mask[5])
        self.assertTrue(np.isinf(dist[0]))
        self.assertTrue(np.isinf(dist[5]))
        # remaining good pairs still yield a sensible result
        self.assertGreater(int(mask.sum()), 30)
        self.assertLess(float(np.median(dist[mask])), 1e-6)

    def test_fundamental_ransac_collinear_returns_none(self):
        # points on a single line in both images: no reliable result
        t = np.linspace(0, 100, 20)
        p1 = np.column_stack([t * 10, t * 5])
        p2 = p1 + np.array([1.0, 0.0])
        res = geometry.fundamental_ransac(p1, p2, 1.0, rng=np.random.default_rng(0))
        self.assertIsNone(res)

    def test_fundamental_ransac_planar_spread_still_works(self):
        # flat wall, points spread in 2 directions: should work as before
        rng = np.random.default_rng(7)
        xy = rng.normal(size=(50, 2)) * 100
        # almost flat (small depth), but spread in X and Y
        pts = np.column_stack([xy[:, 0], xy[:, 1], 1000.0 + rng.normal(0, 1.0, 50)])
        def proj(pts, tx):
            p = pts.copy(); p[:, 0] -= tx
            return p[:, :2] / p[:, 2:3]
        p1 = proj(pts, 0.0) * 800 + np.array([500.0, 400.0])
        p2 = proj(pts, 5.0) * 800 + np.array([500.0, 400.0])
        res = geometry.fundamental_ransac(p1, p2, 1.0, rng=np.random.default_rng(0))
        self.assertIsNotNone(res)
        _, dist, mask = res
        self.assertGreater(int(mask.sum()), 40)

    def test_homography_dlt_nan_returns_none(self):
        p1 = np.array([[i, i * 0.5] for i in range(8)], dtype=float)
        p2 = p1 + 1.0
        p1[0, 0] = np.nan
        # after filtering 7 points remain (<4? no, 7) — but one NaN removed
        # force too few good ones:
        p1b = p1.copy()
        p1b[:] = np.nan
        self.assertIsNone(geometry.homography_dlt(p1b, p2))

    def test_homography_dlt_correct_data_stable(self):
        p1, p2 = _two_views()
        H = geometry.homography_dlt(p1[:20], p2[:20])
        self.assertIsNotNone(H)
        self.assertEqual(H.shape, (3, 3))
        self.assertAlmostEqual(float(H[0, 0]), 0.6544137050538125, delta=1e-6)
        self.assertAlmostEqual(float(H[2, 2]), 0.49913454301413074, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
