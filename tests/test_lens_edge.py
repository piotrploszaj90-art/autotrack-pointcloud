# SPDX-License-Identifier: GPL-3.0-or-later
"""Edge tests for src/autotrack_pointcloud/lens.py (bez Blendera)."""

import importlib.util
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LENS_PATH = ROOT / "src" / "autotrack_pointcloud" / "lens.py"

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

lens = _load_module("lens", LENS_PATH)

# horizontal image (wide) and vertical image (tall), different aspect ratio
LANDSCAPE = (1920, 1080)
PORTRAIT = (1080, 1920)


class TestLensPixelConversions(unittest.TestCase):
    """Vertical and landscape image, zero and negative numbers, roundtrip conversion."""

    def test_equivalent_from_px_landscape(self):
        w, h = LANDSCAPE
        eq = lens.equivalent_from_px(1000, w, h)
        self.assertAlmostEqual(eq, 1000.0 * lens.DIAG_35MM / math.hypot(w, h))

    def test_equivalent_from_px_portrait_same_diagonal(self):
        # portrait image has the same diagonal, so the result is identical
        eq_landscape = lens.equivalent_from_px(1000, *LANDSCAPE)
        eq_portrait = lens.equivalent_from_px(1000, *PORTRAIT)
        self.assertAlmostEqual(eq_portrait, eq_landscape)

    def test_px_from_equivalent_landscape(self):
        w, h = LANDSCAPE
        px = lens.px_from_equivalent(28.0, w, h)
        self.assertAlmostEqual(px, 28.0 * math.hypot(w, h) / lens.DIAG_35MM)

    def test_px_from_equivalent_portrait_same_diagonal(self):
        px_landscape = lens.px_from_equivalent(28.0, *LANDSCAPE)
        px_portrait = lens.px_from_equivalent(28.0, *PORTRAIT)
        self.assertAlmostEqual(px_portrait, px_landscape)

    def test_zero_focal_px(self):
        self.assertEqual(lens.equivalent_from_px(0, *LANDSCAPE), 0.0)

    def test_negative_focal_px(self):
        eq = lens.equivalent_from_px(-500, *LANDSCAPE)
        self.assertLess(eq, 0.0)
        self.assertAlmostEqual(eq, -500.0 * lens.DIAG_35MM / math.hypot(*LANDSCAPE))

    def test_zero_equivalent(self):
        self.assertEqual(lens.px_from_equivalent(0, *LANDSCAPE), 0.0)

    def test_negative_equivalent(self):
        px = lens.px_from_equivalent(-28.0, *LANDSCAPE)
        self.assertLess(px, 0.0)
        self.assertAlmostEqual(px, -28.0 * math.hypot(*LANDSCAPE) / lens.DIAG_35MM)

    def test_roundtrip_landscape(self):
        for px in (500.0, 1000.0, 1234.5):
            eq = lens.equivalent_from_px(px, *LANDSCAPE)
            self.assertAlmostEqual(lens.px_from_equivalent(eq, *LANDSCAPE), px, places=6)

    def test_roundtrip_portrait(self):
        for px in (500.0, 1000.0, 1234.5):
            eq = lens.equivalent_from_px(px, *PORTRAIT)
            self.assertAlmostEqual(lens.px_from_equivalent(eq, *PORTRAIT), px, places=6)

    def test_zero_frame(self):
        self.assertEqual(lens.equivalent_from_px(1000, 0, 0), 0.0)


class TestLensKnownVideoFocal(unittest.TestCase):
    """Unknown device and None."""

    def test_known_device_is_case_insensitive(self):
        self.assertEqual(lens.known_video_focal("Google Pixel 10A"), 26.3)

    def test_unknown_device(self):
        self.assertIsNone(lens.known_video_focal("samsung galaxy s21"))

    def test_none_device(self):
        self.assertIsNone(lens.known_video_focal(None))

    def test_empty_device(self):
        self.assertIsNone(lens.known_video_focal(""))


class TestLensSearchEquivalents(unittest.TestCase):
    """search_equivalents: order, step, and range."""

    def test_values_step_from_min_up_to_max(self):
        values = lens.search_equivalents()
        self.assertGreaterEqual(len(values), 2)
        self.assertEqual(values[0], lens.SEARCH_MIN_EQ)
        for a, b in zip(values, values[1:]):
            self.assertAlmostEqual(b, a * lens.SEARCH_RATIO, places=6)
        for v in values:
            self.assertGreaterEqual(v, lens.SEARCH_MIN_EQ)
            self.assertLessEqual(v, lens.SEARCH_MAX_EQ)


class TestLensDescribe(unittest.TestCase):
    """describe: camera classes at boundaries and non-finite values."""

    def test_class_boundaries(self):
        self.assertEqual(lens.describe(9.9), "Extreme Wide (action camera, fisheye)")
        self.assertEqual(lens.describe(10.0), "Ultra Wide (phone UW, action camera)")
        self.assertEqual(lens.describe(18.0), "Wide (main phone, compact)")
        self.assertEqual(lens.describe(33.0), "Standard (full frame 35-50 mm)")
        self.assertEqual(lens.describe(60.0), "Telephoto (phone 3x, 70-100 mm)")
        self.assertEqual(lens.describe(110.0), "Long Telephoto (100mm and up)")

    def test_non_finite(self):
        self.assertEqual(lens.describe(float("nan")), "Unknown")
        self.assertEqual(lens.describe(float("inf")), "Unknown")
        self.assertEqual(lens.describe(float("-inf")), "Unknown")

    def test_zero_and_negative_current_behaviour(self):
        # zero and negative numbers do not raise; the code classifies them
        # the same way as values below 10 (boundary 10 is excluded)
        self.assertEqual(lens.describe(0.0), "Extreme Wide (action camera, fisheye)")
        self.assertEqual(lens.describe(-5.0), "Extreme Wide (action camera, fisheye)")


class TestLensDescribeDistortion(unittest.TestCase):
    """describe_distortion: k1, threshold, very large distortion."""

    def test_zero_k1(self):
        self.assertEqual(lens.describe_distortion(0.0), "Low Distortion (Corrected Lens)")

    def test_negative_k1_moderate(self):
        self.assertEqual(lens.describe_distortion(-0.05), "Medium Barrel Distortion")

    def test_negative_k1_strong(self):
        self.assertEqual(lens.describe_distortion(-0.5), "Strong Barrel Distortion (Action Camera)")

    def test_positive_k1_pincushion(self):
        self.assertEqual(lens.describe_distortion(0.5), "Pincushion Distortion")

    def test_very_large_k1(self):
        self.assertEqual(lens.describe_distortion(1e9), "Pincushion Distortion")
        self.assertEqual(lens.describe_distortion(-1e9), "Strong Barrel Distortion (Action Camera)")

    def test_k2_is_ignored(self):
        self.assertEqual(lens.describe_distortion(0.5, 99.0), "Pincushion Distortion")

    def test_non_finite(self):
        self.assertEqual(lens.describe_distortion(float("nan")), "Unknown")
        self.assertEqual(lens.describe_distortion(float("inf")), "Unknown")

    def test_thresholds(self):
        self.assertEqual(lens.describe_distortion(-0.1), "Medium Barrel Distortion")
        self.assertEqual(lens.describe_distortion(-0.03), "Low Distortion (Corrected Lens)")
        self.assertEqual(lens.describe_distortion(0.03), "Low Distortion (Corrected Lens)")


if __name__ == "__main__":
    unittest.main()
