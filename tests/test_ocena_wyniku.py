"""Tests for result_rating.rate (no Blender)."""

import importlib.util
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud" / "result_rating.py"
_spec = importlib.util.spec_from_file_location("autotrack_result_rating", _PATH)
result_rating = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(result_rating)

# Baseline parameters used by the error-only cases below.
FRAMES = 100
FILLED = 10


class RateTest(unittest.TestCase):
    """rate(error, filled, frames) returns a (level, advice) tuple."""

    def test_low_error_is_good_without_advice(self):
        level, advice = result_rating.rate(0.2, FILLED, FRAMES)
        self.assertEqual(level, "GOOD")
        self.assertEqual(advice, "")

    def test_error_0_5_is_good(self):
        level, _ = result_rating.rate(0.5, FILLED, FRAMES)
        self.assertEqual(level, "GOOD")

    def test_error_0_6_is_ok_with_advice(self):
        level, advice = result_rating.rate(0.6, FILLED, FRAMES)
        self.assertEqual(level, "OK")
        self.assertNotEqual(advice, "")

    def test_error_1_0_is_ok(self):
        level, _ = result_rating.rate(1.0, FILLED, FRAMES)
        self.assertEqual(level, "OK")

    def test_error_1_5_is_bad_with_different_advice(self):
        _, advice_0_6 = result_rating.rate(0.6, FILLED, FRAMES)
        level, advice_1_5 = result_rating.rate(1.5, FILLED, FRAMES)
        self.assertEqual(level, "BAD")
        self.assertNotEqual(advice_1_5, "")
        self.assertNotEqual(advice_1_5, advice_0_6)

    def test_nan_infinity_and_negative_error_are_bad(self):
        for error in (float("nan"), float("inf"), float("-inf"), -0.1):
            with self.subTest(error=error):
                level, _ = result_rating.rate(error, FILLED, FRAMES)
                self.assertEqual(level, "BAD")

    def test_few_filled_frames_are_good_at_low_error(self):
        level, _ = result_rating.rate(0.2, 10, 100)
        self.assertEqual(level, "GOOD")

    def test_many_filled_frames_are_ok_with_light_advice(self):
        level, advice = result_rating.rate(0.2, 30, 100)
        self.assertEqual(level, "OK")
        self.assertIn("light", advice)

    def test_zero_frames_are_bad_without_exception(self):
        level, _ = result_rating.rate(0.2, 10, 0)
        self.assertEqual(level, "BAD")


if __name__ == "__main__":
    unittest.main()
