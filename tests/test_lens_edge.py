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

# poziomy obraz (szeroki) i pionowy obraz (wysoki), inna proporcja
LANDSCAPE = (1920, 1080)
PORTRAIT = (1080, 1920)


class TestLensPixelConversions(unittest.TestCase):
    """obraz pionowy i poziomy, zero i liczby ujemne, przelzenie tam i z powrotem."""

    def test_equivalent_from_px_landscape(self):
        w, h = LANDSCAPE
        eq = lens.equivalent_from_px(1000, w, h)
        self.assertAlmostEqual(eq, 1000.0 * lens.DIAG_35MM / math.hypot(w, h))

    def test_equivalent_from_px_portrait_same_diagonal(self):
        # pionowy obraz ma tę samą diagonal, więc wynik jest taki sam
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
    """nieznane urządzenie i None."""

    def test_known_device_is_case_insensitive(self):
        self.assertEqual(lens.known_video_focal("Google Pixel 10A"), 26.3)

    def test_unknown_device(self):
        self.assertIsNone(lens.known_video_focal("samsung galaxy s21"))

    def test_none_device(self):
        self.assertIsNone(lens.known_video_focal(None))

    def test_empty_device(self):
        self.assertIsNone(lens.known_video_focal(""))


class TestLensSearchEquivalents(unittest.TestCase):
    """search_equivalents: kolejność, krok i zakres."""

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
    """describe: klasy kamery przy granicach i niezliczalne wartości."""

    def test_class_boundaries(self):
        self.assertEqual(lens.describe(9.9), "Skrajnie szerokokątny (kamera sportowa, fisheye)")
        self.assertEqual(lens.describe(10.0), "Ultraszerokokątny (telefon UW, kamera sportowa)")
        self.assertEqual(lens.describe(18.0), "Szerokokątny (telefon główny, kompakt)")
        self.assertEqual(lens.describe(33.0), "Standardowy (pełnoekran 35-50 mm)")
        self.assertEqual(lens.describe(60.0), "Teleobiektyw (telefon 3x, 70-100 mm)")
        self.assertEqual(lens.describe(110.0), "Długi teleobiektyw (100 mm i więcej)")

    def test_non_finite(self):
        self.assertEqual(lens.describe(float("nan")), "Nieznany")
        self.assertEqual(lens.describe(float("inf")), "Nieznany")
        self.assertEqual(lens.describe(float("-inf")), "Nieznany")

    def test_zero_and_negative_current_behaviour(self):
        # zero i liczby ujemne nie wyrzucają się; kod klasyfikuje je
        # tak samo jak wartości poniżej 10 (granica 10 jest wykluczona)
        self.assertEqual(lens.describe(0.0), "Skrajnie szerokokątny (kamera sportowa, fisheye)")
        self.assertEqual(lens.describe(-5.0), "Skrajnie szerokokątny (kamera sportowa, fisheye)")


class TestLensDescribeDistortion(unittest.TestCase):
    """describe_distortion: k1, próg, bardzo duża zniekształcenie."""

    def test_zero_k1(self):
        self.assertEqual(lens.describe_distortion(0.0), "Małe zniekształcenie (obiektyw skorygowany)")

    def test_negative_k1_moderate(self):
        self.assertEqual(lens.describe_distortion(-0.05), "Średnie zniekształcenie beczkowate")

    def test_negative_k1_strong(self):
        self.assertEqual(lens.describe_distortion(-0.5), "Mocne zniekształcenie beczkowate (kamera sportowa)")

    def test_positive_k1_pincushion(self):
        self.assertEqual(lens.describe_distortion(0.5), "Zniekształcenie poduszkowate")

    def test_very_large_k1(self):
        self.assertEqual(lens.describe_distortion(1e9), "Zniekształcenie poduszkowate")
        self.assertEqual(lens.describe_distortion(-1e9), "Mocne zniekształcenie beczkowate (kamera sportowa)")

    def test_k2_is_ignored(self):
        self.assertEqual(lens.describe_distortion(0.5, 99.0), "Zniekształcenie poduszkowate")

    def test_non_finite(self):
        self.assertEqual(lens.describe_distortion(float("nan")), "Nieznany")
        self.assertEqual(lens.describe_distortion(float("inf")), "Nieznany")

    def test_thresholds(self):
        self.assertEqual(lens.describe_distortion(-0.1), "Średnie zniekształcenie beczkowate")
        self.assertEqual(lens.describe_distortion(-0.03), "Małe zniekształcenie (obiektyw skorygowany)")
        self.assertEqual(lens.describe_distortion(0.03), "Małe zniekształcenie (obiektyw skorygowany)")


if __name__ == "__main__":
    unittest.main()
