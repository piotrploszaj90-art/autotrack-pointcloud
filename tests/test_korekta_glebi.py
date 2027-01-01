"""Testy ograniczenia zbyt mocnej wspólnej korekty głębi (numpy, bez Blendera)."""

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_PATH = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud" / "depth_worker.py"
_spec = importlib.util.spec_from_file_location("autotrack_depth_worker", _PATH)
dw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dw)


def joint(bend, count=300):
    """Dwie klatki z tego samego miejsca; punkty ciągną głębię do kształtu pochylonego o `bend`."""
    camera = dw.Camera({"fx": 100.0, "fy": 100.0, "cx": 100.0, "cy": 100.0}, 200, 200)
    rays = dw.PixelRays(camera).get(200, 200)
    rng = np.random.default_rng(0)
    inv = np.ones((200, 200), np.float32)
    views = []
    for frame in (1, 2):
        u, v = rng.uniform(5, 195, count), rng.uniform(5, 195, count)
        a, _ = camera.rays(u, v)
        views.append({"index": frame - 1, "frame": frame, "rot": np.eye(3), "trans": np.zeros(3),
                      "center": np.zeros(3), "inv": inv.copy(), "valid": np.ones_like(inv, bool), "m": 1.0,
                      "u": u, "v": v, "z": 1.0 / (1.0 + bend * a), "first_fit": 1.0})
    return dw.JointScale(views, camera, rays)


def run(j):
    with mock.patch.object(dw, "info") as info:
        j.run(lambda *a: None)
    return info.call_count


class TestKorektaGlebi(unittest.TestCase):
    def test_mala_korekta_bez_zmian(self):
        plain = joint(0.05)
        plain._solve(lambda *a: None)
        j = joint(0.05)
        self.assertEqual(run(j), 0)
        self.assertGreater(j.spread(), 0.02)
        np.testing.assert_array_equal(j.theta, plain.theta)

    def test_za_duza_korekta_jest_ograniczona(self):
        plain = joint(0.35)
        plain._solve(lambda *a: None)
        self.assertGreater(plain.spread(), dw.SPREAD_LIMIT)
        j = joint(0.35)
        self.assertEqual(run(j), 1)
        self.assertLessEqual(j.spread(), dw.SPREAD_LIMIT)
        self.assertGreater(j.spread(), 0.0)

    def test_odrzucona_gdy_ograniczenie_nie_wystarcza(self):
        j = joint(0.35)
        with mock.patch.object(dw, "TO_ZERO_STRONG", dw.TO_ZERO):
            self.assertEqual(run(j), 2)
        self.assertFalse(j.theta.any())

    def test_sama_skala_nie_jest_wygieciem(self):
        j = joint(0.0)
        j.theta[0::4] = 0.5
        self.assertAlmostEqual(j.spread(), 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
