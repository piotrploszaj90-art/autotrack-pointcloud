"""Quick but real camera motion must not be taken for a jerk (NumPy only)."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "autotrack_camera_smooth_motion",
    Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud" / "camera_smooth.py")
camera_smooth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(camera_smooth)

NOISE = 0.0015


class RealMotionKeptTests(unittest.TestCase):
    def _check(self, motion):
        for fps, own_half in ((24, 3), (30, 4)):
            t = np.arange(4 * fps) / fps
            for half in (own_half, 7):
                for seed in range(6):
                    rng = np.random.default_rng(seed)
                    path = np.column_stack([0.5 * t, motion(t, rng), 0.3 * np.sin(0.5 * t)])
                    noisy = path + rng.normal(0.0, NOISE, path.shape)
                    with self.subTest(fps=fps, half=half, seed=seed):
                        _values, jerk = camera_smooth._bridge_jerks(np.arange(len(t)), noisy, half)
                        self.assertFalse(jerk.any(), "frames %s" % np.flatnonzero(jerk))

    def test_swing_of_10_cm(self):
        self._check(lambda t, rng: 0.10 * np.exp(-((t - rng.uniform(1.4, 2.6)) / 0.2) ** 2))

    def test_steps_with_impact(self):
        self._check(lambda t, rng: 0.02 * np.abs(np.sin(np.pi * rng.uniform(1.6, 2.2) * t + rng.uniform(0, 6))))


if __name__ == "__main__":
    unittest.main()
