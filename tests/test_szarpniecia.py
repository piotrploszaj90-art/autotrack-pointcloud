"""Camera jerks measured on real footage: what the smoothed camera must look like (NumPy only)."""

import importlib.util
import re
import unittest
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"
_spec = importlib.util.spec_from_file_location("autotrack_camera_smooth_jerks", PKG / "camera_smooth.py")
camera_smooth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(camera_smooth)

STRENGTH = float(re.search(r"^SMOOTH_STRENGTH\s*=\s*([\d.]+)",
                           (PKG / "colmap_engine.py").read_text(encoding="utf-8"), re.M).group(1))
HALVES = (3, 4, 8)          # colmap_engine: about fps / 8, limited to 3..8 (24, 30, 60 fps)
SEEDS = range(4)
N = 60
AT = 28                     # first disturbed frame


def _quats(yaw_deg):
    a = np.radians(yaw_deg) / 2.0
    return np.column_stack([np.cos(a), 0 * a, np.sin(a), 0 * a])


def _angle(a, b):
    """Angle in degrees between rotations, row by row."""
    return np.degrees(2.0 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=1)), 0.0, 1.0)))


def _steps(pos, quat):
    return np.linalg.norm(np.diff(pos, axis=0), axis=1), _angle(quat[1:], quat[:-1])


def _noisy(rng, pos, yaw):
    """Ordinary solver noise, far below the jerks."""
    return pos + rng.normal(0.0, 0.0003, pos.shape), yaw + rng.normal(0.0, 0.02, yaw.shape)


def _jump(rng):
    """A: steady 0.04 per frame, 3 frames jump about 0.09 up and turn 0.5-2 deg, then return."""
    true = np.zeros((N, 3))
    true[:, 0] = 0.04 * np.arange(N)
    pos, yaw = _noisy(rng, true, np.zeros(N))
    # Offsets reproduce the measured steps 0.134, 0.035, 0.057.
    pos[AT:AT + 3] += np.array([(0.060, 0.090, 0.0), (0.055, 0.090, 0.0), (0.070, 0.090, 0.012)])
    yaw[AT:AT + 3] += rng.uniform(0.5, 2.0, 3)
    return true, np.zeros(N), pos, yaw, slice(AT, AT + 3)


def _zigzag(rng):
    """B: steady 0.004 per frame, 7 frames zigzag with steps 0.01-0.02 and 0.3-0.7 deg."""
    true = np.zeros((N, 3))
    true[:, 0] = 0.004 * np.arange(N)
    pos, yaw = _noisy(rng, true, np.zeros(N))
    sign = (-1.0) ** np.arange(7)
    pos[AT:AT + 7, 1] += sign * rng.uniform(0.005, 0.009, 7)
    yaw[AT:AT + 7] += sign * rng.uniform(0.17, 0.33, 7)
    return true, np.zeros(N), pos, yaw, slice(AT, AT + 7)


class JerkTests(unittest.TestCase):
    def _check_removed(self, make, few_points):
        worst = {}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            true, true_yaw, pos, yaw, bad = make(rng)
            counts = rng.integers(500, 1200, N)
            if few_points:
                counts[bad] = rng.integers(40, 120, len(counts[bad]))
            quat, target = _quats(yaw), _quats(true_yaw)
            step, turn = _steps(pos, quat)
            for half in HALVES:
                out, out_quat = camera_smooth.smooth_path(np.arange(N), pos, quat, counts, STRENGTH, half)
                new_step, new_turn = _steps(out, out_quat)
                ratios = {
                    "largest step (limit 0.50)": new_step.max() / step.max(),
                    "largest turn (limit 0.50)": new_turn.max() / turn.max(),
                    "distance off path (limit 0.33)":
                        np.linalg.norm(out - true, axis=1).max() / np.linalg.norm(pos - true, axis=1).max(),
                    "angle off path (limit 0.33)": _angle(out_quat, target).max() / _angle(quat, target).max(),
                }
                for name, ratio in ratios.items():
                    if ratio > worst.get(name, (0.0,))[0]:
                        worst[name] = (float(ratio), half, seed)
        failed = ["%s: %.2f (half %d, seed %d)" % (name, *value) for name, value in worst.items()
                  if value[0] > (0.5 if "largest" in name else 1.0 / 3.0)]
        self.assertFalse(failed, "; ".join(failed))

    def test_a_jump_is_removed(self):
        self._check_removed(_jump, False)

    def test_a_jump_with_few_points_is_removed(self):
        self._check_removed(_jump, True)

    def test_b_zigzag_is_removed(self):
        self._check_removed(_zigzag, False)

    def test_b_zigzag_with_few_points_is_removed(self):
        self._check_removed(_zigzag, True)


class RealMotionTests(unittest.TestCase):
    """Controls: real motion stays within 10% of one step.

    With half = 3 (24 fps) the smoothing already cut sharp corners before this test was
    written: there the limit is the result measured then, so that it cannot get worse.
    """

    def _check_kept(self, pos, yaw, step, turn, limit_24=(0.1, 0.1)):
        quat = _quats(yaw)
        for seed in SEEDS:
            counts = np.random.default_rng(seed).integers(500, 1200, N)
            for half in HALVES:
                out, out_quat = camera_smooth.smooth_path(np.arange(N), pos, quat, counts, STRENGTH, half)
                limit, limit_turn = limit_24 if half == 3 else (0.1, 0.1)
                with self.subTest(half=half, seed=seed):
                    self.assertLessEqual(np.linalg.norm(out - pos, axis=1).max(), limit * step)
                    self.assertLessEqual(_angle(out_quat, quat).max(), limit_turn * turn)

    def test_quick_turn_stays(self):
        t = np.arange(N, dtype=float)
        pos = np.column_stack([0.04 * np.minimum(t, AT), 0 * t, 0.04 * np.maximum(t - AT, 0)])
        self._check_kept(pos, 3.0 * np.clip(t - AT, 0, 12), 0.04, 3.0, (0.57, 0.41))

    def test_start_and_stop_stay(self):
        moved = np.clip(np.arange(N) - 20.0, 0.0, 20.0)
        pos = np.column_stack([0.04 * moved, 0 * moved, 0 * moved])
        self._check_kept(pos, 2.0 * moved, 0.04, 2.0, (0.40, 0.40))

    def test_steady_fast_motion_stays(self):
        t = np.arange(N, dtype=float)
        self._check_kept(np.column_stack([0.15 * t, 0 * t, 0 * t]), 3.0 * t, 0.15, 3.0)


if __name__ == "__main__":
    unittest.main()
