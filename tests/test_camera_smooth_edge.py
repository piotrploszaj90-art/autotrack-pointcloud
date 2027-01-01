"""Edge tests for camera motion smoothing (no Blender)."""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_CAMERA_PATH = SRC / "autotrack_pointcloud" / "camera_smooth.py"
_spec = importlib.util.spec_from_file_location("autotrack_camera_smooth_edge", _CAMERA_PATH)
camera_smooth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(camera_smooth)


def _q():
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


class SmoothPathEdgeTests(unittest.TestCase):
    def test_one_two_empty_frames(self):
        # empty list
        pos, quat = camera_smooth.smooth_path([], [], [], [])
        self.assertEqual(pos.shape, (0, 3))
        self.assertEqual(quat.shape, (0, 4))

        # one frame
        p1 = np.array([[1.0, 2.0, 3.0]])
        q1 = np.array([[1.0, 0.0, 0.0, 0.0]])
        out_p, out_q = camera_smooth.smooth_path([5], p1, q1, [10])
        self.assertEqual(out_p.shape, (1, 3))
        self.assertEqual(out_q.shape, (1, 4))
        self.assertTrue(np.all(np.isfinite(out_p)))
        self.assertTrue(np.all(np.isfinite(out_q)))

        # two frames
        p2 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        q2 = np.array([_q(), _q()])
        out_p, out_q = camera_smooth.smooth_path([1, 2], p2, q2, [10, 10])
        self.assertEqual(out_p.shape, (2, 3))
        self.assertEqual(out_q.shape, (2, 4))
        self.assertTrue(np.all(np.isfinite(out_p)))
        self.assertTrue(np.all(np.isfinite(out_q)))

    def test_gap_does_not_bleed_across(self):
        # before the gap: motion around y=0, after the gap: motion around y=100
        frames = np.concatenate([np.arange(0, 20), np.arange(200, 220)])
        pos = np.zeros((40, 3))
        pos[:20, 0] = frames[:20] * 0.1
        pos[:20, 1] = np.sin(frames[:20] * 0.3) * 0.01  # small jitter
        pos[20:, 0] = (frames[20:] - 200) * 0.1
        pos[20:, 1] = 100.0 + np.sin(frames[20:] * 0.3) * 0.01
        quats = np.tile(_q(), (40, 1))
        counts = np.full(40, 100.0)

        out, _ = camera_smooth.smooth_path(frames, pos, quats, counts, strength=1.0)
        # motion after the gap must not pull the pre-gap track toward y=100
        self.assertLess(float(np.max(np.abs(out[:20, 1]))), 1.0)
        # and vice versa: the second side stays at y=100
        self.assertGreater(float(np.min(out[20:, 1])), 99.0)

    def test_single_jump_reduced(self):
        frames = np.arange(40)
        base = np.column_stack([frames * 0.1, np.zeros(40), np.zeros(40)])
        pos = base.copy()
        step = 0.1  # normal step
        pos[20] += np.array([7 * step, 0.0, 0.0])  # jump of about 7 normal steps
        quats = np.tile(_q(), (40, 1))
        counts = np.full(40, 100.0)

        out, _ = camera_smooth.smooth_path(frames, pos, quats, counts, strength=1.0)
        jump_before = float(np.linalg.norm(pos[20] - base[20]))
        jump_after = float(np.linalg.norm(out[20] - base[20]))
        self.assertLess(jump_after, jump_before * 0.5)

    def test_quaternion_sign_flip_same_result(self):
        frames = np.arange(40)
        pos = np.column_stack([np.sin(frames * 0.1), frames * 0.02, np.zeros(40)])
        # smooth rotation around Z
        angle = frames * 0.05
        quats = np.column_stack([np.cos(angle / 2), np.zeros(40), np.zeros(40), np.sin(angle / 2)])
        counts = np.full(40, 100.0)

        out_p1, out_q1 = camera_smooth.smooth_path(frames, pos.copy(), quats.copy(), counts, strength=0.7)

        flipped = quats.copy()
        flipped[20:] *= -1.0  # q and -q are the same rotation
        out_p2, out_q2 = camera_smooth.smooth_path(frames, pos.copy(), flipped, counts, strength=0.7)

        self.assertTrue(np.allclose(out_p1, out_p2, atol=1e-9))
        # same rotation: dot product close to +1 or -1, compared after sign alignment
        dots = np.abs(np.sum(out_q1 * out_q2, axis=1))
        self.assertTrue(np.all(dots > 0.999999))

    def test_straight_even_motion_almost_unchanged(self):
        frames = np.arange(60)
        pos = np.column_stack([frames * 0.1, np.zeros(60), np.ones(60) * 2.0])  # straight, uniform motion
        quats = np.tile(_q(), (60, 1))
        counts = np.full(60, 100.0)

        out_p, out_q = camera_smooth.smooth_path(frames, pos.copy(), quats.copy(), counts, strength=1.0)
        # without jitter the track should stay almost the same
        self.assertLess(float(np.max(np.linalg.norm(out_p - pos, axis=1))), 0.02)
        dots = np.abs(np.sum(out_q * quats, axis=1))
        self.assertTrue(np.all(dots > 0.999999))

    def test_zero_point_counts_no_nan(self):
        frames = np.arange(30)
        pos = np.column_stack([frames * 0.1, np.sin(frames * 0.2) * 0.05, np.zeros(30)])
        quats = np.tile(_q(), (30, 1))
        counts = np.zeros(30)  # 0 points everywhere

        out_p, out_q = camera_smooth.smooth_path(frames, pos.copy(), quats.copy(), counts, strength=0.8)
        self.assertEqual(out_p.shape, (30, 3))
        self.assertEqual(out_q.shape, (30, 4))
        self.assertFalse(np.any(np.isnan(out_p)))
        self.assertFalse(np.any(np.isnan(out_q)))
        self.assertFalse(np.any(np.isinf(out_p)))
        self.assertFalse(np.any(np.isinf(out_q)))
        # quaternions remain unit-length
        norms = np.linalg.norm(out_q, axis=1)
        self.assertTrue(np.all(np.isfinite(norms)))
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
