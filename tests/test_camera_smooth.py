"""Testy wygładzania ruchu kamery (sam NumPy, bez Blendera)."""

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
_spec = importlib.util.spec_from_file_location("autotrack_camera_smooth", _CAMERA_PATH)
camera_smooth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(camera_smooth)


def _unit_quat_vec():
    return np.array([1.0, 0.0, 0.0, 0.0])


def _arc_positions(frames):
    return np.column_stack(
        [np.sin(0.05 * frames), frames * 0.02, np.cos(0.05 * frames)]
    )


def _noise(rng, n, sigma=0.1):
    return rng.normal(0.0, sigma, size=(n, 3))


class SmoothPathTests(unittest.TestCase):
    def test_noise_reduction_arc(self):
        frames = np.arange(0.0, 40.0)
        base = _arc_positions(frames)
        rng = np.random.default_rng(0)
        pos = base + _noise(rng, 40)
        quats = np.tile(_unit_quat_vec().reshape(1, 4), (40, 1)).astype(np.float64)
        counts = np.full(40, 20.0)
        out_pos, out_quat = camera_smooth.smooth_path(frames, pos, quats, counts, strength=0.5)
        pre = float(np.linalg.norm(pos - base, axis=1).mean())
        post = float(np.linalg.norm(out_pos - base, axis=1).mean())
        self.assertLess(post, pre * 0.6)
        self.assertEqual(out_pos.shape, pos.shape)
        # klatki z dużą liczbą punktów prawie się nie przesuwają
        counts_many = np.where(np.arange(40) % 4 == 0, 2000.0, 20.0)
        out_pos_many, _ = camera_smooth.smooth_path(frames, pos, quats, counts_many, strength=0.5)
        shift = np.linalg.norm(out_pos_many - pos, axis=1)[::4].mean()
        shift_20 = np.linalg.norm(out_pos - pos, axis=1)[::4].mean()
        self.assertLess(shift, shift_20 * 0.35)

    def test_sharp_turn_keeps_peak(self):
        frames = np.arange(0.0, 40.0)
        pos = np.column_stack(
            [frames, np.where(frames < 20.0, 0.0, 40.0), np.zeros(40)]
        )
        quats = np.tile(_unit_quat_vec().reshape(1, 4), (40, 1)).astype(np.float64)
        counts = np.full(40, 20.0)
        out_pos, _ = camera_smooth.smooth_path(frames, pos, quats, counts, strength=0.5)
        peak_shift = float(np.linalg.norm(out_pos - pos, axis=1).max())
        self.assertLess(peak_shift, 40.0 * 0.05)

    def test_frame_gaps_separate_segments(self):
        frames = np.concatenate([np.arange(0.0, 10.0), np.arange(20.0, 23.0)])
        base = _arc_positions(frames)
        pos = base + _noise(np.random.default_rng(1), 13)
        quats = np.tile(_unit_quat_vec().reshape(1, 4), (13, 1)).astype(np.float64)
        counts = np.full(13, 20.0)
        out_pos, _ = camera_smooth.smooth_path(frames, pos, quats, counts, strength=0.5)
        # segment 0 ma 10 klatek: przesuwamy pozycje (drganie usuwane)
        self.assertGreater(float(np.linalg.norm(out_pos[0:10] - pos[0:10], axis=1).mean()), 0.0)
        # segment 1 ma 3 klatki: pozycje bez zmian
        self.assertTrue(np.allclose(out_pos[10:13], pos[10:13], atol=1e-12))

    def test_quaternion_sign_changes_and_unit_norm(self):
        frames = np.arange(0.0, 40.0)
        pos = _arc_positions(frames)
        rng = np.random.default_rng(2)
        base_q = np.tile(_unit_quat_vec().reshape(1, 4), (40, 1)).astype(np.float64)
        flip_bits = np.zeros(40)
        for i in range(40):
            if rng.random() < 0.5:
                flip_bits[i] = -1.0
        quats = base_q * flip_bits[:, None]
        quats *= np.array([1.0, 0.2, -0.3, 0.1])
        counts = np.full(40, 20.0)
        out_pos, out_quat = camera_smooth.smooth_path(frames, pos, quats, counts, strength=0.5)
        norms = np.linalg.norm(out_quat, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-6))
        dots = out_quat @ out_quat[0]
        for i in range(1, 40):
            self.assertGreater(dots[i], 0.0)

    def test_small_segments_unchanged_positions_unit_quats(self):
        frames = np.arange(0.0, 4.0)
        pos = np.column_stack([frames, np.zeros(4), frames])
        quats = np.tile(_unit_quat_vec().reshape(1, 4), (4, 1)).astype(np.float64)
        quats[:, 1] = 0.5
        norm = np.linalg.norm(quats, axis=1, keepdims=True)
        quats = quats / norm
        counts = np.full(4, 20.0)
        out_pos, out_quat = camera_smooth.smooth_path(frames, pos, quats, counts, strength=0.5)
        self.assertTrue(np.allclose(out_pos, pos, atol=1e-12))
        self.assertTrue(np.allclose(np.linalg.norm(out_quat, axis=1), 1.0, atol=1e-6))

    def test_quaternion_already_unit(self):
        frames = np.arange(0.0, 40.0)
        pos = _arc_positions(frames)
        base = np.array([1.0, 0.15, 0.25, -0.35])
        base /= np.linalg.norm(base)
        quats = np.tile(base.reshape(1, 4), (40, 1)).astype(np.float64)
        counts = np.full(40, 20.0)
        _, out_quat = camera_smooth.smooth_path(frames, pos, quats, counts, strength=0.5)
        self.assertTrue(np.allclose(np.linalg.norm(out_quat, axis=1), 1.0, atol=1e-6))

    def test_zero_strength_and_shuffled_input_order(self):
        frames = np.arange(0.0, 40.0)
        pos = _arc_positions(frames) + _noise(np.random.default_rng(3), 40)
        quats = np.tile(_unit_quat_vec().reshape(1, 4), (40, 1)).astype(np.float64)
        counts = np.full(40, 20.0)
        out_pos0, out_quat0 = camera_smooth.smooth_path(
            frames, pos, quats, counts, strength=0.0
        )
        self.assertTrue(np.allclose(out_pos0, pos, atol=1e-12))
        self.assertTrue(np.allclose(out_quat0, quats, atol=1e-12))

        rng = np.random.default_rng(4)
        shuffle = rng.permutation(40)
        shuffled_frames = frames[shuffle]
        shuffled_pos = pos[shuffle]
        shuffled_quats = quats[shuffle]
        shuffled_counts = counts[shuffle]
        out_pos, out_quat = camera_smooth.smooth_path(
            shuffled_frames, shuffled_pos, shuffled_quats, shuffled_counts, strength=0.5
        )
        sorted_frames = np.sort(shuffled_frames)
        sorted_order = np.argsort(shuffled_frames, kind="stable")
        ref_pos, ref_quat = camera_smooth.smooth_path(
            sorted_frames,
            shuffled_pos[sorted_order],
            shuffled_quats[sorted_order],
            shuffled_counts[sorted_order],
            strength=0.5,
        )
        self.assertTrue(np.allclose(out_pos, ref_pos[np.argsort(sorted_order)], atol=1e-10))
        self.assertTrue(np.allclose(out_quat, ref_quat[np.argsort(sorted_order)], atol=1e-10))

    def test_real_point_counts_still_smooth(self):
        """Liczy się liczba punktów względem typowej w filmie, nie sama w sobie."""
        frames = np.arange(60)
        base = _arc_positions(frames)
        rng = np.random.default_rng(5)
        pos = base + _noise(rng, 60, 0.02)
        quats = np.tile(_unit_quat_vec(), (60, 1))
        for low, high in ((400, 1600), (4, 16)):
            out, _ = camera_smooth.smooth_path(frames, pos, quats, rng.integers(low, high, 60), 1.0)
            self.assertLess(np.linalg.norm(out - base, axis=1).mean(),
                            0.6 * np.linalg.norm(pos - base, axis=1).mean())

    def test_every_other_frame_is_one_path(self):
        frames = np.arange(0, 80, 2)
        base = _arc_positions(frames)
        pos = base + _noise(np.random.default_rng(6), 40, 0.02)
        out, _ = camera_smooth.smooth_path(frames, pos, np.tile(_unit_quat_vec(), (40, 1)), np.full(40, 800), 1.0)
        self.assertTrue(np.all(np.abs(out - pos).max(axis=1) > 1e-12))
        self.assertLess(np.linalg.norm(out - base, axis=1).mean(), 0.7 * np.linalg.norm(pos - base, axis=1).mean())

    def test_single_jump_is_removed_and_neighbours_stay(self):
        frames = np.arange(40)
        base = _arc_positions(frames)
        pos = base + _noise(np.random.default_rng(7), 40, 0.001)
        pos[20] += (0.5, 0.0, 0.0)
        out, _ = camera_smooth.smooth_path(frames, pos, np.tile(_unit_quat_vec(), (40, 1)), np.full(40, 800), 1.0)
        self.assertLess(np.linalg.norm(out - base, axis=1).max(), 0.01)

    def test_start_and_stop_stay(self):
        frames = np.arange(60)
        x = np.clip(frames - 20.0, 0.0, 20.0)
        pos = np.column_stack([x, 0 * x, 0 * x]) + _noise(np.random.default_rng(8), 60, 0.01)
        out, _ = camera_smooth.smooth_path(frames, pos, np.tile(_unit_quat_vec(), (60, 1)), np.full(60, 800), 1.0)
        self.assertLess(np.abs(out[:, 0] - x).max(), 0.2)

    def test_full_turn_with_changing_signs(self):
        angle = np.radians(np.arange(0.0, 400.0, 4.0))
        quats = np.column_stack([np.cos(angle / 2), 0 * angle, 0 * angle, np.sin(angle / 2)])
        given = quats * np.where(np.random.default_rng(9).random(100) < 0.5, -1.0, 1.0)[:, None]
        _, out = camera_smooth.smooth_path(np.arange(100), np.zeros((100, 3)), given, np.full(100, 800), 1.0)
        self.assertGreater(np.abs(np.sum(out * quats, axis=1)).min(), np.cos(np.radians(0.5) / 2))
        self.assertGreater(np.sum(out[1:] * out[:-1], axis=1).min(), 0.0)

    def test_hold_view_keeps_points_in_place(self):
        rng = np.random.default_rng(10)
        lens = (1300.0, 540.0, 960.0, 0.02, 0.0)
        xyz = rng.uniform((-2.0, -3.0, 5.0), (2.0, 3.0, 5.5), (300, 3))
        _, xy = camera_smooth._project(lens, np.eye(3), np.zeros(3), xyz)
        moved = np.array([0.02, 0.0, 0.0])
        before = camera_smooth.view_error(lens, np.eye(3), moved, xyz, xy)
        rotation = camera_smooth.hold_view(lens, np.eye(3), moved, xyz, xy)
        self.assertTrue(np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9))
        self.assertLess(camera_smooth.view_error(lens, rotation, moved, xyz, xy), 0.15 * before)


if __name__ == "__main__":
    unittest.main()
