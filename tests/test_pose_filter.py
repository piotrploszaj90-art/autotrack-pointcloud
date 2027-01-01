"""Tests for pose_filter without Blender."""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSE_PATH = ROOT / "src" / "autotrack_pointcloud" / "pose_filter.py"


def _load_pose_filter():
    spec = importlib.util.spec_from_file_location("pose_filter", POSE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pose_filter = _load_pose_filter()


class TestPoseFilter(unittest.TestCase):
    def test_all_good(self):
        frames = list(range(1, 101))
        counts = [1800] * 100
        self.assertEqual(pose_filter.reliable_frames(frames, counts), [True] * 100)

    def test_two_weak_in_the_middle(self):
        frames = list(range(1, 101))
        counts = [1800] * 100
        counts[49] = 10
        counts[50] = 10
        expected = [True] * 100
        expected[49] = False
        expected[50] = False
        self.assertEqual(pose_filter.reliable_frames(frames, counts), expected)

    def test_weak_first_and_last(self):
        frames = list(range(1, 101))
        counts = [1800] * 100
        counts[0] = 10
        counts[-1] = 10
        self.assertEqual(pose_filter.reliable_frames(frames, counts), [True] * 100)

    def test_chain_of_20_weak(self):
        frames = list(range(1, 301))
        counts = [1800] * 300
        for i in range(140, 160):
            counts[i] = 10
        self.assertEqual(pose_filter.reliable_frames(frames, counts), [True] * 300)

    def test_15_single_weak(self):
        frames = list(range(1, 101))
        counts = [1800] * 100
        for i in range(4, 89, 6):
            counts[i] = 10
        self.assertEqual(pose_filter.reliable_frames(frames, counts), [True] * 100)

    def test_poor_film(self):
        frames = list(range(1, 21))
        counts = [30] * 20
        self.assertEqual(pose_filter.reliable_frames(frames, counts), [True] * 20)

    def test_all_zero_counts_keep_the_film(self):
        """A film of empty frames is all weak, but max_share keeps it whole."""
        self.assertEqual(pose_filter.reliable_frames([1, 2, 3, 4, 5], [0, 0, 0, 0, 0]), [True] * 5)

    def test_zero_count_is_always_weak(self):
        """A frame with no points is weak even when the median is 0 (threshold 0)."""
        frames = list(range(1, 12))
        counts = [0] * 6 + [1800] * 5
        expected = [True] + [False] * 5 + [True] * 5
        # max_share=1.0 disables the keep-everything fallback, so weak frames really drop.
        self.assertEqual(pose_filter.reliable_frames(frames, counts, max_share=1.0), expected)

    def test_two_frames(self):
        self.assertEqual(pose_filter.reliable_frames([1, 2], [10, 10]), [True, True])

    def test_empty(self):
        self.assertEqual(pose_filter.reliable_frames([], []), [])


if __name__ == "__main__":
    unittest.main()
