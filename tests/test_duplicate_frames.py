"""Tests for duplicate_frames.find_duplicates."""

import importlib.util
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARALLAX_PATH = ROOT / "src" / "autotrack_pointcloud" / "duplicate_frames.py"


def _load_duplicate_frames():
    spec = importlib.util.spec_from_file_location("duplicate_frames", PARALLAX_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


duplicate_frames = _load_duplicate_frames()


def _make_frames_with_dups(n, dup_indices):
    frames = []
    prev = None
    for i in range(n):
        if i in dup_indices:
            frames.append(prev.copy())
        else:
            f = np.random.default_rng(i).normal(0.0, 0.1, size=(8, 8))
            frames.append(f)
            prev = f
    return np.stack(frames)


def _make_frames_no_dups(n):
    rng = np.random.default_rng(1234)
    return np.stack([rng.normal(0.0, 0.1, size=(8, 8)) for _ in range(n)])


def _make_very_small_motion(n):
    frames = []
    prev = None
    for i in range(n):
        if prev is None:
            f = np.random.default_rng(1).normal(0.0, 0.1, size=(8, 8))
        else:
            f = prev + 0.005
        frames.append(f)
        prev = f
    return np.stack(frames)


def _make_slow_fragment(n):
    thumbs = _make_frames_no_dups(n)
    # make frame 2 differ from frame 1 by 2% of typical
    typical = float(np.mean(np.abs(thumbs[1] - thumbs[0])))
    shift = np.full((8, 8), 0.02 * typical)
    thumbs[2] = thumbs[1] + shift
    return thumbs


class TestDuplicateFrames(unittest.TestCase):
    def test_motion_with_duplicates(self):
        n = 10
        dups = [3, 6, 9]
        thumbs = _make_frames_with_dups(n, dups)
        self.assertEqual(duplicate_frames.find_duplicates(thumbs, tolerance=0.01), dups)

    def test_motion_without_duplicates(self):
        n = 5
        thumbs = _make_frames_no_dups(n)
        self.assertEqual(duplicate_frames.find_duplicates(thumbs, tolerance=0.01), [])

    def test_very_small_motion(self):
        n = 5
        thumbs = _make_very_small_motion(n)
        self.assertEqual(duplicate_frames.find_duplicates(thumbs, tolerance=0.01), [])

    def test_slow_fragment(self):
        n = 5
        thumbs = _make_slow_fragment(n)
        self.assertEqual(duplicate_frames.find_duplicates(thumbs, tolerance=0.01), [])

    def test_half_frames_duplicated(self):
        n = 6
        dups = [2, 4]
        thumbs = _make_frames_with_dups(n, dups)
        self.assertEqual(duplicate_frames.find_duplicates(thumbs, tolerance=0.01), dups)

    def test_static_film(self):
        n = 6
        frame = np.random.default_rng(1234).normal(0.0, 0.1, size=(8, 8))
        thumbs = np.stack([frame.copy() for _ in range(n)])
        self.assertEqual(duplicate_frames.find_duplicates(thumbs, tolerance=0.01), [])

    def test_few_frames(self):
        thumbs = np.zeros((0, 4, 4))
        self.assertEqual(duplicate_frames.find_duplicates(thumbs), [])
        thumbs = np.zeros((1, 4, 4))
        self.assertEqual(duplicate_frames.find_duplicates(thumbs), [])
        thumbs = np.zeros((2, 4, 4))
        self.assertEqual(duplicate_frames.find_duplicates(thumbs), [])

    def test_uint8_scale_invariance(self):
        n = 10
        dups = [3, 6, 9]
        thumbs = _make_frames_with_dups(n, dups)
        thumbs_uint8 = (thumbs * 255.0).astype(np.uint8)
        self.assertEqual(duplicate_frames.find_duplicates(thumbs_uint8, tolerance=0.01), dups)

    def test_1000_frames_64x36(self):
        n = 1000
        dups = [i for i in range(1, n) if i % 3 == 0]
        thumbs = _make_frames_with_dups(n, dups)
        start = time.perf_counter()
        result = duplicate_frames.find_duplicates(thumbs, tolerance=0.01)
        elapsed = time.perf_counter() - start
        self.assertEqual(result, dups)
        self.assertLess(elapsed, 1.0)


if __name__ == "__main__":
    unittest.main()
