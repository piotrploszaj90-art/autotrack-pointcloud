"""rescale() when the first round drops every point that connects the sides (numpy, no Blender)."""

import contextlib
import importlib.util
import io
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"


def _load(name):
    spec = importlib.util.spec_from_file_location("autotrack_" + name, _SRC / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ts = _load("track_scale")
dw = _load("depth_worker")
FOCAL, SOLVE_ERROR = 1500.0, 0.3
COUNT = 24                              # cameras
FRAMES = np.arange(1, COUNT + 1)
STILL = np.tile(np.eye(3), (COUNT, 1, 1))


def _walk(rng):
    return np.cumsum(np.array([0.2, 0.0, 0.0]) + rng.normal(0.0, 0.01, (COUNT, 3)), axis=0)


def _points(rng, centers, first, last):
    """Points in front of the middle camera of their frames."""
    middle = (first + last) // 2
    return centers[middle] + rng.uniform((-2.0, -2.0, 4.0), (2.0, 2.0, 8.0), (len(first), 3))


def unfit(seed):
    """Every connecting point is seen by all cameras, and the footage forbids the new scale."""
    rng = np.random.default_rng(seed)
    centers = _walk(rng)
    first, last = np.zeros(200, int), np.full(200, COUNT - 1)
    factor = np.where(FRAMES <= COUNT // 2, 0.0, rng.uniform(1.0, 2.0))
    return centers, _points(rng, centers, first, last), np.c_[FRAMES[first], FRAMES[last]], factor


class RescaleAllPointsDropped(unittest.TestCase):
    def test_none_when_every_connecting_point_is_dropped(self):
        for seed in range(25):
            with self.subTest(seed=seed):
                centers, points, ranges, factor = unfit(seed)
                self.assertIsNone(ts.rescale(FRAMES, STILL, centers, points, ranges, factor, FOCAL, SOLVE_ERROR))

    def test_steady_scale_leaves_the_solve(self):
        rng = np.random.default_rng(1)
        centers = _walk(rng)
        before, after = 7, 16           # cameras where the transition begins and ends
        # Many points on each side only, few (under a tenth) seen all the way through.
        first = np.r_[np.zeros(3000, int), np.full(3000, after), np.zeros(200, int)]
        last = np.r_[np.full(3000, before), np.full(3000, COUNT - 1), np.full(200, COUNT - 1)]
        points = _points(rng, centers, first, last)
        ranges = np.c_[FRAMES[first], FRAMES[last]]
        scales = np.interp(np.arange(COUNT), [before, after], [0.0, 1.5])
        jump = {"first": before, "last": after, "jump": 1.5}
        views = [{"frame": int(f), "z": np.ones(200)} for f in FRAMES]
        frames = [{"frame": int(f)} for f in FRAMES]
        track = {"frames": FRAMES, "rot": STILL, "centers": centers, "error": SOLVE_ERROR}
        camera = dw.Camera({"fx": FOCAL, "fy": FOCAL, "cx": 200.0, "cy": 200.0}, 400, 400)
        out = io.StringIO()
        with mock.patch.object(dw, "_track_scale", return_value=ts), \
                mock.patch.object(dw, "chain_scales", return_value=(scales, np.ones(COUNT, bool))), \
                mock.patch.object(ts, "find_jumps", return_value=([jump], [])), \
                contextlib.redirect_stdout(out):
            result = dw.steady_scale(views, None, frames, points, ranges, camera, None, track)
        self.assertIsNone(result)
        self.assertIn("left as it is", out.getvalue())

    def test_good_data_is_still_corrected(self):
        rng = np.random.default_rng(3)
        # The camera stands still from 8 to 15: only points seen from there connect the sides.
        true = _walk(rng)
        true[8:16] = true[8]
        true[16:] -= true[16] - true[8] - (0.2, 0.0, 0.0)
        half = COUNT // 2
        first = np.r_[rng.integers(0, half - 5, 1000), rng.integers(half, COUNT - 5, 1000),
                      rng.integers(8, 11, 400)]
        last = first + 5
        world = _points(rng, true, first, last)
        # The solve: everything after the middle comes out 1.3 times too big.
        size = np.where(FRAMES <= COUNT // 2, 1.0, 1.3)
        steps = np.diff(true, axis=0) * np.sqrt(size[1:] * size[:-1])[:, None]
        centers = np.cumsum(np.r_[true[:1], steps], axis=0)
        middle = (first + last) // 2
        points = centers[middle] + (world - true[middle]) * size[middle][:, None]
        factor = -np.log(size)
        crossing = (first < COUNT // 2) & (last >= COUNT // 2)
        self.assertGreaterEqual(crossing.sum(), ts.MIN_POINTS)

        solve = ts.rescale(FRAMES, STILL, centers, points, np.c_[FRAMES[first], FRAMES[last]], factor,
                           FOCAL, SOLVE_ERROR)

        self.assertIsNotNone(solve)
        for name in ("rot", "centers", "points", "error"):
            self.assertTrue(np.isfinite(solve[name]).all(), name)
        self.assertLessEqual(solve["error"], 0.35)

        def sides(path):
            step = np.linalg.norm(np.diff(path, axis=0), axis=1)
            return np.median(step[16:]) / np.median(step[:8])

        self.assertAlmostEqual(sides(centers), 1.3, delta=0.1)
        self.assertAlmostEqual(sides(solve["centers"]), 1.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
