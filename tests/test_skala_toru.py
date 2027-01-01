"""Tests of the correction of a scale jump in the camera path (numpy, no Blender)."""

import importlib.util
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
SIZE, FOCAL = 400, 300.0
CAMERA = dw.Camera({"fx": FOCAL, "fy": FOCAL, "cx": 200.0, "cy": 200.0}, SIZE, SIZE)
RAYS = dw.PixelRays(CAMERA).get(200, 200)
FRAMES = np.arange(1, 242)
KEYS = FRAMES[::8]
TURN = (100, 140)
ROOM = np.array([6.0, 2.0, 6.0])      # half sizes of a box room


def _room_depth(rot, center, a, b):
    """Depth (z) of the room's walls along the rays (a, b, 1) of a camera."""
    rays = np.stack([a, b, np.ones_like(a)], -1) @ rot
    with np.errstate(divide="ignore"):
        reach = np.where(rays > 0, (ROOM - center) / rays, (-ROOM - center) / rays)
    return reach.min(axis=-1)


def film(jump=1.0, noise=0.0, seed=1):
    """A walk, a turn by 150 degrees nearly on the spot and a walk in a box room. Before the
    turn the solve is `jump` times too small; its scale changes evenly during the turn."""
    rng = np.random.default_rng(seed)
    share = np.clip((FRAMES - TURN[0]) / (TURN[1] - TURN[0]), 0.0, 1.0)
    angle = np.radians(150.0) * share
    rot = np.array([[[np.cos(t), 0, -np.sin(t)], [0, 1, 0], [np.sin(t), 0, np.cos(t)]] for t in angle])
    speed = np.where((FRAMES > TURN[0]) & (FRAMES < TURN[1]), 0.001, 0.02)
    steps = np.stack([speed, 0.1 * speed * np.sin(FRAMES / 9.0), 0.3 * speed], 1)
    centers = np.cumsum(steps, axis=0) - (1.0, 0.0, 0.5)
    points, ranges = [], []
    for k in range(0, len(FRAMES), 4):      # points found on this frame, seen for some frames after it
        a, b = rng.uniform(-0.6, 0.6, (2, 60))
        z = _room_depth(rot[k], centers[k], a, b)
        world = np.stack([a * z, b * z, z], 1) @ rot[k] + centers[k]
        end = np.full(len(a), k)
        for i in range(k, min(k + 48, len(FRAMES))):
            p = (world - centers[i]) @ rot[i].T
            on = (p[:, 2] > 0.1) & (np.abs(p[:, :2] / np.maximum(p[:, 2:], 0.1)) < 0.66).all(axis=1)
            end = np.where(on & (end == i - 1), i, end)
        good = end >= k + 3
        points.append(world[good])
        ranges.append(np.stack([np.full(good.sum(), FRAMES[k]), FRAMES[end[good]]], 1))
    points, ranges = np.concatenate(points), np.concatenate(ranges)
    log = np.log(jump) * (share - 1.0)
    factor = np.exp(log)
    steps = np.diff(centers, axis=0) * np.sqrt(factor[1:] * factor[:-1])[:, None]
    bent = np.r_[centers[:1], centers[:1] + np.cumsum(steps, axis=0)]
    middle = (np.searchsorted(FRAMES, ranges[:, 0]) + np.searchsorted(FRAMES, ranges[:, 1])) // 2
    bent_points = bent[middle] + (points - centers[middle]) * factor[middle][:, None]
    preds = []
    for frame in KEYS:
        k = frame - 1
        depth = _room_depth(rot[k], centers[k], *RAYS)
        preds.append((1.0 / (depth * np.exp(noise * rng.normal()))).astype(np.float32))
    track = {"frames": FRAMES, "rot": rot, "centers": bent, "error": 0.3}
    items = [{"frame": int(f), "rot": rot[f - 1], "trans": -rot[f - 1] @ bent[f - 1]} for f in KEYS]
    return {"track": track, "points": bent_points, "ranges": ranges, "preds": preds, "frames": items,
            "true": centers}


def steady(f, views=None):
    if views is None:
        views = first(f)
    with mock.patch.object(dw, "info") as info:
        out = dw.steady_scale(views, f["preds"], f["frames"], f["points"], f["ranges"], CAMERA, RAYS, f["track"])
    return out, [c.args[0] for c in info.call_args_list]


def first(f):
    return dw.first_scales(f["preds"], f["frames"], f["points"], f["ranges"], CAMERA, np.random.default_rng(1))[0]


def sizes(centers, true):
    """Size of the path before and after the turn relative to the true one."""
    return [np.linalg.norm(centers[b] - centers[a]) / np.linalg.norm(true[b] - true[a])
            for a, b in ((0, TURN[0] - 2), (TURN[1] + 1, len(FRAMES) - 1))]


class TestScaleOfTheTrack(unittest.TestCase):
    def test_jump_is_taken_out(self):
        f = film(1.75)
        before = sizes(f["track"]["centers"], f["true"])
        self.assertAlmostEqual(before[1] / before[0], 1.75, delta=0.02)
        out, texts = steady(f)
        self.assertIsNotNone(out, texts)
        solve = out[0]
        after = sizes(solve["centers"], f["true"])
        self.assertAlmostEqual(after[1] / after[0], 1.0, delta=0.05)
        self.assertIn("corrected", texts[0])
        # Scale of every key frame against the middle one, measured with the depth again.
        self.assertLess(np.abs(dw.chain_scales(out[2], CAMERA, RAYS)[0]).max(), 0.05)
        # The points stay at their places in the picture.
        self.assertLess(solve["error"], ts.MAX_ERROR)
        keep = solve["keep"]
        self.assertGreater(keep.mean(), 0.9)
        for k in range(0, len(FRAMES), 20):
            seen = keep & (f["ranges"][:, 0] <= FRAMES[k]) & (f["ranges"][:, 1] >= FRAMES[k])
            old = (f["points"][seen] - f["track"]["centers"][k]) @ f["track"]["rot"][k].T
            new = (solve["points"][seen] - solve["centers"][k]) @ solve["rot"][k].T
            off = FOCAL * np.linalg.norm(old[:, :2] / old[:, 2:] - new[:, :2] / new[:, 2:], axis=1)
            self.assertLess(np.median(off), 0.5)
        # No new jerk in the path: no step much longer than the longest true one.
        step = np.linalg.norm(np.diff(solve["centers"], axis=0), axis=1).max()
        self.assertLess(step, 1.3 * np.linalg.norm(np.diff(f["true"], axis=0), axis=1).max() * max(after))

    def test_turn_without_jump_stays(self):
        out, texts = steady(film(1.0))
        self.assertIsNone(out)
        self.assertEqual(texts, [])

    def test_noise_of_the_depth_alone_changes_nothing(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                self.assertIsNone(steady(film(1.0, noise=0.1, seed=seed))[0])

    def test_noisy_scales_stay(self):
        f = film(1.0)
        rng = np.random.default_rng(5)
        views = first(f)
        for view in views:      # first scales that are off by 10 % each
            view["inv"] = view["inv"] * np.float32(np.exp(rng.normal(0.0, 0.1)))
        self.assertIsNone(steady(f, views)[0])

    def test_footage_that_forbids_it_keeps_the_solve(self):
        with mock.patch.object(ts, "MAX_ERROR", 0.0), mock.patch.object(dw, "_track_scale", lambda: ts):
            out, texts = steady(film(1.75))
        self.assertIsNone(out)
        self.assertIn("left as it is", texts[0])

    def test_broken_geometry_keeps_the_solve(self):
        broken = mock.patch.object(ts, "rescale", side_effect=np.linalg.LinAlgError)
        with broken, mock.patch.object(dw, "_track_scale", lambda: ts):
            self.assertIsNone(steady(film(1.75))[0])


class TestFindJumps(unittest.TestCase):
    MANY = [500] * 24

    def test_lasting_jump(self):
        scales = [0.0] * 10 + [0.2, 0.45] + [0.56] * 12
        accepted, rejected = ts.find_jumps(scales, self.MANY)
        self.assertEqual([(j["first"], j["last"]) for j in accepted], [(9, 12)])
        self.assertEqual(rejected, [])
        factor = ts.correction(scales, self.MANY, accepted)
        self.assertLess(np.ptp(factor + scales), 1e-6)

    def test_short_stretch_end_and_few_points_are_left(self):
        for scales, counts in (
                ([0.0] * 10 + [0.35] * 5 + [0.0] * 9, self.MANY),   # comes back
                ([0.0] * 21 + [0.3] * 3, self.MANY),                # only the last key frames
                ([0.0] * 12 + [0.4] * 12, [500] * 12 + [60] * 12),  # too few points
                ([0.0] * 12 + [0.15] * 12, self.MANY)):             # small
            with self.subTest(scales=scales):
                self.assertEqual(ts.find_jumps(scales, counts)[0], [])

    def test_many_shared_points_speak_against_a_jump(self):
        ranges = np.array([[1, 50]] * 30 + [[1, 10]] * 70 + [[40, 90]] * 70)
        self.assertFalse(ts.loosely_tied(ranges, 5, 45))
        self.assertTrue(ts.loosely_tied(ranges[28:], 5, 45))


if __name__ == "__main__":
    unittest.main()
