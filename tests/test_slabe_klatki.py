"""T17 tests: weak frames do not block error reduction."""

import importlib.util
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests"
for path in (SRC, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import atrapa_bpy  # noqa: E402

# Shared bpy/mathutils mock, without overriding bpy.app in the whole discover.
atrapa_bpy.install()

pkg = types.ModuleType("autotrack_pointcloud")
pkg.__path__ = [str(SRC / "autotrack_pointcloud")]
sys.modules.setdefault("autotrack_pointcloud", pkg)
ss = types.ModuleType("autotrack_pointcloud.scene_setup")
ss._fcurves_of = lambda a: []
sys.modules.setdefault("autotrack_pointcloud.scene_setup", ss)
for mod in ["depth", "walls", "camera_smooth", "pose_filter", "camera_jumps", "parallax", "observation_filter"]:
    full = f"autotrack_pointcloud.{mod}"
    if full in sys.modules:
        continue
    p = SRC / "autotrack_pointcloud" / f"{mod}.py"
    if p.exists():
        spec = importlib.util.spec_from_file_location(full, p)
        m = importlib.util.module_from_spec(spec)
        sys.modules[full] = m
        try:
            spec.loader.exec_module(m)
        except Exception:
            sys.modules[full] = types.ModuleType(full)
    else:
        sys.modules[full] = types.ModuleType(full)

spec = importlib.util.spec_from_file_location(
    "autotrack_pointcloud.colmap_engine", SRC / "autotrack_pointcloud" / "colmap_engine.py")
colmap_engine = importlib.util.module_from_spec(spec)
sys.modules["autotrack_pointcloud.colmap_engine"] = colmap_engine
spec.loader.exec_module(colmap_engine)

spec2 = importlib.util.spec_from_file_location(
    "autotrack_observation_filter", SRC / "autotrack_pointcloud" / "observation_filter.py")
observation_filter = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(observation_filter)


def run_gen(gen):
    try:
        while True:
            next(gen)
    except StopIteration as e:
        return e.value


def _make_engine(tmp, strengths):
    """Silnik z podmienionym _model_strength i sztucznymi krokami."""
    eng = object.__new__(colmap_engine.ColmapPipeline)
    eng.workspace = tmp
    eng.s = types.SimpleNamespace(colmap_smooth_path=True, colmap_max_error=1.0)
    eng.notes = []
    eng._status = lambda *a, **k: None
    eng._log = lambda *a, **k: None

    def fake_strength(path, cancelled=None):
        if path in strengths:
            return strengths[path]
        return strengths["after"]

    eng._model_strength_orig = colmap_engine._model_strength

    def fake_filter(source, target, max_error):
        os.makedirs(target, exist_ok=True)
        yield True
        return {"share_kept": 1.0, "min_points_per_frame": 999, "saved_frames": 0}

    def fake_adjust(source, name, *a, **k):
        path = os.path.join(tmp, name)
        os.makedirs(path, exist_ok=True)
        yield True
        return path

    def fake_convert(model, name="text"):
        path = os.path.join(tmp, name)
        os.makedirs(path, exist_ok=True)
        yield True
        return path

    eng._filter_text = fake_filter
    eng._filter = fake_filter
    eng._adjust = fake_adjust
    eng._convert = fake_convert
    return eng, fake_strength


class LowerErrorWeakFrameTests(unittest.TestCase):
    def test_weak_1pt_frame_drops_to_zero_but_stays_in_model(self):
        # Weak frame (1 pt at start) drops to 0, but is still in the model -> does not block.
        with tempfile.TemporaryDirectory() as tmp:
            start = ("text_start",)
            strengths = {
                os.path.join(tmp, "text"): (0.50, {"weak": 1, "strong": 200}),
                "after": (0.30, {"weak": 0, "strong": 190}),
            }
            eng, fake_strength = _make_engine(tmp, strengths)
            orig = colmap_engine._model_strength
            colmap_engine._model_strength = fake_strength
            try:
                text = os.path.join(tmp, "text")
                os.makedirs(text, exist_ok=True)
                result = run_gen(eng._lower_error(text, False))
            finally:
                colmap_engine._model_strength = orig
            # step accepted (error dropped to 0.30 <= target 0.308) -> model swapped
            self.assertTrue(os.path.exists(os.path.join(tmp, "text_before_tighter")))
            self.assertEqual(eng.notes, [])

    def test_frame_disappears_from_model_blocks(self):
        # Frame disappears from model (no name in counts) -> blocks, even if it was weak.
        with tempfile.TemporaryDirectory() as tmp:
            strengths = {
                os.path.join(tmp, "text"): (0.50, {"weak": 1, "strong": 200}),
                "after": (0.30, {"strong": 190}),  # weak disappeared
            }
            eng, fake_strength = _make_engine(tmp, strengths)
            orig = colmap_engine._model_strength
            colmap_engine._model_strength = fake_strength
            try:
                text = os.path.join(tmp, "text")
                os.makedirs(text, exist_ok=True)
                result = run_gen(eng._lower_error(text, False))
            finally:
                colmap_engine._model_strength = orig
            # zablokowane -> zostaje oryginalny text
            self.assertFalse(os.path.exists(os.path.join(tmp, "text_before_tighter")))

    def test_strong_frame_100_to_85_ok_100_to_70_blocks(self):
        # Strong frame 100 -> 85: does not block (threshold 0.8*100=80).
        with tempfile.TemporaryDirectory() as tmp:
            strengths = {
                os.path.join(tmp, "text"): (0.50, {"a": 100, "b": 120}),
                "after": (0.30, {"a": 85, "b": 110}),
            }
            eng, fake_strength = _make_engine(tmp, strengths)
            orig = colmap_engine._model_strength
            colmap_engine._model_strength = fake_strength
            try:
                text = os.path.join(tmp, "text")
                os.makedirs(text, exist_ok=True)
                result = run_gen(eng._lower_error(text, False))
            finally:
                colmap_engine._model_strength = orig
            self.assertTrue(os.path.exists(os.path.join(tmp, "text_before_tighter")))

        # Mocna klatka 100 -> 70: blokuje.
        with tempfile.TemporaryDirectory() as tmp:
            strengths = {
                os.path.join(tmp, "text"): (0.50, {"a": 100, "b": 120}),
                "after": (0.30, {"a": 70, "b": 110}),
            }
            eng, fake_strength = _make_engine(tmp, strengths)
            orig = colmap_engine._model_strength
            colmap_engine._model_strength = fake_strength
            try:
                text = os.path.join(tmp, "text")
                os.makedirs(text, exist_ok=True)
                result = run_gen(eng._lower_error(text, False))
            finally:
                colmap_engine._model_strength = orig
            self.assertFalse(os.path.exists(os.path.join(tmp, "text_before_tighter")))

    def test_mid_frame_uses_04_ratio(self):
        # Frame between WEAK_FRAME_POINTS and TIGHTER_MIN_POINTS: threshold 0.4*n.
        # start 20 -> 7 points: 7 < 8, so it blocks.
        with tempfile.TemporaryDirectory() as tmp:
            strengths = {
                os.path.join(tmp, "text"): (0.50, {"mid": 20, "strong": 200}),
                "after": (0.30, {"mid": 7, "strong": 190}),
            }
            eng, fake_strength = _make_engine(tmp, strengths)
            orig = colmap_engine._model_strength
            colmap_engine._model_strength = fake_strength
            try:
                text = os.path.join(tmp, "text")
                os.makedirs(text, exist_ok=True)
                result = run_gen(eng._lower_error(text, False))
            finally:
                colmap_engine._model_strength = orig
            self.assertFalse(os.path.exists(os.path.join(tmp, "text_before_tighter")))

    def test_weak_frame_below_15_not_blocked_even_low(self):
        # Frame 10 pts at start drops to 2 -> does not block (weak, <15).
        with tempfile.TemporaryDirectory() as tmp:
            strengths = {
                os.path.join(tmp, "text"): (0.50, {"weak": 10, "strong": 200}),
                "after": (0.30, {"weak": 2, "strong": 190}),
            }
            eng, fake_strength = _make_engine(tmp, strengths)
            orig = colmap_engine._model_strength
            colmap_engine._model_strength = fake_strength
            try:
                text = os.path.join(tmp, "text")
                os.makedirs(text, exist_ok=True)
                result = run_gen(eng._lower_error(text, False))
            finally:
                colmap_engine._model_strength = orig
            self.assertTrue(os.path.exists(os.path.join(tmp, "text_before_tighter")))


class FilterCancelTests(unittest.TestCase):
    def _make_big_model(self, folder, n_images=600, n_points=1000):
        # Simple synthetic model: SIMPLE_PINHOLE cameras, points in front of cameras.
        os.makedirs(folder, exist_ok=True)
        # cameras.txt
        with open(os.path.join(folder, "cameras.txt"), "w") as fh:
            fh.write("# Camera list with one line of data per camera:\n")
            fh.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
            fh.write("# Number of cameras: 1\n")
            fh.write("1 SIMPLE_PINHOLE 1920 1080 1200 960 540\n")

        rng = np.random.default_rng(42)
        pts_xyz = np.column_stack([
            rng.uniform(-2, 2, n_points),
            rng.uniform(-1, 1, n_points),
            rng.uniform(4, 8, n_points),
        ])
        # images.txt
        with open(os.path.join(folder, "images.txt"), "w") as fh:
            fh.write("# Image list with two lines of data per image:\n")
            fh.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
            fh.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
            fh.write("# Number of images: %d, mean observations per image: %d\n" % (n_images, n_points))
            for i in range(n_images):
                name = "frame_%04d.png" % i
                fh.write("%d 1 0 0 0 %g 0 0 1 %s\n" % (i + 1, i * 0.01, name))
                # prosta projekcja dla SIMPLE_PINHOLE f=1200 cx=960 cy=540, kamera patrzy w +Z
                # Xc = Xw - tx, Yc = Yw, Zc = Zw
                tx = i * 0.01
                Xc = pts_xyz[:, 0] - tx
                Yc = pts_xyz[:, 1]
                Zc = pts_xyz[:, 2]
                u = 1200 * (Xc / Zc) + 960
                v = 1200 * (Yc / Zc) + 540
                flat = []
                for j in range(n_points):
                    flat.append(str(u[j])); flat.append(str(v[j])); flat.append(str(j + 1))
                fh.write(" ".join(flat) + "\n")

        # points3D.txt
        with open(os.path.join(folder, "points3D.txt"), "w") as fh:
            fh.write("# 3D point list with one line of data per point:\n")
            fh.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
            fh.write("# Number of points: %d, mean track length: %d\n" % (n_points, n_images))
            for j in range(n_points):
                x, y, z = pts_xyz[j]
                track = []
                for i in range(n_images):
                    track.append(str(i + 1)); track.append(str(j))
                fh.write("%d %g %g %g 100 100 100 0.5 %s\n" % (j + 1, x, y, z, " ".join(track)))

    def test_cancel_stops_quickly(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src_model")
            dst = os.path.join(tmp, "dst_model")
            self._make_big_model(src, n_images=600, n_points=1000)

            calls = {"n": 0}

            def cancelled():
                calls["n"] += 1
                # interrupt after a moment of work (after entering the processing loops)
                return calls["n"] > 200

            t0 = time.monotonic()
            err = None
            try:
                observation_filter.filter_text_model(src, dst, max_error=0.8, cancelled=cancelled)
            except Exception as ex:
                err = ex
            dt = time.monotonic() - t0
            self.assertIsNotNone(err, "the filter should have been interrupted")
            self.assertLess(dt, 1.0, "the interruption took too long: %.2fs" % dt)


if __name__ == "__main__":
    unittest.main()
