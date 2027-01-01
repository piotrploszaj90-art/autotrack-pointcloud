"""Testy read_model/_model_strength na uszkodzonym modelu COLMAP (bez Blendera)."""

import importlib.util
import os
import shutil
import sys
import tempfile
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

# Wspólna atrapa bpy/mathutils (jak w pozostałych testach bez Blendera).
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

BROKEN = "Wynik COLMAP-a jest niepełny: sprawdź, czy na dysku jest wolne miejsce"


def _write_model(folder, cameras, images, points):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "cameras.txt"), "w", encoding="utf-8") as fh:
        fh.write(cameras)
    with open(os.path.join(folder, "images.txt"), "w", encoding="utf-8") as fh:
        fh.write(images)
    with open(os.path.join(folder, "points3D.txt"), "w", encoding="utf-8") as fh:
        fh.write(points)


class ReadModelTests(unittest.TestCase):
    def test_empty_second_line_is_valid(self):
        tmp = tempfile.mkdtemp(prefix="rm_")
        try:
            _write_model(tmp,
                         "1 SIMPLE_PINHOLE 1920 1080 1000 960 540\n",
                         "# Image list\n"
                         "1 1 0 0 0 0 0 0 1 frame1.png\n"
                         "\n"
                         "2 1 0 0 0 0.1 0 0 1 frame2.png\n"
                         "10 20 1\n",
                         "# 3D point list\n"
                         "1 0 0 5 255 0 0 0.5 2 0\n")
            data = colmap_engine.read_model(tmp)
            self.assertEqual(list(data["poses"].keys()), ["frame1.png", "frame2.png"])
            self.assertEqual(len(data["views"]["frame1.png"][0]), 0)
            self.assertEqual(data["views"]["frame2.png"][0].tolist(), [0])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_truncated_images_missing_second_line(self):
        tmp = tempfile.mkdtemp(prefix="rm_")
        try:
            _write_model(tmp,
                         "1 SIMPLE_PINHOLE 1920 1080 1000 960 540\n",
                         "# Image list\n"
                         "1 1 0 0 0 0 0 0 1 frame1.png\n"
                         "10 20 1\n"
                         "2 1 0 0 0 0.1 0 0 1 frame2.png\n",  # brak linii punktów
                         "# 3D point list\n"
                         "1 0 0 5 255 0 0 0.5 1 0\n")
            with self.assertRaises(colmap_engine.PipelineError) as ctx:
                colmap_engine.read_model(tmp)
            self.assertEqual(str(ctx.exception), BROKEN)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_truncated_points3d(self):
        tmp = tempfile.mkdtemp(prefix="rm_")
        try:
            _write_model(tmp,
                         "1 SIMPLE_PINHOLE 1920 1080 1000 960 540\n",
                         "# Image list\n1 1 0 0 0 0 0 0 1 frame1.png\n10 20 1\n",
                         "# 3D point list\n1 0 0 5 255 0 0 0.5 1 0\n2 1 0 5 0 255\n")
            with self.assertRaises(colmap_engine.PipelineError) as ctx:
                colmap_engine.read_model(tmp)
            self.assertEqual(str(ctx.exception), BROKEN)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_truncated_cameras(self):
        tmp = tempfile.mkdtemp(prefix="rm_")
        try:
            _write_model(tmp,
                         "1 SIMPLE_PINHOLE 1920 1080 1000\n",  # urwana linia kamery
                         "# Image list\n",
                         "# 3D point list\n")
            with self.assertRaises(colmap_engine.PipelineError) as ctx:
                colmap_engine.read_model(tmp)
            self.assertEqual(str(ctx.exception), BROKEN)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_model_strength_raises_broken_pipeline_error(self):
        tmp = tempfile.mkdtemp(prefix="rm_")
        try:
            _write_model(tmp,
                         "1 SIMPLE_PINHOLE 1920 1080 1000 960 540\n",
                         "# Image list\n1 1 0 0 0 0 0 0 1 frame1.png\n",  # brak linii punktów
                         "# 3D point list\n")
            with self.assertRaises(colmap_engine.PipelineError) as ctx:
                colmap_engine._model_strength(tmp)
            self.assertEqual(str(ctx.exception), BROKEN)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
