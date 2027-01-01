"""T18: bez zbędnej konwersji modelu w pętli zmniejszania błędu."""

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

# Wspólna atrapa bpy/mathutils, bez nadpisywania bpy.app w całym discover.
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


def _write_model(folder, error, counts):
    """Model tekstowy o podanym średnim błędzie; klatka i widzi pierwsze counts[i] punktów."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "cameras.txt"), "w") as fh:
        fh.write("1 SIMPLE_RADIAL 1000 1000 1000 500 500 0\n")
    with open(os.path.join(folder, "images.txt"), "w") as fh:
        for i, count in enumerate(counts):
            fh.write("%d 1 0 0 0 0 0 0 1 f_%06d.png\n" % (i + 1, i + 1))
            fh.write(" ".join("%r 500 %d" % (500.0 + k + error, k + 1) for k in range(count)) + "\n")
    with open(os.path.join(folder, "points3D.txt"), "w") as fh:
        for k in range(max(counts)):
            seen = [i + 1 for i, count in enumerate(counts) if count > k]
            fh.write("%d %r 0 1 9 9 9 %r %s\n" % (k + 1, k / 1000.0, error, " ".join("%d 0" % i for i in seen)))


class BezKonwersjiTest(unittest.TestCase):
    def _run(self, first, models, fail_convert=False):
        ws = tempfile.mkdtemp(prefix="bez_konwersji_")
        real_filter = colmap_engine.observation_filter
        try:
            _write_model(os.path.join(ws, "text"), *first)
            p = colmap_engine.ColmapPipeline.__new__(colmap_engine.ColmapPipeline)
            p.workspace, p.notes, p.last_error = ws, [], "failed"
            p.fixed_focal, p.fixed_distortion = [("x", 0)], [("x", 0)]
            p.s = types.SimpleNamespace(colmap_max_error=1.0, colmap_smooth_path=True)
            p._log = lambda text: None
            limits = []
            convert_calls = []

            def fake_filter(src, dst, max_error, min_points=100, min_track=3, cancelled=None, binary=False):
                limits.append(max_error)
                _write_model(dst, *models[max_error])
                return {"mean_error": models[max_error][0], "share_kept": 0.9,
                        "min_points_per_frame": min(models[max_error][1]), "saved_frames": 0}

            colmap_engine.observation_filter = types.SimpleNamespace(filter_text_model=fake_filter)

            def colmap(label, title, command, options, p0, p1, total=0, stages=None):
                options = dict(options)
                yield True
                if command == "point_filtering":
                    limits.append(options["max_reproj_error"])
                elif command == "bundle_adjuster":
                    _write_model(options["output_path"], *models[limits[-1]])
                elif command == "model_converter":
                    convert_calls.append(dict(options))
                    if fail_convert:
                        return 1
                    shutil.copytree(options["input_path"], options["output_path"], dirs_exist_ok=True)
                return 0

            p._colmap = colmap
            steps = p._lower_error(os.path.join(ws, "text"), True)
            while True:
                try:
                    next(steps)
                except StopIteration as stop:
                    text = stop.value
                    break
            error, counts = colmap_engine._model_strength(text)
            return round(error, 3), list(counts.values()), limits, convert_calls, p.notes, text, ws
        finally:
            colmap_engine.observation_filter = real_filter
            # ws zostaje do sprawdzenia w testach; sprzątamy tutaj
            shutil.rmtree(ws, ignore_errors=True)

    def test_one_convert_when_improved(self):
        many, fewer = [400] * 5, [360] * 5
        error, counts, limits, converts, notes, text, ws = self._run(
            (0.40, many), {0.8: (0.33, fewer), 0.7: (0.30, fewer)})
        self.assertEqual((error, counts, limits, notes), (0.30, fewer, [0.8, 0.7], []))
        self.assertEqual(len(converts), 1)
        self.assertEqual(converts[0]["output_type"], "TXT")
        self.assertEqual(converts[0]["output_path"], os.path.join(ws, "text_tighter_final"))

    def test_no_convert_when_no_improvement(self):
        many = [400] * 5
        error, counts, limits, converts, notes, _text, _ws = self._run((0.30, many), {})
        self.assertEqual((error, counts, limits, notes), (0.30, many, [], []))
        self.assertEqual(len(converts), 0)

    def test_no_convert_when_all_rounds_rejected(self):
        many, bad = [400] * 5, [260] * 5  # 65% < 68% => odrzucone
        error, counts, limits, converts, notes, _text, _ws = self._run(
            (0.40, many), {0.8: (0.30, bad), 0.7: (0.20, bad), 0.6: (0.20, bad), 0.55: (0.20, bad)})
        self.assertEqual(error, 0.40)
        self.assertEqual(counts, many)
        self.assertEqual(len(converts), 0)

    def test_failed_convert_keeps_old_model_and_reports_its_error(self):
        many, fewer = [400] * 5, [360] * 5
        error, counts, _limits, converts, notes, _text, _ws = self._run(
            (0.40, many), {0.8: (0.33, fewer), 0.7: (0.30, fewer)}, fail_convert=True)
        # zostaje stary model (0.40), nie lepszy (0.30)
        self.assertEqual(error, 0.40)
        self.assertEqual(counts, many)
        self.assertEqual(len(converts), 1)
        self.assertTrue(any("0.40" in n for n in notes), notes)
        self.assertFalse(any("0.30" in n for n in notes), notes)


if __name__ == "__main__":
    unittest.main()
