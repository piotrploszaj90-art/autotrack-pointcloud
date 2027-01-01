"""Test limitu czasu mappingu (bez Blendera, bez prawdziwego COLMAP-a)."""

import importlib.util
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests"
for path in (SRC, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import atrapa_bpy  # noqa: E402

# Wspólna, kompletna atrapa bpy (bpy.app.background potrzebne w _run).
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


def _fake_model(folder, n_images):
    os.makedirs(folder, exist_ok=True)
    # minimalny images.bin: 8 bajtów z liczbą obrazów
    with open(os.path.join(folder, "images.bin"), "wb") as fh:
        fh.write(int(n_images).to_bytes(8, "little"))


class MappingTimeoutTests(unittest.TestCase):
    def _make_engine(self, tmp):
        eng = object.__new__(colmap_engine.ColmapPipeline)
        eng.workspace = tmp
        eng.images_dir = os.path.join(tmp, "images")
        os.makedirs(eng.images_dir, exist_ok=True)
        eng.colmap = "colmap"
        eng.proc = None
        eng.log_handle = None
        eng.last_error = ""
        eng.t0 = time.time()
        eng.global_tried = False
        eng.fixed_focal = []
        eng.fixed_distortion = []
        eng.s = types.SimpleNamespace(colmap_mapper="AUTO")
        eng.frame_of = {("f%03d.png" % i): i for i in range(10)}
        eng._log = lambda msg: eng.logs.append(msg)
        eng.logs = []
        eng._status = lambda *a, **k: None
        eng._stage = (0.0, "")
        eng._component = (1, 1)
        return eng

    def _drain(self, gen):
        try:
            while True:
                next(gen)
        except StopIteration as ex:
            return ex.value

    def test_run_stops_hanging_process_after_limit(self):
        tmp = tempfile.mkdtemp(prefix="mt_")
        try:
            eng = self._make_engine(tmp)
            t0 = time.time()
            code = self._drain(eng._run("hang", "test", [sys.executable, "-c", "import time; time.sleep(60)"],
                                        0, 1, time_limit=0.2))
            dt = time.time() - t0
            self.assertEqual(code, -1)
            self.assertLess(dt, 5.0)
            self.assertTrue(any("stopped after" in m for m in eng.logs))
            self.assertTrue(any(m.startswith("hang stopped after") for m in eng.logs))
            self.assertIsNone(eng.proc)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_map_timeout_then_global_mapper_used(self):
        tmp = tempfile.mkdtemp(prefix="mt_")
        old_env = os.environ.get("AT_COLMAP_DEFAULT_INIT")
        os.environ["AT_COLMAP_DEFAULT_INIT"] = "1"
        try:
            eng = self._make_engine(tmp)
            calls = []

            def fake_colmap(label, title, command, options, p0, p1, total=0, stages=None, time_limit=None):
                calls.append((label, command, time_limit))
                if command == "mapper":
                    # symuluj zawieszony/limitowany mapping: brak modelu, kod -1
                    eng._timed_out = True
                    return -1
                    yield  # generator
                return 0
                yield

            def fake_global(database, p0, p1, total, image_list=None):
                calls.append(("global_map", "global_mapper", None))
                model = os.path.join(tmp, "sparse_global", "0")
                _fake_model(model, 10)
                return model
                yield

            eng._colmap = fake_colmap
            eng._map_global = fake_global
            eng._names_of = lambda db, pair: ["f000.png", "f001.png"]
            # podmień connected_frames na stałą
            orig_cf = colmap_engine.connected_frames
            colmap_engine.connected_frames = lambda db, names, min_matches=20: len(names)
            try:
                result = self._drain(eng._map(os.path.join(tmp, "db.db"), 0, 1, 10))
            finally:
                colmap_engine.connected_frames = orig_cf

            self.assertEqual(os.path.basename(os.path.dirname(result)), "sparse_global")
            # mapper dostał limit czasu
            mapper_calls = [c for c in calls if c[1] == "mapper"]
            self.assertTrue(mapper_calls)
            self.assertEqual(mapper_calls[0][2], max(150.0, 2.0 * 10))
            # był fallback do globalnego
            self.assertTrue(any(c[1] == "global_mapper" for c in calls))
        finally:
            if old_env is None:
                os.environ.pop("AT_COLMAP_DEFAULT_INIT", None)
            else:
                os.environ["AT_COLMAP_DEFAULT_INIT"] = old_env
            shutil.rmtree(tmp, ignore_errors=True)

    def test_map_timeout_global_fails_uses_partial_model(self):
        tmp = tempfile.mkdtemp(prefix="mt_")
        old_env = os.environ.get("AT_COLMAP_DEFAULT_INIT")
        os.environ["AT_COLMAP_DEFAULT_INIT"] = "1"
        try:
            eng = self._make_engine(tmp)
            calls = []

            def fake_colmap(label, title, command, options, p0, p1, total=0, stages=None, time_limit=None):
                calls.append((label, command, time_limit))
                if command == "mapper":
                    # zapisany częściowy model, ale proces przerwany limitem
                    sparse = os.path.join(tmp, "sparse")
                    _fake_model(os.path.join(sparse, "0"), 4)
                    eng._timed_out = True
                    return -1
                    yield
                return 0
                yield

            def fake_global(database, p0, p1, total, image_list=None):
                calls.append(("global_map", "global_mapper", None))
                raise colmap_engine.PipelineError("global failed")
                yield

            eng._colmap = fake_colmap
            eng._map_global = fake_global
            eng._names_of = lambda db, pair: ["f000.png", "f001.png"]
            orig_cf = colmap_engine.connected_frames
            colmap_engine.connected_frames = lambda db, names, min_matches=20: len(names)
            try:
                result = self._drain(eng._map(os.path.join(tmp, "db.db"), 0, 1, 10))
            finally:
                colmap_engine.connected_frames = orig_cf

            # użyty częściowy model z przerwanego mappingu
            self.assertEqual(os.path.basename(result), "0")
            self.assertIn("sparse", result)
            self.assertTrue(any(c[1] == "global_mapper" for c in calls))
        finally:
            if old_env is None:
                os.environ.pop("AT_COLMAP_DEFAULT_INIT", None)
            else:
                os.environ["AT_COLMAP_DEFAULT_INIT"] = old_env
            shutil.rmtree(tmp, ignore_errors=True)


    def test_map_timeout_global_smaller_uses_partial_model(self):
        tmp = tempfile.mkdtemp(prefix="mt_")
        old_env = os.environ.get("AT_COLMAP_DEFAULT_INIT")
        os.environ["AT_COLMAP_DEFAULT_INIT"] = "1"
        try:
            eng = self._make_engine(tmp)
            calls = []

            def fake_colmap(label, title, command, options, p0, p1, total=0, stages=None, time_limit=None):
                calls.append((label, command, time_limit))
                if command == "mapper":
                    sparse = os.path.join(tmp, "sparse")
                    _fake_model(os.path.join(sparse, "0"), 8)  # przerwany, ale zapisał 8 klatek
                    eng._timed_out = True
                    return -1
                    yield
                return 0
                yield

            def fake_global(database, p0, p1, total, image_list=None):
                calls.append(("global_map", "global_mapper", None))
                model = os.path.join(tmp, "sparse_global", "0")
                _fake_model(model, 3)  # global gorszy
                return model
                yield

            eng._colmap = fake_colmap
            eng._map_global = fake_global
            eng._names_of = lambda db, pair: ["f000.png", "f001.png"]
            orig_cf = colmap_engine.connected_frames
            colmap_engine.connected_frames = lambda db, names, min_matches=20: len(names)
            try:
                result = self._drain(eng._map(os.path.join(tmp, "db.db"), 0, 1, 10))
            finally:
                colmap_engine.connected_frames = orig_cf

            self.assertEqual(os.path.basename(os.path.dirname(result)), "sparse")
            self.assertEqual(colmap_engine._model_size(result), 8)
        finally:
            if old_env is None:
                os.environ.pop("AT_COLMAP_DEFAULT_INIT", None)
            else:
                os.environ["AT_COLMAP_DEFAULT_INIT"] = old_env
            shutil.rmtree(tmp, ignore_errors=True)


    def test_limit_only_for_first_try_when_global_in_tries(self):
        # punkt 1: mapping_default/mapping_relaxed nie dostają limitu; bez global też nie.
        tmp = tempfile.mkdtemp(prefix="mt_")
        old_env = os.environ.get("AT_COLMAP_DEFAULT_INIT")
        os.environ["AT_COLMAP_DEFAULT_INIT"] = "1"
        try:
            eng = self._make_engine(tmp)
            calls = []

            def fake_colmap(label, title, command, options, p0, p1, total=0, stages=None, time_limit=None):
                calls.append((label, command, time_limit))
                # zawsze brak modelu, nie-timeout
                return 1
                yield

            eng._colmap = fake_colmap
            eng._map_global = lambda *a, **k: (_ for _ in ()).throw(colmap_engine.PipelineError("no"))
            eng._names_of = lambda db, pair: ["f000.png", "f001.png"]
            orig_cf = colmap_engine.connected_frames
            colmap_engine.connected_frames = lambda db, names, min_matches=20: len(names)
            try:
                with self.assertRaises(colmap_engine.PipelineError):
                    self._drain(eng._map(os.path.join(tmp, "db.db"), 0, 1, 10))
            finally:
                colmap_engine.connected_frames = orig_cf

            mapper_calls = [c for c in calls if c[1] == "mapper"]
            # pierwszy (mapping_default, bo start pusty) ma limit, kolejne nie
            self.assertIsNotNone(mapper_calls[0][2])
            for c in mapper_calls[1:]:
                self.assertIsNone(c[2], c)
        finally:
            if old_env is None:
                os.environ.pop("AT_COLMAP_DEFAULT_INIT", None)
            else:
                os.environ["AT_COLMAP_DEFAULT_INIT"] = old_env
            shutil.rmtree(tmp, ignore_errors=True)

    def test_normal_error_ignores_partial_model(self):
        # punkt 2: zwykły błąd (nie timeout) nie może użyć częściowego modelu z dysku.
        tmp = tempfile.mkdtemp(prefix="mt_")
        old_env = os.environ.get("AT_COLMAP_DEFAULT_INIT")
        os.environ["AT_COLMAP_DEFAULT_INIT"] = "1"
        try:
            eng = self._make_engine(tmp)
            calls = []

            def fake_colmap(label, title, command, options, p0, p1, total=0, stages=None, time_limit=None):
                calls.append((label, command, time_limit))
                if command == "mapper":
                    sparse = os.path.join(tmp, "sparse")
                    _fake_model(os.path.join(sparse, "0"), 4)  # częściowy model na dysku
                    eng._timed_out = False
                    return 1  # zwykły błąd, NIE timeout
                    yield
                return 0
                yield

            def fake_global(database, p0, p1, total, image_list=None):
                calls.append(("global_map", "global_mapper", None))
                model = os.path.join(tmp, "sparse_global", "0")
                _fake_model(model, 10)
                return model
                yield

            eng._colmap = fake_colmap
            eng._map_global = fake_global
            eng._names_of = lambda db, pair: ["f000.png", "f001.png"]
            orig_cf = colmap_engine.connected_frames
            colmap_engine.connected_frames = lambda db, names, min_matches=20: len(names)
            try:
                result = self._drain(eng._map(os.path.join(tmp, "db.db"), 0, 1, 10))
            finally:
                colmap_engine.connected_frames = orig_cf

            # częściowy model z błędu zwykłego pominięty, użyty global
            self.assertEqual(os.path.basename(os.path.dirname(result)), "sparse_global")
        finally:
            if old_env is None:
                os.environ.pop("AT_COLMAP_DEFAULT_INIT", None)
            else:
                os.environ["AT_COLMAP_DEFAULT_INIT"] = old_env
            shutil.rmtree(tmp, ignore_errors=True)

    def test_timeout_partial_then_retry_without_limit_takes_larger(self):
        # punkt 3: timeout+częściowy < enough, global zawodzi -> retry bez limitu, bierze większy.
        tmp = tempfile.mkdtemp(prefix="mt_")
        old_env = os.environ.get("AT_COLMAP_DEFAULT_INIT")
        os.environ["AT_COLMAP_DEFAULT_INIT"] = "1"
        try:
            eng = self._make_engine(tmp)
            calls = []

            def fake_colmap(label, title, command, options, p0, p1, total=0, stages=None, time_limit=None):
                calls.append((label, command, time_limit))
                if command == "mapper" and label != "mapping_retry":
                    sparse = os.path.join(tmp, "sparse")
                    _fake_model(os.path.join(sparse, "0"), 4)  # częściowy 4/10
                    eng._timed_out = True
                    return -1
                    yield
                if label == "mapping_retry":
                    # ponowny bez limitu daje lepszy model
                    sparse = os.path.join(tmp, "sparse")
                    _fake_model(os.path.join(sparse, "0"), 9)
                    eng._timed_out = False
                    return 0
                    yield
                return 0
                yield

            def fake_global(database, p0, p1, total, image_list=None):
                calls.append(("global_map", "global_mapper", None))
                raise colmap_engine.PipelineError("global failed")
                yield

            eng._colmap = fake_colmap
            eng._map_global = fake_global
            eng._names_of = lambda db, pair: ["f000.png", "f001.png"]
            orig_cf = colmap_engine.connected_frames
            colmap_engine.connected_frames = lambda db, names, min_matches=20: len(names)
            try:
                result = self._drain(eng._map(os.path.join(tmp, "db.db"), 0, 1, 10))
            finally:
                colmap_engine.connected_frames = orig_cf

            retry_calls = [c for c in calls if c[0] == "mapping_retry"]
            self.assertTrue(retry_calls)
            self.assertIsNone(retry_calls[0][2])  # bez limitu
            self.assertEqual(colmap_engine._model_size(result), 9)
        finally:
            if old_env is None:
                os.environ.pop("AT_COLMAP_DEFAULT_INIT", None)
            else:
                os.environ["AT_COLMAP_DEFAULT_INIT"] = old_env
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
