"""The reason shown when COLMAP gives no model belongs to the step that failed (no Blender)."""

import importlib.util
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests"
for path in (SRC, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import atrapa_bpy  # noqa: E402

atrapa_bpy.install()

pkg = types.ModuleType("autotrack_pointcloud")
pkg.__path__ = [str(SRC / "autotrack_pointcloud")]
sys.modules.setdefault("autotrack_pointcloud", pkg)
ss = types.ModuleType("autotrack_pointcloud.scene_setup")
ss._fcurves_of = lambda a: []
sys.modules.setdefault("autotrack_pointcloud.scene_setup", ss)

spec = importlib.util.spec_from_file_location(
    "autotrack_pointcloud.colmap_engine", SRC / "autotrack_pointcloud" / "colmap_engine.py")
colmap_engine = importlib.util.module_from_spec(spec)
sys.modules["autotrack_pointcloud.colmap_engine"] = colmap_engine
spec.loader.exec_module(colmap_engine)

CARD_REASON = "Graphics card found too few features"

# A pretend colmap: feature_extractor succeeds; the mappers do what FAKE_MAPPER says
# and never write a model.
FAKE_COLMAP = """#!%s
import os, sys, time
if sys.argv[1] in ("mapper", "global_mapper"):
    mode = os.environ.get("FAKE_MAPPER", "empty")
    if mode == "error":
        print("mapper ran out of memory", flush=True)
        sys.exit(1)
    if mode == "hang":
        print("bundle adjustment is not converging", flush=True)
        time.sleep(30)
""" % sys.executable


@unittest.skipIf(os.name == "nt", "the pretend colmap is a script with a shebang")
class FailureReasonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="reason_")
        fake = os.path.join(self.tmp, "colmap")
        with open(fake, "w") as fh:
            fh.write(FAKE_COLMAP)
        os.chmod(fake, 0o755)
        eng = object.__new__(colmap_engine.ColmapPipeline)
        eng.s = types.SimpleNamespace(colmap_mapper='INCREMENTAL')
        eng.colmap = fake
        eng.workspace = eng.images_dir = self.tmp
        eng.proc = None
        eng.procs = []
        eng.log_handle = None
        eng.last_error = ""
        eng.t0 = time.time()
        eng.progress = 0.0
        eng.message = ""
        eng._stage, eng._component = (0.0, ""), (1, 1)
        eng._log = lambda text: None
        eng.frame_of = {"1.png": 1, "2.png": 2}
        eng.fixed_focal = []
        eng.fixed_distortion = []
        eng.global_tried = False
        self.eng = eng
        for patch in (mock.patch.dict(os.environ, {"AT_COLMAP_DEFAULT_INIT": "1"}),
                      # no match database: the two frames count as connected
                      mock.patch.object(colmap_engine, "connected_frames", lambda database, names: len(names))):
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.eng._stop_process()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _drain(self, gen):
        end = time.time() + 15.0
        try:
            while time.time() < end:
                next(gen)
                time.sleep(0.02)
        except StopIteration as stop:
            return stop.value
        self.fail("the generator did not finish")

    def _fixed_earlier_error(self):
        """The graphics card found too few features, then the processor did the step well."""
        # _prepare records this reason after the card's run, then repeats the step on the processor.
        self.eng.last_error = CARD_REASON
        code = self._drain(self.eng._colmap("features_cpu", "Features", "feature_extractor", [], 0.0, 1.0))
        self.assertEqual(code, 0)

    def _error_of(self, method, mode):
        os.environ["FAKE_MAPPER"] = mode  # restored by the patch.dict of setUp
        with self.assertRaises(colmap_engine.PipelineError) as caught:
            self._drain(method(os.path.join(self.tmp, "database.db"), 0.0, 1.0, 2))
        return str(caught.exception)

    def test_mapper_without_model_does_not_repeat_fixed_error(self):
        self._fixed_earlier_error()
        text = self._error_of(self.eng._map, "empty")
        self.assertNotIn(CARD_REASON, text)
        self.assertIn("no model", text)

    def test_global_mapper_without_model_does_not_repeat_fixed_error(self):
        self._fixed_earlier_error()
        text = self._error_of(self.eng._map_global, "empty")
        self.assertNotIn(CARD_REASON, text)
        self.assertIn("no model", text)

    def test_failed_mapper_shows_its_own_reason(self):
        self._fixed_earlier_error()
        self.assertIn("mapper ran out of memory", self._error_of(self.eng._map, "error"))

    def test_time_limit_keeps_reason_from_log(self):
        self._fixed_earlier_error()
        real = self.eng._colmap

        def limited(*args, **kwargs):  # the global mapper has no time limit of its own
            kwargs["time_limit"] = 1.0
            return real(*args, **kwargs)

        self.eng._colmap = limited
        self.assertIn("bundle adjustment is not converging", self._error_of(self.eng._map_global, "hang"))


if __name__ == "__main__":
    unittest.main()
