"""Parallel film frame export on mock processes (no Blender)."""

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

# Kompletna atrapa: bpy.app.binary_path i bpy.path.abspath potrzebne w _frames.
bpy = atrapa_bpy.install()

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
colmap_export = sys.modules["autotrack_pointcloud.colmap_export"]


class FakePopen:
    pid = 2 ** 22 + 1  # above the highest Linux PID: never a real process
    instances = []
    on_start = staticmethod(lambda proc: None)

    def __init__(self, args, stdout=None, stderr=None, cwd=None, env=None, creationflags=0):
        self.args = list(args)
        self.stdout = stdout
        self.returncode = None
        self.killed = False
        self.first, self.last = int(self.args[-2]), int(self.args[-1])
        self.images = self.args[self.args.index("--") + 2]
        FakePopen.instances.append(self)
        FakePopen.on_start(self)

    def poll(self):
        return self.returncode

    def write_frames(self, upto=None):
        end = self.last if upto is None else upto
        for frame in range(self.first, end + 1):
            open(os.path.join(self.images, "f_%06d.png" % frame), "wb").close()

    def finish(self, code=0, error=None):
        if self.returncode is not None:
            return
        self.returncode = code
        if self.stdout is not None:
            if code == 0:
                self.stdout.write(b"AUTOTRACK_EXPORT_DONE %d %d\n" % (self.first, self.last))
            else:
                self.stdout.write(b"AUTOTRACK_EXPORT_ERROR %s\n" % (error or "blad").encode())
            self.stdout.flush()

    def kill(self):
        self.killed = True
        if self.returncode is None:
            self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


class ParallelExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pe_")
        FakePopen.instances = []
        FakePopen.on_start = staticmethod(lambda proc: None)
        self._sub = colmap_engine.subprocess
        self._child = colmap_engine.child_command
        outer = self

        class FakeSub:
            Popen = FakePopen
            STDOUT = outer._sub.STDOUT
            TimeoutExpired = outer._sub.TimeoutExpired

        colmap_engine.subprocess = FakeSub()
        colmap_engine.child_command = lambda args: list(args)

    def tearDown(self):
        colmap_engine.subprocess = self._sub
        colmap_engine.child_command = self._child
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _engine(self, first=1, total=1000, offset=0):
        sub = tempfile.mkdtemp(prefix="eng_", dir=self.tmp)
        eng = object.__new__(colmap_engine.ColmapPipeline)
        eng.workspace = os.path.join(sub, "ws")
        os.makedirs(eng.workspace)
        eng.clip = types.SimpleNamespace(source='MOVIE', filepath=os.path.join(sub, "film.mkv"),
                                         library=None, frame_offset=offset, name="film.mkv")
        eng.images_dir = None
        eng.frame_of = {}
        eng.sfra, eng.efra = first, first + total - 1
        eng.proc = None
        eng.procs = []
        eng.log_handle = None
        eng.last_error = ""
        eng.t0 = time.time()
        eng.progress = 0.0
        eng.message = ""
        eng._stage, eng._component = (0.0, ""), (1, 1)
        eng.logs = []
        eng._log = eng.logs.append
        return eng

    def _drain(self, gen):
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value

    def test_worker_count_and_contiguous_ranges(self):
        cases = ((1089, 8, 4), (1089, 6, 3), (399, 16, 3), (400, 16, 4), (99, 16, 1), (500, 3, 1))
        for total, cpus, expected in cases:
            with self.subTest(total=total, cpus=cpus):
                FakePopen.instances = []
                FakePopen.on_start = staticmethod(lambda p: (p.write_frames(), p.finish(0)))
                eng = self._engine(first=7, total=total, offset=50)
                old = os.cpu_count
                colmap_engine.os.cpu_count = lambda: cpus
                try:
                    self._drain(eng._frames())
                finally:
                    colmap_engine.os.cpu_count = old
                procs = FakePopen.instances
                self.assertEqual(len(procs), expected)
                ranges = [(p.first, p.last) for p in procs]
                self.assertEqual(ranges[0][0], 57)
                self.assertEqual(ranges[-1][1], 57 + total - 1)
                for (a, b), (c, d) in zip(ranges, ranges[1:]):
                    self.assertEqual(c, b + 1)
                sizes = [b - a + 1 for a, b in ranges]
                self.assertLessEqual(max(sizes) - min(sizes), 1)
                self.assertEqual(len(eng.frame_of), total)

    def test_frame_ranges_cover_every_frame_once(self):
        ranges = colmap_export.frame_ranges(51, 1053, 4)
        frames = [f for a, b in ranges for f in range(a, b + 1)]
        self.assertEqual(frames, list(range(51, 1054)))
        self.assertEqual(ranges, [(51, 301), (302, 552), (553, 803), (804, 1053)])
        self.assertEqual(colmap_export.frame_ranges(10, 12, 5), [(10, 10), (11, 11), (12, 12)])

    def test_parallel_success_progress_and_logs(self):
        def start(proc):
            proc.write_frames(upto=proc.first + 9)  # 10 frames from each range

        FakePopen.on_start = staticmethod(start)
        eng = self._engine(first=1, total=1003)
        old = os.cpu_count
        colmap_engine.os.cpu_count = lambda: 16
        try:
            gen = eng._frames()
            next(gen)
            procs = FakePopen.instances
            self.assertEqual(len(procs), 4)
            self.assertTrue(all(p.returncode is None for p in procs))
            self.assertAlmostEqual(eng.progress, 0.01 + 0.14 * 40 / 1003, places=6)
            for proc in procs:
                proc.write_frames()
                proc.finish(0)
            self._drain(gen)
        finally:
            colmap_engine.os.cpu_count = old
        self.assertEqual(len(eng.frame_of), 1003)
        self.assertIn("f_000001.png", eng.frame_of)
        self.assertIn("f_001003.png", eng.frame_of)
        with open(os.path.join(eng.workspace, "export.log"), "rb") as fh:
            log = fh.read()
        self.assertEqual(log.count(b"AUTOTRACK_EXPORT_DONE"), 4)

    def test_one_failure_stops_others_with_today_message(self):
        eng = self._engine(first=1, total=1003)
        old = os.cpu_count
        colmap_engine.os.cpu_count = lambda: 16
        try:
            gen = eng._frames()
            next(gen)
            procs = FakePopen.instances
            self.assertEqual(len(procs), 4)
            procs[1].finish(1, error="nie mozna odczytac klatki")
            with self.assertRaises(colmap_engine.PipelineError) as caught:
                next(gen)
            self.assertEqual(str(caught.exception),
                             "Failed to save frames for COLMAP: nie mozna odczytac klatki")
            self.assertFalse(procs[1].killed)
            self.assertTrue(all(p.killed for p in procs if p is not procs[1]))
            self.assertTrue(all(p.returncode is not None for p in procs))
        finally:
            colmap_engine.os.cpu_count = old

    def test_cancel_kills_all_processes(self):
        eng = self._engine(first=1, total=1003)
        old = os.cpu_count
        colmap_engine.os.cpu_count = lambda: 16
        try:
            gen = eng._frames()
            next(gen)
            procs = FakePopen.instances
            self.assertEqual(len(procs), 4)
            gen.close()
            self.assertTrue(all(p.killed and p.returncode is not None for p in procs))
            self.assertEqual(eng.procs, [])
        finally:
            colmap_engine.os.cpu_count = old

    def test_single_worker_same_as_before(self):
        FakePopen.on_start = staticmethod(lambda p: (p.write_frames(), p.finish(0)))
        eng = self._engine(first=3, total=99)
        old = os.cpu_count
        colmap_engine.os.cpu_count = lambda: 16
        try:
            self._drain(eng._frames())
        finally:
            colmap_engine.os.cpu_count = old
        self.assertEqual(len(FakePopen.instances), 1)
        proc = FakePopen.instances[0]
        self.assertEqual(proc.args[-2:], ["3", "101"])
        self.assertTrue(os.path.exists(os.path.join(eng.workspace, "export.log")))
        self.assertFalse(os.path.exists(os.path.join(eng.workspace, "export_1.log")))
        self.assertEqual(len(eng.frame_of), 99)


if __name__ == "__main__":
    unittest.main()
