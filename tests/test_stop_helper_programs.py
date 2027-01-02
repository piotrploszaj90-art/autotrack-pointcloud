"""Stopping helper programs, including the children they start (no Blender)."""

import importlib.util
import os
import shutil
import signal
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

# A wrapper script without exec: it starts a child, saves its PID to $0 and waits.
# The PID file is renamed into place so that it is never seen half written.
WRAPPER = 'sleep 30 & echo $! > "$0.tmp"; mv "$0.tmp" "$0"; wait'
# Exits with code 3 once all the PID files given as arguments exist.
FAIL_AFTER = ('n=0; for f in "$@"; do while [ ! -f "$f" ] && [ $n -lt 100 ]; do '
              'sleep 0.05; n=$((n+1)); done; done; exit 3')
POSIX_ONLY = unittest.skipIf(os.name == "nt", "needs sh and process children")


def alive(pid):
    """True while the process runs; a zombie counts as finished."""
    try:
        with open("/proc/%d/stat" % pid) as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        if os.path.isdir("/proc/self"):
            return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def gone(pid, timeout=3.0):
    end = time.time() + timeout
    while alive(pid):
        if time.time() > end:
            return False
        time.sleep(0.05)
    return True


class StopHelperProgramsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="stop_")
        self.procs = []
        self.pid_files = []
        eng = object.__new__(colmap_engine.ColmapPipeline)
        eng.workspace = self.tmp
        eng.proc = None
        eng.procs = []
        eng.log_handle = None
        eng.last_error = ""
        eng.t0 = time.time()
        eng.progress = 0.0
        eng.message = ""
        eng._stage, eng._component = (0.0, ""), (1, 1)
        eng._log = lambda text: None
        self.eng = eng

    def tearDown(self):
        self.eng._stop_process()
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
        for path in self.pid_files:
            if os.path.exists(path):
                with open(path) as fh:
                    pid = int(fh.read())
                if alive(pid):
                    os.kill(pid, signal.SIGKILL)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _pid_file(self, name):
        path = os.path.join(self.tmp, name + ".pid")
        self.pid_files.append(path)
        return path

    def _pid(self, path):
        self.assertTrue(os.path.exists(path), "the child never started")
        with open(path) as fh:
            return int(fh.read())

    def _step(self, gen):
        """One step of the generator; remembers the started processes."""
        next(gen)
        for proc in [self.eng.proc] + self.eng.procs:
            if proc is not None and proc not in self.procs:
                self.procs.append(proc)

    def _drain(self, gen):
        end = time.time() + 8.0
        try:
            while time.time() < end:
                self._step(gen)
                time.sleep(0.02)
        except StopIteration as stop:
            return stop.value
        self.fail("the generator did not finish")

    def _assert_gone(self, children):
        for proc in self.procs:
            self.assertTrue(gone(proc.pid), "the wrapper script is still running")
        for pid in children:
            self.assertTrue(gone(pid), "the child of the script is still running")

    @POSIX_ONLY
    def test_cancel_stops_script_and_child(self):
        path = self._pid_file("child")
        gen = self.eng._run("job", "Job", ["sh", "-c", WRAPPER, path], 0.0, 1.0)
        end = time.time() + 5.0
        while not os.path.exists(path) and time.time() < end:
            self._step(gen)
            time.sleep(0.02)
        child = self._pid(path)
        gen.close()
        self.eng._stop_process()
        self._assert_gone([child])

    @POSIX_ONLY
    def test_time_limit_stops_script_and_child(self):
        path = self._pid_file("child")
        gen = self.eng._run("job", "Job", ["sh", "-c", WRAPPER, path], 0.0, 1.0, time_limit=1.0)
        self.assertEqual(self._drain(gen), -1)
        self._assert_gone([self._pid(path)])

    @POSIX_ONLY
    def test_failed_export_stops_other_scripts_and_children(self):
        paths = [self._pid_file("child1"), self._pid_file("child2")]
        commands = [["sh", "-c", WRAPPER, path] for path in paths]
        commands.append(["sh", "-c", FAIL_AFTER, "fail"] + paths)
        gen = self.eng._run_export("export", "Export", commands, 0.0, 1.0, 0, None, None)
        self.assertNotEqual(self._drain(gen), 0)
        self._assert_gone([self._pid(path) for path in paths])

    def test_cancel_stops_plain_program(self):
        args = [sys.executable, "-c", "import time; time.sleep(30)"]
        gen = self.eng._run("job", "Job", args, 0.0, 1.0)
        self._step(gen)
        gen.close()
        self.eng._stop_process()
        self.assertEqual(len(self.procs), 1)
        self.assertTrue(gone(self.procs[0].pid))

    def test_finished_program_returns_its_code(self):
        for code in (0, 3):
            with self.subTest(code=code):
                args = [sys.executable, "-c", "raise SystemExit(%d)" % code]
                gen = self.eng._run("job%d" % code, "Job", args, 0.0, 1.0)
                self.assertEqual(self._drain(gen), code)

    def test_damaged_binary_model_gives_pipeline_error(self):
        def overflow(folder, cancelled=None):
            raise OverflowError("int too big to convert")

        original = colmap_engine.model_binary.read_model_bin
        colmap_engine.model_binary.read_model_bin = overflow
        try:
            with self.assertRaises(colmap_engine.PipelineError) as caught:
                colmap_engine.read_model(self.tmp)
        finally:
            colmap_engine.model_binary.read_model_bin = original
        self.assertEqual(str(caught.exception),
                         colmap_engine.tr("COLMAP result is incomplete: check if there is free disk space"))


if __name__ == "__main__":
    unittest.main()
