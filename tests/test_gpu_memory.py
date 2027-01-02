"""Tests of available GPU memory (standard library only, without Blender)."""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_GPU_PATH = SRC / "autotrack_pointcloud" / "gpu_memory.py"
_spec = importlib.util.spec_from_file_location("autotrack_gpu_memory", _GPU_PATH)
gpu_memory = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gpu_memory)


class _Result:
    def __init__(self, stdout, returncode=0):
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = ""


def _stub_run(stdout, returncode=0):
    def run(*args, **kwargs):
        return _Result(stdout, returncode)
    return run


def _raise_file_not_found(*args, **kwargs):
    raise FileNotFoundError("nvidia-smi not found")


def _raise_timeout(*args, **kwargs):
    raise subprocess.TimeoutExpired(["nvidia-smi"], 5.0)


class FreeMemoryTests(unittest.TestCase):
    def test_single_card(self):
        run = _stub_run("2048\n")
        self.assertEqual(gpu_memory.free_memory_mb(run=run), 2048.0)

    def test_two_cards_take_max(self):
        run = _stub_run("512, 4096\n")
        self.assertEqual(gpu_memory.free_memory_mb(run=run), 4096.0)

    def test_missing_program(self):
        self.assertIsNone(gpu_memory.free_memory_mb(run=_raise_file_not_found))

    def test_timeout(self):
        self.assertIsNone(gpu_memory.free_memory_mb(run=_raise_timeout))

    def test_nonzero_exit_code(self):
        run = _stub_run("1024\n", returncode=9)
        self.assertIsNone(gpu_memory.free_memory_mb(run=run))

    def test_empty_output(self):
        run = _stub_run("\n")
        self.assertIsNone(gpu_memory.free_memory_mb(run=run))

    def test_na_output(self):
        run = _stub_run("[N/A], [N/A]\n")
        self.assertIsNone(gpu_memory.free_memory_mb(run=run))


class EnoughMemoryTests(unittest.TestCase):
    def test_none_means_unknown_try(self):
        self.assertTrue(gpu_memory.enough_memory(100, None))

    def test_too_little(self):
        self.assertFalse(gpu_memory.enough_memory(100, 50))

    def test_exactly_enough(self):
        self.assertTrue(gpu_memory.enough_memory(100, 100))


if __name__ == "__main__":
    unittest.main()
