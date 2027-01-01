"""Blender test for skipping the GPU when the card is not free.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_depth_gpu_memory.py
"""

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autotrack_pointcloud import depth  # noqa: E402


class Settings:
    depth_use_gpu = True


def _check(free_mb, expected):
    original_linux = depth.nvidia_linux
    original_ready = depth.gpu_runtime_ready
    original_free = depth.gpu_memory.free_memory_mb
    try:
        depth.nvidia_linux = lambda: True
        depth.gpu_runtime_ready = lambda: True
        if free_mb is None:
            depth.gpu_memory.free_memory_mb = lambda: None
        else:
            depth.gpu_memory.free_memory_mb = lambda: free_mb
        providers = depth.gpu_providers(Settings())
        if providers != expected:
            raise AssertionError(
                "expected %s for free_mb=%s, got %s" % (expected, free_mb, providers))
    finally:
        depth.nvidia_linux = original_linux
        depth.gpu_runtime_ready = original_ready
        depth.gpu_memory.free_memory_mb = original_free


def run():
    _check(346, ["CPUExecutionProvider"])
    _check(8000, ["CUDAExecutionProvider", "CPUExecutionProvider"])
    _check(None, ["CUDAExecutionProvider", "CPUExecutionProvider"])


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    print("depth_gpu_memory PASSED")
