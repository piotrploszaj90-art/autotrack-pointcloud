"""Tests for next_step (no Blender)."""

import importlib.util
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud" / "next_step.py"
_spec = importlib.util.spec_from_file_location("autotrack_next_step", _PATH)
next_step_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(next_step_module)

next_step = next_step_module.next_step


def expected(has_clip, model_ready, running, has_result, has_walls):
    if running:
        return "WAIT"
    if not has_clip:
        return "OPEN_CLIP"
    if has_result and has_walls:
        return "DONE"
    if not model_ready:
        return "INSTALL_MODEL"
    if has_result and not has_walls:
        return "DETECT_WALLS"
    return "RUN"


class NextStepTest(unittest.TestCase):
    def test_all_32_combinations(self):
        for has_clip in (True, False):
            for model_ready in (True, False):
                for running in (True, False):
                    for has_result in (True, False):
                        for has_walls in (True, False):
                            with self.subTest(has_clip=has_clip, model_ready=model_ready,
                                              running=running, has_result=has_result, has_walls=has_walls):
                                self.assertEqual(
                                    next_step(has_clip, model_ready, running, has_result, has_walls),
                                    expected(has_clip, model_ready, running, has_result, has_walls))

    def test_wait_wins(self):
        self.assertEqual(next_step(False, False, True, False, False), "WAIT")
        self.assertEqual(next_step(True, True, True, True, True), "WAIT")

    def test_open_clip(self):
        self.assertEqual(next_step(False, True, False, False, False), "OPEN_CLIP")

    def test_done(self):
        self.assertEqual(next_step(True, True, False, True, True), "DONE")

    def test_install_model(self):
        self.assertEqual(next_step(True, False, False, False, False), "INSTALL_MODEL")
        self.assertEqual(next_step(True, False, False, True, False), "INSTALL_MODEL")

    def test_detect_walls(self):
        self.assertEqual(next_step(True, True, False, True, False), "DETECT_WALLS")

    def test_run(self):
        self.assertEqual(next_step(True, True, False, False, False), "RUN")
        self.assertEqual(next_step(True, True, False, False, True), "RUN")


if __name__ == "__main__":
    unittest.main()
