# SPDX-License-Identifier: GPL-3.0-or-later
"""footage_problem for image sequences must notice when the frames are gone.

A SEQUENCE clip whose folder still exists but no longer holds any readable
frame of the series is broken, yet the current check only tests the folder,
so the user gets no warning. These tests describe the expected behaviour.
"""

import importlib.util
import os
import shutil
import sys
import tempfile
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

# Shared bpy/mathutils mock: bpy.path.abspath is the identity and i18n falls
# back to the English texts, so the messages below are the code's own strings.
atrapa_bpy.install()

PKG = "_at_missing_frames_pkg"


def _load_utils():
    """Load the real utils.py (and i18n.py) under a stub package name."""
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [str(SRC / "autotrack_pointcloud")]
    sys.modules[PKG] = pkg
    for name in ("i18n", "translations_pl", "utils"):
        full = f"{PKG}.{name}"
        if full in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(
            full, SRC / "autotrack_pointcloud" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
    return sys.modules[f"{PKG}.utils"]


utils = _load_utils()


def clip(filepath, source="SEQUENCE"):
    """A minimal stand-in for bpy.types.MovieClip."""
    return types.SimpleNamespace(filepath=filepath, library=None, source=source)


class MissingFramesTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp(prefix="at_missing_frames_")

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def frame_path(self, name):
        return os.path.join(self.folder, name)

    def test_empty_folder_warns(self):
        # 1. The folder is there, but every image of the series is gone.
        path = self.frame_path("klatka_0001.png")
        problem = utils.footage_problem(clip(path))
        self.assertIsInstance(problem, str)
        self.assertIn("Missing video file", problem)
        self.assertIn(path, problem)

    def test_folder_with_unrelated_files_warns(self):
        # 2. Notes and images of another series do not make the clip readable.
        Path(self.frame_path("notatki.txt")).write_text("notes", encoding="utf-8")
        Path(self.frame_path("inny_0001.png")).write_bytes(b"png")
        path = self.frame_path("klatka_0001.png")
        problem = utils.footage_problem(clip(path))
        self.assertIsInstance(problem, str)
        self.assertIn("Missing video file", problem)
        self.assertIn(path, problem)

    def test_missing_first_frame_only_is_readable(self):
        # 3. Blender still reads the sequence when only the first frame is
        # gone and the next frames of the same series are in place.
        Path(self.frame_path("klatka_0002.png")).write_bytes(b"png")
        problem = utils.footage_problem(clip(self.frame_path("klatka_0001.png")))
        self.assertIsNone(problem)

    def test_all_frames_present_is_readable(self):
        # 4. Odd but legal names must not trip the check.
        for name in ("klatka 0001.png", "klatkaąęś 0001.png",
                     "klatka[1]_0001.png", "klatka_0001.PNG"):
            Path(self.frame_path(name)).write_bytes(b"png")
            problem = utils.footage_problem(clip(self.frame_path(name)))
            self.assertIsNone(problem)

    def test_missing_folder_and_movies(self):
        # 5. A gone folder still warns, movies keep the old behaviour and a
        # phone path keeps the phone message.
        gone = os.path.join(self.folder, "nie_ma_takiego", "klatka_0001.png")
        problem = utils.footage_problem(clip(gone))
        self.assertIsInstance(problem, str)
        self.assertIn("Missing video file", problem)

        movie = self.frame_path("film.mov")
        Path(movie).write_bytes(b"mov")
        self.assertIsNone(utils.footage_problem(clip(movie, source="MOVIE")))
        missing = utils.footage_problem(clip(movie + ".nie.ma", source="MOVIE"))
        self.assertIsInstance(missing, str)
        self.assertIn("Missing video file", missing)

        phone = ("/run/user/1000/gvfs/mtp:host=SAMSUNG_ABC/DCIM/CIM/clip_0001.png")
        problem = utils.footage_problem(clip(phone))
        self.assertIsInstance(problem, str)
        self.assertIn("phone or camera", problem)


if __name__ == "__main__":
    unittest.main()
