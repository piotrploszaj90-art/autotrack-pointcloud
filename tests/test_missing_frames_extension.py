# SPDX-License-Identifier: GPL-3.0-or-later
"""The digit in an extension such as .jp2 is not the frame number of an image sequence."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_missing_frames import clip, utils  # noqa: E402


class MissingFramesExtensionTest(unittest.TestCase):
    def problem(self, name, files):
        with tempfile.TemporaryDirectory() as folder:
            for other in files:
                Path(folder, other).write_bytes(b"x")
            return utils.footage_problem(clip(os.path.join(folder, name)))

    def test_later_frames_make_the_clip_readable(self):
        self.assertIsNone(self.problem("shot_0001.jp2", ["shot_0002.jp2", "shot_0003.jp2"]))
        self.assertIsNone(self.problem("shot 2_0001_L.jp2", ["shot 2_0107_L.jp2"]))

    def test_another_extension_is_another_series(self):
        self.assertIsInstance(self.problem("shot_0001.jp2", ["shot_0001.jp3"]), str)

    def test_name_without_a_number(self):
        self.assertIsNone(self.problem("shot.jp2", ["shot.jp2"]))
        self.assertIsInstance(self.problem("shot.jp2", ["shot.jp3"]), str)


if __name__ == "__main__":
    unittest.main()
