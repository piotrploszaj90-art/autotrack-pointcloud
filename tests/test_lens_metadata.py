# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for lens and metadata bugfixes."""

import unittest
import math
import struct
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
LENS_PATH = ROOT / "src" / "autotrack_pointcloud" / "lens.py"
METADATA_PATH = ROOT / "src" / "autotrack_pointcloud" / "metadata.py"

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

lens = _load_module("lens", LENS_PATH)
metadata = _load_module("metadata", METADATA_PATH)


class TestLensMetadata(unittest.TestCase):

    def test_equivalent_from_px_zero(self):
        self.assertEqual(lens.equivalent_from_px(1000, 0, 0), 0.0)

    def test_describe_unknown(self):
        self.assertEqual(lens.describe(float('nan')), "Nieznany")
        self.assertEqual(lens.describe(float('inf')), "Nieznany")
        self.assertEqual(lens.describe(float('-inf')), "Nieznany")
        self.assertEqual(lens.describe_distortion(float('nan')), "Nieznany")
        self.assertEqual(lens.describe_distortion(float('inf')), "Nieznany")
        self.assertEqual(lens.describe_distortion(float('-inf')), "Nieznany")

    def test_metadata_truncation_and_size_zero(self):
        # 3. Truncation to 256 chars
        name = metadata.device_name("A" * 300, "B" * 300)
        make_part, model_part = name.split(" ", 1)
        self.assertLessEqual(len(make_part), 256)
        self.assertLessEqual(len(model_part), 256)

        # Size == 0 container vs top-level test
        # Top level with size=0 should read until end
        top_box = struct.pack(">I4s", 0, b'moov') + struct.pack(">I4s", 8, b'free')
        found = metadata.parse_metadata(top_box)
        self.assertIsInstance(found, dict)

        # Inside container (e.g. depth > 0), size=0 should stop without exception
        # Let's verify _atoms with top_level=False on size=0
        atoms = list(metadata._atoms(struct.pack(">I4s", 0, b'moov'), 0, 4, top_level=False))
        self.assertEqual(len(atoms), 0)


if __name__ == "__main__":
    unittest.main()
