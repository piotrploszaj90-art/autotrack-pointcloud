# SPDX-License-Identifier: GPL-3.0-or-later
"""The panel and the preferences show one language: no Polish word in English, no English sentence in Polish."""

import ast
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"
sys.path.insert(0, str(SRC))
import lens  # noqa: E402
from translations_pl import POLISH  # noqa: E402


def _tree(name):
    return ast.parse((SRC / name).read_text(encoding="utf-8"))


def _translated(tree):
    """Arguments of every tr(...) call."""
    return [n.args[0] for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "tr" and n.args]


class TestTextsOneLanguage(unittest.TestCase):
    def test_downloaded_model_is_named_in_english(self):
        tree = _tree("properties.py")
        texts = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        self.assertEqual([t for t in texts if "pobrany" in t], [])
        keys = {a.value for a in _translated(tree) if isinstance(a, ast.Constant)}
        self.assertIn("%s: downloaded", keys)
        self.assertEqual(POLISH.get("%s: downloaded"), "%s: pobrany")

    def test_lens_distortion_is_translated_in_the_panel(self):
        shown = [n for n in ast.walk(_tree("ui.py")) if isinstance(n, ast.Attribute) and n.attr == "result_distortion"]
        translated = [a for a in _translated(_tree("ui.py"))
                      if isinstance(a, ast.Attribute) and a.attr == "result_distortion"]
        self.assertTrue(shown)
        self.assertEqual(len(translated), len(shown))
        for k1 in (-0.2, -0.05, 0.0, 0.05, float("nan")):
            self.assertIn(lens.describe_distortion(k1, 0.0), POLISH)

    def test_every_export_tip_has_a_polish_text(self):
        tips = [k.value.value for n in ast.walk(_tree("export.py")) if isinstance(n, ast.Call)
                for k in n.keywords if k.arg == "description" and isinstance(k.value, ast.Constant)]
        self.assertGreater(len(tips), 3)
        self.assertEqual([t for t in tips if t and t not in POLISH], [])


if __name__ == "__main__":
    unittest.main()
