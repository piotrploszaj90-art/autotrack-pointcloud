# SPDX-License-Identifier: GPL-3.0-or-later
"""A message about a problem says what to do next, and the Polish one uses the button's Polish name."""

import ast
import re
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"
sys.path.insert(0, str(SRC))
from translations_pl import POLISH  # noqa: E402

# What the message starts with: the whole English text, words the Polish one must have.
MESSAGES = {
    "Cannot create the export folder":
        ("Cannot create the export folder (%s). Choose another folder and try again", ["%s", "inny folder"]),
    "Failed to write or read file":
        ("Failed to write or read file (%s). Check that the disk is connected and the folder allows writing, "
         "then try again", ["%s", "dysk", "spróbuj"]),
    "Densify":
        ("Densify is not needed here: the COLMAP solve already has its points", ["COLMAP"]),
    "No solved points in view for test cones":
        ("No solved points in view for test cones. Move to another frame and try again", ["klatk", "spróbuj"]),
    "Densify supports":
        ("Densify supports the Polynomial lens distortion model only. Set the lens distortion of the clip to "
         "Polynomial and run Track & Solve again", [POLISH["Track & Solve"]]),
    " | Walls not created":
        (" | Walls not created: %s. Click Detect Walls to try again", ["%s", POLISH["Detect Walls"]]),
}
OLD = ["Cannot create the export folder: %s", "Failed to write or read file (%s)",
       "Densify works on a solve of the built-in engine; the COLMAP solve already has its points",
       "No solved points in view for test cones", "Densify supports the Polynomial lens distortion model only",
       " | Walls not created: %s"]


def _code():
    """Texts of the code and the names of its buttons."""
    texts, buttons = set(), set()
    for path in SRC.glob("*.py"):
        if path.name == "translations_pl.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                texts.add(node.value)
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                    and any(isinstance(t, ast.Name) and t.id == "bl_label" for t in node.targets)):
                buttons.add(node.value.value)
    return texts, buttons


class TestMessagesNextStep(unittest.TestCase):
    def test_message_says_what_to_do(self):
        texts, _ = _code()
        for start, (english, polish_words) in MESSAGES.items():
            with self.subTest(start):
                self.assertIn(english, texts)
                self.assertIn(english, POLISH)
                for word in polish_words:
                    self.assertIn(word, POLISH[english])
        for old in OLD:
            with self.subTest(old):
                self.assertNotIn(old, texts)
                self.assertNotIn(old, POLISH)

    def test_polish_message_names_the_polish_button(self):
        _, buttons = _code()
        translated = [b for b in buttons if " " in b and POLISH.get(b, b) != b]
        self.assertGreater(len(translated), 10)
        wrong = [(button, polish) for polish in POLISH.values() for button in translated
                 if re.search(r"(?<!\w)%s(?!\w)" % re.escape(button), polish)]
        self.assertEqual(wrong, [])


if __name__ == "__main__":
    unittest.main()
