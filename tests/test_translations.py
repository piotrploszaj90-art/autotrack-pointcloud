# SPDX-License-Identifier: GPL-3.0-or-later
"""The interface is English in the code and every text has a Polish translation that fits it."""

import ast
import re
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"
sys.path.insert(0, str(SRC))
from translations_pl import POLISH  # noqa: E402

POLISH_LETTERS = re.compile("[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]")
SHOWN = {"text", "description", "name", "bl_label", "bl_description"}


def _trees():
    for path in sorted(SRC.glob("*.py")):
        if path.name != "translations_pl.py":
            yield path.name, ast.parse(path.read_text(encoding="utf-8"))


def _docstrings(tree):
    return {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body and isinstance(n.body[0], ast.Expr)}


def _placeholders(text):
    return re.findall(r"%%|%[-+0-9.]*[a-zA-Z]", text)


class TestTranslations(unittest.TestCase):
    def test_no_polish_text_in_the_code(self):
        found = []
        for name, tree in _trees():
            docs = _docstrings(tree)
            found += ["%s:%d %r" % (name, n.lineno, n.value[:60]) for n in ast.walk(tree)
                      if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
                      and POLISH_LETTERS.search(n.value)]
        self.assertEqual(found, [])

    def test_every_translated_text_is_in_the_table(self):
        missing = []
        for name, tree in _trees():
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "tr" and n.args \
                        and isinstance(n.args[0], ast.Constant) and n.args[0].value not in POLISH:
                    missing.append("%s:%d %r" % (name, n.lineno, n.args[0].value))
        self.assertEqual(missing, [])

    def test_labels_and_tooltips_are_in_the_table(self):
        missing = []
        for name, tree in _trees():
            if name not in ("properties.py", "operators.py", "export.py"):
                continue
            for n in ast.walk(tree):
                pairs = []
                if isinstance(n, ast.Call) and getattr(n.func, "id", "").endswith("Property"):
                    pairs = [k.value for k in n.keywords if k.arg in SHOWN]
                elif isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in SHOWN:
                    pairs = [n.value]
                missing += ["%s:%d %r" % (name, v.lineno, v.value) for v in pairs
                            if isinstance(v, ast.Constant) and isinstance(v.value, str) and v.value not in POLISH
                            and v.value not in SAME]
        self.assertEqual(missing, [])

    def test_placeholders_and_edges_fit(self):
        for english, polish in POLISH.items():
            with self.subTest(english):
                self.assertEqual(_placeholders(english), _placeholders(polish))
                self.assertEqual(english[:1] == " ", polish[:1] == " ")
                self.assertEqual(english[-1:] == " ", polish[-1:] == " ")


# The same in both languages.
SAME = {"COLMAP", "LightGlue", "Folder", "Model", "Nuke, Houdini, Maya, Cinema 4D"}

if __name__ == "__main__":
    unittest.main()
