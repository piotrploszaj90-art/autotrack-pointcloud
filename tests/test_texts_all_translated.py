"""Every text the user can see has a Polish version (reads the source, no Blender)."""

import ast
import re
import sys
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"
sys.path.insert(0, str(PKG))
import translations_pl  # noqa: E402

SHOWN_CALLS = {"tr", "PipelineError", "label", "_status", "report"}
SHOWN_NAMES = {"bl_label", "bl_description", "message", "summary"}
RETURNING = {"operators.py", "export.py", "ui.py"}   # their functions return texts for the user
PLACEHOLDER = re.compile(r"%[-+ 0-9.]*[a-zA-Z%]")


def _keys():
    table = max((v for v in vars(translations_pl).values() if isinstance(v, dict)), key=len)
    return {key[1] if isinstance(key, tuple) else key for key in table}


def _literals(node):
    """(text, filled in with % outside tr) of the plain literals an expression can show."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [(node.value, False)]
    if isinstance(node, ast.IfExp):
        return _literals(node.body) + _literals(node.orelse)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return [(text, True) for text, _ in _literals(node.left)]
    return []


def _shown(path):
    """Yields (line, text, filled) for every literal shown by the module."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        values = []
        if isinstance(node, ast.Call):
            if getattr(node.func, "attr", getattr(node.func, "id", "")) in SHOWN_CALLS:
                values += node.args
            values += [k.value for k in node.keywords if k.arg in {"text", "name", "description"}]
        elif isinstance(node, ast.Return) and node.value is not None and path.name in RETURNING:
            values.append(node.value)
        elif isinstance(node, ast.Assign) and any(
                getattr(t, "id", getattr(t, "attr", "")) in SHOWN_NAMES for t in node.targets):
            values.append(node.value)
        for value in values:
            for text, filled in _literals(value):
                words = re.findall(r"[A-Za-z]{2,}", PLACEHOLDER.sub(" ", text))
                if len(words) >= 2 and " " in text.strip():
                    yield node.lineno, text, filled


class TestAllTextsTranslated(unittest.TestCase):
    def setUp(self):
        self.shown = [(path.name,) + item for path in sorted(PKG.glob("*.py"))
                      if not path.name.startswith("translations") for item in _shown(path)]
        self.assertGreater(len(self.shown), 300, "the search lost the texts")

    def test_every_shown_text_has_a_polish_version(self):
        keys = _keys()
        self.assertEqual([item[:3] for item in self.shown if item[2] not in keys], [])

    def test_texts_with_numbers_are_translated_before_filling_in(self):
        # Blender looks up the finished text, so a number put in first hides the translation.
        self.assertEqual([item[:3] for item in self.shown if item[3]], [])


if __name__ == "__main__":
    unittest.main()
