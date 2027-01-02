"""Leftover English texts must go through tr() and have a Polish version."""

import ast
import sys
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"
sys.path.insert(0, str(PKG))
from translations_pl import POLISH  # noqa: E402

TEXTS = [
    ("colmap_engine.py", "no model"),
    ("colmap_engine.py", "no images"),
    ("pipeline.py", " (tripod shot detected)"),
]


def _nearest_call(node, parents):
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.Call):
            return node
    return None


class TestLeftoverEnglish(unittest.TestCase):
    def test_every_leftover_is_inside_tr_and_translated(self):
        for filename, text in TEXTS:
            with self.subTest(text=text):
                tree = ast.parse((PKG / filename).read_text(encoding="utf-8"))
                parents = {child: node for node in ast.walk(tree)
                           for child in ast.iter_child_nodes(node)}
                # strip(): the surrounding space may be moved outside tr().
                found = [n for n in ast.walk(tree)
                         if isinstance(n, ast.Constant) and isinstance(n.value, str)
                         and n.value.strip() == text.strip()]
                self.assertTrue(found, "%s no longer contains %r" % (filename, text))
                for node in found:
                    call = _nearest_call(node, parents)
                    func = call.func if call else None
                    name = getattr(func, "attr", getattr(func, "id", None))
                    self.assertEqual(name, "tr", "%s:%s %r is not inside tr()" % (
                        filename, node.lineno, node.value))
                    # The source constant must be the dictionary key itself.
                    self.assertIn(node.value, POLISH, "%r has no Polish version" % node.value)
                    self.assertNotIn(text.strip(" ()"), POLISH[node.value],
                                     "%r is not translated" % node.value)


if __name__ == "__main__":
    unittest.main()
