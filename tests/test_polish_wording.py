"""The Polish texts point at things by their real names and are spelled with Polish letters."""

import ast
import re
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "src" / "autotrack_pointcloud"
# Words that came out without their Polish letters; each has only one correct spelling.
UNACCENTED = re.compile(r"\b(sie|moze|mozna|zeby|juz|tez|wiecej|powiodl\w*|niedostepn\w*|oszczed\w*|"
                        r"scian\w*|glebi\w*|sledz\w*|zrodl\w*|bledn\w*|plik[oó]w sa|uzyj\w*|wlacz\w*|wylacz\w*)\b", re.I)


def polish():
    tree = ast.parse((PACKAGE / "translations_pl.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "POLISH":
            return ast.literal_eval(node.value)
    raise AssertionError("POLISH not found")


def property_names():
    """Labels of the settings, in the order of properties.py."""
    tree = ast.parse((PACKAGE / "properties.py").read_text(encoding="utf-8"))
    return [k.value.value for node in ast.walk(tree) if isinstance(node, ast.Call)
            for k in node.keywords if k.arg == "name" and isinstance(k.value, ast.Constant)]


class PolishWording(unittest.TestCase):
    def test_collection_keeps_its_real_name(self):
        wrong = [value for key, value in polish().items()
                 if re.search(r"(\"Walls\" collection|Walls collection|collection \"?Walls)", key) and "Walls" not in value]
        self.assertEqual(wrong, [], "the collection is called Walls in every language")

    def test_polish_letters(self):
        wrong = [value for value in polish().values() if UNACCENTED.search(value)]
        self.assertEqual(wrong, [])

    def test_two_settings_do_not_share_a_name(self):
        table, seen, wrong = polish(), {}, []
        for name in dict.fromkeys(property_names()):
            other = seen.setdefault(table.get(name, name), name)
            if other != name:
                wrong.append((other, name, table.get(name)))
        self.assertEqual(wrong, [])


if __name__ == "__main__":
    unittest.main()
