# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the pure function that wraps long text in the panel."""

import ast
import unittest
from pathlib import Path


def _zaladuj_funkcje():
    """Load functions from UI file for testing."""
    zrodlo = (Path(__file__).resolve().parents[1] / "src/autotrack_pointcloud/ui.py").read_text(encoding="utf-8")
    drzewo = ast.parse(zrodlo)
    kawalki = []
    for wezel in drzewo.body:
        if isinstance(wezel, ast.FunctionDef) and wezel.name in ("_zawin_tekst", "_dlugi_napis"):
            kawalki.append(ast.get_source_segment(zrodlo, wezel))
    ns = {"tr": lambda text: text}
    exec("\n\n".join(kawalki), ns)
    return ns["_zawin_tekst"], ns["_dlugi_napis"]


_ZAWIN_TEKST, _DLUGI_NAPIS = _zaladuj_funkcje()


class TestZawinTekst(unittest.TestCase):
    def test_pusty_tekst(self):
        self.assertEqual(_ZAWIN_TEKST("", 20), [""])

    def test_jedno_bardzo_dlugie_slowo(self):
        self.assertEqual(_ZAWIN_TEKST("superdlugieslowoktoregoniedasieuciąć", 10),
                         ["superdlugieslowoktoregoniedasieuciąć"])

    def test_szerokosc_zero(self):
        self.assertEqual(_ZAWIN_TEKST("jakiś długi napis", 0), ["jakiś długi napis"])

    def test_dzielenie_po_slowach(self):
        linie = _ZAWIN_TEKST("Finds floor, ceiling and walls in the depth mesh", 24)
        self.assertEqual(linie, ["Finds floor, ceiling and", "walls in the depth mesh"])
        self.assertTrue(all(len(l) <= 24 for l in linie))

    def test_krotki_napis_jedna_linia(self):
        self.assertEqual(_ZAWIN_TEKST("Krótko", 30), ["Krótko"])


class TestDlugiNapis(unittest.TestCase):
    def test_ikona_tylko_w_pierwszej_linii(self):
        class FakeLayout:
            def __init__(self):
                self.calls = []

            def label(self, **kw):
                self.calls.append(kw)

        class FakeRegion:
            width = 120  # narrow -> forces wrapping

        class FakePrefs:
            class view:
                ui_scale = 1.0

        class FakeContext:
            region = FakeRegion()
            preferences = FakePrefs()

        layout = FakeLayout()
        _DLUGI_NAPIS(layout, "To jest długi komunikat informacyjny w panelu", 'INFO', FakeContext())
        self.assertGreater(len(layout.calls), 1)
        self.assertEqual(layout.calls[0].get("icon"), 'INFO')
        for call in layout.calls[1:]:
            self.assertNotIn("icon", call)

    def test_brak_ikony(self):
        """No icon."""
        class FakeLayout:
            def __init__(self):
                self.calls = []

            def label(self, **kw):
                self.calls.append(kw)

        class FakeRegion:
            width = 120

        class FakeContext:
            region = FakeRegion()
            preferences = None

        layout = FakeLayout()
        _DLUGI_NAPIS(layout, "To jest długi komunikat bez ikony w panelu", 'NONE', FakeContext())
        self.assertGreater(len(layout.calls), 1)
        for call in layout.calls:
            self.assertNotIn("icon", call)


if __name__ == "__main__":
    unittest.main()
