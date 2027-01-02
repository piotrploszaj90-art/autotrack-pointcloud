# SPDX-License-Identifier: GPL-3.0-or-later
"""Ensures label lengths in narrow side panels (approx. 240 px)."""

import ast
import os
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"

# Sections drawn in "Advanced" and "Walls" (narrow panel).
FUNKCJE_WASKIE = {
    "_draw_advanced", "_draw_track_solve_modes", "_draw_tracking",
    "_draw_depth", "_draw_scene", "_draw_walls",
}

# Props with longer labels that cannot be reasonably shortened
# (full description is in the tooltip). Keep this list short.
WYJATKI_PROP = set()

# Full-width buttons with longer text (short list).
WYJATKI_PRZYCISK = set()


def _wczytaj(nazwa):
    return (SRC / nazwa).read_text(encoding="utf-8")


def _nazwy_wlasciwosci():
    """Map: field name -> label (name=) from properties.py."""
    tree = ast.parse(_wczytaj("properties.py"))
    wynik = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        cel = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if node.targets else None)
        if not isinstance(cel, ast.Name):
            continue
        wartosc = node.value
        if not isinstance(wartosc, ast.Call):
            continue
        func = wartosc.func
        nazwa_f = func.id if isinstance(func, ast.Name) else ""
        if not nazwa_f.endswith("Property"):
            continue
        for kw in wartosc.keywords:
            if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                wynik[cel.id] = kw.value.value
    return wynik


def _prop_y_w_waskich():
    """Names of fields passed to prop() in narrow sections."""
    tree = ast.parse(_wczytaj("ui.py"))
    pola = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in FUNKCJE_WASKIE:
            continue
        for pod in ast.walk(node):
            if not isinstance(pod, ast.Call):
                continue
            f = pod.func
            if isinstance(f, ast.Attribute) and f.attr == "prop" and len(pod.args) >= 2:
                arg = pod.args[1]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    pola.append((node.name, arg.value))
    return pola


def _teksty_przyciskow_w_waskich():
    """Button texts (text= / bl_label used by operator) in narrow sections."""
    tree = ast.parse(_wczytaj("ui.py"))
    wyniki = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in FUNKCJE_WASKIE:
            continue
        for pod in ast.walk(node):
            if not isinstance(pod, ast.Call):
                continue
            f = pod.func
            if not (isinstance(f, ast.Attribute) and f.attr == "operator"):
                continue
            # explicit text=
            for kw in pod.keywords:
                if kw.arg == "text" and isinstance(kw.value, ast.Constant):
                    wyniki.append((node.name, kw.value.value))
            # no text= -> bl_label of the operator will be used (checked separately below)
    return wyniki


def _bl_label_operatorow():
    """Map: bl_idname -> bl_label from operators.py and export.py."""
    wynik = {}
    for nazwa in ("operators.py", "export.py"):
        sciezka = SRC / nazwa
        if not sciezka.exists():
            continue
        tree = ast.parse(sciezka.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bl_id = None
            bl_label = None
            for stmt in node.body:
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    cel = stmt.target if isinstance(stmt, ast.AnnAssign) else (stmt.targets[0] if stmt.targets else None)
                    if not isinstance(cel, ast.Name) or not isinstance(stmt.value, ast.Constant):
                        continue
                    if cel.id == "bl_idname":
                        bl_id = stmt.value.value
                    if cel.id == "bl_label":
                        bl_label = stmt.value.value
            if bl_id and bl_label:
                wynik[bl_id] = bl_label
    return wynik


def _operatory_bez_tekstu_w_waskich():
    """Operators in narrow sections without explicit text= (uses bl_label)."""
    tree = ast.parse(_wczytaj("ui.py"))
    wyniki = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in FUNKCJE_WASKIE:
            continue
        for pod in ast.walk(node):
            if not isinstance(pod, ast.Call):
                continue
            f = pod.func
            if not (isinstance(f, ast.Attribute) and f.attr == "operator"):
                continue
            ma_tekst = any(kw.arg == "text" for kw in pod.keywords)
            if ma_tekst or not pod.args:
                continue
            arg = pod.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                wyniki.append((node.name, arg.value))
    return wyniki


class TestDlugoscEtykiet(unittest.TestCase):
    def test_etykiety_prop_w_waskich_sekcjach(self):
        # Label splits the row in half with the value: approx 16 characters left.
        nazwy = _nazwy_wlasciwosci()
        za_dluga = []
        for funkcja, pole in _prop_y_w_waskich():
            etykieta = nazwy.get(pole)
            if etykieta is None or pole in WYJATKI_PROP:
                continue
            if len(etykieta) > 16:
                za_dluga.append("%s: %s (%d chars) -> \"%s\"" % (funkcja, pole, len(etykieta), etykieta))
        self.assertEqual(za_dluga, [], "Label too long (shorten name= or use a separate line):\n" + "\n".join(za_dluga))

    def test_przyciski_w_waskich_sekcjach(self):
        # Full-width button accommodates approx 30 characters.
        za_dlugi = []
        for funkcja, tekst in _teksty_przyciskow_w_waskich():
            if tekst in WYJATKI_PRZYCISK:
                continue
            if len(tekst) > 30:
                za_dlugi.append("%s: (%d chars) -> \"%s\"" % (funkcja, len(tekst), tekst))
        bl = _bl_label_operatorow()
        for funkcja, op_id in _operatory_bez_tekstu_w_waskich():
            tekst = bl.get(op_id)
            if tekst is None or tekst in WYJATKI_PRZYCISK:
                continue
            if len(tekst) > 30:
                za_dlugi.append("%s: %s (%d chars) -> \"%s\"" % (funkcja, op_id, len(tekst), tekst))
        self.assertEqual(za_dlugi, [], "Button text too long (max approx 30 characters):\n" + "\n".join(za_dlugi))


if __name__ == "__main__":
    unittest.main()
