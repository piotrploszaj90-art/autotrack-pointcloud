# SPDX-License-Identifier: GPL-3.0-or-later
"""Pilnuje długości napisów w wąskim panelu bocznym (ok. 240 px)."""

import ast
import os
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"

# Sekcje rysowane w „Zaawansowane” i „Ściany” (wąski panel).
FUNKCJE_WASKIE = {
    "_draw_advanced", "_draw_track_solve_modes", "_draw_tracking",
    "_draw_depth", "_draw_scene", "_draw_walls",
}

# Prop-y z dłuższą etykietą, których nie da się sensownie skrócić
# (pełny opis jest w dymku). Trzymaj tę listę krótką.
WYJATKI_PROP = set()

# Przyciski na całą szerokość z dłuższym tekstem (krótka lista).
WYJATKI_PRZYCISK = set()


def _wczytaj(nazwa):
    return (SRC / nazwa).read_text(encoding="utf-8")


def _nazwy_wlasciwosci():
    """Mapa: nazwa pola -> etykieta (name=) z properties.py."""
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
    """Nazwy pól przekazanych do prop() w wąskich sekcjach."""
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
    """Teksty przycisków (text= / bl_label używany przez operator) w wąskich sekcjach."""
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
            # jawny text=
            for kw in pod.keywords:
                if kw.arg == "text" and isinstance(kw.value, ast.Constant):
                    wyniki.append((node.name, kw.value.value))
            # bez text= -> użyty zostanie bl_label operatora (sprawdzamy niżej osobno)
    return wyniki


def _bl_label_operatorow():
    """Mapa: bl_idname -> bl_label z operators.py i export.py."""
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
    """Operatory w wąskich sekcjach bez własnego text= (biorą bl_label)."""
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
        # Etykieta dzieli wiersz na pół z wartością: na nią zostaje ok. 16 znaków.
        nazwy = _nazwy_wlasciwosci()
        za_dluga = []
        for funkcja, pole in _prop_y_w_waskich():
            etykieta = nazwy.get(pole)
            if etykieta is None or pole in WYJATKI_PROP:
                continue
            if len(etykieta) > 16:
                za_dluga.append("%s: %s (%d znaków) -> \"%s\"" % (funkcja, pole, len(etykieta), etykieta))
        self.assertEqual(za_dluga, [], "Za długa etykieta (skróć name= albo daj osobną linijkę):\n" + "\n".join(za_dluga))

    def test_przyciski_w_waskich_sekcjach(self):
        # Przycisk na całą szerokość mieści ok. 30 znaków.
        za_dlugi = []
        for funkcja, tekst in _teksty_przyciskow_w_waskich():
            if tekst in WYJATKI_PRZYCISK:
                continue
            if len(tekst) > 30:
                za_dlugi.append("%s: (%d znaków) -> \"%s\"" % (funkcja, len(tekst), tekst))
        bl = _bl_label_operatorow()
        for funkcja, op_id in _operatory_bez_tekstu_w_waskich():
            tekst = bl.get(op_id)
            if tekst is None or tekst in WYJATKI_PRZYCISK:
                continue
            if len(tekst) > 30:
                za_dlugi.append("%s: %s (%d znaków) -> \"%s\"" % (funkcja, op_id, len(tekst), tekst))
        self.assertEqual(za_dlugi, [], "Za długi napis na przycisku (max ok. 30 znaków):\n" + "\n".join(za_dlugi))


if __name__ == "__main__":
    unittest.main()
