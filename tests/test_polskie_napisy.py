# SPDX-License-Identifier: GPL-3.0-or-later
"""Strażnik polskich napisów: test, że każdy angielski napis z listy ZNANE."""

import ast
import os
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"
FILES = sorted(SRC_DIR.glob("*.py"))

EN_WORDS = {"the","of","and","with","not","is","are","for","to","from","could","failed","no","frames","points","camera","track","depth","mesh","settings","use"}
SKIP_KWARGS = {"icon","subtype","unit","mode","bl_idname","bl_space_type","bl_region_type","bl_category","options"}

def is_english(s):
    for c in s:
        if c in "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ":
            return False
    words = set(w.strip(".,;:!?()\"'").lower() for w in s.replace(",", " ").replace("(", " ").replace(")", " ").split())
    return any(w in EN_WORDS for w in words)

def consts_of(node, out):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        out.append(node.value)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        consts_of(node.left, out)
        consts_of(node.right, out)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        consts_of(node.left, out)
    elif isinstance(node, ast.JoinedStr):
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                out.append(v.value)
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for e in node.elts:
            consts_of(e, out)

def expr_strings(node):
    out = []
    consts_of(node, out)
    return out

def target_values(call):
    vals = []
    for kw in call.keywords:
        if kw.arg is None or kw.arg in SKIP_KWARGS:
            continue
        if kw.arg in ("text", "description", "bl_label", "bl_description"):
            vals.extend(expr_strings(kw.value))
        elif kw.arg == "name":
            fname = None
            f = call.func
            if isinstance(f, ast.Name):
                fname = f.id
            elif isinstance(f, ast.Attribute):
                fname = f.attr
            if fname is not None and fname.endswith("Property"):
                vals.extend(expr_strings(kw.value))
        elif kw.arg == "items":
            if isinstance(kw.value, (ast.List, ast.Tuple)):
                for elt in kw.value.elts:
                    if isinstance(elt, (ast.List, ast.Tuple)) and len(elt.elts) >= 3:
                        vals.extend(expr_strings(elt.elts[1]))
                        vals.extend(expr_strings(elt.elts[2]))
    fname = None
    f = call.func
    if isinstance(f, ast.Name):
        fname = f.id
    elif isinstance(f, ast.Attribute):
        fname = f.attr
    if fname == "report" and len(call.args) >= 2:
        vals.extend(expr_strings(call.args[1]))
    if fname in ("PipelineError", "RuntimeError") and len(call.args) >= 1:
        vals.extend(expr_strings(call.args[0]))
    if fname == "_status":
        for a in call.args[2:]:
            vals.extend(expr_strings(a))
    return vals

def assign_values(target, value_node):
    vals = []
    if isinstance(target, ast.Name) and target.id in ("bl_label", "bl_description"):
        vals.extend(expr_strings(value_node))
    elif isinstance(target, ast.Attribute) and target.attr == "result_message":
        vals.extend(expr_strings(value_node))
    return vals

def docstrings(tree):
    res = set()
    def check(node):
        if (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)):
            res.add(id(node.body[0].value))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            check(node)
    return res

found = {}

for path in FILES:
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    ds = docstrings(tree)
    base = os.path.basename(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for v in target_values(node):
                if v not in ds:
                    found.setdefault((base, v), True)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for v in assign_values(t, node.value):
                    if v not in ds:
                        found.setdefault((base, v), True)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            t = node.target
            ok = (isinstance(t, ast.Name) and t.id in ("bl_label", "bl_description")) or \
                 (isinstance(t, ast.Attribute) and t.attr == "result_message")
            if ok:
                for v in expr_strings(node.value):
                    if v not in ds:
                        found.setdefault((base, v), True)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
            if name == "append" and isinstance(f, ast.Attribute) and "notes" in (getattr(f.value, "id", ""), getattr(f.value, "attr", "")):
                for a in node.args:
                    for v in expr_strings(a):
                        if v not in ds:
                            found.setdefault((base, v), True)


ZNANE = [
('operators.py', 'Model of the Scene'),
('operators.py', 'ONNX Runtime for NVIDIA graphics cards ('),
('operators.py', 'The model chosen in the AutoTrack panel'),
# nazwy modeli, zdanie jest po polsku
('properties.py', 'Modele: Depth Anything 3 Mono Large i De'),
]


class TestPolskieNapis(unittest.TestCase):
    """Każdy napis dla użytkownika spoza listy ZNANE ma być po polsku."""

    def test_english_strings_match_known_list(self):
        known = {(f, s[:40]) for (f, s) in ZNANE}
        actual = {(f, s[:40]) for (f, s) in found if is_english(s)}
        self.assertEqual(sorted(actual), sorted(known))


if __name__ == "__main__":
    unittest.main()
