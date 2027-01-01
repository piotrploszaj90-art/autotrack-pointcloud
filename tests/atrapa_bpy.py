# SPDX-License-Identifier: GPL-3.0-or-later
"""Wspólna atrapa ``bpy`` i ``mathutils`` dla testów bez Blendera.

Kilka plików testowych ładuje ``colmap_engine`` i inne moduły dodatku, które na
górze robią ``import bpy``. Gdy ``unittest discover`` uruchamia wszystkie pliki
w jednym procesie, każdy dawniej doklejał własną, okrojoną atrapę do
``sys.modules`` i nadpisywał ``bpy.app`` — ostatni plik wygrywał i np.
``bpy.app.binary_path`` znikał, przez co ``test_parallel_export`` padał
tylko w całym discover.

``install()`` jest idempotentne: współdzieli jeden kompletny moduł ``bpy``
z ``app`` i ``path`` oraz ``mathutils``, a brakujące atrybuty tylko uzupełnia.
Dzięki temu ten sam proces działa zarówno z ``discover``, jak i gdy każdy plik
testowy jest uruchamiany osobno. Testy operatorów (``test_blad_dysku``) używają
własnej, bogatszej atrapy z ``bpy.types``/``bpy.props`` i przywracają
``sys.modules`` — nie korzystają stąd.
"""

import sys
import types

FAKE_BLENDER = "/fake/blender"


def _ensure_app(bpy):
    app = getattr(bpy, "app", None)
    if not isinstance(app, types.SimpleNamespace):
        app = types.SimpleNamespace()
        bpy.app = app
    # Atrybuty czytane przez colmap_engine w testach procesów i limitu czasu.
    for name, value in (
        ("background", True),
        ("binary_path", FAKE_BLENDER),
        ("version", (5, 3, 0)),
        ("online_access", False),
    ):
        if not hasattr(app, name):
            setattr(app, name, value)
    if not hasattr(app, "handlers"):
        app.handlers = types.SimpleNamespace()
    return app


def _ensure_path(bpy):
    path = getattr(bpy, "path", None)
    if not isinstance(path, types.SimpleNamespace):
        path = types.SimpleNamespace()
        bpy.path = path
    if not hasattr(path, "abspath"):
        path.abspath = lambda filepath, library=None: filepath
    if not hasattr(path, "relpath"):
        path.relpath = lambda filepath, start=None: filepath
    return path


def _ensure_mathutils():
    if "mathutils" in sys.modules:
        mu = sys.modules["mathutils"]
    else:
        mu = types.ModuleType("mathutils")
        sys.modules["mathutils"] = mu

    # Quaternion/Macierz wektor wystarczające dla testów czystej matematyki
    # (camera_smooth/colmap_engine) i orientacji sceny.
    if not hasattr(mu, "Quaternion"):
        class Quaternion:
            def __init__(self, w=1.0, x=0.0, y=0.0, z=0.0):
                self.w, self.x, self.y, self.z = float(w), float(x), float(y), float(z)

            def __iter__(self):
                return iter((self.w, self.x, self.y, self.z))

            def __getitem__(self, i):
                return (self.w, self.x, self.y, self.z)[i]

        mu.Quaternion = Quaternion

    if not hasattr(mu, "Vector"):
        class Vector:
            def __init__(self, value=None):
                self.value = list(value) if value is not None else value

        mu.Vector = Vector

    # Zawsze podmień na bogatą Macierz, gdy brak jej lub jest okrojona (np.
    # inny test zostawił własną atrapę w tym samym procesie discover).
    need_matrix = not hasattr(mu, "Matrix") or not hasattr(getattr(mu, "Matrix"), "to_quaternion")
    if need_matrix:
        try:
            import numpy as np
        except Exception:
            np = None

        class Matrix:
            # Konstruktor musi przyjąć dowolne argumenty (np. Identity/Translation).
            def __init__(self, rows=None):
                self.rows = [list(row) for row in rows] if rows is not None else None
                if np is not None and rows is not None:
                    self._m = np.array(rows, dtype=np.float64)
                elif np is not None:
                    self._m = np.eye(4)
                else:
                    self._m = None

            def to_quaternion(self):
                m = self._m
                if m is None:
                    return mu.Quaternion(1.0, 0.0, 0.0, 0.0)
                tr = m[0, 0] + m[1, 1] + m[2, 2]
                if tr > 0:
                    s = (tr + 1.0) ** 0.5 * 2
                    w = 0.25 * s
                    x = (m[2, 1] - m[1, 2]) / s
                    y = (m[0, 2] - m[2, 0]) / s
                    z = (m[1, 0] - m[0, 1]) / s
                elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
                    s = (1.0 + m[0, 0] - m[1, 1] - m[2, 2]) ** 0.5 * 2
                    w = (m[2, 1] - m[1, 2]) / s
                    x = 0.25 * s
                    y = (m[0, 1] + m[1, 0]) / s
                    z = (m[0, 2] + m[2, 0]) / s
                elif m[1, 1] > m[2, 2]:
                    s = (1.0 + m[1, 1] - m[0, 0] - m[2, 2]) ** 0.5 * 2
                    w = (m[0, 2] - m[2, 0]) / s
                    x = (m[0, 1] + m[1, 0]) / s
                    y = 0.25 * s
                    z = (m[1, 2] + m[2, 1]) / s
                else:
                    s = (1.0 + m[2, 2] - m[0, 0] - m[1, 1]) ** 0.5 * 2
                    w = (m[1, 0] - m[0, 1]) / s
                    x = (m[0, 2] + m[2, 0]) / s
                    y = (m[1, 2] + m[2, 1]) / s
                    z = 0.25 * s
                return mu.Quaternion(w, x, y, z)

            def to_scale(self):
                a = self._m if self._m is not None else np.asarray(self.rows, dtype=np.float64)
                s = float(np.linalg.norm(a[:3, 0]))
                return (s, s, s)

            @property
            def T(self):
                return Matrix(self._m.T.tolist())

            def __matmul__(self, other):
                if isinstance(other, Matrix):
                    return Matrix((self._m @ other._m).tolist())
                return NotImplemented

            def __rmatmul__(self, other):
                if np is not None and isinstance(other, np.ndarray):
                    return other @ self._m
                return NotImplemented

            def tolist(self):
                return self._m.tolist()

            def __array__(self, dtype=None, copy=None):
                if np is None:
                    return self.rows
                return np.array(self._m, dtype=dtype)

        mu.Matrix = Matrix
    return mu


def install():
    """Zamontuj wspólną atrapę w ``sys.modules`` (bezpieczne wielokrotnie). Zwraca ``bpy``."""
    for name in ("bpy", "bpy_extras", "bpy_extras.io_utils"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    bpy = sys.modules["bpy"]
    _ensure_app(bpy)
    _ensure_path(bpy)
    _ensure_mathutils()
    return bpy
