"""Blender test: the panel is English, and Polish when Blender itself is set to Polish.

  blender -b --factory-startup --python-exit-code 1 --python tests/blender_language.py
"""

import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import wall_objects  # noqa: E402
from autotrack_pointcloud.i18n import tr  # noqa: E402


def check(got, expected):
    if got != expected:
        raise AssertionError("expected %r, got %r" % (expected, got))


def check_old_scene():
    """Walls made by an older version with Polish names are used again, not doubled."""
    scene = bpy.context.scene
    old = bpy.data.collections.new("Sciany")
    scene.collection.children.link(old)
    floor = np.array([[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]], dtype=float)
    wall = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 2], [0, 0, 2]], dtype=float)
    for name, corners in (("Podloga", floor), ("Sciana_1", wall)):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([tuple(c) for c in corners], [], [(0, 1, 2, 3)] if name == "Podloga" else [(3, 2, 1, 0)])
        ob = bpy.data.objects.new(name, mesh)
        ob["autotrack_surface"] = name
        old.objects.link(ob)
    bpy.context.view_layer.update()
    made = wall_objects.create_objects(scene, [
        {"kind": "floor", "normal": np.array([0.0, 0.0, 1.0]), "corners": floor},
        {"kind": "wall", "normal": np.array([0.0, 1.0, 0.0]), "corners": wall}])
    check(sorted(ob.name for ob in made), ["Podloga", "Sciana_1"])
    check(len(old.objects), 2)
    check(bpy.data.collections.get("Walls"), None)


def run():
    addon.register()
    view = bpy.context.preferences.view
    label = bpy.ops.autotrack.detect_walls.get_rna_type().name
    check(label, "Detect Walls")
    check(tr("Detect Walls"), "Detect Walls")
    view.language = 'pl_PL'
    view.use_translate_interface = view.use_translate_tooltips = True
    check(tr("Detect Walls"), "Wykryj ściany")
    check(tr("Solve error: %.2f px") % 0.5, "Błąd dopasowania: 0.50 px")
    check(bpy.app.translations.pgettext_iface(label, "Operator"), "Wykryj ściany")
    check(tr("Walls"), "Ściany")
    view.language = 'en_US'
    check_old_scene()
    check(tr("Detect Walls"), "Detect Walls")
    addon.unregister()
    addon.register()
    addon.unregister()
    print("LANGUAGE PASSED")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
