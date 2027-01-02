"""Blender test: the export ends cleanly when the solved camera is the only object of the scene.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_export_camera_only.py
"""

import os
import sys
import tempfile
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import autotrack_pointcloud as addon  # noqa: E402

FILES = {"fbx": "_camera.fbx", "abc": "_camera.abc", "usd": "_camera.usda"}
CASES = [(others, selected, formats) for others in (0, 1, 3) for selected in (True, False)
         for formats in (("fbx",), ("abc",), ("usd",), ("fbx", "abc", "usd"))]
failed = 0


def names(collection):
    return sorted(item.name for item in collection)


def check(others, selected, formats):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene, layer = bpy.context.scene, bpy.context.view_layer
    scene.frame_end = 5
    camera = bpy.data.objects.new("solved", bpy.data.cameras.new("solved"))
    scene.collection.objects.link(camera)
    for k in range(others):
        scene.collection.objects.link(bpy.data.objects.new("other %d" % k, None))
    camera.keyframe_insert("location", frame=1)
    camera.select_set(selected)
    layer.objects.active = camera if selected else None
    scene.autotrack_pc.camera_object = camera
    layer.update()
    before = [names(data) for data in (bpy.data.objects, bpy.data.cameras, bpy.data.actions, bpy.data.collections)]
    problems = []
    with tempfile.TemporaryDirectory(prefix="camera_only_") as folder:
        try:
            result = bpy.ops.autotrack.export(directory=folder, **{"camera_" + f: f in formats for f in FILES})
            if result != {'FINISHED'}:
                problems.append("result %s" % result)
        except RuntimeError as ex:
            problems.append("error: %s" % str(ex).strip().splitlines()[-2].strip())
        written = sorted(os.listdir(folder))
        if [n[n.index("_camera"):] for n in written] != sorted(FILES[f] for f in formats):
            problems.append("files %s" % written)
    after = [names(data) for data in (bpy.data.objects, bpy.data.cameras, bpy.data.actions, bpy.data.collections)]
    if after != before:
        problems.append("left behind: %s -> %s" % (before, after))
    layer.update()
    if [ob.name for ob in layer.objects if ob.select_get()] != (["solved"] if selected else []):
        problems.append("the selection changed")
    if layer.objects.active != (camera if selected else None):
        problems.append("the active object changed")
    return problems


addon.register()
for case in CASES:
    found = check(*case)
    failed += bool(found)
    print("%s other objects %d, camera selected %s, %s%s" % (
        ("FAIL" if found else "PASS",) + case[:2] + ("+".join(case[2]), "".join("\n     " + p for p in found))), flush=True)
addon.unregister()
if failed:
    print("CAMERA ONLY EXPORT FAILED: %d of %d cases" % (failed, len(CASES)), flush=True)
    sys.exit(1)
print("CAMERA ONLY EXPORT PASSED")
