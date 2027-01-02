"""Blender test: autotrack.export must not write walls or a depth mesh of a previous camera.

After a new solve the old walls and depth mesh stay in the scene (walls_outdated / depth_outdated)
and do not fit the new camera.

  blender -b --factory-startup --python-exit-code 1 -P tests/blender_export_outdated.py
"""

import contextlib
import io
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path

import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud.wall_objects import _TAG  # noqa: E402

reports = []  # (type, text) of the last export, as Blender prints them


def box(name, z):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, z), (1, 0, z), (1, 1, z), (0, 1, z)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def make_scene(walls_outdated, depth_outdated):
    """A camera, a cloud, a depth mesh and two walls; returns the depth mesh and the walls."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(camera)
    cloud, depth = box("cloud", 0), box("depth", 1)
    walls = [box("Floor", 2), box("Wall", 3)]
    for ob in walls:
        ob[_TAG] = ob.name
    scene.frame_start, scene.frame_end = 1, 3
    s = scene.autotrack_pc
    s.camera_object, s.cloud_object, s.depth_object = camera, cloud, depth
    s.walls_outdated, s.depth_outdated = walls_outdated, depth_outdated
    bpy.context.view_layer.update()
    return [depth] + walls


def export(folder, walls_fbx=True):
    reports.clear()
    output = io.StringIO()
    with contextlib.redirect_stdout(output):  # bpy.ops prints the reports to Python's stdout
        result = bpy.ops.autotrack.export(
            directory=folder + os.sep, camera_fbx=True, camera_abc=True, camera_usd=True,
            cloud_ply=True, mesh_ply=True, mesh_obj=True, walls_fbx=walls_fbx)
    text = output.getvalue()
    print(text, flush=True)
    reports.extend(re.findall(r"(Info|Warning): (AutoTrack export.*)", text))
    assert result == {'FINISHED'}, (result, reports)


def state(objects):
    return [(ob.name, ob.hide_viewport, ob.hide_get(), ob.hide_select, ob.hide_render, ob.select_get(),
             tuple(c.name for c in ob.users_collection), tuple(tuple(v.co) for v in ob.data.vertices),
             tuple(map(tuple, ob.matrix_world))) for ob in objects]


CAMERA = ["_camera.abc", "_camera.fbx", "_camera.usda", "_point_cloud.ply"]
DEPTH = ["_depth_mesh.obj", "_depth_mesh.ply"]
WALLS = ["_walls.fbx"]


def check_files(folder, expected):
    names = os.listdir(folder)
    found = sorted(s for s in CAMERA + DEPTH + WALLS if any(n.endswith(s) for n in names))
    assert found == sorted(expected), "files written: %s, expected: %s" % (found, sorted(expected))


def check_warning(word):
    assert reports, "no report"
    kind, text = reports[-1]
    assert kind == "Warning" and word in text and "previous camera" in text, \
        "last report should be a WARNING with '%s' and 'previous camera', got %s: %s" % (word, kind, text)


def check_camera_files(folder):
    """No mesh in the files of the camera."""
    importers = {".fbx": bpy.ops.import_scene.fbx, ".abc": bpy.ops.wm.alembic_import,
                 ".usda": bpy.ops.wm.usd_import}
    paths = [os.path.join(folder, n) for n in os.listdir(folder) if os.path.splitext(n)[0].endswith("_camera")]
    assert len(paths) == 3, paths
    for path in paths:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        assert importers[os.path.splitext(path)[1]](filepath=path) == {'FINISHED'}
        kinds = [ob.type for ob in bpy.data.objects]
        assert 'CAMERA' in kinds and 'MESH' not in kinds, (os.path.basename(path), kinds)


def old_walls():
    make_scene(True, False)
    with tempfile.TemporaryDirectory() as folder:
        export(folder)
        check_files(folder, CAMERA + DEPTH)
        check_warning("walls")


def old_depth_mesh():
    make_scene(False, True)
    with tempfile.TemporaryDirectory() as folder:
        export(folder)
        check_files(folder, CAMERA + WALLS)
        check_warning("depth mesh")


def old_both_stay_in_the_scene():
    objects = make_scene(True, True)
    objects[0].hide_set(True)  # "Show Depth Mesh" off
    objects[1].hide_viewport = True
    before = state(objects)
    with tempfile.TemporaryDirectory() as folder:
        export(folder)
        assert state(objects) == before, (before, state(objects))
        check_camera_files(folder)
        check_files(folder, CAMERA)


def nothing_old():
    make_scene(False, False)
    with tempfile.TemporaryDirectory() as folder:
        export(folder)
        check_files(folder, CAMERA + DEPTH + WALLS)
        assert [kind for kind, _ in reports] == ["Info"], reports


def walls_unticked():
    make_scene(True, False)
    with tempfile.TemporaryDirectory() as folder:
        export(folder, walls_fbx=False)
        check_files(folder, CAMERA + DEPTH)
        assert reports and "walls" not in "".join(t for kind, t in reports if kind == "Warning"), reports


addon.register()  # once: the registration outlives loading the factory settings

CHECKS = [
    ("1 walls of a previous camera: no walls file, warning", old_walls),
    ("2 depth mesh of a previous camera: no PLY/OBJ, warning", old_depth_mesh),
    ("3 both old: not in any file, scene untouched", old_both_stay_in_the_scene),
    ("4 nothing old: every file, no warning", nothing_old),
    ("5 Walls FBX unticked: no warning about walls", walls_unticked),
]

failed = []
for label, check in CHECKS:
    try:
        check()
    except Exception as ex:  # every check is reported, whatever the others did
        traceback.print_exc()
        failed.append(label)
        print("FAIL %s: %s" % (label, ex), flush=True)
    else:
        print("PASS %s" % label, flush=True)
print("EXPORT OUTDATED: %d of %d failed" % (len(failed), len(CHECKS)))
if failed:
    sys.exit(1)
