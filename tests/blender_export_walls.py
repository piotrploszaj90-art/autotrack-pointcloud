"""Blender test: autotrack.export writes the detected walls into <name>_walls.fbx.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_export_walls.py
"""

import math
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import wall_objects  # noqa: E402

TOLERANCE = 0.001  # metres
SIDE = 60          # grid points along each side of a room surface


def grid(origin, u, v):
    origin, u, v = (np.array(c, dtype=float) for c in (origin, u, v))
    a, b = np.meshgrid(np.linspace(0, 1, SIDE), np.linspace(0, 1, SIDE), indexing="ij")
    points = origin + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v
    return points, [(i * SIDE + j, i * SIDE + j + SIDE, i * SIDE + j + SIDE + 1, i * SIDE + j + 1)
                    for i in range(SIDE - 1) for j in range(SIDE - 1)]


def make_scene(detect=True):
    """A room under a moved, turned and scaled root, its walls found by the real operator, and a
    user's object that must stay out of the walls file."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    verts, faces = [], []
    sides = [((0, 0, 0), (4, 0, 0), (0, 5, 0)), ((0, 0, 0), (0, 5, 0), (0, 0, 2.5)),
             ((4, 0, 0), (0, 0, 2.5), (0, 5, 0)), ((0, 0, 0), (0, 0, 2.5), (4, 0, 0))]
    for k, side in enumerate(sides):
        points, quads = grid(*side)
        faces += [tuple(i + SIDE * SIDE * k for i in quad) for quad in quads]
        verts.append(points)
    mesh = bpy.data.meshes.new("depth")
    mesh.from_pydata(np.concatenate(verts).tolist(), [], faces)
    root = bpy.data.objects.new("root", None)
    depth = bpy.data.objects.new("depth", mesh)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    prop_mesh = bpy.data.meshes.new("user prop")
    prop_mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    prop = bpy.data.objects.new("user prop", prop_mesh)
    for ob in (root, depth, camera, prop):
        scene.collection.objects.link(ob)
    depth.parent = camera.parent = prop.parent = root
    camera.location = (2.0, 4.0, 1.5)
    camera.rotation_euler = (1.4, 0.1, 0.2)
    root.matrix_world = Matrix.LocRotScale(Vector((1.0, 2.0, 0.5)), None, Vector((2.0, 2.0, 2.0))) @ \
        Matrix.Rotation(math.radians(3.0), 4, Vector((0.8, 0.6, 0.0))) @ Matrix.Rotation(0.7, 4, 'Z')
    scene.frame_start, scene.frame_end = 1, 3
    settings = scene.autotrack_pc
    settings.root_object, settings.depth_object, settings.camera_object = root, depth, camera
    bpy.context.view_layer.update()
    if detect:
        assert bpy.ops.autotrack.detect_walls() == {'FINISHED'}
        bpy.context.view_layer.update()
        assert len(walls()) >= 4, [ob.name for ob in walls()]
    # Something selected and active, to see that the export gives it back.
    for ob in bpy.context.view_layer.objects:
        ob.select_set(ob == prop)
    bpy.context.view_layer.objects.active = prop
    return scene


def walls():
    collection = bpy.data.collections.get("Walls")
    return [] if collection is None else list(collection.objects)


def world_vertices(ob):
    return np.array([tuple(ob.matrix_world @ v.co) for v in ob.data.vertices])


def snapshot_walls():
    """{name: world vertices}; taken while the walls are visible, so matrix_world is current."""
    bpy.context.view_layer.update()
    return {ob.name: world_vertices(ob) for ob in walls()}


def export(folder, up_axis='Y', **options):
    options.setdefault("walls_fbx", True)
    result = bpy.ops.autotrack.export(
        directory=folder + os.sep, up_axis=up_axis, camera_fbx=True, camera_abc=False, camera_usd=False,
        cloud_ply=False, mesh_ply=False, mesh_obj=False, **options)
    assert result == {'FINISHED'}, result


def walls_files(folder):
    return sorted(name for name in os.listdir(folder) if name.endswith("_walls.fbx"))


def read_walls(folder):
    """[(name without .001, type, world vertices)] of everything in the walls file."""
    files = walls_files(folder)
    assert len(files) == 1, "expected one _walls.fbx, the folder has %s" % sorted(os.listdir(folder))
    before = set(bpy.data.objects)
    assert bpy.ops.import_scene.fbx(filepath=os.path.join(folder, files[0])) == {'FINISHED'}
    bpy.context.view_layer.update()
    new = [ob for ob in bpy.data.objects if ob not in before]
    found = [(re.sub(r"\.\d{3}$", "", ob.name), ob.type,
              world_vertices(ob) if ob.type == 'MESH' else None) for ob in new]
    for ob in new:
        bpy.data.objects.remove(ob)
    return found


def check_names(found, expected):
    assert all(kind == 'MESH' for _, kind, _ in found), [(n, k) for n, k, _ in found]
    assert sorted(n for n, _, _ in found) == sorted(expected), (sorted(n for n, _, _ in found), sorted(expected))


def check_positions(found, expected):
    points = {name: verts for name, kind, verts in found if kind == 'MESH'}
    for name, want in expected.items():
        assert name in points, "%s is not in the file" % name
        got = points[name]
        distance = np.linalg.norm(got[:, None, :] - want[None, :, :], axis=2)
        worst = max(distance.min(axis=0).max(), distance.min(axis=1).max())
        assert len(got) == len(want) and worst <= TOLERANCE, (name, len(got), len(want), float(worst))


def layer_collection():
    return bpy.context.view_layer.layer_collection.children["Walls"]


def state():
    """Everything the export has to leave as it was."""
    view_layer = bpy.context.view_layer
    collection = bpy.data.collections["Walls"]
    layer = layer_collection()
    return {
        "objects": sorted((ob.name, ob.hide_viewport, ob.hide_get(), ob.hide_select, ob.hide_render,
                           ob.select_get(), tuple(sorted(c.name for c in ob.users_collection)))
                          for ob in bpy.data.objects),
        "active": getattr(view_layer.objects.active, "name", None),
        "collections": sorted((c.name, c.hide_viewport, c.hide_select, c.hide_render,
                               tuple(sorted(child.name for child in c.children))) for c in bpy.data.collections),
        "scene children": sorted(c.name for c in bpy.context.scene.collection.children),
        "walls layer": (collection.name, layer.exclude, layer.hide_viewport),
        "meshes": len(bpy.data.meshes),
    }


def names_of_exported_objects(up_axis):
    make_scene()
    expected = snapshot_walls()
    with tempfile.TemporaryDirectory() as folder:
        export(folder, up_axis)
        check_names(read_walls(folder), expected)


def positions_of_vertices(up_axis):
    make_scene()
    expected = snapshot_walls()
    with tempfile.TemporaryDirectory() as folder:
        export(folder, up_axis)
        check_positions(read_walls(folder), expected)


def hidden_walls(hide):
    make_scene()
    expected = snapshot_walls()
    hide()
    bpy.context.view_layer.update()
    before = state()
    with tempfile.TemporaryDirectory() as folder:
        export(folder)
        after = state()
        changed = {key: (before[key], after[key]) for key in before if before[key] != after[key]}
        assert not changed, "the export changed the scene: %s" % changed
        # An excluded collection hides its objects' own state: look again once it is back.
        eyes = [(ob.name, ob.hide_viewport) for ob in walls()]
        layer_collection().exclude = False
        bpy.context.view_layer.update()
        assert eyes == [(ob.name, ob.hide_viewport) for ob in walls()]
        found = read_walls(folder)
        check_names(found, expected)
        check_positions(found, expected)


def hide_single_walls():
    walls()[0].hide_set(True)
    walls()[1].hide_viewport = True


def hide_collection_in_viewports():
    bpy.data.collections["Walls"].hide_viewport = True


def hide_collection_in_view_layer():
    layer_collection().hide_viewport = True


def exclude_collection():
    layer_collection().exclude = True


def scene_without_walls():
    make_scene(detect=False)
    with tempfile.TemporaryDirectory() as folder:
        export(folder)  # an {'ERROR'} report raises here
        files = os.listdir(folder)
        assert not walls_files(folder), files
        cameras = [name for name in files if name.endswith("_camera.fbx")]
        assert len(cameras) == 1 and os.path.getsize(os.path.join(folder, cameras[0])) > 0, files


def walls_switched_off():
    make_scene()
    with tempfile.TemporaryDirectory() as folder:
        export(folder, walls_fbx=False)
        assert not walls_files(folder), os.listdir(folder)


def deleted_and_moved_walls():
    make_scene()
    gone, moved = walls()[0], walls()[1]
    gone_name, moved_name = gone.name, moved.name
    old = snapshot_walls()[moved_name]
    bpy.data.objects.remove(gone)
    moved.matrix_world = Matrix.Translation((0.3, -0.2, 0.15)) @ moved.matrix_world
    expected = snapshot_walls()
    assert gone_name not in expected and np.abs(expected[moved_name] - old).max() > 0.1
    with tempfile.TemporaryDirectory() as folder:
        export(folder)
        found = read_walls(folder)
        check_names(found, expected)
        check_positions(found, expected)


def default_is_on():
    make_scene(detect=False)
    prop = bpy.ops.autotrack.export.get_rna_type().properties.get("walls_fbx")
    assert prop is not None, "autotrack.export has no walls_fbx option"
    assert (prop.type, prop.default, prop.name) == ('BOOLEAN', True, "Walls FBX"), (prop.type, prop.name)


addon.register()  # once: the registration outlives loading the factory settings

CHECKS = [
    ("0 option walls_fbx: boolean, on by default, 'Walls FBX'", default_is_on),
    ("1 same mesh objects and names, nothing else (Y up)", lambda: names_of_exported_objects('Y')),
    ("1 same mesh objects and names, nothing else (Z up)", lambda: names_of_exported_objects('Z')),
    ("2 vertices within 1 mm (Y up)", lambda: positions_of_vertices('Y')),
    ("2 vertices within 1 mm (Z up)", lambda: positions_of_vertices('Z')),
    ("3 hidden walls (eye and viewport switch)", lambda: hidden_walls(hide_single_walls)),
    ("3 collection disabled in viewports", lambda: hidden_walls(hide_collection_in_viewports)),
    ("3 collection hidden in the view layer", lambda: hidden_walls(hide_collection_in_view_layer)),
    ("3 collection excluded from the view layer", lambda: hidden_walls(exclude_collection)),
    ("4 no walls: no error, no walls file, camera written", scene_without_walls),
    ("4 walls_fbx=False writes no walls file", walls_switched_off),
    ("5 deleted wall left out, moved wall in its new place", deleted_and_moved_walls),
]

failed = []
for label, check in CHECKS:
    try:
        check()
    except Exception as ex:  # every check is reported, whatever the others did
        traceback.print_exc()
        failed.append(label)
        print("FAIL %s: %s" % (label, str(ex).strip().splitlines()[-1:] or type(ex).__name__))
    else:
        print("PASS %s" % label)
print("EXPORT WALLS: %d of %d failed" % (len(failed), len(CHECKS)))
assert not failed, failed
print("EXPORT WALLS PASSED")
