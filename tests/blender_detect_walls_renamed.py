"""Blender test: Detect Walls must know its own walls after Blender renames them (".001").

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_detect_walls_renamed.py
"""

import sys
import tempfile
import traceback
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import autotrack_pointcloud as addon  # noqa: E402
from blender_detect_walls import _make_room  # noqa: E402


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def _walls(scene):
    """Every mesh object of the scene except the depth mesh; tags are what is under test."""
    depth = scene.autotrack_pc.depth_object
    return [o for o in scene.objects if o.type == "MESH" and o != depth]


def _ids(objects):
    return sorted(o.session_uid for o in objects)


def _state(ob):
    return (ob.name, ob.session_uid, ob.data.session_uid,
            [tuple(row) for row in ob.matrix_world], [tuple(v.co) for v in ob.data.vertices])


def _states(objects):
    return sorted(_state(o) for o in objects)


def _detect(scene):
    bpy.context.window.scene = scene
    bpy.context.view_layer.update()
    result = bpy.ops.autotrack.detect_walls()
    _check(result == {'FINISHED'}, f"Detect Walls returned {result}")
    bpy.context.view_layer.update()


def _room_with_walls():
    """A new file whose only scene has the depth mesh and its 5 walls."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    room, _surfaces = _make_room(scene)
    scene.autotrack_pc.depth_object = room
    _detect(scene)
    _check(len(_walls(scene)) == 5, f"setup: expected 5 walls, got {len(_walls(scene))}")
    return scene


def _check_redetect(scene, original, runs=1):
    own = _ids(_walls(scene))
    _check(len(own) == 5, f"expected 5 walls before Detect Walls, got {len(own)}")
    before = _states(_walls(original))
    for run_number in range(1, runs + 1):
        _detect(scene)
        names = sorted(o.name for o in _walls(scene))
        _check(len(names) == 5, f"run {run_number}: expected 5 walls, got {len(names)}: {names}")
        _check(_ids(_walls(scene)) == own, f"run {run_number}: walls are not the same objects: {names}")
    _check(_states(_walls(original)) == before, "walls of the first scene changed")


def _append(runs):
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "room.blend")
        _room_with_walls()
        bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
        original = _room_with_walls()
        with bpy.data.libraries.load(path) as (source, target):
            target.scenes = list(source.scenes)
        appended = target.scenes[0]
        depth = appended.autotrack_pc.depth_object
        _check(depth is not None and depth.name in appended.objects, "appended scene lost its depth mesh")
        _check(any(o.name.endswith(".001") for o in _walls(appended)), "setup: nothing was renamed")
        _check_redetect(appended, original, runs)


def case_a():
    _append(1)


def case_b():
    original = _room_with_walls()
    bpy.ops.scene.new(type='FULL_COPY')
    copy = bpy.context.scene
    _check(copy != original, "setup: scene was not copied")
    _check(not set(_ids(_walls(copy))) & set(_ids(_walls(original))), "setup: walls are shared")
    _check_redetect(copy, original)


def case_c():
    _append(2)


def case_d():
    scene = _room_with_walls()
    own = _ids(_walls(scene))
    wall = scene.objects["Wall_1"]
    duplicate = wall.copy()
    duplicate.data = wall.data.copy()
    wall.users_collection[0].objects.link(duplicate)
    duplicate.location.x += 1.0
    bpy.context.view_layer.update()
    before = _state(duplicate)
    _detect(scene)
    _check(before[1] in _ids(scene.objects), "the copy was removed")
    _check(_state(duplicate) == before, "the copy was changed")
    proper = [i for i in _ids(_walls(scene)) if i != before[1]]
    _check(proper == own, f"expected the same 5 walls beside the copy, got {[o.name for o in _walls(scene)]}")


def case_e():
    scene = _room_with_walls()
    wall = scene.objects["Wall_1"]
    wall.name = "My wall"
    bpy.context.view_layer.update()
    before = _state(wall)
    _detect(scene)
    _check(before[1] in _ids(scene.objects), "the renamed wall was removed")
    _check(_state(wall) == before, "the renamed wall was changed")


def run():
    addon.register()
    failed = False
    cases = (("A append", case_a), ("B full copy", case_b), ("C append, detect twice", case_c),
             ("D manual copy stays", case_d), ("E renamed wall stays", case_e))
    for label, case in cases:
        try:
            case()
        except Exception as error:
            failed = True
            if not isinstance(error, AssertionError):
                traceback.print_exc()
            print(f"FAIL {label}: {error}")
        else:
            print(f"OK {label}")
    if failed:
        sys.exit(1)
    print("DETECT_WALLS_RENAMED PASSED")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
