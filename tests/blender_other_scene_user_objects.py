"""Blender test: results the user renamed are kept, and a linked copy of a scene keeps the first scene's results.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_other_scene_user_objects.py
"""

import sys
import tempfile
import traceback
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blender_other_scene as base  # noqa: E402


def renamed_result_is_kept(tool, folder):
    a, = base.start(tool, folder, ("A",))
    ob = a.objects[sorted(base.first_use(tool, a))[0]]
    ob.name = "My own"
    place = tuple(ob.location)
    tool.use(a)
    assert "My own" in a.objects, "the renamed object was deleted"
    assert tuple(a.objects["My own"].location) == place, "the renamed object moved"


def linked_copy_keeps_first_scene(tool, folder):
    a, = base.start(tool, folder, ("A",))
    base.first_use(tool, a)
    before = base.snapshot(a)
    bpy.ops.scene.new(type='LINK_COPY')
    b = bpy.context.scene
    assert b != a, "test setup: no copy of the scene"
    count = len(b.objects)
    for _ in range(2):
        tool.use(b)
        base.check_same(before, a, "use in a linked copy")
        assert len(b.objects) == count, "linked copy: %d objects, was %d" % (len(b.objects), count)
    lost = [ob.name for ob in bpy.data.objects if not ob.users_scene]
    assert not lost, "objects left in no scene: %s" % lost


def main():
    failed = 0
    if not hasattr(bpy.types.Scene, "autotrack_pc"):
        base.addon.register()
    for tool in base.TOOLS:
        for case in (renamed_result_is_kept, linked_copy_keeps_first_scene):
            if tool.name == "test cones" and case is renamed_result_is_kept:
                continue  # the cones are replaced by their collection, whatever their names
            try:
                with tempfile.TemporaryDirectory() as folder:
                    case(tool, Path(folder))
                print("OK   %s: %s" % (tool.name, case.__name__))
            except Exception:
                failed += 1
                traceback.print_exc()
                print("FAIL %s: %s" % (tool.name, case.__name__))
    if failed:
        raise SystemExit(1)
    print("OTHER_SCENE_USER_OBJECTS PASSED")


if __name__ == "__main__":
    main()
