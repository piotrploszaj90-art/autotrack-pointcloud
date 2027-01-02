"""Blender test: "Add Test Cones" replaces its own cones and keeps the user's objects.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_test_cones_user_objects.py
"""

import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blender_other_scene as base  # noqa: E402

NAME = "AutoTrack Test Cones"
TOOL = next(tool for tool in base.TOOLS if tool.name == "test cones")


def start(folder):
    scene, = base.start(TOOL, folder, ("A",))
    return scene


def state(name):
    """What the user sees of one object: its data, shape and place."""
    ob = bpy.data.objects[name]
    data = ob.data
    shape = [tuple(v.co) for v in data.vertices] if ob.type == 'MESH' else []
    energy = data.energy if ob.type == 'LIGHT' else None
    return (ob.type, data.name if data else None, shape, energy,
            [x for row in ob.matrix_world for x in row])


def check_kept(scene, before):
    for name, value in before.items():
        assert name in bpy.data.objects, "the user's object %r was deleted" % name
        assert name in scene.objects, "the user's object %r is not in the scene" % name
        assert bpy.data.objects[name].visible_get(), "the user's object %r is hidden" % name
        assert state(name) == value, "the user's object %r changed" % name


def places(scene, names):
    return sorted(tuple(round(x, 4) for x in scene.objects[n].matrix_world.translation) for n in names)


def click_again(scene, cones):
    """Click once more: the same cones in the same places, nothing added, no stale meshes left.

    Returns the names of the cones after the click."""
    counts = len(scene.objects), len(bpy.data.objects), len(bpy.data.meshes)
    others = set(scene.objects.keys()) - cones
    old = places(scene, cones)
    TOOL.use(scene)
    now = len(scene.objects), len(bpy.data.objects), len(bpy.data.meshes)
    assert now == counts, "(scene objects, objects, meshes) were %s, now %s" % (counts, now)
    new = set(scene.objects.keys()) - others
    assert places(scene, new) == old, "the cones are not the same as before"
    return new


def link_user_object(coll, name, data, place):
    ob = bpy.data.objects.new(name, data)
    ob.location = place
    coll.objects.link(ob)
    bpy.context.view_layer.update()
    return ob.name


def case_second_click(folder):
    scene = start(folder)
    cones = base.first_use(TOOL, scene)
    click_again(scene, click_again(scene, cones))


def case_user_objects_in_cone_collection(folder):
    scene = start(folder)
    cones = base.first_use(TOOL, scene)
    coll = scene.objects[sorted(cones)[0]].users_collection[0]
    mesh = bpy.data.meshes.new("My mesh")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    light = bpy.data.lights.new("My light", 'POINT')
    light.energy = 123.0
    mine = [link_user_object(coll, "My mesh", mesh, (1.0, 2.0, 3.0)),
            link_user_object(coll, "My light", light, (-1.0, 0.5, 2.0)),
            link_user_object(coll, "My empty", None, (2.0, -1.0, 0.5))]
    before = {name: state(name) for name in mine}
    count = len(scene.objects)
    try:
        TOOL.use(scene)
    finally:
        check_kept(scene, before)  # a deleted object matters more than the button's own error
    assert len(scene.objects) == count, "%d objects in the scene, was %d" % (len(scene.objects), count)
    click_again(scene, {n for n in scene.objects.keys() if n.startswith(NAME)})
    check_kept(scene, before)


def case_user_collection_with_same_name(folder):
    scene = start(folder)
    coll = bpy.data.collections.new(NAME)
    scene.collection.children.link(coll)
    name = link_user_object(coll, "My empty", None, (1.0, 2.0, 3.0))
    before = {name: state(name)}
    base.first_use(TOOL, scene)
    check_kept(scene, before)


def case_old_version_collection(folder):
    scene = start(folder)
    # Learn how many cones this shot gets, then replace them by an older version's: names only, no marks.
    cones = base.first_use(TOOL, scene)
    coll = scene.objects[sorted(cones)[0]].users_collection[0]
    for name in cones:
        ob = bpy.data.objects[name]
        mesh = ob.data
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(mesh)
    bpy.data.collections.remove(coll)
    coll = bpy.data.collections.new(NAME)
    scene.collection.children.link(coll)
    for k in range(len(cones)):
        name = "%s %d" % (NAME, k + 1)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 1), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        link_user_object(coll, name, mesh, (k, 0.0, 50.0))
    counts = len(scene.objects), len(bpy.data.objects), len(bpy.data.meshes)
    TOOL.use(scene)
    now = len(scene.objects), len(bpy.data.objects), len(bpy.data.meshes)
    assert now == counts, "(scene objects, objects, meshes) were %s, now %s" % (counts, now)
    left = [ob.name for ob in scene.objects if ob.matrix_world.translation.z > 40.0]
    assert not left, "old cones were not replaced: %s" % left


def case_user_duplicate_of_cone(folder):
    scene = start(folder)
    cones = base.first_use(TOOL, scene)
    cone = scene.objects[sorted(cones)[0]]
    copy = cone.copy()
    copy.data = cone.data.copy()
    cone.users_collection[0].objects.link(copy)
    copy.location = np.array(cone.location) + (0.0, 0.0, 5.0)
    bpy.context.view_layer.update()
    assert copy.name.endswith(".001"), "test setup: the copy is called %r" % copy.name
    name = copy.name
    before = {name: state(name)}
    count = len(scene.objects)
    TOOL.use(scene)
    check_kept(scene, before)
    assert len(scene.objects) == count, "%d objects in the scene, was %d" % (len(scene.objects), count)


CASES = (
    ("A: second click replaces the cones", case_second_click),
    ("B: user's objects in the cone collection are kept", case_user_objects_in_cone_collection),
    ("C: user's collection with the same name is kept", case_user_collection_with_same_name),
    ("D: older version's cones are replaced", case_old_version_collection),
    ("E: user's duplicate of a cone is kept", case_user_duplicate_of_cone),
)


def main():
    base.addon.register()
    results = []
    for label, case in CASES:
        try:
            with tempfile.TemporaryDirectory() as folder:
                case(Path(folder))
            results.append("OK   %s" % label)
        except Exception as error:
            traceback.print_exc()
            results.append("BAD  %s: %s" % (label, error))
    print("\n".join(results), flush=True)
    if any(line.startswith("BAD") for line in results):
        raise SystemExit(1)
    print("TEST_CONES_USER_OBJECTS PASSED")


if __name__ == "__main__":
    main()
