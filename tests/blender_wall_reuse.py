"""Blender test: walls follow the scene's root and a second detection keeps the user's changes.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_wall_reuse.py
"""

import math
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import wall_objects  # noqa: E402
from blender_jeden_kolor import _make_room  # noqa: E402


def rectangle(kind, center, normal, along, width, height):
    center, normal, along = (np.array(v, dtype=np.float64) for v in (center, normal, along))
    other = np.cross(normal, along)
    corners = np.array([center + a * along * width / 2 + b * other * height / 2
                        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return {"kind": kind, "normal": normal, "corners": corners}


FLOOR = rectangle("floor", (2, 2.5, 0), (0, 0, 1), (1, 0, 0), 4, 5)
WEST = rectangle("wall", (0, 2.5, 1.25), (1, 0, 0), (0, 1, 0), 5, 2.5)
EAST = rectangle("wall", (4, 2.5, 1.25), (-1, 0, 0), (0, 1, 0), 5, 2.5)
SOUTH = rectangle("wall", (2, 0, 1.25), (0, 1, 0), (1, 0, 0), 4, 2.5)


def turned(surface, matrix):
    rotation = np.array(matrix.to_3x3())
    return dict(surface, normal=rotation @ surface["normal"],
                corners=surface["corners"] @ rotation.T + np.array(matrix.translation))


def update():
    bpy.context.view_layer.update()


def check_fits(ob, surface):
    """World corners and the face normal of the object are those of the surface."""
    update()
    world = np.array([ob.matrix_world @ v.co for v in ob.data.vertices])
    gaps = np.linalg.norm(world[:, None] - surface["corners"][None], axis=2)
    assert gaps.min(axis=0).max() < 1e-4 and gaps.min(axis=1).max() < 1e-4, f"{ob.name}: corners {world}"
    normal = np.array(ob.matrix_world.to_3x3().inverted().transposed() @ ob.data.polygons[0].normal)
    assert normal @ surface["normal"] > 0.0, f"{ob.name}: normal turned over"


def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    root = bpy.data.objects.new("Korzen", None)
    scene.collection.objects.link(root)
    root.location = (1.0, 2.0, 0.5)
    root.rotation_euler = (0.1, 0.2, 0.3)
    root.scale = (2.0, 2.0, 2.0)
    scene.autotrack_pc.root_object = root
    update()
    return scene, root


def test_walls_follow_root():
    scene, root = fresh()
    surfaces = [FLOOR, WEST, EAST]
    created = wall_objects.create_objects(scene, surfaces)
    for ob, surface in zip(created, surfaces):
        assert ob.parent == root, f"{ob.name} has no parent"
        check_fits(ob, surface)
    turn = Matrix.Translation((3, 0, 1)) @ Matrix.Rotation(math.radians(70), 4, 'Z')
    root.matrix_world = turn @ root.matrix_world
    moved = [turned(surface, turn) for surface in surfaces]
    for ob, surface in zip(created, moved):
        check_fits(ob, surface)
    picture = bpy.data.objects.new("Obraz", None)
    scene.collection.objects.link(picture)
    picture.parent = created[1]
    picture.location = (0.0, 1.0, 0.3)
    update()
    place = picture.matrix_world.copy()
    again = wall_objects.create_objects(scene, moved)
    assert again == created, "walls turned with the root were not found again"
    for ob, surface in zip(again, moved):
        check_fits(ob, surface)
    assert np.allclose(picture.matrix_world, place, atol=1e-4), "a child of the wall moved"


def test_old_walls_without_parent():
    scene, root = fresh()
    scene.autotrack_pc.root_object = None
    created = wall_objects.create_objects(scene, [FLOOR, WEST])
    assert all(ob.parent is None for ob in created)
    scene.autotrack_pc.root_object = root
    assert wall_objects.create_objects(scene, [FLOOR, WEST]) == created
    assert all(ob.parent == root for ob in created)
    check_fits(created[1], WEST)
    created[1].scale.x *= -1.0  # mirrored by the user
    update()
    west = dict(WEST, normal=-WEST["normal"]) if wall_objects._plane(created[1])[0][0] < 0 else WEST
    assert wall_objects.create_objects(scene, [FLOOR, west])[1] == created[1]
    check_fits(created[1], west)


def test_user_changes_stay():
    scene, _root = fresh()
    floor, west, east, south = wall_objects.create_objects(scene, [FLOOR, WEST, EAST, SOUTH])
    brick = bpy.data.materials.new("Cegla")
    east.data.materials.clear()
    east.data.materials.append(brick)
    east.is_shadow_catcher = False
    east.modifiers.new("Grubosc", 'SOLIDIFY')
    lamp = bpy.data.objects.new("Lampa", None)
    scene.collection.objects.link(lamp)
    lamp.parent = east
    shelf = bpy.data.objects.new("Polka", None)
    scene.collection.objects.link(shelf)
    shelf.parent = west
    update()
    shelf_place = shelf.matrix_world.copy()
    east_name = east.name

    # The west wall is gone, so the east one is now the first; it also moved a little and grew.
    grown = rectangle("wall", (4.1, 2.4, 1.3), (-1, 0, 0), (0, 1, 0), 5.4, 2.6)
    north = rectangle("wall", (2, 5, 1.25), (0, -1, 0), (1, 0, 0), 4, 2.5)
    west_name = west.name
    result = wall_objects.create_objects(scene, [FLOOR, grown, SOUTH, north])
    assert result[:3] == [floor, east, south], "objects not reused"
    assert east.name == east_name and list(east.data.materials) == [brick]
    assert not east.is_shadow_catcher and [m.name for m in east.modifiers] == ["Grubosc"]
    assert lamp.parent == east
    check_fits(east, grown)
    check_fits(result[3], north)
    assert result[3].name == west_name, "the freed number should be used again"
    assert len([ob for ob in scene.objects if ob.type == 'MESH']) == 4
    assert np.allclose(shelf.matrix_world, shelf_place, atol=1e-4), "child of a removed wall moved"
    assert not [mesh.name for mesh in bpy.data.meshes if mesh.users == 0]


def test_hidden_collection():
    for hide_parent in (False, True):
        scene, root = fresh()
        outer = bpy.data.collections.new("Zewnetrzna")
        inner = bpy.data.collections.new("Wewnetrzna")
        scene.collection.children.link(outer)
        outer.children.link(inner)
        mesh = bpy.data.objects.new("Siatka", bpy.data.meshes.new("Siatka"))
        inner.objects.link(mesh)
        mesh.parent = root
        mesh.location = (1.0, 0.0, 0.0)
        update()
        (outer if hide_parent else inner).hide_viewport = True
        update()
        root.location.x += 5.0
        update()
        expected = root.matrix_world @ mesh.matrix_basis
        assert np.allclose(wall_objects._world_matrix(mesh), expected, atol=1e-5), "position of a hidden mesh is stale"


def test_linked_collection():
    scene, _root = fresh()
    wall_objects.create_objects(scene, [FLOOR, WEST])
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "inny.blend")
        bpy.data.libraries.write(path, {bpy.data.collections["Sciany"]})
        scene, _root = fresh()
        with bpy.data.libraries.load(path, link=True) as (_source, target):
            target.collections = ["Sciany"]
        linked = target.collections[0]
        scene.collection.children.link(linked)
        update()
        theirs = set(linked.objects)
        created = wall_objects.create_objects(scene, [FLOOR, WEST])
        again = wall_objects.create_objects(scene, [FLOOR, WEST])
        assert again == created and not theirs & set(created)
        assert all(ob.library is None for ob in created)
        assert set(linked.objects) == theirs and len(theirs) == 2


def test_hidden_walls_leave_depth_mesh():
    scene, _root = fresh()
    settings = scene.autotrack_pc
    settings.depth_object = _make_room(scene)
    created, _ = wall_objects.detect_in_scene(scene)
    assert created and not settings.depth_show
    layer = bpy.context.view_layer.layer_collection.children["Sciany"]
    for owner, name in ((layer, "exclude"), (layer, "hide_viewport"), (layer.collection, "hide_viewport")):
        settings.depth_show = True
        setattr(owner, name, True)
        created, message = wall_objects.detect_in_scene(scene)
        assert created and settings.depth_show, f"{name}: nothing left on the screen"
        assert "ukryte" in message
        setattr(owner, name, False)
    created, message = wall_objects.detect_in_scene(scene)
    assert not settings.depth_show and "ukryte" not in message


def test_edit_mode():
    scene, _root = fresh()
    scene.autotrack_pc.depth_object = _make_room(scene)
    created, _ = wall_objects.detect_in_scene(scene)
    bpy.context.view_layer.objects.active = created[1]
    bpy.ops.object.mode_set(mode='EDIT')
    result, message = wall_objects.detect_in_scene(scene)
    assert result == [] and "trybie edycji" in message
    bpy.ops.object.mode_set(mode='OBJECT')
    assert wall_objects.detect_in_scene(scene)[0] == created


if __name__ == "__main__":
    addon.register()
    failed = False
    for name, test in [item for item in globals().items() if item[0].startswith("test_")]:
        try:
            test()
            print("OK", name)
        except Exception:
            traceback.print_exc()
            print("ZLE", name)
            failed = True
    if failed:
        sys.exit(1)
    print("WALL_REUSE PASSED")
