"""Blender test: the depth mesh turns the whole scene upright, or leaves it alone.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_upright.py
"""

import math
import sys
import types
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autotrack_pointcloud import depth, wall_objects  # noqa: E402


def grid(origin, u, v, turn):
    origin, u, v = (np.array(c, dtype=float) for c in (origin, u, v))
    a, b = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 60), indexing="ij")
    points = (origin + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v) @ np.array(turn).T
    return points, [(i * 60 + j, i * 60 + j + 60, i * 60 + j + 61, i * 60 + j + 1)
                    for i in range(59) for j in range(59)]


def make_scene(tilt_deg, bend_deg=0.0):
    """A room under a root that is moved, turned and scaled; `bend_deg` leans one wall and the floor apart."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    verts, faces = [], []
    sides = [((0, 0, 0), (4, 0, 0), (0, 5, 0)), ((0, 0, 0), (0, 5, 0), (0, 0, 2.5)), ((4, 0, 0), (0, 0, 2.5), (0, 5, 0)),
             ((0, 0, 0), (0, 0, 2.5), (4, 0, 0))]
    for k, side in enumerate(sides):
        points, quads = grid(*side, Matrix.Rotation(math.radians(bend_deg if k == 3 else 0.0), 3, 'X'))
        faces += [tuple(i + 3600 * k for i in quad) for quad in quads]
        verts.append(points)
    mesh = bpy.data.meshes.new("depth")
    mesh.from_pydata(np.concatenate(verts).tolist(), [], faces)
    root = bpy.data.objects.new("root", None)
    ob = bpy.data.objects.new("depth", mesh)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    for o in (root, ob, camera):
        scene.collection.objects.link(o)
    ob.parent = camera.parent = root
    camera.location = (2.0, 4.0, 1.5)
    camera.rotation_euler = (1.4, 0.1, 0.2)
    root.matrix_world = Matrix.LocRotScale(Vector((1.0, 2.0, 0.5)), None, Vector((2.0, 2.0, 2.0))) @ \
        Matrix.Rotation(math.radians(tilt_deg), 4, Vector((0.8, 0.6, 0.0))) @ Matrix.Rotation(0.7, 4, 'Z')
    bpy.context.view_layer.update()
    return scene, types.SimpleNamespace(root_object=root, depth_object=ob, camera_object=camera, path_object=None)


def lean(ob):
    """Largest angle (degrees) of the found surfaces from vertical or horizontal."""
    found = wall_objects.surfaces_from_object(ob)
    assert len(found) == 4, [s["kind"] for s in found]
    return max(math.degrees(math.asin(min(1.0, abs(s["fitted"][2])))) if s["kind"] == "wall" else
               math.degrees(math.acos(min(1.0, abs(s["fitted"][2])))) for s in found)


def relative(s):
    return np.array(s.depth_object.matrix_world.inverted() @ s.camera_object.matrix_world)


def test_tilted_scene_is_turned():
    scene, s = make_scene(6.0)
    view, floor = relative(s), s.depth_object.matrix_world @ Vector((2.0, 2.5, 0.0))
    assert lean(s.depth_object) > 3.0
    turn = depth.refine_upright(scene, s)
    assert abs(turn - 6.0) < 0.3, turn
    assert lean(s.depth_object) < 0.3, lean(s.depth_object)
    assert np.allclose(relative(s), view, atol=1e-4), "the camera moved against the mesh"
    assert (s.depth_object.matrix_world @ Vector((2.0, 2.5, 0.0)) - floor).length < 0.05, "the floor moved"
    assert abs(s.root_object.matrix_world.to_scale().x - 2.0) < 1e-4
    assert depth.refine_upright(scene, s) == 0.0


def test_scene_stays():
    for tilt_deg, bend_deg in ((0.3, 0.0), (3.0, 11.0)):  # nearly upright; a bent mesh
        scene, s = make_scene(tilt_deg, bend_deg)
        before = np.array(s.root_object.matrix_world)
        assert depth.refine_upright(scene, s) == 0.0, (tilt_deg, bend_deg)
        assert np.array_equal(np.array(s.root_object.matrix_world), before)


test_tilted_scene_is_turned()
test_scene_stays()
print("UPRIGHT PASSED")
