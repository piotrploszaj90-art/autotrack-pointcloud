"""Blender test: a warped depth mesh is stood upright by the way the camera was held.

Dark footage gives a mesh whose surfaces do not agree on one vertical, so they cannot correct the
scene. A phone carried level while it pans shows the vertical on its own.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_upright_camera.py
"""

import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "src", ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import blender_upright as room  # noqa: E402  (runs its own checks first)
from autotrack_pointcloud import depth, scene_setup  # noqa: E402

BEND = 11.0   # degrees: one wall leans this much, so the surfaces do not agree
FRAMES = 80


def add_camera_path(scene, s, sweep, off=0.0, seed=3):
    """Camera path as a solve leaves it; `off` tilts the whole path against the room."""
    rng = np.random.default_rng(seed)
    yaw = np.radians(np.linspace(20.0, 20.0 + sweep, FRAMES))
    pitch, roll = np.radians(-20.0 + rng.normal(0, 3, FRAMES)), np.radians(rng.normal(0, 1.5, FRAMES))
    forward = np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], 1)
    side = np.stack([np.sin(yaw), -np.cos(yaw), np.zeros(FRAMES)], 1)
    up = np.cos(roll)[:, None] * np.cross(side, forward) + np.sin(roll)[:, None] * side
    place = np.stack([np.linspace(1.5, 2.5, FRAMES), np.full(FRAMES, 2.5), np.full(FRAMES, 1.5)], 1)
    turn = np.array(Matrix.Rotation(math.radians(off), 3, 'X'))
    mesh = bpy.data.meshes.new("path")
    mesh.from_pydata((place @ turn.T).tolist(), [], [])
    for name, vectors in ((scene_setup.PATH_UP_ATTR, up), (scene_setup.PATH_FORWARD_ATTR, forward)):
        mesh.attributes.new(name, 'FLOAT_VECTOR', 'POINT').data.foreach_set("vector", (vectors @ turn.T).ravel())
    ob = bpy.data.objects.new("path", mesh)
    scene.collection.objects.link(ob)
    ob.parent = s.root_object
    s.path_object = ob
    bpy.context.view_layer.update()


def room_lean(s):
    """Angle (degrees) between the true vertical of the room and the vertical of the scene."""
    up = (s.depth_object.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
    return math.degrees(math.acos(min(1.0, up.z)))


def test_warped_mesh_follows_the_camera():
    for tilt in (10.0, 14.0, 18.0):
        scene, s = room.make_scene(tilt, BEND)
        add_camera_path(scene, s, 100.0)
        view, size = room.relative(s), s.root_object.matrix_world.to_scale().x
        turn = depth.refine_upright(scene, s)
        assert room_lean(s) < 2.0, (tilt, turn, room_lean(s))
        assert abs(turn - tilt) < 2.0, (tilt, turn)
        assert np.allclose(room.relative(s), view, atol=1e-4), "the camera moved against the mesh"
        assert abs(s.root_object.matrix_world.to_scale().x - size) < 1e-4
        assert depth.refine_upright(scene, s) == 0.0, "the second run has nothing left to do"


def stays(tilt, sweep, off, why):
    scene, s = room.make_scene(tilt, BEND)
    if sweep is not None:
        add_camera_path(scene, s, sweep, off)
    before = np.array(s.root_object.matrix_world)
    turn = depth.refine_upright(scene, s)
    assert turn == 0.0 and np.array_equal(np.array(s.root_object.matrix_world), before), (why, turn)


def test_scene_stays_when_the_camera_proves_nothing():
    stays(14.0, None, 0.0, "no camera path")
    stays(14.0, 8.0, 0.0, "the camera hardly turned, its vertical is a guess")
    stays(0.0, 100.0, 14.0, "the mesh stands better the way it is")
    stays(4.0, 100.0, 0.0, "a small difference is within the error of both")


def test_agreeing_surfaces_win_over_the_camera():
    scene, s = room.make_scene(6.0)
    add_camera_path(scene, s, 100.0, off=14.0)
    turn = depth.refine_upright(scene, s)
    assert abs(turn - 6.0) < 0.3 and room_lean(s) < 0.3, (turn, room_lean(s))


failed = []
for test in (test_warped_mesh_follows_the_camera, test_scene_stays_when_the_camera_proves_nothing,
             test_agreeing_surfaces_win_over_the_camera):
    try:
        test()
        print("ok  ", test.__name__)
    except AssertionError as error:
        failed.append(test.__name__)
        print("FAIL", test.__name__, error)
assert not failed, failed
print("UPRIGHT CAMERA PASSED")
