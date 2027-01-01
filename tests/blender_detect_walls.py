"""Blender test for the autotrack.detect_walls operator and its panel settings.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_detect_walls.py
"""

import math
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import wall_objects  # noqa: E402
from autotrack_pointcloud.utils import RunState  # noqa: E402


def _normalize(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _grid(origin, u, v, size_u, size_v, nu, nv):
    origin = np.asarray(origin, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    a = np.linspace(0.0, size_u, nu)
    b = np.linspace(0.0, size_v, nv)
    aa, bb = np.meshgrid(a, b, indexing="ij")
    pts = (
        origin[None, :]
        + aa.reshape(-1, 1) * u[None, :]
        + bb.reshape(-1, 1) * v[None, :]
    )
    faces = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            k = i * nv + j
            faces.append((k, k + nv, k + nv + 1, k + 1))
    return pts, faces


def _mesh_object(scene, name, surfaces, transform=None):
    all_pts = []
    all_faces = []
    offset = 0
    for origin, u, v, su, sv, nu, nv in surfaces:
        pts, faces = _grid(origin, u, v, su, sv, nu, nv)
        all_pts.append(pts)
        all_faces.extend(tuple(idx + offset for idx in face) for face in faces)
        offset += pts.shape[0]
    verts = np.concatenate(all_pts, axis=0)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(float(c) for c in p) for p in verts], [], all_faces)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(ob)
    if transform is not None:
        loc, rot_z_deg, scale = transform
        ob.location = loc
        ob.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
        ob.scale = scale if isinstance(scale, tuple) else (scale, scale, scale)
    bpy.context.view_layer.update()
    return ob


def _make_room(scene):
    surfaces = [
        ([0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, 71, 71),
        ([0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, 71, 71),
        ([4, 0, 0], [0, 0, 1], [0, 1, 0], 2.5, 5.0, 71, 71),
        ([0, 0, 0], [0, 0, 1], [1, 0, 0], 2.5, 4.0, 71, 71),
        ([0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, 71, 71),
    ]
    return _mesh_object(
        scene, "Pokoj", surfaces, transform=((1.5, -2.0, 0.0), 30.0, 2.0)
    ), surfaces


def _world_plane(ob, origin, u, v):
    m = np.array(ob.matrix_world, dtype=np.float64)
    m3 = m[:3, :3]
    origin = np.asarray(origin, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    normal = _normalize(np.cross(u, v))
    point = m3 @ origin + m[:3, 3]
    wnormal = _normalize(np.linalg.inv(m3).T @ normal)
    wd = -float(np.dot(wnormal, point))
    return wnormal, wd


def _object_plane(ob):
    me = ob.data
    count = len(me.vertices)
    co = np.empty(count * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(count, 3).astype(np.float64)
    m = np.array(ob.matrix_world, dtype=np.float64)
    world = co @ m[:3, :3].T + m[:3, 3]
    normal = np.array(me.polygons[0].normal, dtype=np.float64)
    normal = _normalize(m[:3, :3].T @ normal)
    d = -float(np.dot(normal, world.mean(axis=0)))
    return normal, d


def _angle(a, b):
    a = _normalize(a)
    b = _normalize(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def _is_tracked(ob):
    tag = ob.get("autotrack_surface")
    return isinstance(tag, str) and tag == ob.name


def _tracked(scene):
    return [o for o in scene.objects if _is_tracked(o)]


def run():
    scene = bpy.context.scene
    for ob in list(scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)

    addon.register()
    settings = scene.autotrack_pc
    if abs(float(settings.walls_sensitivity) - 0.5) > 1e-6:
        raise AssertionError("walls_sensitivity default should be 0.5")

    room_ob, local_surfaces = _make_room(scene)
    settings.depth_object = room_ob
    bpy.context.view_layer.update()

    result = bpy.ops.autotrack.detect_walls()
    if result != {'FINISHED'}:
        raise AssertionError(f"operator should finish, got {result}")
    coll = bpy.data.collections.get("Walls")
    if coll is None or coll.get("autotrack_surface") is not True:
        raise AssertionError("collection Walls missing or not tagged")
    found = _tracked(scene)
    if len(found) != 5:
        raise AssertionError(f"expected 5 surface objects (floor + 4 walls), got {len(found)}")
    floors = [o for o in found if o.name == "Floor"]
    walls_found = [o for o in found if o.name.startswith("Wall_")]
    if len(floors) != 1 or len(walls_found) != 4:
        raise AssertionError(f"unexpected objects: {[o.name for o in found]}")
    for ob in found:
        if ob.name not in coll.objects:
            raise AssertionError(f"{ob.name} not in Walls collection")
        me = ob.data
        if len(me.vertices) != 4 or len(me.polygons) != 1:
            raise AssertionError(f"{ob.name}: mesh should have 4 verts and 1 face")
        if ob.get("autotrack_surface") != ob.name:
            raise AssertionError(f"{ob.name}: tag is not the object name")

    # Floor at world z = 0 pointing up; walls at the transformed room planes.
    f_normal, f_d = _object_plane(floors[0])
    if float(f_normal[2]) < 0.999 or abs(f_d) > 0.05:
        raise AssertionError(f"floor in wrong place: n={f_normal}, d={f_d}")
    expected = [
        _world_plane(room_ob, s[0], s[1], s[2])
        for s in local_surfaces[1:]
    ]
    used = set()
    for ob in walls_found:
        normal, d = _object_plane(ob)
        matched = False
        for i, (en, ed) in enumerate(expected):
            if i in used:
                continue
            if _angle(normal, en) <= 2.0 and abs(abs(d) - abs(ed)) <= 0.05:
                used.add(i)
                matched = True
                break
        if not matched:
            raise AssertionError(f"{ob.name} in wrong place: n={normal}, d={d}")

    # Second run must not duplicate objects or leave orphan meshes.
    result = bpy.ops.autotrack.detect_walls()
    if result != {'FINISHED'}:
        raise AssertionError(f"second run should finish, got {result}")
    if len(_tracked(scene)) != 5:
        raise AssertionError(f"second run duplicated objects: {[o.name for o in _tracked(scene)]}")
    if len(scene.objects) != 6:
        raise AssertionError(f"expected 6 scene objects (room + 5), got {len(scene.objects)}")
    if any(mesh.users == 0 for mesh in bpy.data.meshes):
        raise AssertionError("orphan meshes after second run")
    if len(bpy.data.meshes) != 6:
        raise AssertionError(f"expected 6 meshes, got {len(bpy.data.meshes)}")
    before = list(_tracked(scene))

    # Operator poll is off while a job is running.
    RunState.running = True
    try:
        if bpy.types.AUTOTRACK_OT_detect_walls.poll(bpy.context):
            raise AssertionError("operator poll should be False while RunState.running")
        if bpy.ops.autotrack.detect_walls.poll():
            raise AssertionError("operator should be disabled while RunState.running")
    finally:
        RunState.running = False
    if not bpy.types.AUTOTRACK_OT_detect_walls.poll(bpy.context):
        raise AssertionError("operator poll should be True when idle")

    # No depth object: CANCELLED and old walls stay untouched.
    settings.depth_object = None
    bpy.context.view_layer.update()
    result = bpy.ops.autotrack.detect_walls()
    if result != {'CANCELLED'}:
        raise AssertionError(f"no depth object should cancel, got {result}")
    after = _tracked(scene)
    if [o.name for o in after] != [o.name for o in before]:
        raise AssertionError("walls changed when depth object is missing")
    if any(a is not b for a, b in zip(after, before)):
        raise AssertionError("walls were replaced when depth object is missing")

    # Mesh without walls (a 45 degree slope): CANCELLED, old walls stay untouched.
    slope_ob = _mesh_object(
        scene,
        "Zbocze",
        [([10, 0, 0], [1, 0, 1], [0, 1, 0], 3.0, 3.0, 50, 50)],
    )
    if wall_objects.surfaces_from_object(slope_ob) != []:
        raise AssertionError("slope test mesh should have no surfaces")
    settings.depth_object = slope_ob
    bpy.context.view_layer.update()
    result = bpy.ops.autotrack.detect_walls()
    if result != {'CANCELLED'}:
        raise AssertionError(f"wall-less mesh should cancel, got {result}")
    after = _tracked(scene)
    if len(after) != 5 or any(a is not b for a, b in zip(after, before)):
        raise AssertionError("walls changed when nothing was found")
    if any(mesh.users == 0 for mesh in bpy.data.meshes):
        raise AssertionError("orphan meshes after cancelled runs")

    # A false wall between the moving camera and the room is not created; without a camera it is.
    settings.depth_object = room_ob
    cam = bpy.data.objects.new("Kamera", bpy.data.cameras.new("Kamera"))
    scene.collection.objects.link(cam)
    cam.parent = room_ob
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)  # looks along the room's +Y
    scene.frame_start, scene.frame_end = 1, 40
    for frame, x in ((1, 1.0), (40, 3.0)):
        cam.location = (x, 0.5, 1.5)
        cam.keyframe_insert("location", frame=frame)
    scene.frame_set(7)
    m = np.array(room_ob.matrix_world, dtype=np.float64)
    corners = np.array([(0, 1.5, 0), (4, 1.5, 0), (4, 1.5, 2.5), (0, 1.5, 2.5)]) @ m[:3, :3].T + m[:3, 3]
    normal = _normalize(np.cross(corners[1] - corners[0], corners[3] - corners[0]))
    false = {"kind": "wall", "normal": normal, "d": -float(normal @ corners[0]), "corners": corners,
             "share": 0.01, "fitted": normal}
    original_tidy = wall_objects.room_shape.tidy_room
    wall_objects.room_shape.tidy_room = lambda surfaces: original_tidy(surfaces) + [false]
    try:
        for camera, expected in ((None, 6), (cam, 5)):
            settings.camera_object = camera
            created, _message = wall_objects.detect_in_scene(scene)
            if len(created) != expected or len(_tracked(scene)) != expected:
                raise AssertionError(f"camera {camera}: expected {expected} surfaces, got {len(created)}")
    finally:
        wall_objects.room_shape.tidy_room = original_tidy
    if scene.frame_current != 7:
        raise AssertionError("wall detection moved the current frame")
    settings.camera_object = None
    bpy.data.objects.remove(cam, do_unlink=True)

    # Unregistering and registering the add-on again must work.
    addon.unregister()
    if hasattr(bpy.types.Scene, "autotrack_pc"):
        raise AssertionError("autotrack_pc still registered after unregister")
    addon.register()
    settings = scene.autotrack_pc
    if abs(float(settings.walls_sensitivity) - 0.5) > 1e-6:
        raise AssertionError("walls_sensitivity default missing after re-register")
    settings.depth_object = room_ob
    bpy.context.view_layer.update()
    result = bpy.ops.autotrack.detect_walls()
    if result != {'FINISHED'}:
        raise AssertionError(f"operator after re-register should finish, got {result}")
    if len(_tracked(scene)) != 5:
        raise AssertionError("expected 5 surface objects after re-register")

    print("DETECT_WALLS PASSED")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
