"""Blender test for wall_objects: surfaces_from_object and create_objects.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_wall_objects.py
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

from autotrack_pointcloud import wall_objects  # noqa: E402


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


def _make_room_object(scene):
    """One mesh with floor + 4 walls, ~5000 vertices each, with world transform."""
    surfaces = [
        # floor, 4 x 5
        ([0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0),
        # wall x=0, normal +x
        ([0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5),
        # wall x=4, normal -x
        ([4, 0, 0], [0, 0, 1], [0, 1, 0], 2.5, 5.0),
        # wall y=0, normal +y
        ([0, 0, 0], [0, 0, 1], [1, 0, 0], 2.5, 4.0),
        # wall y=5, normal -y
        ([0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5),
    ]
    all_pts = []
    all_faces = []
    offset = 0
    for origin, u, v, su, sv in surfaces:
        pts, faces = _grid(origin, u, v, su, sv, 71, 71)  # 5041 vertices
        all_pts.append(pts)
        all_faces.extend(tuple(idx + offset for idx in face) for face in faces)
        offset += pts.shape[0]
    verts = np.concatenate(all_pts, axis=0)
    mesh = bpy.data.meshes.new("Pokoj")
    mesh.from_pydata([tuple(float(c) for c in p) for p in verts], [], all_faces)
    mesh.update()
    ob = bpy.data.objects.new("Pokoj", mesh)
    scene.collection.objects.link(ob)
    ob.location = (1.5, -2.0, 0.0)
    ob.rotation_euler = (0.0, 0.0, math.radians(30.0))
    ob.scale = (2.0, 2.0, 2.0)
    bpy.context.view_layer.update()
    return ob, surfaces


def _local_plane_info(origin, u, v):
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    normal = np.cross(u, v)
    return np.asarray(origin, dtype=np.float64), _normalize(normal)


def _world_plane(ob, origin, normal):
    m = np.array(ob.matrix_world, dtype=np.float64)
    m3 = m[:3, :3]
    o = m3 @ origin + m[:3, 3]
    n = _normalize(np.linalg.inv(m3).T @ normal)
    d = -float(np.dot(n, o))
    return o, n, d


def _angle(a, b):
    a = _normalize(a)
    b = _normalize(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def _surface_inliers(ob):
    me = ob.data
    count = len(me.vertices)
    co = np.empty(count * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(count, 3).astype(np.float64)
    m = np.array(ob.matrix_world, dtype=np.float64)
    world = co @ m[:3, :3].T + m[:3, 3]
    vn = np.empty(count * 3, dtype=np.float32)
    me.vertex_normals.foreach_get("vector", vn)
    vn = vn.reshape(count, 3).astype(np.float64)
    return world, vn


def run():
    scene = bpy.context.scene
    for ob in list(scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)

    # User object "Sciana_1" without tag.
    user_mesh = bpy.data.meshes.new("MeshUzytkownika")
    user_verts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    user_mesh.from_pydata(user_verts, [], [(0, 1, 2, 3)])
    user_mesh.update()
    user_ob = bpy.data.objects.new("Sciana_1", user_mesh)
    scene.collection.objects.link(user_ob)

    # Another user object inserted into the "Sciany" collection.
    user_coll = bpy.data.collections.get("Sciany")
    if user_coll is None:
        user_coll = bpy.data.collections.new("Sciany")
        scene.collection.children.link(user_coll)
    user_mesh2 = bpy.data.meshes.new("MeshUzytkownika2")
    user_verts2 = [(0, 0, 5), (1, 0, 5), (1, 1, 5), (0, 1, 5)]
    user_mesh2.from_pydata(user_verts2, [], [(0, 1, 2, 3)])
    user_mesh2.update()
    user_ob2 = bpy.data.objects.new("Użytkownik", user_mesh2)
    user_ob2.location = (7.0, 8.0, 9.0)
    user_coll.objects.link(user_ob2)
    bpy.context.view_layer.update()

    # Room object with floor + 4 walls.
    room_ob, _ = _make_room_object(scene)
    if len(room_ob.data.vertices) < 25000:
        raise AssertionError("room mesh not dense enough")

    found = wall_objects.surfaces_from_object(room_ob)
    kinds = [s["kind"] for s in found]
    if kinds.count("floor") != 1 or kinds.count("wall") != 4:
        raise AssertionError(f"unexpected kinds: {kinds}")

    created = wall_objects.create_objects(scene, found)
    if len(created) != 5:
        raise AssertionError(f"expected 5 created, got {len(created)}")

    # Check user objects intact.
    if bpy.data.objects.get("Sciana_1") is not user_ob:
        raise AssertionError("user Sciana_1 changed")
    if user_ob.data is not user_mesh:
        raise AssertionError("user Sciana_1 mesh changed")
    if user_ob.name not in [o.name for o in scene.collection.objects]:
        raise AssertionError("Sciana_1 removed from scene collection")
    if bpy.data.objects.get("Użytkownik") is not user_ob2:
        raise AssertionError("user Użytkownik changed")
    if user_ob2.data is not user_mesh2:
        raise AssertionError("user Użytkownik mesh changed")
    if user_ob2.name not in [o.name for o in user_coll.objects]:
        raise AssertionError("Użytkownik not in Sciany collection")

    # Point 3: two scenes in one file.
    scene2 = bpy.data.scenes.new("Scene2")
    coll2 = bpy.data.collections.new("Sciany")
    scene2.collection.children.link(coll2)
    room2_ob, _ = _make_room_object(scene2)
    if len(room2_ob.data.vertices) < 25000:
        raise AssertionError("second room mesh not dense enough")
    found2 = wall_objects.surfaces_from_object(room2_ob)
    if len(found2) != 5:
        raise AssertionError(f"second scene found {len(found2)} surfaces, expected 5")
    created2 = wall_objects.create_objects(scene2, found2)
    if len(created2) != 5:
        raise AssertionError(f"second scene created {len(created2)} objects, expected 5")
    first_names = [ob.name for ob in scene.objects if isinstance(ob.get("autotrack_surface"), str)]
    if len(first_names) != 5:
        raise AssertionError(f"first scene has {len(first_names)} tagged objects, expected 5")

    # Duplicate a created object and check it survives a second detection.
    duplicate = created[1].copy()
    duplicate.data = created[1].data.copy()
    scene.collection.objects.link(duplicate)
    bpy.context.view_layer.update()
    dup_name = duplicate.name
    dup_tag = duplicate.get("autotrack_surface")
    dup_mesh = duplicate.data

    def check_duplicate_intact():
        if duplicate.name not in scene.objects:
            raise AssertionError("duplicate removed")
        if duplicate.get("autotrack_surface") != dup_tag:
            raise AssertionError("duplicate tag changed")
        if duplicate.data is not dup_mesh:
            raise AssertionError("duplicate mesh changed")

    created2 = wall_objects.create_objects(scene, found)
    if len(created2) != 5:
        raise AssertionError(f"second detection created {len(created2)} objects, duplicates left")
    check_duplicate_intact()

    print("WALL_OBJECTS_SAFETY PASSED")

if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
