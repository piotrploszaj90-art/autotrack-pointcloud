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


def check_normal_matrix():
    """Normals of a turned, unevenly scaled object: the inverse transpose of its matrix."""
    m = np.random.default_rng(1).normal(size=(4, 4))
    if not np.allclose(wall_objects._inverse_transpose_3x3(m), np.linalg.inv(m[:3, :3]).T):
        raise AssertionError("wrong matrix for the normals")


def run():
    check_normal_matrix()
    scene = bpy.context.scene
    for ob in list(scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)

    # Existing collection "Sciany" with a user object named "Sciana_1".
    user_mesh = bpy.data.meshes.new("MeshUzytkownika")
    user_verts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    user_mesh.from_pydata(user_verts, [], [(0, 1, 2, 3)])
    user_mesh.update()
    user_coll = bpy.data.collections.new("Sciany")
    scene.collection.children.link(user_coll)
    user_ob = bpy.data.objects.new("Sciana_1", user_mesh)
    user_ob.location = (7.0, 8.0, 9.0)
    user_coll.objects.link(user_ob)
    bpy.context.view_layer.update()

    room_ob, local_surfaces = _make_room_object(scene)
    if len(room_ob.data.vertices) < 25000:
        raise AssertionError("room mesh not dense enough")

    found = wall_objects.surfaces_from_object(room_ob)
    kinds = [s["kind"] for s in found]
    if kinds.count("floor") != 1:
        raise AssertionError(f"expected 1 floor, got {kinds}")
    if kinds.count("ceiling") != 0:
        raise AssertionError(f"unexpected ceiling: {kinds}")
    if kinds.count("wall") != 4:
        raise AssertionError(f"expected 4 walls, got {kinds}")

    # Check world positions against transformed local planes.
    expected = [
        _world_plane(room_ob, *_local_plane_info(s[0], s[1], s[2]))
        for s in local_surfaces
    ]
    expected = [(o, n, d) for o, n, d in expected]
    used = set()
    for surf in found:
        ok = False
        for i, (o, n, d) in enumerate(expected):
            if i in used:
                continue
            if _angle(surf["normal"], n) <= 2.0:
                dist = abs(float(np.dot(surf["normal"], o)) + surf["d"])
                if dist <= 0.05:
                    ok = True
                    used.add(i)
                    break
        if not ok:
            raise AssertionError(f"surface out of place: {surf['kind']} {surf}")

    # Floor is at world z = 0 and points up.
    floor = [s for s in found if s["kind"] == "floor"][0]
    if abs(float(floor["normal"][2]) - 1.0) > 1e-6:
        raise AssertionError("floor normal not up")
    if abs(floor["d"]) > 0.05:
        raise AssertionError(f"floor not at z=0: d={floor['d']}")

    created = wall_objects.create_objects(scene, found)
    bpy.context.view_layer.update()
    if len(created) != 5:
        raise AssertionError(f"expected 5 created objects, got {len(created)}")
    coll = bpy.data.collections.get("Sciany")
    if coll is None or coll.get("autotrack_surface") is not True:
        raise AssertionError("collection Sciany missing or not tagged")
    if created[0].name != "Podloga":
        raise AssertionError(f"first object should be Podloga, got {created[0].name}")
    for ob, surf in zip(created, found):
        if ob.get("autotrack_surface") != ob.name:
            raise AssertionError(f"object {ob.name} tag is not its name")
        if ob.name not in coll.objects:
            raise AssertionError(f"object {ob.name} not in Sciany collection")
        me = ob.data
        if len(me.vertices) != 4 or len(me.polygons) != 1:
            raise AssertionError(f"{ob.name}: mesh should have 4 verts and 1 face")
        corners = np.asarray(surf["corners"], dtype=np.float64)
        center = corners.mean(axis=0)
        if np.linalg.norm(np.array(ob.location, dtype=np.float64) - center) > 1e-4:
            raise AssertionError(f"{ob.name}: origin not at rectangle center")
        poly_normal = np.array(me.polygons[0].normal, dtype=np.float64)
        if float(np.dot(poly_normal, surf["normal"])) < 0.999:
            raise AssertionError(f"{ob.name}: mesh normal not along surface normal")
        world, vn = _surface_inliers(ob)
        if not np.all(vn @ surf["normal"] > 0.999):
            raise AssertionError(f"{ob.name}: vertex normals disagree")
        # World corners of mesh match surface corners (any starting corner / order).
        dmat = np.linalg.norm(world[:, None, :] - corners[None, :, :], axis=2)
        if float(dmat.min(axis=0).max()) > 1e-4 or float(dmat.min(axis=1).max()) > 1e-4:
            raise AssertionError(f"{ob.name}: mesh corners differ from surface corners")

    def check_user_intact():
        if user_ob.name not in scene.objects:
            raise AssertionError("user object removed")
        if bpy.data.objects.get("Sciana_1") is not user_ob:
            raise AssertionError("user object Sciana_1 renamed or replaced")
        if user_ob.data is not user_mesh:
            raise AssertionError("user mesh changed")
        if "Sciany" not in [c.name for c in user_ob.users_collection]:
            raise AssertionError("user object removed from Sciany collection")
        if abs(user_ob.location.x - 7.0) > 1e-6 or abs(user_ob.location.z - 9.0) > 1e-6:
            raise AssertionError("user object moved")
        co = np.empty(len(user_mesh.vertices) * 3, dtype=np.float32)
        user_mesh.vertices.foreach_get("co", co)
        if not np.allclose(co.reshape(-1, 3), np.array(user_verts), atol=1e-5):
            raise AssertionError("user mesh vertices changed")

    check_user_intact()

    # Shift+D copy inherits the tag but gets a new name: must survive re-detection.
    duplicate = created[1].copy()
    duplicate.data = created[1].data.copy()
    scene.collection.objects.link(duplicate)
    bpy.context.view_layer.update()
    dup_name = duplicate.name
    dup_tag = duplicate.get("autotrack_surface")
    dup_mesh = duplicate.data
    dup_loc = tuple(duplicate.location)
    if dup_name == dup_tag:
        raise AssertionError("duplicate should have a new name different from its tag")

    def check_duplicate_intact():
        if duplicate.name not in scene.objects:
            raise AssertionError("duplicated wall was removed")
        if duplicate.name != dup_name or duplicate.get("autotrack_surface") != dup_tag:
            raise AssertionError("duplicated wall changed")
        if duplicate.data is not dup_mesh:
            raise AssertionError("duplicated wall mesh changed")
        if max(abs(a - b) for a, b in zip(duplicate.location, dup_loc)) > 1e-6:
            raise AssertionError("duplicated wall moved")

    def is_tracked(ob):
        tag = ob.get("autotrack_surface")
        return isinstance(tag, str) and tag == ob.name

    # Second call: no duplicates, old meshes gone, user and duplicate untouched.
    created2 = wall_objects.create_objects(scene, found)
    bpy.context.view_layer.update()
    if len(created2) != 5:
        raise AssertionError(f"second call created {len(created2)} objects")
    marked = [o for o in scene.objects if is_tracked(o)]
    if len(marked) != 5:
        raise AssertionError(f"expected 5 tagged objects after second call, got {len(marked)}")
    if len(scene.objects) != 8:
        raise AssertionError(
            f"expected 8 scene objects (5 + user + room + duplicate), got {len(scene.objects)}"
        )
    check_user_intact()
    check_duplicate_intact()
    if any(mesh.users == 0 for mesh in bpy.data.meshes):
        raise AssertionError("orphan meshes left after second call")
    if len(bpy.data.meshes) != 8:
        raise AssertionError(f"expected 8 meshes, got {len(bpy.data.meshes)}")

    # Remove the test duplicate before the empty-call cleanup check.
    bpy.data.objects.remove(duplicate, do_unlink=True)
    if dup_mesh.users == 0:
        bpy.data.meshes.remove(dup_mesh)

    # Empty list cleans tagged objects and meshes, keeps user object.
    result = wall_objects.create_objects(scene, [])
    if result != []:
        raise AssertionError("empty surface list should return []")
    marked = [o for o in scene.objects if is_tracked(o)]
    if marked:
        raise AssertionError("tagged objects left after empty call")
    if len(scene.objects) != 2:
        raise AssertionError(
            f"expected only user object and room, got {list(scene.objects)}"
        )
    check_user_intact()
    if any(mesh.users == 0 for mesh in bpy.data.meshes):
        raise AssertionError("orphan meshes left after empty call")
    remaining = list(bpy.data.meshes)
    if len(remaining) != 2 or user_mesh not in remaining or room_ob.data not in remaining:
        raise AssertionError("expected only user and room meshes to remain")

    print("WALL_OBJECTS PASSED")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
