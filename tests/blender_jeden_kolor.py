"""Blender test for one shared wall material and depth_show off.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_jeden_kolor.py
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


def _make_room(scene):
    surfaces = [
        ([0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0),
        ([0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5),
        ([4, 0, 0], [0, 0, 1], [0, 1, 0], 2.5, 5.0),
        ([0, 0, 0], [0, 0, 1], [1, 0, 0], 2.5, 4.0),
        ([0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5),
    ]
    all_pts = []
    all_faces = []
    offset = 0
    for origin, u, v, su, sv in surfaces:
        pts, faces = _grid(origin, u, v, su, sv, 71, 71)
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
    return ob


def _is_tracked(ob):
    tag = ob.get("autotrack_surface")
    return isinstance(tag, str) and tag == ob.name


def run():
    scene = bpy.context.scene
    for ob in list(scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)

    addon.register()
    settings = scene.autotrack_pc

    room_ob = _make_room(scene)
    settings.depth_object = room_ob
    bpy.context.view_layer.update()

    created, message = wall_objects.detect_in_scene(scene)
    if len(created) != 5:
        raise AssertionError(f"expected 5 objects, got {len(created)}")
    mat_name = "AutoTrack Sciany"
    for ob in created:
        if len(ob.data.materials) != 1:
            raise AssertionError(f"{ob.name}: expected one material, got {len(ob.data.materials)}")
        if ob.data.materials[0].name != mat_name:
            raise AssertionError(f"{ob.name}: material is {ob.data.materials[0].name}")
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        raise AssertionError("material AutoTrack Sciany missing")
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) if mat.use_nodes else None
    if bsdf is not None:
        rough = bsdf.inputs.get("Roughness")
        if rough is None or abs(rough.default_value - 0.9) > 1e-6:
            raise AssertionError(f"roughness should be 0.9, got {rough.default_value if rough else None}")
    if settings.depth_show:
        raise AssertionError("depth_show should be False after detect")

    # Second detection: still one shared material, objects replaced.
    created2, _ = wall_objects.detect_in_scene(scene)
    if len(created2) != 5:
        raise AssertionError(f"second call created {len(created2)} objects")
    mats = [m for m in bpy.data.materials if m.name == mat_name]
    if len(mats) != 1:
        raise AssertionError(f"expected one material AutoTrack Sciany, got {len(mats)}")
    for ob in created2:
        if ob.data.materials[0] is not mat:
            raise AssertionError(f"{ob.name}: not the same shared material")
    if settings.depth_show:
        raise AssertionError("depth_show should be False after second detect")
    marked = [o for o in scene.objects if _is_tracked(o)]
    if len(marked) != 5:
        raise AssertionError(f"expected 5 tagged objects, got {len(marked)}")

    # The hidden mesh follows its parent: scaling the whole scene scales the walls found next.
    def width(objects):
        return max(max(ob.dimensions) for ob in objects)

    bpy.context.view_layer.update()
    before = width(created2)
    root = bpy.data.objects.new("Korzen", None)
    scene.collection.objects.link(root)
    room_ob.parent = root
    root.scale = (3.0, 3.0, 3.0)
    bpy.context.view_layer.update()
    created3, _ = wall_objects.detect_in_scene(scene)
    bpy.context.view_layer.update()
    if abs(width(created3) / before - 3.0) > 0.05:
        raise AssertionError(f"hidden mesh: walls {width(created3) / before:.2f} times larger, expected 3")
    if not all(ob.is_shadow_catcher for ob in created3):
        raise AssertionError("walls should catch shadows, not hide the footage")

    addon.unregister()
    print("JEDEN_KOLOR PASSED")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
