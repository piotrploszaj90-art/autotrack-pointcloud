# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender objects for detected room surfaces (floor, ceiling, walls)."""

import math

import bpy
import numpy as np

from . import room_shape, walls

_TAG = "autotrack_surface"
_COLLECTION_NAME = "Sciany"


def _inverse_transpose_3x3(m):
    """Inverse transpose of the 3x3 part of a 4x4 matrix, or None if singular."""
    a, b, c = m[0][0], m[0][1], m[0][2]
    d, e, f = m[1][0], m[1][1], m[1][2]
    g, h, i = m[2][0], m[2][1], m[2][2]
    aa = e * i - f * h
    bb = -(d * i - f * g)
    cc = d * h - e * g
    det = a * aa + b * bb + c * cc
    if not math.isfinite(float(det)) or abs(float(det)) < 1e-12:
        return None
    inv = np.array(
        [
            [aa / det, -(b * i - c * h) / det, (b * f - c * e) / det],
            [bb / det, (a * i - c * g) / det, -(a * f - c * d) / det],
            [cc / det, -(a * h - b * g) / det, (a * e - b * d) / det],
        ],
        dtype=np.float64,
    )
    return inv.T


def _world_matrix(ob):
    """World matrix, also of an object hidden in viewports, which Blender does not update."""
    if not getattr(ob, "hide_viewport", False):
        return ob.matrix_world
    if ob.parent is None:
        return ob.matrix_basis
    return _world_matrix(ob.parent) @ ob.matrix_parent_inverse @ ob.matrix_basis


def surfaces_from_object(ob, **options):
    """Read a mesh object in world space and find its floor, ceiling and walls."""
    if ob is None or getattr(ob, "type", None) != "MESH" or ob.data is None:
        return []
    mesh = ob.data
    count = len(mesh.vertices)
    if count < 100:
        return []
    co = np.empty(count * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(count, 3).astype(np.float64)
    try:
        vn = np.empty(count * 3, dtype=np.float32)
        mesh.vertex_normals.foreach_get("vector", vn)
        vn = vn.reshape(count, 3).astype(np.float64)
    except (AttributeError, TypeError, RuntimeError):
        vn = np.array([tuple(v.vector) for v in mesh.vertex_normals], dtype=np.float64)

    m = _world_matrix(ob)
    px, py, pz = co[:, 0], co[:, 1], co[:, 2]
    wx = m[0][0] * px + m[0][1] * py + m[0][2] * pz + m[0][3]
    wy = m[1][0] * px + m[1][1] * py + m[1][2] * pz + m[1][3]
    wz = m[2][0] * px + m[2][1] * py + m[2][2] * pz + m[2][3]
    world_points = np.stack([wx, wy, wz], axis=1)

    g = _inverse_transpose_3x3(m)
    if g is None:
        return []
    nx, ny, nz = vn[:, 0], vn[:, 1], vn[:, 2]
    wnx = g[0][0] * nx + g[0][1] * ny + g[0][2] * nz
    wny = g[1][0] * nx + g[1][1] * ny + g[1][2] * nz
    wnz = g[2][0] * nx + g[2][1] * ny + g[2][2] * nz
    world_normals = np.stack([wnx, wny, wnz], axis=1)

    options.setdefault("up", (0, 0, 1))
    return walls.find_surfaces(world_points, world_normals, **options)


def _wall_material():
    """One shared material for all wall objects; do not touch an existing one."""
    mat = bpy.data.materials.get("AutoTrack Sciany")
    if mat is not None:
        return mat
    mat = bpy.data.materials.new("AutoTrack Sciany")
    try:
        mat.diffuse_color = (0.8, 0.8, 0.8, 1.0)
    except AttributeError:
        pass
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf = next((n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is not None:
        base = bsdf.inputs.get("Base Color")
        if base is not None:
            base.default_value = (0.8, 0.8, 0.8, 1.0)
        rough = bsdf.inputs.get("Roughness")
        if rough is not None:
            rough.default_value = 0.9
    return mat


def _collection_in_scene(scene, name):
    for coll in scene.collection.children:
        if coll.name == name:
            return coll
    for coll in scene.collection.children_recursive:
        if coll.name == name:
            return coll
    return None


def _remove_old(scene):
    """Remove tagged objects in this scene and their unused meshes."""
    meshes = []
    for ob in list(scene.objects):
        tag = ob.get(_TAG)
        if not isinstance(tag, str) or ob.name != tag:
            continue
        if ob.type == "MESH" and ob.data is not None:
            meshes.append(ob.data)
        bpy.data.objects.remove(ob, do_unlink=True)
    for mesh in meshes:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def _face_corners(corners, normal, center):
    """Order corners so the face normal agrees with ``normal``; relative to center."""
    c0 = corners[0] - center
    c1 = corners[1] - center
    c3 = corners[3] - center
    e1 = c1 - c0
    e2 = c3 - c0
    gn = np.array(
        [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ],
        dtype=np.float64,
    )
    dot = float(gn[0] * normal[0] + gn[1] * normal[1] + gn[2] * normal[2])
    relative = corners - center
    if dot < 0.0:
        return relative[::-1].copy()
    return relative


def create_objects(scene, surfaces):
    """Create tagged Blender objects for surfaces in the scene's "Sciany" collection."""
    _remove_old(scene)

    collection = _collection_in_scene(scene, _COLLECTION_NAME)
    if collection is None:
        collection = bpy.data.collections.new(_COLLECTION_NAME)
        scene.collection.children.link(collection)
    collection[_TAG] = True

    created = []
    wall_index = 0
    for surface in surfaces:
        kind = surface.get("kind")
        if kind == "floor":
            name = "Podloga"
        elif kind == "ceiling":
            name = "Sufit"
        elif kind == "front":
            name = "Szafa_lub_drzwi"
        else:
            wall_index += 1
            name = f"Sciana_{wall_index}"
        corners = np.asarray(surface["corners"], dtype=np.float64).reshape(4, 3)
        normal = np.asarray(surface["normal"], dtype=np.float64).reshape(3)
        center = corners.mean(axis=0)
        relative = _face_corners(corners, normal, center)

        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(
            [tuple(float(v) for v in corner) for corner in relative],
            [],
            [(0, 1, 2, 3)],
        )
        mesh.update()
        mesh.materials.append(_wall_material())

        ob = bpy.data.objects.new(name, mesh)
        ob.location = (float(center[0]), float(center[1]), float(center[2]))
        ob[_TAG] = ob.name
        # Like the depth mesh: renders over the footage get only the shadows of added objects (Cycles).
        ob.is_shadow_catcher = True
        collection.objects.link(ob)
        created.append(ob)
    return created

def _found_message(created, surfaces):
    floors = sum(1 for s in surfaces if s.get("kind") == "floor")
    ceilings = sum(1 for s in surfaces if s.get("kind") == "ceiling")
    fronts = sum(1 for s in surfaces if s.get("kind") == "front")
    wall_count = len(created) - floors - ceilings - fronts
    parts = []
    if floors:
        parts.append("podłoga" if floors == 1 else f"{floors} podłogi")
    if ceilings:
        parts.append("sufit" if ceilings == 1 else f"{ceilings} sufity")
    if wall_count:
        if wall_count == 1:
            parts.append("1 ściana")
        elif wall_count % 10 in (2, 3, 4) and wall_count % 100 not in (12, 13, 14):
            parts.append(f"{wall_count} ściany")
        else:
            parts.append(f"{wall_count} ścian")
    if fronts:
        if fronts == 1:
            parts.append("1 szafa lub drzwi")
        elif fronts % 10 in (2, 3, 4) and fronts % 100 not in (12, 13, 14):
            parts.append(f"{fronts} szafy lub drzwi")
        else:
            parts.append(f"{fronts} szaf lub drzwi")
    return "Znaleziono: " + ", ".join(parts)


def detect_in_scene(scene):
    """Find surfaces in the scene's depth mesh and create their objects.

    Returns (created_objects, polish_message). Missing depth mesh or no surfaces
    found leaves the previous walls untouched and returns an empty list.
    """
    settings = scene.autotrack_pc
    ob = settings.depth_object
    valid = False
    if ob is not None:
        try:
            valid = scene.objects.get(ob.name) == ob and ob.type == "MESH"
        except ReferenceError:
            valid = False
    if not valid:
        return [], "Najpierw zbuduj siatkę głębi (Zaawansowane > Siatka głębi)"
    sensitivity = max(0.0, min(1.0, float(settings.walls_sensitivity)))
    min_share = 0.04 * (0.25 ** sensitivity)
    surfaces = surfaces_from_object(ob, min_share=min_share)
    if not surfaces:
        return [], "Nie znaleziono podłogi, sufitu ani ścian w siatce głębi"
    if settings.walls_tidy:
        surfaces = room_shape.tidy_room(surfaces) or surfaces
    created = create_objects(scene, surfaces)
    settings.depth_show = False  # the bumpy mesh is only the source of the flat walls
    return created, _found_message(created, surfaces)
