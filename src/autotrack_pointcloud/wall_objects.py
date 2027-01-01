# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender objects for detected room surfaces (floor, ceiling, walls)."""

import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import room_shape, walls

_TAG = "autotrack_surface"
_COLLECTION_NAME = "Sciany"
_NAMES = {"floor": "Podloga", "ceiling": "Sufit", "front": "Szafa_lub_drzwi"}  # else "Sciana_<n>"
_SAME_COS = 0.94       # a wall found again is turned by less than 20 degrees...
_SAME_DISTANCE = 0.1   # ...and moved by less than this part of the room's diagonal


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


def _constrained(ob):
    return any(not c.mute for c in ob.constraints)


def _world_matrix(ob):
    """World matrix from the object's own transform and its parents.

    Blender does not update matrix_world of an object hidden by itself or by any of its
    collections; only constraints and parenting to a bone or vertices still need it.
    """
    if _constrained(ob) or (ob.parent is not None and ob.parent_type != "OBJECT"):
        return ob.matrix_world.copy()
    if ob.parent is None:
        return ob.matrix_basis.copy()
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


def _is_local(block):
    """Not linked from another file, so it can be changed."""
    return block.library is None and block.override_library is None


def _collection_in_scene(scene, name):
    for coll in scene.collection.children:
        if coll.name == name and _is_local(coll):
            return coll
    for coll in scene.collection.children_recursive:
        if coll.name == name and _is_local(coll):
            return coll
    return None


def _old_walls(scene):
    """Objects made here earlier; a renamed or duplicated one belongs to the user."""
    return [ob for ob in scene.objects
            if isinstance(ob.get(_TAG), str) and ob.name == ob[_TAG] and ob.type == "MESH" and _is_local(ob)]


def _remove_unused(mesh):
    if mesh is not None and mesh.users == 0 and mesh.library is None:
        bpy.data.meshes.remove(mesh)


def _set_parent(ob, parent):
    """Change the parent without moving the object in the world."""
    world = _world_matrix(ob)
    ob.parent = parent
    ob.parent_type = "OBJECT"
    if parent is not None:
        ob.matrix_parent_inverse = _world_matrix(parent).inverted_safe()
    ob.matrix_basis = world


def _root(scene):
    settings = getattr(scene, "autotrack_pc", None)
    root = settings.root_object if settings is not None else None
    return root if root is not None and scene.objects.get(root.name) == root else None


def _kind(ob):
    for kind, name in _NAMES.items():
        if ob.name.startswith(name):
            return kind
    return "wall"


def _plane(ob):
    """World normal and centre of the largest face, or None."""
    face = max(ob.data.polygons, key=lambda polygon: polygon.area, default=None)
    matrix = _world_matrix(ob)
    g = _inverse_transpose_3x3(matrix)
    if face is None or g is None:
        return None
    normal = g @ np.array(face.normal, dtype=np.float64)
    length = float(np.sqrt((normal * normal).sum()))
    if length < 1e-12:
        return None
    return normal / length, np.array(matrix @ face.center, dtype=np.float64)


def _match(old, planned):
    """{index in planned: old object} of the same kind and nearly the same plane, the closest first."""
    if not planned:
        return {}
    every = np.concatenate([corners for _, corners, _ in planned])
    size = max(float(np.sqrt(((every.max(axis=0) - every.min(axis=0)) ** 2).sum())), 1e-9)
    pairs = []
    for number, ob in enumerate(old):
        plane = _plane(ob)
        if plane is None:
            continue
        for index, (kind, corners, normal) in enumerate(planned):
            if kind != _kind(ob):
                continue
            offset = (plane[1] - corners.mean(axis=0)) / size
            distance = abs(float((offset * normal).sum()))
            cos = float((plane[0] * normal).sum())
            # There is one floor and one ceiling, whatever their height.
            if kind in ("wall", "front") and (cos < _SAME_COS or distance > _SAME_DISTANCE):
                continue
            aside = float(np.sqrt((offset * offset).sum()))  # tells apart walls in one plane
            pairs.append((distance + 1.0 - cos + 0.1 * aside, number, index))
    matched, used = {}, set()
    for _, number, index in sorted(pairs):
        if number not in used and index not in matched:
            used.add(number)
            matched[index] = old[number]
    return matched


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


def _new_mesh(name, corners, normal, matrix, materials):
    """Rectangle with the given world corners for an object with the world matrix ``matrix``."""
    center = corners.mean(axis=0)
    world = _face_corners(corners, normal, center) + center
    if matrix.determinant() < 0.0:  # a mirrored object turns its faces over
        world = world[::-1]
    inverse = matrix.inverted()
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([inverse @ Vector(corner.tolist()) for corner in world], [], [(0, 1, 2, 3)])
    mesh.update()
    for material in materials:
        mesh.materials.append(material)
    return mesh


def _update_wall(scene, ob, corners, normal, root):
    """Move an existing wall to the new rectangle; all the user added to it stays."""
    if root is not None and (ob.parent is None or ob.parent.name not in scene.objects):
        _set_parent(ob, root)
    matrix = _world_matrix(ob)
    if not _constrained(ob):
        # Only across its plane, so that things attached to the wall stay where they are on it.
        origin = np.array(matrix.translation, dtype=np.float64)
        origin -= normal * float(((origin - corners.mean(axis=0)) * normal).sum())
        matrix.translation = origin.tolist()
        before = _world_matrix(ob.parent) @ ob.matrix_parent_inverse if ob.parent is not None else Matrix()
        ob.location = (before.inverted_safe() @ matrix).translation - Vector(ob.delta_location)
        matrix = _world_matrix(ob)
    old = ob.data
    index = old.polygons[0].material_index if len(old.polygons) else 0
    mesh = _new_mesh(ob.name, corners, normal, matrix, old.materials)
    mesh.polygons[0].material_index = index
    ob.data = mesh
    _remove_unused(old)
    mesh.name = ob.name


def create_objects(scene, surfaces):
    """Put the surfaces into the scene as tagged objects, new ones in the "Sciany" collection.

    A wall found before keeps its object (materials, modifiers, children); walls without
    a counterpart are removed, once there is a collection to put the new ones in.
    """
    planned = []
    for surface in surfaces:
        kind = surface.get("kind")
        planned.append((kind if kind in _NAMES else "wall",
                        np.asarray(surface["corners"], dtype=np.float64).reshape(4, 3),
                        np.asarray(surface["normal"], dtype=np.float64).reshape(3)))

    collection = _collection_in_scene(scene, _COLLECTION_NAME)
    if collection is None:
        collection = bpy.data.collections.new(_COLLECTION_NAME)
        scene.collection.children.link(collection)
    collection[_TAG] = True

    root = _root(scene)
    old = _old_walls(scene)
    matched = _match(old, planned)
    kept = {ob.name for ob in matched.values()}
    for ob in old:
        if ob.name in kept:
            continue
        for child in ob.children:
            if _is_local(child):
                _set_parent(child, root)
        mesh = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        _remove_unused(mesh)

    created = []
    wall_index = 0
    for index, (kind, corners, normal) in enumerate(planned):
        ob = matched.get(index)
        if ob is not None:
            _update_wall(scene, ob, corners, normal, root)
            created.append(ob)
            continue
        name = _NAMES.get(kind)
        while name is None or name in kept:
            wall_index += 1
            name = f"Sciana_{wall_index}"
        matrix = Matrix.Translation(corners.mean(axis=0).tolist())
        ob = bpy.data.objects.new(name, _new_mesh(name, corners, normal, matrix, [_wall_material()]))
        ob.matrix_basis = matrix
        if root is not None:
            _set_parent(ob, root)
        ob[_TAG] = ob.name
        # Like the depth mesh: renders over the footage get only the shadows of added objects (Cycles).
        ob.is_shadow_catcher = True
        collection.objects.link(ob)
        created.append(ob)
    return created


def _any_visible(scene, objects):
    """Whether any object shows in the scene's view layer (collections may be switched off)."""
    layer = bpy.context.view_layer if bpy.context.scene == scene else scene.view_layers[0]
    layer.update()
    return any(ob.visible_get(view_layer=layer) for ob in objects)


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
    edited = next((wall.name for wall in _old_walls(scene) if wall.mode == "EDIT"), None)
    if edited is not None:  # Blender does not change the mesh of an object in Edit Mode
        return [], f"{edited} jest w trybie edycji: przełącz w tryb obiektu i wykryj ponownie"
    created = create_objects(scene, surfaces)
    message = _found_message(created, surfaces)
    if _any_visible(scene, created):
        settings.depth_show = False  # the bumpy mesh is only the source of the flat walls
    else:
        message += " (ukryte: włącz kolekcję „Sciany” w Outlinerze)"
    return created, message
