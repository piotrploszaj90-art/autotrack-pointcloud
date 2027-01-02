# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds the 3D scene from a camera solve: camera rig, orientation, point cloud."""

import math
import os
import re

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

from .i18n import tr
from . import geometry
from .utils import log, camera_tracking_object, scene_has_object, marker_arrays

COLLECTION_NAME = "AutoTrack"
ROOT_NAME = "AutoTrack Root"
CAMERA_NAME = "AutoTrack Camera"
CLOUD_NAME = "AutoTrack Points"
PATH_NAME = "AutoTrack Camera Path"
COLOR_ATTR = "Col"
ERROR_ATTR = "at_error"
DENSE_ATTR = "at_dense"
PATH_UP_ATTR = "at_up"
PATH_FORWARD_ATTR = "at_forward"
PATH_FRAME_ATTR = "at_frame"
# First and last clip frame on which a point was seen (0 when unknown).
FIRST_ATTR = "at_first"
LAST_ATTR = "at_last"


# ---------------------------------------------------------------------------
# Scene / rig
# ---------------------------------------------------------------------------

FRAME_ERROR_PROP = "at_frame_error"
FRAME_POINTS_PROP = "at_frame_points"


def store_frame_quality(cam_ob, frames, errors, counts):
    """Per-frame solve quality as animated custom properties of the camera object (see them in the Graph
    Editor, like the error graph of tracking programs): mean reprojection error (px) and number of points
    used. `frames` are scene frames. Earlier values are replaced."""
    for prop in (FRAME_ERROR_PROP, FRAME_POINTS_PROP):
        anim = cam_ob.animation_data
        if anim is not None and anim.action is not None:
            for fc in list(_fcurves_of(anim.action)):
                if fc.data_path == '["%s"]' % prop:
                    _remove_fcurve(anim.action, fc)
        if prop in cam_ob.keys():
            del cam_ob[prop]
    if len(frames) == 0:
        return
    cam_ob[FRAME_ERROR_PROP] = 0.0
    cam_ob[FRAME_POINTS_PROP] = 0
    ui = cam_ob.id_properties_ui(FRAME_ERROR_PROP)
    ui.update(description=tr("AutoTrack: average solve error for this frame in pixels"))
    ui = cam_ob.id_properties_ui(FRAME_POINTS_PROP)
    ui.update(description=tr("AutoTrack: number of solved points visible in this frame"))
    for frame, err, count in zip(frames, errors, counts):
        cam_ob[FRAME_ERROR_PROP] = float(err)
        cam_ob[FRAME_POINTS_PROP] = int(count)
        cam_ob.keyframe_insert('["%s"]' % FRAME_ERROR_PROP, frame=int(frame))
        cam_ob.keyframe_insert('["%s"]' % FRAME_POINTS_PROP, frame=int(frame))


def _fcurves_of(action):
    try:
        from bpy_extras import anim_utils
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    yield from bag.fcurves
    except (AttributeError, ImportError):
        yield from getattr(action, "fcurves", [])


def _remove_fcurve(action, fc):
    try:
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    if fc in bag.fcurves[:]:
                        bag.fcurves.remove(fc)
                        return
    except AttributeError:
        action.fcurves.remove(fc)


def weak_frames(frames, errors, counts, limit=3):
    """Stretches of frames that hold less well (error over twice the median, or under 40% of the median
    number of points), as text like 'frames 501-560, 905-951', or ''."""
    frames = np.asarray(frames)
    if len(frames) < 10:
        return ""
    errors = np.asarray(errors, np.float64)
    counts = np.asarray(counts, np.float64)
    bad = (errors > 2.0 * np.median(errors)) | (counts < 0.4 * np.median(counts))
    runs = []
    start = None
    for i, b in enumerate(bad):
        if b and start is None:
            start = i
        if start is not None and (not b or i == len(bad) - 1):
            end = i if b else i - 1
            if runs and frames[start] - runs[-1][1] <= 4:
                runs[-1][1] = frames[end]
            else:
                runs.append([frames[start], frames[end]])
            start = None
    runs = [r for r in runs if r[1] - r[0] >= 2]
    runs.sort(key=lambda r: r[0] - r[1])
    runs = sorted(runs[:limit])
    return ", ".join("%d-%d" % (a, b) for a, b in runs)


TEST_CONES_NAME = "AutoTrack Test Cones"
_TAG = "autotrack_result"  # custom property: the full name a result was created with
_NAME_TAG = "autotrack_result_name"  # custom property: the name Blender really gave it (maybe with .001)


def mark_ours(ob, name):
    """Tag a new result object; `name` is its full intended name (Blender may still add .001)."""
    ob[_TAG] = name
    ob[_NAME_TAG] = ob.name


def _is_local(block):
    """Not linked from another file, so it can be changed."""
    return block.library is None and block.override_library is None


def _own_collections(scene):
    """The scene's root collection and the local ones below it that no other scene uses."""
    foreign = {coll for other in bpy.data.scenes if other != scene for coll in other.collection.children_recursive}
    return [scene.collection] + [coll for coll in scene.collection.children_recursive
                                 if _is_local(coll) and coll not in foreign]


def find_old_object(scene, name):
    """Our earlier object `name` in this scene only: tagged, or an exact-name one from an older
    version. A renamed or duplicated one belongs to the user. One in a collection shared with another
    scene is left out, because it cannot be taken out of this scene alone.
    Blender's own suffixes are never stripped: Track and Track.001 are different results."""
    own = _own_collections(scene)
    shared = [coll for coll in scene.collection.children_recursive if coll not in own]
    for ob in scene.objects:
        tag = ob.get(_TAG)
        ours = ob.name == name if tag is None else tag == name and ob.get(_NAME_TAG) == ob.name
        if ours and _is_local(ob) and not any(coll in shared for coll in ob.users_collection):
            return ob
    return None


def remove_scene_object(scene, ob):
    """Take `ob` out of this scene; delete it from the file unless another scene still uses it.
    Collections that another scene uses too are left alone."""
    shared = len(ob.users_scene) > 1
    for coll in _own_collections(scene):
        if ob.name in coll.objects:
            coll.objects.unlink(ob)
    if shared:
        return
    data = ob.data
    bpy.data.objects.remove(ob)
    if data is not None and data.users == 0 and data.library is None:
        bpy.data.batch_remove((data,))  # a mesh, a light, a camera...


def cones_collection(scene):
    """The test-cone collection of this scene; every scene gets its own tagged one."""
    own = _own_collections(scene)
    # Tagged ones first, then those from an older version, known by name only.
    ours = [coll for coll in scene.collection.children_recursive if _is_local(coll) and coll.get(_TAG) is True]
    ours += [coll for coll in scene.collection.children_recursive
             if _is_local(coll) and coll.get(_TAG) is None and coll.name == TEST_CONES_NAME]
    for coll in ours:
        if coll in own:
            coll[_TAG] = True
            return coll
    for coll in ours:  # shared with another scene (a linked copy): leave it to that one
        for parent in own:
            if coll in parent.children[:]:
                parent.children.unlink(coll)
    coll = bpy.data.collections.new(TEST_CONES_NAME)
    coll[_TAG] = True
    scene.collection.children.link(coll)
    return coll


def _old_cones(scene, coll):
    """Cones made here earlier; anything else in the collection belongs to the user.

    Append and Full Copy rename a cone (".001") but keep its marks. Such a cone is ours if the
    one it was copied from exists outside this scene; one per original, the lowest number.
    """
    cone = re.escape(TEST_CONES_NAME) + r" \d+"
    own, copies = [], {}
    for ob in coll.objects:
        if ob.type != 'MESH' or not _is_local(ob):
            continue
        tag, made = ob.get(_TAG), ob.get(_NAME_TAG)
        if tag is None:
            if re.fullmatch(cone, ob.name):
                own.append(ob)
            continue
        if not isinstance(tag, str) or not re.fullmatch(cone + r"(\.\d+)?", tag) or not isinstance(made, str):
            continue
        if ob.name == made:
            own.append(ob)
        elif (ob.name.split(".")[0] == made.split(".")[0]
              and made in bpy.data.objects and made not in scene.objects):
            if made not in copies or ob.name < copies[made].name:
                copies[made] = ob
    return own + list(copies.values())


def solved_points(s):
    """World positions of the solved points with their reprojection error (px) and track length (frames).

    Points added by Densify are left out: they are triangulated from short tracks."""
    cloud = s.cloud_object
    if cloud is None or cloud.type != 'MESH':
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    pos, err, _colors, dense = read_cloud(cloud.data)
    ranges = read_ranges(cloud.data)
    keep = ~dense
    mw = np.array(cloud.matrix_world)
    world = pos.astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
    length = np.where(ranges[:, 1] > 0, ranges[:, 1] - ranges[:, 0] + 1, 0)
    return world[keep], err[keep].astype(np.float64), length[keep]


def surface_at(points, target, neighbours=80, rng=None):
    """The solved surface near `target`: a plane fitted to its nearest solved points.

    Returns (point on the plane nearest to target, unit normal, inlier count, spread of the inliers) or None."""
    if len(points) < 12:
        return None
    dist = np.linalg.norm(points - target, axis=1)
    near = np.argsort(dist)[:neighbours]
    pts = points[near]
    radius = float(dist[near].max())
    if radius <= 0.0:
        return None
    fit = geometry.fit_plane_ransac(pts, np.full(len(pts), 0.08 * radius), rng=rng or np.random.default_rng(0))
    if fit is None:
        return None
    normal, off, mask = fit
    if mask.sum() < 12:
        return None
    resid = pts[mask] @ normal + off
    point = target - (float(target @ normal) + off) * normal
    return point, normal, int(mask.sum()), float(np.std(resid))


def add_test_cones(scene, s, count=9, max_error=0.6, min_length=30):
    """Small cones on well-solved points spread over the current view (corners, centre, near and far): when
    they stay glued to the footage through the shot, the camera solve holds. Replaces earlier test cones.
    Returns the number of cones."""
    points, err, length = solved_points(s)
    cam = s.camera_object
    if len(points) == 0 or cam is None:
        return 0
    good = (length >= min_length) & (err <= max_error)
    if good.sum() < count:
        good = length >= min(min_length, max(1, int(np.median(length)))) if length.any() else np.ones(len(points), bool)
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    width, height = scene.render.resolution_x, scene.render.resolution_y
    u = np.full(len(points), -1.0)
    v = np.full(len(points), -1.0)
    depth = np.full(len(points), -1.0)
    for i in np.nonzero(good)[0]:
        p = world_to_camera_view(scene, cam, Vector(points[i]))
        u[i], v[i], depth[i] = p.x * width, p.y * height, p.z
    visible = good & (depth > 0) & (u > 0.04 * width) & (u < 0.96 * width) & (v > 0.04 * height) & (v < 0.96 * height)
    if not visible.any():
        visible = good & (depth > 0)
    idx = np.nonzero(visible)[0]
    if len(idx) == 0:
        return 0
    # One cone per cell of a 3 x 3 grid of the picture: the best point of the cell (low error, long track).
    cell = (np.clip((u[idx] / width * 3).astype(int), 0, 2) * 3 + np.clip((v[idx] / height * 3).astype(int), 0, 2))
    score = err[idx] - 0.002 * length[idx]
    chosen = []
    for c in range(9):
        in_cell = idx[cell == c]
        if len(in_cell):
            chosen.append(in_cell[np.argmin(score[np.searchsorted(idx, in_cell)])])
    chosen = chosen[:count]
    coll = cones_collection(scene)
    for ob in _old_cones(scene, coll):
        remove_scene_object(scene, ob)
    mat = bpy.data.materials.get(TEST_CONES_NAME)
    if mat is None:  # the colour is set once, the user may change it
        mat = bpy.data.materials.new(TEST_CONES_NAME)
        mat.diffuse_color = (1.0, 0.25, 0.0, 1.0)
    for k, i in enumerate(chosen):
        size = 0.03 * float(depth[i])
        mesh = bpy.data.meshes.new("%s %d" % (TEST_CONES_NAME, k + 1))
        verts = [(0.0, 0.0, size)]
        ring = 12
        verts += [(0.35 * size * math.cos(2 * math.pi * j / ring), 0.35 * size * math.sin(2 * math.pi * j / ring), 0.0)
                  for j in range(ring)]
        faces = [(0, 1 + j, 1 + (j + 1) % ring) for j in range(ring)] + [tuple(range(ring, 0, -1))]
        mesh.from_pydata(verts, [], faces)
        mesh.materials.append(mat)
        ob = bpy.data.objects.new(mesh.name, mesh)
        ob.location = points[i]
        mark_ours(ob, mesh.name)
        coll.objects.link(ob)
    return len(chosen)


TRACKED_PLANE_NAME = "AutoTrack Tracked Plane"
TRACKED_POINT_NAME = "AutoTrack Tracked Point"
FOLLOW_SMOOTH = 5  # frames averaged when the plane follows its markers


def triangulate_clip_tracks(scene, s, clip, tracks):
    """3D world positions of 2D tracks the user tracked in the clip, seen through the solved camera.

    This is how match-movers pin an object to a surface without solved points (a monitor screen, a sign):
    track its corners, triangulate them with the known camera. Returns a dict like
    geometry.triangulate_tracks (points in world space) plus "names", or None without a model or camera."""
    cam = s.camera_object
    model = camera_model(clip)
    if cam is None or model is None or not tracks:
        return None
    width, height = clip.size
    frames = sorted({m.frame for t in tracks for m in t.markers if not m.mute})
    if len(frames) < 2:
        return None
    index = {f: i for i, f in enumerate(frames)}
    pixels = np.full((len(tracks), len(frames), 2), np.nan)
    for ti, t in enumerate(tracks):
        for m in t.markers:
            if not m.mute:
                pixels[ti, index[m.frame]] = (m.co[0] * width, m.co[1] * height)
    rot = np.zeros((len(frames), 3, 3))
    pos = np.zeros((len(frames), 3))
    current = scene.frame_current
    try:
        for i, f in enumerate(frames):
            scene.frame_set(f + clip.frame_start - 1)
            mw = cam.matrix_world.normalized()
            rot[i] = np.array(mw.to_3x3())
            pos[i] = np.array(mw.translation)
    finally:
        scene.frame_set(current)
    # A marker that jumped off its feature in some frames must not pull the point: drop the frames that
    # disagree with the rest (more than 3x the typical miss, at least 4 px) and triangulate again.
    total = (~np.isnan(pixels[..., 0])).sum(axis=1)
    for _ in range(3):
        result = geometry.triangulate_tracks(pixels, rot, pos, model)
        proj, _depth = geometry.reproject(result["points"], rot, pos, model)
        miss = np.linalg.norm(proj - pixels, axis=-1)
        typical = np.nanmedian(miss, axis=1)
        bad = miss > np.maximum(4.0, 3.0 * typical)[:, None]
        keep_some = (~np.isnan(pixels[..., 0]) & ~bad).sum(axis=1) >= 2
        bad &= keep_some[:, None]
        if not bad.any():
            break
        pixels[bad] = np.nan
    result["names"] = [t.name for t in tracks]
    result["used"] = (~np.isnan(pixels[..., 0])).sum(axis=1) / np.maximum(total, 1)
    result.update(pixels=pixels, frames=np.array(frames), rot=rot, pos=pos, model=model)
    return result


def follow_offsets(found, index, clip, scene_frames):
    """Per scene frame, how far the 3D point of track `index` must move so that it projects exactly onto its
    marker: the point on the marker's ray at the same distance along it (no change in depth). Frames
    without a marker get offsets interpolated between their neighbours. Returns (len(scene_frames), 3).

    This is a corner pin in 3D: a tracked plane then covers its tracked corners in every frame, also where
    the solved camera is a few pixels off over a long shot."""
    point = found["points"][index]
    px = found["pixels"][index]
    have = ~np.isnan(px[:, 0])
    if not have.any():
        return np.zeros((len(scene_frames), 3))
    rays = np.einsum('fij,fj->fi', found["rot"], found["model"].rays(np.where(have[:, None], px, 0.0)))
    origin = found["pos"]
    t = ((point - origin) * rays).sum(axis=1)
    offsets = origin + rays * t[:, None] - point
    at = found["frames"][have] + clip.frame_start - 1
    out = np.stack([np.interp(scene_frames, at, offsets[have, k]) for k in range(3)], axis=1)
    # The drift to fix is slow; a light average keeps the marker's own jitter (about a pixel) out of the plane.
    if len(out) > FOLLOW_SMOOTH:
        pad = FOLLOW_SMOOTH // 2
        padded = np.concatenate([np.repeat(out[:1], pad, 0), out, np.repeat(out[-1:], pad, 0)])
        kernel = np.ones(FOLLOW_SMOOTH) / FOLLOW_SMOOTH
        out = np.stack([np.convolve(padded[:, k], kernel, mode='valid') for k in range(3)], axis=1)
    return out


def rectangle_corners(points):
    """Four corners from 3 or 4 tracked corners. Returns (corners (4, 3), recipe): recipe[k] is a track
    index, or (a, b, c) for a corner made as a + c - b (the hidden 4th corner of a rectangle seen by
    3 tracks: b is the corner between the two others)."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 4:
        centre = pts.mean(axis=0)
        _u, _sv, vt = np.linalg.svd(pts - centre)
        order = np.argsort(np.arctan2((pts - centre) @ vt[1], (pts - centre) @ vt[0]))
        return pts[order], [int(i) for i in order]
    # b sits opposite the longest side
    sides = [np.linalg.norm(pts[(i + 1) % 3] - pts[(i + 2) % 3]) for i in range(3)]
    b = int(np.argmax(sides))
    a, c = [i for i in range(3) if i != b]
    return np.array([pts[a], pts[b], pts[c], pts[a] + pts[c] - pts[b]]), [a, b, c, (a, b, c)]


def keyframe_locations(ob, frames, locations):
    """Linear location keys on every given frame, written in one go."""
    ob.animation_data_create()
    action = bpy.data.actions.new(ob.name)
    ob.animation_data.action = action
    for k in range(3):
        fc = action.fcurve_ensure_for_datablock(ob, "location", index=k)
        fc.keyframe_points.add(len(frames))
        co = np.empty(2 * len(frames), np.float32)
        co[0::2] = frames
        co[1::2] = locations[:, k]
        fc.keyframe_points.foreach_set("co", co)
        fc.keyframe_points.foreach_set("interpolation", [bpy.types.Keyframe.bl_rna.properties[
            "interpolation"].enum_items["LINEAR"].value] * len(frames))
        fc.update()


def hook_vertices(plane, empties):
    """Hook each vertex of `plane` to the empty resting on it, so the plane follows animated empties."""
    from mathutils import Matrix as _M
    rest = [np.array(plane.matrix_world @ v.co) for v in plane.data.vertices]
    for vi, pos in enumerate(rest):
        ob, home = min(empties, key=lambda e: float(np.linalg.norm(e[1] - pos)))
        mod = plane.modifiers.new("Hook %s" % ob.name, 'HOOK')
        mod.object = ob
        mod.vertex_indices_set([vi])
        mod.matrix_inverse = _M.Translation(home).inverted() @ plane.matrix_world


def plane_through(points):
    """Quad corners (4, 3) on the best plane through 3+ points, plus the plane normal and the largest
    distance of a point from that plane. Four points stay four corners (in order around their centre):
    the tracked corners of a screen or a sign; otherwise the bounding rectangle in the plane."""
    pts = np.asarray(points, dtype=np.float64)
    centre = pts.mean(axis=0)
    _u, _sv, vt = np.linalg.svd(pts - centre)
    normal = vt[2]
    off = (pts - centre) @ normal
    flat = pts - np.outer(off, normal)
    a, b = vt[0], vt[1]
    ua, ub = (flat - centre) @ a, (flat - centre) @ b
    if len(pts) == 4:
        order = np.argsort(np.arctan2(ub, ua))
        corners = flat[order]
    else:
        corners = np.array([centre + a * x + b * y for x, y in (
            (ua.min(), ub.min()), (ua.max(), ub.min()), (ua.max(), ub.max()), (ua.min(), ub.max()))])
    return corners, normal, float(np.abs(off).max())


def add_tracked_plane(scene, corners, normal, toward):
    """A quad object with UVs on the given corners, facing `toward` (the camera). Replaces an earlier one."""
    corners = np.asarray(corners, dtype=np.float64)
    if float(np.cross(corners[1] - corners[0], corners[2] - corners[0]) @ (np.asarray(toward) - corners.mean(0))) < 0:
        corners = corners[::-1]
    # Start at the lower end of the lowest edge: seen from the camera the corners go round counter-clockwise,
    # so the image on the UVs stands upright (bottom edge first, left to right).
    low = [float(corners[k][2] + corners[(k + 1) % 4][2]) for k in range(4)]
    corners = np.roll(corners, -int(np.argmin(low)), axis=0)
    centre = corners.mean(axis=0)
    mesh = bpy.data.meshes.new(TRACKED_PLANE_NAME)
    mesh.from_pydata([tuple(c - centre) for c in corners], [], [(0, 1, 2, 3)])
    # UVs follow the corners: the first edge is u, so an image or video fills the tracked rectangle.
    uv = mesh.uv_layers.new(name="UVMap")
    for loop, co in zip(mesh.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[loop.index].uv = co
    mesh.update()
    old = find_old_object(scene, TRACKED_PLANE_NAME)
    if old is not None:
        remove_scene_object(scene, old)
    ob = bpy.data.objects.new(TRACKED_PLANE_NAME, mesh)
    ob.location = centre
    mark_ours(ob, TRACKED_PLANE_NAME)
    scene.collection.objects.link(ob)
    return ob


COMPOSITING_NAME = "AutoTrack Over Footage"


def _is_our_compositing(tree, in_this_scene):
    """Tagged by us. An untagged one from an older version counts only if this scene already uses it."""
    if tree.bl_idname != 'CompositorNodeTree' or not _is_local(tree):
        return False
    tag = tree.get(_TAG)
    if tag is None:
        return in_this_scene and tree.name == COMPOSITING_NAME
    return tag == COMPOSITING_NAME and tree.get(_NAME_TAG) == tree.name


def _compositing_group(scene):
    """A group of ours that no other scene uses: this scene's one, else a spare one, else a new one."""
    current = scene.compositing_node_group
    foreign = [other.compositing_node_group for other in bpy.data.scenes if other != scene]
    if current is not None:
        if not _is_our_compositing(current, True):
            current.use_fake_user = True  # the user's own compositing: keep it in the saved file
        elif current not in foreign:
            return current
    for tree in bpy.data.node_groups:
        # users == 0: no scene has it and it is not a node inside the user's compositing.
        if tree.users == 0 and _is_our_compositing(tree, False):
            return tree
    return bpy.data.node_groups.new(COMPOSITING_NAME, 'CompositorNodeTree')


def setup_compositing(scene, clip):
    """Compositor nodes that lay the render over the original footage, with the clip's lens distortion put
    back onto the render (Movie Distortion, Distort): the solved camera is a distortion-free pinhole, the
    footage is not, so without it rendered objects slide against the footage towards the frame's edges.
    Turns on Film > Transparent. Returns the node group."""
    tree = _compositing_group(scene)
    mark_ours(tree, COMPOSITING_NAME)
    tree.nodes.clear()
    if not any(item.item_type == 'SOCKET' and item.in_out == 'OUTPUT' for item in tree.interface.items_tree):
        tree.interface.new_socket(name="Image", in_out='OUTPUT', socket_type='NodeSocketColor')
    nodes, links = tree.nodes, tree.links
    render = nodes.new('CompositorNodeRLayers')
    render.scene = scene
    render.location = (-500, 150)
    footage = nodes.new('CompositorNodeMovieClip')
    footage.clip = clip
    footage.location = (-500, -150)
    # The clip comes in at its own pixel size; the camera (HORIZONTAL sensor) shows it across the whole
    # render width. "Render Size" follows later percentage changes; Fit / Crop picks the width-filling scale.
    r = scene.render
    width, height = clip.size
    fit = nodes.new('CompositorNodeScale')
    fit.inputs["Type"].default_value = 'Render Size'
    wider = width * r.resolution_y * r.pixel_aspect_y >= height * r.resolution_x * r.pixel_aspect_x
    fit.inputs["Frame Type"].default_value = 'Fit' if wider else 'Crop'
    fit.location = (-380, -150)
    links.new(footage.outputs["Image"], fit.inputs["Image"])
    picture = fit.outputs["Image"]
    if r.pixel_aspect_x != r.pixel_aspect_y:  # non-square render pixels change the picture's height
        squeeze = nodes.new('CompositorNodeScale')
        squeeze.inputs["Y"].default_value = r.pixel_aspect_x / r.pixel_aspect_y
        squeeze.location = (-250, -150)
        links.new(picture, squeeze.inputs["Image"])
        picture = squeeze.outputs["Image"]
    distort = nodes.new('CompositorNodeMovieDistortion')
    distort.clip = clip
    distort.inputs["Type"].default_value = 'Distort'
    distort.location = (-250, 150)
    over = nodes.new('CompositorNodeAlphaOver')
    over.location = (0, 0)
    out = nodes.new('NodeGroupOutput')
    out.location = (250, 0)
    viewer = nodes.new('CompositorNodeViewer')
    viewer.location = (250, -150)
    links.new(render.outputs["Image"], distort.inputs["Image"])
    links.new(distort.outputs["Image"], over.inputs["Foreground"])
    links.new(picture, over.inputs["Background"])
    links.new(over.outputs["Image"], out.inputs[0])
    links.new(over.outputs["Image"], viewer.inputs["Image"])
    scene.compositing_node_group = tree
    scene.render.use_compositing = True
    scene.render.film_transparent = True
    return tree


def match_scene_to_clip(scene, clip, sfra, efra):
    """Resolution, frame rate and frame range of the scene follow the footage."""
    width, height = clip.size
    render = scene.render
    render.resolution_x = width
    render.resolution_y = height
    render.resolution_percentage = 100
    fps = clip.fps
    if fps > 0.0:
        rounded = round(fps)
        if abs(fps - rounded) < 0.005:
            render.fps = int(rounded)
            render.fps_base = 1.0
        else:
            render.fps = int(math.ceil(fps))
            render.fps_base = render.fps / fps
    scene.frame_start = sfra + clip.frame_start - 1
    scene.frame_end = efra + clip.frame_start - 1


def mark_new_solve(s):
    """A new camera solve: the depth mesh and the walls belong to the previous one."""
    s.depth_outdated = True
    s.walls_outdated = True


def ensure_collection(scene, s):
    coll = s.collection
    if coll is not None:
        try:
            if coll == scene.collection or coll in scene.collection.children_recursive:
                return coll
        except ReferenceError:
            pass
    coll = bpy.data.collections.new(COLLECTION_NAME)
    scene.collection.children.link(coll)
    s.collection = coll
    return coll


def _reset_child(ob, root):
    ob.parent = root
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.location = (0.0, 0.0, 0.0)
    ob.rotation_mode = 'XYZ'
    ob.rotation_euler = (0.0, 0.0, 0.0)
    ob.scale = (1.0, 1.0, 1.0)


def ensure_rig(scene, clip, s, solver=True):
    """Root empty + camera. Returns (root, camera).

    With `solver` the camera follows the clip's camera solve through a Camera
    Solver constraint. Without it (COLMAP engine) the camera is keyframed and
    the constraint is removed.
    """
    coll = ensure_collection(scene, s)

    root = s.root_object
    if not scene_has_object(scene, root) or root.type != 'EMPTY':
        root = bpy.data.objects.new(ROOT_NAME, None)
        root.empty_display_type = 'PLAIN_AXES'
        root.empty_display_size = 0.5
        coll.objects.link(root)
        s.root_object = root

    cam_ob = s.camera_object
    if not scene_has_object(scene, cam_ob) or cam_ob.type != 'CAMERA':
        cam_ob = bpy.data.objects.new(CAMERA_NAME, bpy.data.cameras.new(CAMERA_NAME))
        coll.objects.link(cam_ob)
        s.camera_object = cam_ob
    if not solver:
        # Keyframed camera: keep its transform and animation, only the parent matters.
        for c in list(cam_ob.constraints):
            if c.type == 'CAMERA_SOLVER':
                cam_ob.constraints.remove(c)
        if cam_ob.parent != root:
            cam_ob.parent = root
            cam_ob.matrix_parent_inverse = Matrix.Identity(4)
        scene.camera = cam_ob
        scene.active_clip = clip
        return root, cam_ob

    # The solved motion is applied on top of the camera's own transform, which
    # therefore has to stay at identity relative to the root. Keyframes left
    # by a COLMAP solve would move it.
    if cam_ob.animation_data is not None:
        cam_ob.animation_data_clear()
    _reset_child(cam_ob, root)

    con = None
    for c in cam_ob.constraints:
        if c.type == 'CAMERA_SOLVER':
            con = c
            break
    if con is None:
        con = cam_ob.constraints.new('CAMERA_SOLVER')
    con.use_active_clip = False
    con.clip = clip

    scene.camera = cam_ob
    scene.active_clip = clip
    return root, cam_ob


def sync_camera(cam, clip):
    """Copy the solved lens to a Blender camera (valid for any aspect ratio)."""
    tcam = clip.tracking.camera
    width, height = clip.size
    cam.type = 'PERSP'
    cam.sensor_fit = 'HORIZONTAL'
    cam.sensor_width = tcam.sensor_width
    cam.lens = tcam.focal_length
    ppx, ppy = tcam.principal_point_pixels
    if width > 0:
        cam.shift_x = (0.5 * width - ppx) / width
        cam.shift_y = (0.5 * height - ppy) / width


def setup_background(cam, clip):
    """Show the footage behind the 3D scene in camera view."""
    cam.show_background_images = True
    bg = None
    for item in cam.background_images:
        if item.source == 'MOVIE_CLIP' and item.clip == clip:
            bg = item
            break
    if bg is None:
        bg = cam.background_images.new()
    bg.source = 'MOVIE_CLIP'
    bg.use_camera_clip = False
    bg.clip = clip
    tcam = clip.tracking.camera
    distorted = any(abs(v) > 1e-7 for v in (tcam.k1, tcam.k2, tcam.k3)) or tcam.distortion_model != 'POLYNOMIAL'
    bg.clip_user.use_render_undistorted = distorted
    bg.alpha = 1.0
    bg.display_depth = 'BACK'
    bg.frame_method = 'FIT'


# ---------------------------------------------------------------------------
# Reconstruction data
# ---------------------------------------------------------------------------

def camera_arrays(clip):
    """Solved cameras in reconstruction space: frames, positions, up and forward vectors."""
    _, tobj = camera_tracking_object(clip)
    cams = tobj.reconstruction.cameras
    count = len(cams)
    frames = np.empty(count, dtype=np.int32)
    pos = np.empty((count, 3))
    up = np.empty((count, 3))
    fwd = np.empty((count, 3))
    for i, cam in enumerate(cams):
        m = cam.matrix
        frames[i] = cam.frame
        pos[i] = m.translation
        up[i] = m.col[1].xyz
        fwd[i] = -m.col[2].xyz
    return frames, pos, up, fwd


def camera_matrices(clip):
    """Solved cameras as arrays: frames (n,), rotations (n, 3, 3), positions (n, 3)."""
    _, tobj = camera_tracking_object(clip)
    cams = tobj.reconstruction.cameras
    count = len(cams)
    frames = np.empty(count, dtype=np.int32)
    rot = np.empty((count, 3, 3))
    pos = np.empty((count, 3))
    for i, cam in enumerate(cams):
        m = np.array(cam.matrix)
        frames[i] = cam.frame
        rot[i] = m[:3, :3]
        pos[i] = m[:3, 3]
    return frames, rot, pos


def camera_model(clip):
    """geometry.CameraModel of the clip, or None for an unsupported distortion model."""
    tcam = clip.tracking.camera
    coeffs = (0.0, 0.0, 0.0)
    if tcam.distortion_model == 'POLYNOMIAL':
        coeffs = (tcam.k1, tcam.k2, tcam.k3)
    else:
        values = {
            'DIVISION': (tcam.division_k1, tcam.division_k2),
            'NUKE': (tcam.nuke_k1, tcam.nuke_k2, tcam.nuke_p1, tcam.nuke_p2),
            'BROWN': (tcam.brown_k1, tcam.brown_k2, tcam.brown_k3, tcam.brown_k4, tcam.brown_p1, tcam.brown_p2),
        }.get(tcam.distortion_model, ())
        if any(abs(v) > 1e-9 for v in values):
            return None
    aspect = 1.0 / tcam.pixel_aspect if tcam.pixel_aspect > 0.0 else 1.0
    return geometry.CameraModel(tcam.focal_length_pixels, tuple(tcam.principal_point_pixels), coeffs, aspect)


def point_tracks(clip, max_error):
    _, tobj = camera_tracking_object(clip)
    tracks = [t for t in tobj.tracks if t.has_bundle]
    if max_error > 0.0:
        tracks = [t for t in tracks if t.average_error <= max_error]
    return tracks


def track_points(tracks):
    count = len(tracks)
    pos = np.empty((count, 3), dtype=np.float32)
    err = np.empty(count, dtype=np.float32)
    for i, track in enumerate(tracks):
        pos[i] = track.bundle
        err[i] = track.average_error
    return pos, err


# ---------------------------------------------------------------------------
# Footage colours
# ---------------------------------------------------------------------------

class FrameReader:
    """Reads single frames of a movie clip as (H, W, 4) float arrays."""

    def __init__(self, clip):
        self.clip = clip
        self.path = bpy.path.abspath(clip.filepath, library=clip.library)
        self.image = None
        self.texture = None
        self.buffer = None
        self.is_linear = False
        self.failed = False
        self._sequence = None
        if clip.source == 'SEQUENCE':
            folder, name = os.path.split(self.path)
            stem, ext = os.path.splitext(name)
            match = re.match(r"^(.*?)(\d+)(\D*)$", stem)
            if match:
                self._sequence = (folder, match.group(1), int(match.group(2)), len(match.group(2)),
                                  match.group(3) + ext)

    def read(self, clip_frame):
        if self.failed:
            return None
        try:
            if self.clip.source == 'SEQUENCE':
                return self._read_sequence(clip_frame)
            return self._read_movie(clip_frame)
        except Exception as ex:
            log("could not read footage frame %d: %s" % (clip_frame, ex))
            self.failed = True
            return None

    def _pixels(self, image):
        width, height = image.size
        if width <= 0 or height <= 0:
            return None
        size = width * height * 4
        if self.buffer is None or self.buffer.size != size:
            self.buffer = np.empty(size, dtype=np.float32)
        image.pixels.foreach_get(self.buffer)
        self.is_linear = bool(image.is_float)
        return self.buffer.reshape(height, width, 4)

    def _read_sequence(self, clip_frame):
        if self._sequence is None:
            path = self.path
        else:
            folder, head, first, digits, tail = self._sequence
            number = first + (clip_frame - 1) + self.clip.frame_offset
            path = os.path.join(folder, "%s%0*d%s" % (head, digits, number, tail))
        if not os.path.exists(path):
            return None
        image = bpy.data.images.load(path, check_existing=False)
        try:
            image.colorspace_settings.name = self.clip.colorspace_settings.name
        except Exception:
            pass
        try:
            return self._pixels(image)
        finally:
            bpy.data.images.remove(image)

    def _read_movie(self, clip_frame):
        if self.image is None:
            self.image = bpy.data.images.load(self.path, check_existing=False)
            try:
                self.image.colorspace_settings.name = self.clip.colorspace_settings.name
            except Exception:
                pass
            self.texture = bpy.data.textures.new("AutoTrack Frame Reader", 'IMAGE')
            self.texture.image = self.image
        user = self.texture.image_user
        user.use_auto_refresh = False
        user.frame_current = clip_frame + self.clip.frame_offset
        # Evaluating the texture makes the image decode exactly this frame,
        # which is then the one returned by Image.pixels.
        self.texture.evaluate((0.5, 0.5, 0.0))
        return self._pixels(self.image)

    def close(self):
        if self.texture is not None:
            bpy.data.textures.remove(self.texture)
            self.texture = None
        if self.image is not None:
            bpy.data.images.remove(self.image)
            self.image = None
        self.buffer = None


def sample_colors(clip, tracks):
    """Display-referred RGB colour of every track, sampled from the footage.

    Returns an (n, 3) array or None when the footage could not be read.
    """
    count = len(tracks)
    if count == 0:
        return None
    first = np.zeros(count, dtype=np.int64)
    last = np.zeros(count, dtype=np.int64)
    data = []
    for i, track in enumerate(tracks):
        frames, coords, enabled = marker_arrays(track)
        frames = frames[enabled]
        coords = coords[enabled]
        data.append((frames, coords))
        if len(frames):
            first[i] = frames[0]
            last[i] = frames[-1]
    needed, assignment = geometry.stab_intervals(first, last)
    colors = np.full((count, 3), 0.5, dtype=np.float32)
    sampled = 0
    reader = FrameReader(clip)
    try:
        for frame in needed:
            image = reader.read(frame)
            if image is None:
                if reader.failed:
                    break
                continue
            height, width = image.shape[:2]
            for i in np.nonzero(assignment == frame)[0]:
                frames, coords = data[i]
                if not len(frames):
                    continue
                j = int(np.argmin(np.abs(frames - frame)))
                x = min(width - 1, max(0, int(coords[j, 0] * width)))
                y = min(height - 1, max(0, int(coords[j, 1] * height)))
                patch = image[max(0, y - 1):y + 2, max(0, x - 1):x + 2, :3].reshape(-1, 3).mean(axis=0)
                if reader.is_linear:
                    patch = geometry.linear_to_srgb(patch)
                colors[i] = patch
                sampled += 1
    finally:
        reader.close()
    if sampled < 0.5 * count:
        return None
    return np.clip(colors, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Objects
# ---------------------------------------------------------------------------

def _mesh_object(scene, s, prop, name, coll, root):
    ob = getattr(s, prop)
    if not scene_has_object(scene, ob) or ob.type != 'MESH':
        ob = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        coll.objects.link(ob)
        setattr(s, prop, ob)
    _reset_child(ob, root)
    return ob


def _replace_mesh(ob, mesh):
    old = ob.data
    ob.data = mesh
    if old is not None and old.users == 0:
        bpy.data.meshes.remove(old)


def make_cloud_mesh(pos, err, colors, dense=None, ranges=None):
    """Mesh with one vertex per point.

    pos: (n, 3) reconstruction space, err: (n,) pixels, colors: (n, 3) display
    referred sRGB or None, dense: (n,) bool marking points added by Densify,
    ranges: (n, 2) first and last clip frame seeing each point (0 = unknown).
    """
    count = len(pos)
    mesh = bpy.data.meshes.new(CLOUD_NAME)
    if count == 0:
        mesh.update()
        return mesh
    # Blender draws a mesh that consists of vertices only as black dots, which
    # would cover the coloured points of the overlay. One zero-length edge
    # between two extra vertices switches that off; those two "anchor"
    # vertices are not points (see cloud_point_mask).
    anchor = pos.mean(axis=0, keepdims=True)
    co = np.vstack([pos, anchor, anchor]).astype(np.float32)
    total = count + 2
    mesh.vertices.add(total)
    mesh.vertices.foreach_set("co", co.ravel())
    mesh.edges.add(1)
    mesh.edges.foreach_set("vertices", np.array([count, count + 1], dtype=np.int32))

    values = np.zeros(total, dtype=np.float32)
    values[:count] = err
    attr = mesh.attributes.new(ERROR_ATTR, 'FLOAT', 'POINT')
    attr.data.foreach_set("value", values)

    flags = np.zeros(total, dtype=bool)
    if dense is not None:
        flags[:count] = dense
    attr = mesh.attributes.new(DENSE_ATTR, 'BOOLEAN', 'POINT')
    attr.data.foreach_set("value", flags)

    if ranges is not None:
        for column, name in enumerate((FIRST_ATTR, LAST_ATTR)):
            values = np.zeros(total, dtype=np.int32)
            values[:count] = np.asarray(ranges)[:, column]
            attr = mesh.attributes.new(name, 'INT', 'POINT')
            attr.data.foreach_set("value", values)

    if colors is not None:
        rgba = np.zeros((total, 4), dtype=np.float32)
        rgba[:, 3] = 1.0
        rgba[:count, :3] = geometry.srgb_to_linear(colors)
        attr = mesh.attributes.new(COLOR_ATTR, 'FLOAT_COLOR', 'POINT')
        attr.data.foreach_set("color", rgba.ravel())
        try:
            mesh.attributes.active_color_name = COLOR_ATTR
            mesh.attributes.default_color_name = COLOR_ATTR
        except Exception:
            pass
    mesh.update()
    return mesh


def cloud_point_mask(mesh):
    """Boolean mask of the vertices that are points (not part of an edge)."""
    mask = np.ones(len(mesh.vertices), dtype=bool)
    n_edges = len(mesh.edges)
    if n_edges:
        verts = np.empty(n_edges * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", verts)
        mask[verts] = False
    return mask


def read_cloud(mesh):
    """Points of a cloud mesh: (pos, err, colors or None, dense). Colours are display sRGB."""
    total = len(mesh.vertices)
    mask = cloud_point_mask(mesh)
    co = np.empty(total * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    pos = co.reshape(total, 3)[mask]

    err = np.zeros(total, dtype=np.float32)
    attr = mesh.attributes.get(ERROR_ATTR)
    if attr is not None and attr.domain == 'POINT' and len(attr.data) == total:
        attr.data.foreach_get("value", err)

    dense = np.zeros(total, dtype=bool)
    attr = mesh.attributes.get(DENSE_ATTR)
    if attr is not None and attr.domain == 'POINT' and attr.data_type == 'BOOLEAN' and len(attr.data) == total:
        attr.data.foreach_get("value", dense)

    colors = None
    attr = mesh.attributes.get(COLOR_ATTR)
    if attr is not None and attr.domain == 'POINT' and attr.data_type == 'FLOAT_COLOR' and len(attr.data) == total:
        buf = np.empty(total * 4, dtype=np.float32)
        attr.data.foreach_get("color", buf)
        colors = geometry.linear_to_srgb(buf.reshape(total, 4)[:, :3])[mask]
    return pos, err[mask], colors, dense[mask]


def read_ranges(mesh):
    """(n, 2) first/last clip frame of the points of a cloud mesh, zeros when unknown."""
    total = len(mesh.vertices)
    mask = cloud_point_mask(mesh)
    ranges = np.zeros((total, 2), dtype=np.int32)
    for column, name in enumerate((FIRST_ATTR, LAST_ATTR)):
        attr = mesh.attributes.get(name)
        if attr is not None and attr.domain == 'POINT' and attr.data_type == 'INT' and len(attr.data) == total:
            values = np.empty(total, dtype=np.int32)
            attr.data.foreach_get("value", values)
            ranges[:, column] = values
    return ranges[mask]


def track_ranges(tracks):
    """(n, 2) first and last enabled marker frame of every track."""
    ranges = np.zeros((len(tracks), 2), dtype=np.int32)
    for i, track in enumerate(tracks):
        frames, _, enabled = marker_arrays(track)
        frames = frames[enabled]
        if len(frames):
            ranges[i] = (frames.min(), frames.max())
    return ranges


def set_cloud(scene, clip, s, pos, err, colors, dense=None, solver=True, ranges=None):
    """Replace the mesh of the point cloud object."""
    from . import overlay

    coll = ensure_collection(scene, s)
    root, _ = ensure_rig(scene, clip, s, solver=solver)
    mesh = make_cloud_mesh(pos, err, colors, dense, ranges)
    ob = _mesh_object(scene, s, "cloud_object", CLOUD_NAME, coll, root)
    _replace_mesh(ob, mesh)
    s.cloud_has_color = colors is not None
    overlay.invalidate()
    return ob


def build_cloud(scene, clip, s):
    """(Re)create the point cloud mesh object from the solved tracks. Returns the point count."""
    tracks = point_tracks(clip, s.cloud_max_error)
    count = len(tracks)
    pos, err = track_points(tracks)
    colors = sample_colors(clip, tracks) if (s.use_footage_colors and count) else None
    ranges = track_ranges(tracks)
    del tracks
    set_cloud(scene, clip, s, pos, err, colors, ranges=ranges)
    return count


def _track_curves(cam_ob):
    """Location and rotation curves of a camera keyed for both on the same frames, or None."""
    data = cam_ob.animation_data
    if data is None or data.action is None or cam_ob.rotation_mode != 'QUATERNION':
        return None
    found = {(fc.data_path, fc.array_index): fc for fc in _fcurves_of(data.action)}
    curves = [found.get(("location", k)) for k in range(3)] + [
        found.get(("rotation_quaternion", k)) for k in range(4)]
    if any(fc is None or len(fc.keyframe_points) != len(curves[0].keyframe_points) for fc in curves):
        return None
    return curves


def camera_keys(cam_ob):
    """Keyframed camera (COLMAP engine) relative to the root: scene frames (n,), rotations
    (n, 3, 3), positions (n, 3); None when it is not keyed on whole frames."""
    curves = _track_curves(cam_ob)
    if curves is None:
        return None
    keys = np.empty((len(curves), 2 * len(curves[0].keyframe_points)), dtype=np.float32)
    for fc, row in zip(curves, keys):
        fc.keyframe_points.foreach_get("co", row)
    frames, values = keys[:, ::2], keys[:, 1::2].astype(np.float64)
    if not (frames == frames[0].round()).all():
        return None
    rot = np.array([Quaternion(q).normalized().to_matrix() for q in values[3:].T])
    return frames[0].astype(np.int64), rot, values[:3].T


def replace_track(scene, clip, s, rot, centers, points, keep):
    """New place for every camera key and every cloud point (COLMAP engine); points not in `keep` go."""
    quats = []
    for matrix in rot:
        quat = Matrix(matrix.tolist()).to_quaternion()
        if quats and quats[-1].dot(quat) < 0.0:
            quat.negate()
        quats.append(quat)
    values = np.column_stack([centers, np.array([tuple(quat) for quat in quats])])
    for fc, column in zip(_track_curves(s.camera_object), values.T):
        co = np.empty(2 * len(column), dtype=np.float32)
        fc.keyframe_points.foreach_get("co", co)
        co[1::2] = column
        fc.keyframe_points.foreach_set("co", co)
        fc.update()
    frames = camera_keys(s.camera_object)[0] - clip.frame_start + 1
    _, err, colors, dense = read_cloud(s.cloud_object.data)
    ranges = read_ranges(s.cloud_object.data)
    set_cloud(scene, clip, s, points[keep].astype(np.float32), err[keep], None if colors is None else colors[keep],
              dense[keep], solver=False, ranges=ranges[keep])
    s.result_points = int(keep.sum())
    set_path(scene, clip, s, centers, solver=False, up=rot[:, :, 1], forward=-rot[:, :, 2], frames=frames)
    fit_clipping(s.camera_object.data, s.root_object, points[keep], centers)
    scene.frame_set(scene.frame_current)


def build_path(scene, clip, s):
    """A polyline through the solved camera positions."""
    frames, pos, _, _ = camera_arrays(clip)
    return set_path(scene, clip, s, pos, frames=frames)


def set_path(scene, clip, s, pos, solver=True, up=None, forward=None, frames=None):
    """A polyline through the given camera positions (reconstruction space).

    `up` and `forward` (camera directions per position) are stored on the
    vertices when the solve lives only in the scene (COLMAP), so that the
    scene can be oriented again later. `frames` are the clip frames of the
    positions.
    """
    coll = ensure_collection(scene, s)
    root, _ = ensure_rig(scene, clip, s, solver=solver)
    mesh = bpy.data.meshes.new(PATH_NAME)
    if len(pos) >= 2:
        edges = [(i, i + 1) for i in range(len(pos) - 1)]
        mesh.from_pydata(pos.tolist(), edges, [])
        if up is not None and forward is not None:
            for name, values in ((PATH_UP_ATTR, up), (PATH_FORWARD_ATTR, forward)):
                attr = mesh.attributes.new(name, 'FLOAT_VECTOR', 'POINT')
                attr.data.foreach_set("vector", np.asarray(values, dtype=np.float32).ravel())
        if frames is not None and len(frames) == len(pos):
            attr = mesh.attributes.new(PATH_FRAME_ATTR, 'INT', 'POINT')
            attr.data.foreach_set("value", np.asarray(frames, dtype=np.int32))
    mesh.update()
    ob = _mesh_object(scene, s, "path_object", PATH_NAME, coll, root)
    _replace_mesh(ob, mesh)
    ob.hide_render = True
    ob.hide_select = True
    return len(pos)


# ---------------------------------------------------------------------------
# Orientation
# ---------------------------------------------------------------------------

def auto_orient(scene, clip, s):
    """Make the scene upright (Z up) and put the floor on Z = 0 when one is found.

    Only the root empty is transformed, so Blender's own orientation tools
    (Floor, Origin, Set Scale...) keep working on top of this.
    Returns a short description of what was done.
    """
    root, _ = ensure_rig(scene, clip, s)
    _, cam_pos, cam_up, cam_fwd = camera_arrays(clip)
    if len(cam_pos) == 0:
        return tr("No solved camera to orient")
    pos, _ = track_points(point_tracks(clip, s.cloud_max_error))
    return orient_root(root, s, cam_pos, cam_up, cam_fwd, pos, clip.tracking.settings.use_tripod_solver)


def _stored_camera(s):
    """Camera positions and directions stored on the camera path, or None."""
    path = s.path_object
    if path is None or path.type != 'MESH':
        return None
    mesh = path.data
    count = len(mesh.vertices)
    up_attr = mesh.attributes.get(PATH_UP_ATTR)
    forward_attr = mesh.attributes.get(PATH_FORWARD_ATTR)
    if count < 2 or up_attr is None or forward_attr is None:
        return None
    arrays = []
    for source, key in ((mesh.vertices, "co"), (up_attr.data, "vector"), (forward_attr.data, "vector")):
        buf = np.empty(count * 3, dtype=np.float32)
        source.foreach_get(key, buf)
        arrays.append(buf.reshape(count, 3).astype(np.float64))
    return arrays


def can_orient_stored(s):
    """True when the scene holds a solve that can be oriented without the clip's reconstruction."""
    try:
        return s.cloud_object is not None and _stored_camera(s) is not None
    except ReferenceError:
        return False


def orient_stored(scene, clip, s):
    """Orient a scene from its own camera path and point cloud (a COLMAP solve)."""
    stored = _stored_camera(s)
    if stored is None or s.cloud_object is None:
        return tr("No solved camera to orient")
    cam_pos, cam_up, cam_fwd = stored
    root, cam_ob = ensure_rig(scene, clip, s, solver=False)
    pos = read_cloud(s.cloud_object.data)[0].astype(np.float64)
    text = orient_root(root, s, cam_pos, cam_up, cam_fwd, pos, tripod=False)
    fit_clipping(cam_ob.data, root, pos, cam_pos)
    return text


# Without a detected floor the scene scale is only approximate: the median
# camera-to-point distance is made to stand for this many metres.
NO_FLOOR_DISTANCE = 3.0


def no_floor_scale(pos, cam_pos, target=NO_FLOOR_DISTANCE):
    """Scale that makes the median point distance from the mean camera position equal `target` metres.

    Used when no floor plane was found. Returns 1.0 when the median cannot be a
    positive finite number (empty/degenerate data, NaN/Inf distances, zero median).
    """
    points = np.asarray(pos, dtype=np.float64)
    cameras = np.asarray(cam_pos, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0
            or cameras.ndim != 2 or cameras.shape[1] != 3 or cameras.shape[0] == 0):
        return 1.0
    center = cameras.mean(axis=0)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        return 1.0
    distances = np.linalg.norm(points - center, axis=1)
    distances = distances[np.isfinite(distances)]
    if distances.size == 0:
        return 1.0
    median = float(np.median(distances))
    if not math.isfinite(median) or median <= 0.0:
        return 1.0
    scale = float(target) / median
    return scale if math.isfinite(scale) and scale > 0.0 else 1.0


def orient_root(root, s, cam_pos, cam_up, cam_fwd, pos, tripod):
    """Orient the root empty from camera positions/directions and points (reconstruction space)."""
    pos = np.asarray(pos, dtype=np.float64)
    cam_pos = np.asarray(cam_pos, dtype=np.float64)
    rng = np.random.default_rng(4321)

    up = cam_up.mean(axis=0)
    up_len = np.linalg.norm(up)
    up = up / up_len if up_len > 1e-9 else np.array([0.0, 1.0, 0.0])
    forward = cam_fwd.mean(axis=0)

    floor = None
    if s.detect_floor and not tripod and len(pos) >= 12:
        floor = geometry.find_floor(pos, cam_pos, cam_up, cam_fwd, rng=rng)

    if floor is not None:
        normal = floor["normal"]
        inliers = pos[floor["mask"]]
        origin = np.median(inliers, axis=0)
        origin = origin - normal * (float(normal @ origin) + floor["d"])
        scale = 1.0
        if s.use_camera_height and floor["height"] > 1e-9:
            scale = s.camera_height / floor["height"]
        matrix = geometry.orientation_matrix(normal, forward, origin, scale)
        text = tr("Floor found (%d%% points)") % round(100.0 * floor["fraction"])
    else:
        first = cam_pos[0]
        scale = 1.0
        if tripod or len(pos) < 8:
            origin = first - up * (s.camera_height if s.use_camera_height else 0.0)
            text = tr("Tripod shot: oriented by camera")
        else:
            # The low percentile of point heights stands in for the floor. Drop
            # non-finite points so NaN/Inf cannot poison the percentile.
            finite_pos = pos[np.all(np.isfinite(pos), axis=1)]
            if len(finite_pos) >= 8:
                floor_height = float(np.percentile(finite_pos @ up, 3.0))
                origin = first + up * (floor_height - float(first @ up))
            else:
                origin = first.copy()
            if s.use_camera_height:
                # No floor: approximate metric scale from typical camera distance.
                scale = no_floor_scale(pos, cam_pos)
                text = tr("Floor not found: oriented by camera, approximate scale")
            else:
                text = tr("Floor not found: oriented by camera")
        matrix = geometry.orientation_matrix(up, forward, origin, scale)

    root.matrix_world = Matrix(matrix.tolist())
    return text


def _fit_camera_clipping(cam, root, clip, s):
    pos, _ = track_points(point_tracks(clip, s.cloud_max_error))
    _, cam_pos, _, _ = camera_arrays(clip)
    fit_clipping(cam, root, pos, cam_pos)


def fit_clipping(cam, root, pos, cam_pos):
    """Camera clip start/end that hold the whole point cloud."""
    if len(pos) == 0 or len(cam_pos) == 0:
        return
    scale = abs(root.matrix_world.to_scale()[0])
    center = cam_pos.mean(axis=0)
    dist = np.linalg.norm(pos - center, axis=1) * scale
    cam.clip_end = max(1000.0, 4.0 * float(dist.max()))
    cam.clip_start = min(0.1, max(0.001, 0.02 * float(np.median(dist))))


def finish(scene, clip, s):
    """Everything that happens after a successful solve."""
    root, cam_ob = ensure_rig(scene, clip, s)
    sync_camera(cam_ob.data, clip)
    setup_background(cam_ob.data, clip)
    orientation = "Orientation unchanged"
    if s.auto_orient:
        orientation = auto_orient(scene, clip, s)
    points = build_cloud(scene, clip, s)
    build_path(scene, clip, s)
    _fit_camera_clipping(cam_ob.data, root, clip, s)
    return {"points": points, "orientation": orientation}
