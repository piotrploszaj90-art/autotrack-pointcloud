# SPDX-License-Identifier: GPL-3.0-or-later
"""Export for other programs: the solved camera (FBX, Alembic, USD), the point
cloud (PLY), the depth mesh (PLY, OBJ) and the detected walls (FBX), all into one
folder.

The camera is exported as a baked copy: its world motion keyed on every frame,
without the AutoTrack Root parent, the Camera Solver constraint or the root's
scale, which other programs handle badly. The FBX, USD, PLY and OBJ files share
one up axis: Y up (most programs) or Z up (Blender's own). Alembic is always Y
up, as the format expects. All files hold metres (the FBX says so in its unit
setting), so their numbers agree.
"""

import errno
import mmap
import os
import re
import shutil
import tempfile
import unicodedata
import zlib

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, StringProperty

from .i18n import tr
from . import scene_setup
from .utils import RunState, log, scene_has_object, work_base
from .wall_objects import _TAG

EXPORT_FOLDER = "autotrack_export"


_NO_WRITE = (errno.EACCES, errno.EPERM, errno.EROFS)


def _safe(name):
    full = unicodedata.normalize("NFC", os.path.splitext(name)[0])
    # Non-ASCII spaces and controls are not "printable"; the two joiners are kept for emoji and Indic scripts.
    stem = "".join(c if c.isprintable() or c in "\u200c\u200d" else " " for c in full)
    stem = re.sub(r"[^A-Za-z0-9_.\x80-\U0010ffff-]+", "_", stem)
    if len(stem) > 40:  # the checksum keeps two long names apart
        stem = "%s_%08x" % (stem[:31], zlib.crc32(full.encode("utf-8", "surrogatepass")))
    return stem or "shot"


def _animated(id_data):
    """True when an ID has an action, NLA strips or drivers."""
    anim = id_data.animation_data
    return anim is not None and (anim.action is not None or len(anim.nla_tracks) > 0 or len(anim.drivers) > 0)


# Camera settings that the exporters write per frame, baked when the camera's data is animated.
BAKED_DATA = ("shift_x", "shift_y", "clip_start", "clip_end", "dof.focus_distance", "dof.aperture_fstop")


def bake_camera(scene, cam, f0, f1):
    """An unparented copy of `cam` with its world motion and lens keyed on every frame (and the other
    settings of its data too when they are animated: a focus pull, a moving lens shift)."""
    animated = _animated(cam.data)
    data = cam.data.copy()
    if data.animation_data is not None:
        # A copy shares the original's action: keys on it would change the user's camera.
        data.animation_data_clear()
    data.name = "AutoTrack Camera Export"
    ob = bpy.data.objects.new(data.name, data)  # same name: USD names the object after its data
    scene.collection.objects.link(ob)
    ob.rotation_mode = 'XYZ'
    # The film gate says the frame's aspect explicitly (FBX writes width and height).
    width, height = scene.render.resolution_x, scene.render.resolution_y
    fit = data.sensor_fit
    if fit == 'AUTO':
        fit = 'HORIZONTAL' if width >= height else 'VERTICAL'
    shift_scale = 1.0
    if fit == 'VERTICAL':
        # AUTO on a portrait frame puts sensor_width on the vertical side; VERTICAL uses sensor_height.
        vertical = data.sensor_width if data.sensor_fit == 'AUTO' else data.sensor_height
        data.sensor_width = vertical * width / max(1, height)
        # The lens shift is measured in the fitted side, from now on the width.
        shift_scale = height / max(1, width)
        data.shift_x *= shift_scale
        data.shift_y *= shift_scale
    data.sensor_fit = 'HORIZONTAL'
    data.sensor_height = data.sensor_width * height / max(1, width)
    # The keys sit on every frame and the exporters sample whole frames, so the
    # interpolation between them does not matter.
    current = scene.frame_current
    scene_camera = scene.camera
    # The scene camera is always evaluated, also when its collection is disabled in viewports.
    scene.camera = cam
    try:
        previous = None
        for frame in range(f0, f1 + 1):
            scene.frame_set(frame)
            if scene.camera != cam:  # a timeline marker bound to another camera switched it
                scene.camera = cam
                bpy.context.view_layer.update()
            evaluated = cam.evaluated_get(bpy.context.evaluated_depsgraph_get())
            location, rotation, _scale = evaluated.matrix_world.decompose()
            euler = rotation.to_euler('XYZ', previous) if previous is not None else rotation.to_euler('XYZ')
            previous = euler
            ob.location = location
            ob.rotation_euler = euler
            ob.keyframe_insert("location", frame=frame)
            ob.keyframe_insert("rotation_euler", frame=frame)
            data.lens = evaluated.data.lens
            data.keyframe_insert("lens", frame=frame)
            if animated:
                source = evaluated.data
                data.shift_x = source.shift_x * shift_scale
                data.shift_y = source.shift_y * shift_scale
                data.clip_start, data.clip_end = source.clip_start, source.clip_end
                data.dof.focus_distance = source.dof.focus_distance
                data.dof.aperture_fstop = source.dof.aperture_fstop
                for path in BAKED_DATA:
                    data.keyframe_insert(path, frame=frame)
    finally:
        scene.camera = scene_camera
        scene.frame_set(current)
    return ob


PLY_SIZES = {"char": 1, "uchar": 1, "short": 2, "ushort": 2, "int": 4, "uint": 4, "float": 4, "double": 8}


def _ply_complete(path, min_vertices=0):
    """True when a binary PLY is exactly as long as its header says."""
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
        end = data.find(b"end_header\n")
        if end < 0:
            return False
        elements = []  # (name, count, [property words])
        for line in data[:end].decode("ascii", "replace").splitlines():
            words = line.split()
            if words[:1] == ["element"]:
                elements.append((words[1], int(words[2]), []))
            elif words[:1] == ["property"]:
                elements[-1][2].append(words[1:])
        pos, vertices = end + len(b"end_header\n"), 0
        for name, count, props in elements:
            if name == "vertex":
                vertices = count
            if not any(prop[0] == "list" for prop in props):
                pos += count * sum(PLY_SIZES[prop[0]] for prop in props)
                continue
            for _ in range(count):  # lists differ in length, so row by row
                for prop in props:
                    if prop[0] != "list":
                        pos += PLY_SIZES[prop[0]]
                        continue
                    size = PLY_SIZES[prop[1]]
                    if pos + size > len(data):
                        return False
                    pos += size + int.from_bytes(data[pos:pos + size], "little") * PLY_SIZES[prop[2]]
        return vertices >= min_vertices and pos == len(data)


def _obj_complete(path, vertices, faces):
    v, f, line = 0, 0, b""
    with open(path, "rb") as fh:
        for line in fh:
            v += line.startswith(b"v ")
            f += line.startswith(b"f ")
    return v == vertices and f == faces and line.endswith(b"\n")


def _usda_complete(path):
    with open(path, "rb") as fh:
        head = fh.read(5)
        fh.seek(max(0, os.path.getsize(path) - 64))
        return head == b"#usda" and fh.read().rstrip().endswith(b"}")


def _abc_complete(path):
    with open(path, "rb") as fh:
        return fh.read(6) == b"Ogawa\xff"  # 0xff marks a closed archive


def _save(path, label, write, complete, probe=0):
    """Write into a temporary folder and move over `path` only a whole file. Returns the problem, "" if none.

    `probe` bytes are test-written first, for an exporter that crashes Blender when the disk is full."""
    problem = tr("%s: the file is not complete, the disk may be full. Free some space and try again") % label
    temp = None
    try:
        temp = tempfile.mkdtemp(prefix=".export_", dir=os.path.dirname(path))
        if probe:
            trial = os.path.join(temp, "probe")
            with open(trial, "wb") as fh:
                fh.write(os.urandom(probe))
                fh.flush()
                os.fsync(fh.fileno())
            os.remove(trial)
        target = os.path.join(temp, os.path.basename(path))
        result = write(target)
        if (isinstance(result, set) and 'FINISHED' not in result) or not complete(target):
            return problem
        os.replace(target, path)
    except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as ex:
        return "%s (%s)" % (problem, _last_line(ex))
    finally:
        if temp is not None:
            shutil.rmtree(temp, ignore_errors=True)
    return ""


def _try_write(folder):
    """Create and remove a file in `folder`: os.access is wrong on Windows and network drives.

    Not tempfile: on Windows it retries a refused folder thousands of times and loses the errno."""
    path = os.path.join(folder, ".export_" + os.urandom(8).hex())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        os.close(fd)
    finally:
        os.remove(path)


def _last_line(ex):
    lines = str(ex).strip().splitlines()
    return lines[-1][:120] if lines else type(ex).__name__


def _to_y_up(points):
    """Blender (Z up) to the Y-up convention of FBX/OBJ/PLY exporters (forward -Z): (x, y, z) -> (x, z, -y)."""
    return np.stack([points[:, 0], points[:, 2], -points[:, 1]], axis=1)


def write_cloud_ply(path, ob, y_up):
    """Binary PLY of the cloud's points in world space, with footage colours and the reprojection error."""
    pos, err, colors, _dense = scene_setup.read_cloud(ob.data)
    world = np.array(ob.matrix_world, dtype=np.float64)
    points = pos.astype(np.float64) @ world[:3, :3].T + world[:3, 3]
    if y_up:
        points = _to_y_up(points)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    fields.append(("error", "<f4"))
    rows = np.empty(len(points), dtype=fields)
    rows["x"], rows["y"], rows["z"] = points[:, 0], points[:, 1], points[:, 2]
    if colors is not None:
        rgb = np.clip(np.round(np.asarray(colors) * 255.0), 0, 255).astype(np.uint8)  # display sRGB
        rows["red"], rows["green"], rows["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    rows["error"] = err
    types = {"<f4": "float", "u1": "uchar"}
    header = ["ply", "format binary_little_endian 1.0", "comment AutoTrack Point Cloud (%s up)" % ("Y" if y_up else "Z"),
              "element vertex %d" % len(rows)]
    header += ["property %s %s" % (types[t], name) for name, t in fields]
    header.append("end_header")
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(rows.tobytes())
    return len(rows)


def _select_only(context, objects):
    for ob in context.view_layer.objects:
        ob.select_set(False)
    for ob in objects:
        ob.select_set(True)
    context.view_layer.objects.active = objects[0]


class AUTOTRACK_OT_export(bpy.types.Operator):
    bl_idname = "autotrack.export"
    bl_label = "Export for Other Programs"
    bl_description = ("Write the solved camera (FBX, Alembic, USD), the point cloud (PLY), the depth mesh "
                      "(PLY, OBJ) and the walls (FBX) into one folder, for After Effects, Nuke, Unreal, Maya, "
                      "Houdini, MeshLab...")
    bl_options = {'REGISTER'}

    # Not remembered: every export starts next to the current file (or the footage).
    directory: StringProperty(name="Folder", subtype='DIR_PATH', options={'SKIP_SAVE'})
    filter_folder: BoolProperty(default=True, options={'HIDDEN', 'SKIP_SAVE'})
    camera_fbx: BoolProperty(name="Camera FBX", description="Unreal, Unity, Maya, Cinema 4D, After Effects (with an FBX import plug-in)", default=True)
    camera_abc: BoolProperty(name="Camera Alembic", description="Nuke, Houdini, Maya, Cinema 4D", default=True)
    camera_usd: BoolProperty(name="Camera USD", description="USD pipelines (Houdini Solaris, Omniverse, Unreal)",
                             default=False)
    cloud_ply: BoolProperty(name="Point Cloud PLY", description="Points with footage colours and their error",
                            default=True)
    mesh_ply: BoolProperty(name="Depth Mesh PLY", description="The depth mesh with its colours", default=True)
    mesh_obj: BoolProperty(name="Depth Mesh OBJ", description="The depth mesh with vertex colours (read by Blender, MeshLab, CloudCompare; many "
                                                                  "programs ignore OBJ colours)",
                           default=False)
    walls_fbx: BoolProperty(name="Walls FBX", description="The detected floor, ceiling and walls as separate objects",
                            default=True)
    up_axis: EnumProperty(
        name="Up Axis", description="Up axis of the FBX, USD, PLY and OBJ files (Alembic is always Y up)",
        items=[('Y', "Y Up", "The convention of most programs"), ('Z', "Z Up", "Blender's own convention")],
        default='Y')

    @classmethod
    def poll(cls, context):
        s = context.scene.autotrack_pc
        return not RunState.running and scene_has_object(context.scene, s.camera_object)

    def invoke(self, context, _event):
        if not self.directory:
            s = context.scene.autotrack_pc
            clip = s.solved_clip or s.clip or context.scene.active_clip
            footage = ""
            if clip is not None:
                footage = os.path.dirname(os.path.abspath(bpy.path.abspath(clip.filepath, library=clip.library)))
                if clip.source == 'SEQUENCE':  # next to the folder of the frames, not inside it
                    footage = os.path.dirname(footage) or footage
            if bpy.data.filepath:
                self.directory = bpy.path.abspath("//" + EXPORT_FOLDER + os.sep)
            elif footage and os.path.isdir(footage):
                # An unsaved file: next to the footage, not in a hidden temporary folder.
                self.directory = os.path.join(footage, EXPORT_FOLDER) + os.sep
            else:
                prefs = getattr(context.preferences.addons.get(__package__), "preferences", None)
                base = work_base(getattr(prefs, "workspace_dir", ""), "AUTOTRACK_COLMAP_WORKSPACE")
                self.directory = os.path.join(base, EXPORT_FOLDER) + os.sep
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        scene = context.scene
        s = scene.autotrack_pc
        folder = bpy.path.abspath(self.directory) if self.directory else bpy.path.abspath("//" + EXPORT_FOLDER)
        folder = os.path.abspath(os.path.expanduser(folder))
        try:
            os.makedirs(folder, exist_ok=True)
            _try_write(folder)
        except OSError as ex:
            if ex.errno in _NO_WRITE:
                self.report({'ERROR'}, tr("Cannot write to the folder %s. Choose another folder and try again") % folder)
                return {'CANCELLED'}
            if not os.path.isdir(folder):
                self.report({'ERROR'}, tr("Cannot create the export folder (%s). Choose another folder and try again") % ex)
                return {'CANCELLED'}
            # anything else, a full disk too, is reported file by file
        clip = s.solved_clip or s.clip or scene.active_clip
        base = _safe(clip.name if clip is not None else scene.name)
        y_up = self.up_axis == 'Y'
        axes = dict(axis_forward='-Z', axis_up='Y') if y_up else dict(axis_forward='Y', axis_up='Z')
        mesh_axes = dict(forward_axis='NEGATIVE_Z', up_axis='Y') if y_up else dict(forward_axis='Y', up_axis='Z')
        f0, f1 = scene.frame_start, scene.frame_end
        written, failed = [], []

        view_layer = context.view_layer
        selected = [ob for ob in view_layer.objects if ob.select_get()]
        active = view_layer.objects.active
        mode_ok = context.mode == 'OBJECT'
        if not mode_ok:
            self.report({'ERROR'}, tr("Switch to Object Mode to export"))
            return {'CANCELLED'}
        baked = None
        hidden, holder = [], None
        try:
            if self.camera_fbx or self.camera_abc or self.camera_usd:
                baked = bake_camera(scene, s.camera_object, f0, f1)
                _select_only(context, [baked])
                jobs = []
                if self.camera_fbx:
                    def fbx(p):
                        # The FBX exporter takes the context's selection, which in a 3D
                        # View leaves out objects outside Local View or hidden by type.
                        with context.temp_override(selected_objects=[baked], active_object=baked, object=baked):
                            return bpy.ops.export_scene.fbx(
                                filepath=p, use_selection=True, object_types={'CAMERA'}, bake_anim=True,
                                bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                                bake_anim_simplify_factor=0.0, bake_anim_force_startend_keying=True,
                                add_leaf_bones=False, apply_scale_options='FBX_SCALE_UNITS', **axes)
                    jobs.append(("_camera.fbx", fbx))
                if self.camera_abc:
                    jobs.append(("_camera.abc", lambda p: bpy.ops.wm.alembic_export(
                        filepath=p, selected=True, start=f0, end=f1, flatten=True)))
                if self.camera_usd:
                    jobs.append(("_camera.usda", lambda p: bpy.ops.wm.usd_export(
                        filepath=p, selected_objects_only=True, export_animation=True, export_meshes=False,
                        export_lights=False, export_materials=False, convert_orientation=y_up,
                        export_global_forward_selection='NEGATIVE_Z', export_global_up_selection='Y')))
                for suffix, run in jobs:
                    path = os.path.join(folder, base + suffix)
                    complete, probe = os.path.getsize, 0
                    if suffix.endswith(".usda"):
                        complete = _usda_complete
                    elif suffix.endswith(".abc"):
                        complete, probe = _abc_complete, 64 * 1024 + 512 * (f1 - f0 + 1)
                    problem = _save(path, suffix[1:], run, complete, probe)
                    if problem:
                        failed.append(problem)
                    else:
                        written.append(path)
            if self.cloud_ply and scene_has_object(scene, s.cloud_object):
                path = os.path.join(folder, base + "_point_cloud.ply")
                problem = _save(path, "point cloud", lambda p: write_cloud_ply(p, s.cloud_object, y_up),
                                _ply_complete)
                if problem:
                    failed.append(problem)
                else:
                    written.append(path)
            depth_mesh = s.depth_object
            if not ((self.mesh_ply or self.mesh_obj) and scene_has_object(scene, depth_mesh)
                    and depth_mesh.type == 'MESH'):
                depth_mesh = None
            walls = [ob for ob in scene.objects
                     if ob.type == 'MESH' and isinstance(ob.get(_TAG), str)] if self.walls_fbx else []
            skipped = []  # made for a previous camera: they do not fit this one
            if walls and s.walls_outdated:
                walls = []
                skipped.append(tr("walls skipped, made for the previous camera: click Detect Walls to build them again"))
            if depth_mesh and s.depth_outdated:
                depth_mesh = None
                skipped.append(tr("depth mesh skipped, made for the previous camera: click Build Depth Mesh to build it again"))
            shown = list(dict.fromkeys(walls + ([depth_mesh] if depth_mesh else [])))
            if shown:
                # The exporters skip hidden objects ('Show Depth Mesh' off hides the mesh) and
                # objects of hidden or excluded collections: for the export they are all
                # shown and also linked into a temporary collection of the scene.
                holder = bpy.data.collections.new("AutoTrack Export")
                scene.collection.children.link(holder)
                for ob in shown:
                    holder.objects.link(ob)
                view_layer.update()
                for ob in shown:
                    hidden.append((ob, ob.hide_viewport, ob.hide_get(view_layer=view_layer), ob.hide_select,
                                   ob.hide_render))
                    ob.hide_viewport = ob.hide_select = ob.hide_render = False
                    ob.hide_set(False, view_layer=view_layer)
            if walls:
                def walls_fbx(p):
                    with context.temp_override(selected_objects=walls, active_object=walls[0], object=walls[0]):
                        return bpy.ops.export_scene.fbx(
                            filepath=p, use_selection=True, object_types={'MESH'}, bake_anim=False,
                            apply_scale_options='FBX_SCALE_UNITS', **axes)
                path = os.path.join(folder, base + "_walls.fbx")
                try:
                    _select_only(context, walls)
                    problem = _save(path, "walls FBX", walls_fbx, os.path.getsize)
                except RuntimeError as ex:
                    problem = "walls FBX: %s" % _last_line(ex)
                if problem:
                    failed.append(problem)
                else:
                    written.append(path)
            if depth_mesh:
                mesh = depth_mesh
                try:
                    _select_only(context, [mesh])
                except RuntimeError as ex:
                    failed.append("depth mesh: %s" % _last_line(ex))
                else:
                    jobs = []
                    if self.mesh_ply:
                        jobs.append(("_depth_mesh.ply", "depth mesh PLY", lambda p: bpy.ops.wm.ply_export(
                            filepath=p, export_selected_objects=True, export_colors='SRGB', export_normals=False,
                            export_uv=False, export_attributes=False, apply_modifiers=True,
                            evaluation_mode='DAG_EVAL_VIEWPORT', **mesh_axes),
                            lambda p: _ply_complete(p, min_vertices=1)))
                    if self.mesh_obj:
                        exported = mesh.evaluated_get(context.evaluated_depsgraph_get()).data
                        counts = len(exported.vertices), len(exported.polygons)
                        jobs.append(("_depth_mesh.obj", "depth mesh OBJ", lambda p: bpy.ops.wm.obj_export(
                            filepath=p, export_selected_objects=True, export_colors=True, export_materials=False,
                            export_uv=False, export_normals=False, apply_modifiers=True, **mesh_axes),
                            lambda p: _obj_complete(p, *counts)))
                    for suffix, label, run, complete in jobs:
                        path = os.path.join(folder, base + suffix)
                        problem = _save(path, label, run, complete)
                        if problem:
                            failed.append(problem)
                        else:
                            written.append(path)
        finally:
            for ob, viewport, eye, select, render in hidden:
                ob.hide_viewport, ob.hide_select, ob.hide_render = viewport, select, render
                ob.hide_set(eye, view_layer=view_layer)
            if holder is not None:
                bpy.data.collections.remove(holder)  # unlinks its objects
                view_layer.update()  # drops the stale entries of excluded objects
            if baked is not None:
                data = baked.data
                actions = {ad.action for ad in (baked.animation_data, data.animation_data)
                           if ad is not None and ad.action is not None}
                bpy.data.objects.remove(baked)
                if data.users == 0:
                    bpy.data.cameras.remove(data)
                for action in actions:  # made by the bake, nothing else uses them
                    if action.users == 0:
                        bpy.data.actions.remove(action)
                view_layer.update()  # drops the stale entry of the removed camera copy
            for ob in view_layer.objects:
                ob.select_set(ob in selected)
            view_layer.objects.active = active
        for path in written:
            log("export: wrote %s" % path)
        if not (written or failed or skipped):
            self.report({'WARNING'}, tr("AutoTrack export: nothing to export. Tick a file type for something that is in the scene (camera, point cloud, depth mesh or walls)"))
            return {'CANCELLED'}
        if failed:
            message = (tr("AutoTrack export: %d files written to %s; failed: %s")
                       % (len(written), folder, "; ".join(failed)))
        else:
            message = tr("AutoTrack export: %d files written to %s") % (len(written), folder)
        self.report({'WARNING'} if failed or skipped else {'INFO'}, " | ".join([message] + skipped))
        return {'FINISHED'} if written or failed else {'CANCELLED'}


def register():
    bpy.utils.register_class(AUTOTRACK_OT_export)


def unregister():
    bpy.utils.unregister_class(AUTOTRACK_OT_export)
