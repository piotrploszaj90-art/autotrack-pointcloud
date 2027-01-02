# SPDX-License-Identifier: GPL-3.0-or-later
"""Sidebar panels in the Movie Clip Editor and the 3D viewport."""

import bpy

from .i18n import tr
from . import colmap_engine
from . import depth
from . import utils
from . import wall_objects
from .next_step import next_step
from .result_rating import rate
from .utils import RunState

CATEGORY = "AutoTrack"


def _zawin_tekst(tekst, szerokosc_znakow):
    """Splits text into word-wrapped lines. Returns a list of lines."""
    if not tekst:
        return [""]
    if szerokosc_znakow <= 0:
        return [str(tekst)]
    slowa = str(tekst).split()
    if not slowa:
        return [""]
    linie = []
    biezaca = slowa[0]
    for slowo in slowa[1:]:
        if len(biezaca) + 1 + len(slowo) <= szerokosc_znakow:
            biezaca += " " + slowo
        else:
            linie.append(biezaca)
            biezaca = slowo
    linie.append(biezaca)
    return linie


def _dlugi_napis(layout, text, icon, context):
    """Shows a long text on multiple lines so it doesn't get cut off in a narrow panel."""
    tekst = tr(str(text))
    szerokosc = 0
    region = getattr(context, "region", None)
    if region is not None:
        szerokosc = int(getattr(region, "width", 0) or 0)
    ui_scale = 1.0
    prefs = getattr(context, "preferences", None)
    if prefs is not None:
        # system.ui_scale also includes screen enlargement, view.ui_scale is only the user slider
        system = getattr(prefs, "system", None)
        ui_scale = float(getattr(system, "ui_scale", 1.0) or 1.0)
    zapas = (60 if icon and icon != 'NONE' else 36) * ui_scale
    znaki = max(8, int((szerokosc - zapas) / (7 * max(ui_scale, 0.1))))
    for i, linia in enumerate(_zawin_tekst(tekst, znaki)):
        if i == 0 and icon and icon != 'NONE':
            layout.label(text=linia, icon=icon)
        else:
            layout.label(text=linia)


def _depth_install_mb(s):
    size = depth.MODELS[s.depth_model]["size_mb"]
    return size + (0 if depth.runtime_ready() else depth.runtime_size_mb())


def _has_depth_mesh(context):
    s = context.scene.autotrack_pc
    ob = s.depth_object
    return not s.depth_outdated and utils.scene_has_object(context.scene, ob) and ob.type == 'MESH'


def _has_result(s, clip):
    """Is there a result for the selected video? Older files do not store which video was solved."""
    return s.result_valid and (clip is None or s.solved_clip in (None, clip))


def _draw_step(layout, context, clip):
    """The next step and its button, the only big one. Returns the step."""
    s = context.scene.autotrack_pc
    step = next_step(clip is not None, depth.ready(s), RunState.running, _has_result(s, clip),
                     not s.walls_outdated and bool(wall_objects._old_walls(context.scene)))
    if step == "WAIT":
        return step
    col = layout.column(align=True)
    if step == "DONE":
        _dlugi_napis(col, tr("Done: the walls are in the scene"), 'CHECKMARK', context)
        return step
    big = layout.column()
    big.scale_y = 1.8
    if step == "OPEN_CLIP":
        _dlugi_napis(col, tr("Next step: open your video"), 'FORWARD', context)
        big.operator("clip.open", text=tr("Open Video"), icon='FILE_MOVIE')
    elif step == "INSTALL_MODEL":
        mb = _depth_install_mb(s)
        _dlugi_napis(col, tr("Next step: install the depth model (%d MB, once)") % mb, 'FORWARD', context)
        _dlugi_napis(col, tr("Without it no walls are made."), 'INFO', context)
        if not bpy.app.online_access:
            _dlugi_napis(col, tr("No internet access: turn on Allow Online Access in Edit > Preferences > System > Network"),
                         'ERROR', context)
        op = big.operator("autotrack.depth_setup", text=tr("Install Depth Model (%d MB)") % mb, icon='IMPORT')
        op.model = 'SCENE'
    elif step == "RUN":
        _dlugi_napis(col, tr("Next step: make the camera and walls"), 'FORWARD', context)
        op = big.operator("autotrack.track_solve", text=tr("Do Everything: Camera and Walls"), icon='TRACKER')
        op.mode = 'ALL'
    elif _has_depth_mesh(context):
        _dlugi_napis(col, tr("Next step: find the walls"), 'FORWARD', context)
        big.operator("autotrack.detect_walls", text=tr("Detect Walls"), icon='MESH_GRID')
    else:
        # Solved before the model was installed: walls need the depth mesh first.
        _dlugi_napis(col, tr("Next step: build the depth mesh for the walls"), 'FORWARD', context)
        op = big.operator("autotrack.track_solve", text=tr("Build Depth Mesh"), icon='MESH_GRID')
        op.mode = 'DEPTH'
    return step


def _draw_run(layout, context, clip, step):
    s = context.scene.autotrack_pc
    if RunState.running:
        col = layout.column(align=True)
        col.progress(factor=max(0.0, min(1.0, RunState.progress)), text="%d%%" % round(100 * RunState.progress))
        _dlugi_napis(col, RunState.message, 'NONE', context)
        _dlugi_napis(col, tr("Press Esc to cancel"), 'CANCEL', context)
        return
    if step != "RUN":
        col = layout.column(align=True)
        col.enabled = clip is not None
        op = col.operator("autotrack.track_solve", text=tr("Do Everything: Camera and Walls"), icon='TRACKER')
        op.mode = 'ALL'
    if _has_result(s, clip):
        box = layout.box()
        col = box.column(align=True)
        # Scenes solved by an older version have no frame count stored.
        frames = s.result_frames or (s.solved_clip.frame_duration if s.solved_clip else 1)
        level, advice = rate(s.result_error, s.result_filled, frames)
        title, icon = {"GOOD": ("Camera: good", 'CHECKMARK'), "OK": ("Camera: OK", 'INFO'),
                       "BAD": ("Camera: poor", 'ERROR')}[level]
        _dlugi_napis(col, tr(title), icon, context)
        if advice:
            _dlugi_napis(col, tr(advice), 'NONE', context)
        header, details = box.panel("autotrack_result", default_closed=True)
        header.label(text=tr("Details"))
        if not details:
            return
        col = details.column(align=True)
        icon = 'CHECKMARK' if s.result_error <= max(s.target_error, 0.5) else 'ERROR'
        _dlugi_napis(col, tr("Solve error: %.2f px") % s.result_error, icon, context)
        if s.result_engine == 'COLMAP':
            _dlugi_napis(col, tr("Filled-in frames, not in the error: %d") % s.result_filled, 'NONE', context)
            _dlugi_napis(col, tr("%d points (COLMAP)") % s.result_points, 'NONE', context)
        else:
            _dlugi_napis(col, tr("%d tracks, %d points") % (s.result_tracks, s.result_points), 'NONE', context)
        if s.result_message:
            _dlugi_napis(col, s.result_message, 'NONE', context)
        if s.result_focal_eq > 0.0:
            col.separator()
            _dlugi_napis(col, tr("Lens: %.1f mm, 35 mm equivalent") % s.result_focal_eq, 'CAMERA_DATA', context)
            _dlugi_napis(col, tr("Probably: ") + tr(s.result_lens), 'NONE', context)
            _dlugi_napis(col, tr(s.result_distortion), 'NONE', context)
            if s.result_device:
                _dlugi_napis(col, tr("Device from file: ") + s.result_device, 'NONE', context)
        if s.result_error > 1.0:
            _dlugi_napis(col, tr("Large error: try Approximate or check for stabilization"), 'INFO', context)


def _draw_track_solve_modes(layout):
    # Separate modes; the "Do Everything" panel is at the top, these are in "Advanced".
    row = layout.row(align=True)
    op = row.operator("autotrack.track_solve", text=tr("Track & Solve"), icon='TRACKER')
    op.mode = 'FULL'
    op = row.operator("autotrack.track_solve", text=tr("Solve Only"), icon='CON_CAMERASOLVER')
    op.mode = 'SOLVE'


def _draw_tracking(layout, context, clip):
    s = context.scene.autotrack_pc
    layout.use_property_split = True
    layout.use_property_decorate = False
    col = layout.column()
    col.prop(s, "engine", expand=True)
    colmap = colmap_engine.find_colmap() if s.engine != 'BLENDER' else None
    if s.engine == 'COLMAP' and colmap is None:
        _dlugi_napis(col, tr("No COLMAP: set its path in the add-on preferences"), 'ERROR', context)
    elif s.engine == 'AUTO':
        _dlugi_napis(col, tr("COLMAP is used") if colmap else tr("Built-in tracking is used (no COLMAP)"), 'INFO', context)
    if s.engine != 'BLENDER':
        header, body = layout.panel("autotrack_colmap", default_closed=True)
        header.label(text="COLMAP")
        if body:
            sub = body.column()
            sub.prop(s, "colmap_mapper")
            sub.prop(s, "colmap_features")
            sub.prop(s, "colmap_dense_features")
            if s.colmap_features == 'ALIKED':
                sub.prop(s, "colmap_lightglue")
                lightglue = s.colmap_lightglue and colmap is not None and colmap_engine.colmap_has_cuda(colmap)
                if s.colmap_lightglue and colmap is not None and not lightglue:
                    _dlugi_napis(sub, tr("LightGlue requires COLMAP with CUDA (NVIDIA): standard solve"), 'INFO', context)
                missing = colmap_engine.aliked_missing(lightglue)
                if missing:
                    mb = max(1, round(sum(m[2] for m in missing) / 1048576))
                    if bpy.app.online_access:
                        _dlugi_napis(sub, tr("Models (%d MB) will be downloaded on the first solve") % mb, 'INFO', context)
                    else:
                        _dlugi_napis(sub, tr("Allow online access (Preferences > System) to download the models"), 'ERROR', context)
            sub.prop(s, "colmap_max_error")
            sub.prop(s, "colmap_overlap")
            sub.prop(s, "colmap_keep_files")
            sub.prop(s, "colmap_smooth_path")
            sub.prop(s, "use_scene_range")
    # Settings of the built-in tracker do nothing when COLMAP solves.
    builtin = s.engine == 'BLENDER' or colmap is None
    col = layout.column()
    col.active = builtin
    col.prop(s, "preset", expand=True)
    col.prop(s, "target_features")
    col.prop(s, "tripod")
    sub = col.column()
    sub.active = builtin and not s.tripod
    sub.prop(s, "auto_tripod")

    header, body = layout.panel("autotrack_camera", default_closed=False)
    header.label(text=tr("Camera and Lens"))
    if body:
        col = body.column()
        if clip is not None:
            tcam = clip.tracking.camera
            col.prop(tcam, "sensor_width")
            col.prop(tcam, "focal_length")
        col.prop(s, "focal_mode")
        if s.focal_mode == 'SEARCH':
            _dlugi_napis(col, tr("Lens and sensor are detected from the clip"), 'INFO', context)
        sub = col.column()
        sub.active = not s.tripod
        sub.prop(s, "refine_distortion")
        sub.prop(s, "refine_principal")

    header, body = layout.panel("autotrack_solve", default_closed=True)
    header.label(text=tr("Solve Refinement"))
    if body:
        col = body.column()
        col.active = builtin
        col.prop(s, "target_error")
        col.prop(s, "max_refine_iterations")
        col.prop(s, "min_keep_ratio")
        col.prop(s, "use_epipolar_filter")
        sub = col.column()
        sub.active = s.use_epipolar_filter
        sub.prop(s, "epipolar_threshold")

    header, body = layout.panel("autotrack_advanced", default_closed=True)
    header.label(text=tr("Tracking Details"))
    if body:
        col = body.column()
        col.active = builtin
        col.prop(s, "motion_model")
        col.prop(s, "pattern_match")
        col.prop(s, "pattern_size")
        col.prop(s, "search_size")
        col.prop(s, "scale_with_resolution")
        col.prop(s, "correlation_min")
        col.prop(s, "use_normalization")
        col.prop(s, "track_backwards")
        col.prop(s, "detect_threshold")
        col.prop(s, "redetect_ratio")
        col.prop(s, "redetect_interval")
        col.prop(s, "min_track_length")
        col.prop(s, "clear_existing")
        col = body.column()
        col.separator()
        col.prop(s, "use_scene_range")
        col.prop(s, "match_scene")


def _draw_depth_install(layout, context):
    # Visible on top: without a depth model, no walls are made.
    s = context.scene.autotrack_pc
    if depth.ready(s):
        return
    box = layout.box()
    _dlugi_napis(box, tr("Depth model is not installed"), 'INFO', context)
    _dlugi_napis(box, tr("Without it no walls are made."), 'INFO', context)
    op = box.operator("autotrack.depth_setup", text=tr("Install Depth Model (%d MB)") % _depth_install_mb(s),
                      icon='IMPORT')
    op.model = 'SCENE'


def _draw_depth(layout, context):
    s = context.scene.autotrack_pc
    header, body = layout.panel("autotrack_depth", default_closed=False)
    header.label(text=tr("Depth Mesh"))
    if not body:
        return
    installed = depth.ready(s)
    col = body.column()
    col.prop(s, "depth_model", expand=True)
    col.prop(s, "depth_auto")
    sub = body.column()
    sub.scale_y = 1.3
    sub.enabled = installed
    op = sub.operator("autotrack.track_solve", text=tr("Build Depth Mesh"), icon='MESH_GRID')
    op.mode = 'DEPTH'
    if s.depth_object is not None and s.depth_message:
        col = body.column()
        row = col.row()
        row.prop(s, "depth_show")
        row.prop(s, "depth_shadow_catcher")
        _dlugi_napis(col, s.depth_message, 'CHECKMARK', context)
    header2, body2 = body.panel("autotrack_depth_more", default_closed=True)
    header2.label(text=tr("Depth Details"))
    if body2:
        col = body2.column()
        col.prop(s, "depth_frames")
        col.prop(s, "depth_detail")
        col.prop(s, "depth_range")
        col.prop(s, "depth_use_gpu")
        if s.depth_use_gpu and depth.nvidia_linux() and depth.runtime_ready() and not depth.gpu_runtime_ready():
            box = col.box()
            _dlugi_napis(box, tr("CPU-only version: the NVIDIA card is not used"), 'INFO', context)
            op = box.operator("autotrack.depth_setup", text=tr("Install GPU Runtime (about %d MB)") % depth.GPU_RUNTIME_MB,
                              icon='IMPORT')
            op.model = 'GPU'
        col.prop(s, "depth_keep_files")


def _draw_walls(layout, context):
    s = context.scene.autotrack_pc
    header, body = layout.panel("autotrack_walls", default_closed=False)
    header.label(text=tr("Walls"))
    if not body:
        return
    has_depth = _has_depth_mesh(context)
    col = body.column()
    col.enabled = has_depth
    col.operator("autotrack.detect_walls", text=tr("Detect Walls"), icon='MESH_GRID')
    body.prop(s, "walls_sensitivity")
    body.prop(s, "walls_tidy")
    if has_depth:
        body.prop(s, "depth_show")
    if has_depth:
        _dlugi_napis(body, tr("Finds floor, ceiling and walls in the depth mesh"), 'INFO', context)
    else:
        _dlugi_napis(body, tr("Build the depth mesh first"), 'INFO', context)
        sub = body.column()
        sub.scale_y = 1.3
        sub.enabled = depth.ready(s)
        op = sub.operator("autotrack.track_solve", text=tr("Build Depth Mesh"), icon='MESH_GRID')
        op.mode = 'DEPTH'


def _draw_scene(layout, context):
    # Remaining scene sections; drawn only inside "Advanced".
    s = context.scene.autotrack_pc
    layout.use_property_split = True
    layout.use_property_decorate = False

    header, body = layout.panel("autotrack_cloud", default_closed=False)
    header.label(text=tr("Point Cloud"))
    if body:
        col = body.column()
        col.prop(s, "show_overlay")
        sub = col.column()
        sub.active = s.show_overlay
        sub.prop(s, "point_size")
        sub.prop(s, "color_mode")
        if s.color_mode == 'UNIFORM':
            sub.prop(s, "uniform_color")
        if s.color_mode == 'FOOTAGE' and s.cloud_object is not None and not s.cloud_has_color:
            _dlugi_napis(sub, tr("No footage colors: showing the error"), 'INFO', context)
        sub.prop(s, "in_front")
        col.separator()
        col.prop(s, "cloud_max_error")
        col.prop(s, "use_footage_colors")
        row = body.row(align=True)
        row.operator("autotrack.build_cloud", icon='FILE_REFRESH')
        row = body.row(align=True)
        row.operator("autotrack.frame_cloud", text=tr("Frame"), icon='VIEWZOOM')
        row.operator("autotrack.camera_view", text=tr("Camera View"), icon='VIEW_CAMERA')

    header, body = layout.panel("autotrack_densify", default_closed=False)
    header.label(text=tr("Densify"))
    if body:
        col = body.column()
        col.prop(s, "densify_keyframes")
        col.prop(s, "densify_features")
        sub = body.column()
        sub.scale_y = 1.3
        op = sub.operator("autotrack.track_solve", text=tr("Densify Point Cloud"), icon='OUTLINER_OB_POINTCLOUD')
        op.mode = 'DENSIFY'
        header2, body2 = body.panel("autotrack_densify_more", default_closed=True)
        header2.label(text=tr("Densify Details"))
        if body2:
            col = body2.column()
            col.prop(s, "densify_range")
            sub = col.column()
            sub.active = s.densify_range == 0
            sub.prop(s, "densify_parallax")
            col.prop(s, "densify_min_angle")
            col.prop(s, "densify_max_error")

    header, body = layout.panel("autotrack_orient", default_closed=False)
    header.label(text=tr("Scene Orientation"))
    if body:
        col = body.column()
        col.prop(s, "auto_orient")
        col.prop(s, "detect_floor")
        col.prop(s, "use_camera_height")
        sub = col.column()
        sub.active = s.use_camera_height
        sub.prop(s, "camera_height")
        body.operator("autotrack.orient", icon='ORIENTATION_GLOBAL')

    header, body = layout.panel("autotrack_export", default_closed=True)
    header.label(text=tr("Insert, Render and Export"))
    if body:
        col = body.column()
        _dlugi_napis(col, tr("Camera (FBX, Alembic, USD), point cloud and depth mesh (PLY, OBJ), walls (FBX)"), 'INFO', context)
        col.operator("autotrack.export", icon='EXPORT')
        col.separator()
        _dlugi_napis(col, tr("Blender render over the footage, lens distortion put back"), 'INFO', context)
        col.operator("autotrack.render_over_footage", icon='NODE_COMPOSITING')
        col.separator()
        _dlugi_napis(col, tr("Check the solve and place objects on it"), 'INFO', context)
        col.operator("autotrack.add_test_cones", icon='CONE')
        col.operator("autotrack.place_on_points", icon='SNAP_FACE')
        col.separator()
        _dlugi_napis(col, tr("Screen or sign without points: track its corners and select them"), 'INFO', context)
        col.operator("autotrack.plane_from_tracks", icon='MESH_PLANE')


def _draw_advanced(layout, context, clip):
    header, body = layout.panel("autotrack_main_advanced", default_closed=True)
    header.label(text=tr("Advanced"))
    if not body:
        return
    _draw_track_solve_modes(body)
    _draw_tracking(body, context, clip)
    _draw_depth(body, context)
    _draw_scene(body, context)


def _draw_rest(layout, context, clip, step):
    _draw_run(layout, context, clip, step)
    col = layout.column()
    col.enabled = not RunState.running
    if step != "INSTALL_MODEL":
        _draw_depth_install(col, context)
    _draw_walls(col, context)
    _draw_advanced(col, context, clip)


class AUTOTRACK_PT_clip(bpy.types.Panel):
    bl_idname = "AUTOTRACK_PT_clip"
    bl_label = "AutoTrack"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'UI'
    bl_category = CATEGORY

    def draw(self, context):
        layout = self.layout
        clip = utils.get_clip(context)
        step = _draw_step(layout, context, clip)
        _draw_rest(layout, context, clip, step)


class AUTOTRACK_PT_view3d(bpy.types.Panel):
    bl_idname = "AUTOTRACK_PT_view3d"
    bl_label = "AutoTrack"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY

    def draw(self, context):
        layout = self.layout
        s = context.scene.autotrack_pc
        clip = utils.get_clip(context)
        step = _draw_step(layout, context, clip)
        row = layout.row()
        row.enabled = not RunState.running
        row.template_ID(s, "clip", open="clip.open")
        _draw_rest(layout, context, clip, step)


CLASSES = (
    AUTOTRACK_PT_clip,
    AUTOTRACK_PT_view3d,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
