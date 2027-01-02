# SPDX-License-Identifier: GPL-3.0-or-later
"""Add-on settings stored on the scene."""

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .i18n import tr
from . import utils

PRESETS = {
    'FAST': {
        "target_features": 150,
        "motion_model": 'Loc',
        "pattern_size": 21,
        "use_normalization": False,
        "track_backwards": False,
        "max_refine_iterations": 3,
    },
    'BALANCED': {
        "target_features": 300,
        "motion_model": 'Affine',
        "pattern_size": 21,
        "use_normalization": False,
        "track_backwards": True,
        "max_refine_iterations": 6,
    },
    # Location-only tracking with a larger pattern. On real handheld phone footage it
    # gave a lower solve error than Balanced (1.05 vs 1.62 px), on clean synthetic
    # footage it is less accurate, so it is a separate choice and not the default.
    'HANDHELD': {
        "target_features": 300,
        "motion_model": 'Loc',
        "pattern_size": 31,
        "use_normalization": False,
        "track_backwards": True,
        "max_refine_iterations": 6,
    },
    'PRECISE': {
        "target_features": 600,
        "motion_model": 'Affine',
        "pattern_size": 21,
        "use_normalization": True,
        "track_backwards": True,
        "max_refine_iterations": 10,
    },
}


def _apply_preset(self, _context):
    for name, value in PRESETS.get(self.preset, {}).items():
        setattr(self, name, value)


def _redraw(_self, _context):
    utils.redraw_all(('VIEW_3D',))


def _invalidate(_self, _context):
    from . import overlay
    overlay.invalidate()
    utils.redraw_all(('VIEW_3D',))


def _get_depth_show(self):
    ob = self.depth_object
    try:
        return ob is not None and not ob.hide_viewport
    except ReferenceError:
        return False


def _set_depth_show(self, value):
    ob = self.depth_object
    try:
        if ob is not None:
            ob.hide_viewport = not value
            ob.hide_render = not value
    except ReferenceError:
        pass


def _get_depth_catcher(self):
    ob = self.depth_object
    try:
        return ob is not None and ob.is_shadow_catcher
    except ReferenceError:
        return False


def _set_depth_catcher(self, value):
    ob = self.depth_object
    try:
        if ob is not None:
            ob.is_shadow_catcher = value
    except ReferenceError:
        pass


class AutoTrackSettings(bpy.types.PropertyGroup):
    # -- what to work on ------------------------------------------------
    clip: PointerProperty(
        name="Clip", type=bpy.types.MovieClip,
        description="Footage to track when no Movie Clip Editor is showing one")

    # -- engine -----------------------------------------------------------
    engine: EnumProperty(
        name="Engine",
        description="Program that tracks the footage and solves the camera",
        items=[
            ('AUTO', "Auto", "COLMAP when it is installed (add-on preferences), otherwise the built-in tracker"),
            ('BLENDER', "Built-in", "Blender's tracker and camera solver"),
            ('COLMAP', "COLMAP", "SIFT features and bundle adjustment of COLMAP: lower error and many more points on real "
                                 "footage. Needs COLMAP installed"),
        ],
        default='AUTO')
    colmap_max_error: FloatProperty(
        name="Max Error", description="Observations with a larger reprojection error (pixels) are removed before the final "
                                         "bundle adjustment of COLMAP",
        default=1.0, min=0.3, max=10.0, precision=2)
    colmap_overlap: IntProperty(
        name="Frame Overlap", description="Each frame is matched with this many following frames. On long shots keyframes are at "
                                        "most this many frames apart",
        default=15, min=3, max=100)
    colmap_mapper: EnumProperty(
        name="Reconstruction", description="How COLMAP builds the camera path from the matched frames",
        items=[
            ('AUTO', "Auto", "Incremental reconstruction; when it misses frames, the global mapper takes over"),
            ('INCREMENTAL', "Incremental", "Only COLMAP's incremental mapper: frame by frame (on long shots: keyframes first, then "
                                           "the frames in between), as in version 1.3"),
            ('GLOBAL', "Global", "COLMAP's global mapper (GLOMAP) first: all frames at once. The incremental mapper takes "
                                   "over when it misses frames"),
        ],
        default='AUTO')
    colmap_features: EnumProperty(
        name="Features", description="Image features that COLMAP finds and matches between the frames",
        items=[
            ('SIFT', "SIFT", "Classic SIFT features: fast on any computer, the most tested choice"),
            ('ALIKED', "ALIKED", "Learned ALIKED features (a neural network): an alternative when SIFT loses the shot. "
                                 "About 3 times slower than SIFT on the processor; fast on an NVIDIA card. Downloads 3 MB "
                                 "once"),
        ],
        default='SIFT')
    colmap_dense_features: BoolProperty(
        name="More Features", description="Find about twice as many SIFT points per frame and match them guided by the geometry: "
                                         "frames blurred by fast moves keep more points, so the camera holds better there (on a "
                                         "handheld phone clip the worst slips fell by about a quarter). The solve takes about "
                                         "twice as long",
        default=False)
    colmap_lightglue: BoolProperty(
        name="LightGlue", description="Match the ALIKED features with the LightGlue network instead of nearest neighbours: "
                                      "about 50% more matches, but about 30 times slower (0.4 s per frame pair on an RTX "
                                      "3060). Only on an NVIDIA card. Downloads 46 MB once",
        default=False)
    colmap_keep_files: BoolProperty(
        name="Keep COLMAP Files", description="Keep the written frames and the COLMAP project after a successful solve (they are "
                                           "deleted otherwise)",
        default=False)
    colmap_smooth_path: BoolProperty(
        default=True,
        name="Smooth Motion",
        description="Removes camera shake and jumps. Disable if the camera no longer matches the image accurately")

    # -- quality ----------------------------------------------------------
    preset: EnumProperty(
        name="Quality",
        description="Starting point for the tracking settings",
        items=[
            ('FAST', "Fast", "Fewer features and a simple motion model: quick preview solve"),
            ('BALANCED', "Balanced", "Good accuracy for most handheld, dolly and drone shots"),
            ('PRECISE', "Precise", "Many features, lighting compensation and more refinement passes"),
            ('HANDHELD', "Handheld", "Handheld phone footage with motion blur and noise: location-only tracking with a larger "
                                    "pattern. Less accurate than Balanced on clean or strongly distorted footage"),
        ],
        default='BALANCED', update=_apply_preset)
    target_features: IntProperty(
        name="Features", description="Number of points kept alive on every frame. More points give a denser point cloud and a "
                                  "more stable solve, but take longer",
        default=300, min=20, max=5000, soft_max=1500)
    detect_threshold: FloatProperty(
        name="Threshold", description="Corner strength needed for a feature. It is lowered automatically when the footage does "
                                             "not provide enough features",
        default=0.3, min=0.0002, max=10.0, precision=4)
    motion_model: EnumProperty(
        name="Motion Model", description="How a tracked pattern is allowed to deform between frames",
        items=[
            ('Loc', "Location", "Translation only: fastest, tracks break sooner"),
            ('LocRot', "Location + Rotation", "Translation and Rotation"),
            ('LocScale', "Location + Scale", "Translation and Scale"),
            ('LocRotScale', "Location + Rotation + Scale", "Translation, Rotation and Scale"),
            ('Affine', "Affine", "Handles rotation, scale and skew: long, precise tracks"),
            ('Perspective', "Perspective", "Full perspective deformation: for large flat patterns"),
        ],
        default='Affine')
    pattern_match: EnumProperty(
        name="Match", description="What the pattern is compared with in each frame",
        items=[
            ('KEYFRAME', "Keyframe", "Compare with the frame the feature was detected on: no drift"),
            ('PREV_FRAME', "Previous Frame", "Compare with the previous frame: longer tracks that may drift"),
        ],
        default='KEYFRAME')
    pattern_size: IntProperty(
        name="Pattern Size", description="Size of the tracked pattern in pixels (for 1920 px wide footage)",
        default=21, min=7, max=201)
    search_size: IntProperty(
        name="Search Size", description="Size of the area searched for the pattern on the next frame (for 1920 px wide footage). "
                                    "Increase it for fast camera motion",
        default=91, min=21, max=801)
    scale_with_resolution: BoolProperty(
        name="Scale to Size", description="Scale pattern and search size with the width of the footage",
        default=True)
    correlation_min: FloatProperty(
        name="Correlation", description="Minimum similarity for a track to continue. Higher is stricter",
        default=0.75, min=0.3, max=0.99)
    use_normalization: BoolProperty(
        name="Normalize Lighting", description="Compensate brightness changes while tracking (slower)",
        default=False)
    track_backwards: BoolProperty(
        name="Track Backwards", description="Also track features found later in the shot back in time, which gives longer tracks and "
                                           "a tighter solve",
        default=True)
    redetect_ratio: FloatProperty(
        name="Redetect Below", description="New features are detected when the number of active tracks falls below this fraction of "
                                            "the feature count",
        default=0.75, min=0.2, max=0.98, subtype='FACTOR')
    redetect_interval: IntProperty(
        name="Redetect Every", description="Minimum number of frames between two feature detections",
        default=4, min=1, max=100)
    min_track_length: IntProperty(
        name="Min Length", description="Tracks shorter than this many frames are discarded",
        default=10, min=3, max=500)
    use_epipolar_filter: BoolProperty(
        name="Reject Moving", description="Before solving, remove tracks that do not move like the static scene (people, cars, "
                                            "reflections)",
        default=True)
    epipolar_threshold: FloatProperty(
        name="Reject Above", description="Allowed deviation from the camera motion in pixels (for 1920 px wide footage)",
        default=3.0, min=0.5, max=50.0)
    clear_existing: BoolProperty(
        name="Replace Tracks", description="Delete the tracks already on the clip before tracking",
        default=True)
    use_scene_range: BoolProperty(
        name="Scene Range", description="Track only the frame range of the scene instead of the whole clip",
        default=False)
    match_scene: BoolProperty(
        name="Match Scene to Clip", description="Set resolution, frame rate and frame range of the scene from the footage",
        default=True)

    # -- solve ------------------------------------------------------------
    tripod: BoolProperty(
        name="Tripod Shot", description="The camera only rotates and does not move. No depth can be reconstructed in that case, "
                                       "the points end up on a sphere around the camera",
        default=False)
    auto_tripod: BoolProperty(
        name="Detect Tripod", description="Switch to the tripod solver automatically when the camera turns out to rotate without "
                                          "moving",
        default=True)
    focal_mode: EnumProperty(
        name="Lens Info",
        description="How much is known about the lens",
        items=[
            ('FIXED', "Exact", "The focal length and sensor width above are exact and are not changed"),
            ('REFINE', "Approximate", "Start from the focal length above and let the solver improve it"),
            ('SEARCH', "Auto", "Detect the lens from the footage: the field of view is searched from phone ultra-wide "
                               "to long tele, so the sensor size does not need to be known (slower)"),
        ],
        default='SEARCH')
    refine_distortion: BoolProperty(
        name="Refine Distortion", description="Estimate radial lens distortion (K1, K2). It is only kept when it clearly improves the "
                                              "solve",
        default=True)
    refine_principal: BoolProperty(
        name="Refine Center", description="Estimate the optical center of the lens. Only useful for cropped or stabilized footage",
        default=False)
    target_error: FloatProperty(
        name="Target Error", description="Solve error in pixels to aim for. The worst tracks are removed and the camera is solved "
                                            "again until this error is reached",
        default=0.3, min=0.05, max=10.0, precision=2)
    max_refine_iterations: IntProperty(
        name="Passes", description="Maximum number of clean-up and re-solve passes",
        default=6, min=0, max=30)
    min_keep_ratio: FloatProperty(
        name="Keep at Least", description="Fraction of the solved tracks that refinement is never allowed to remove",
        default=0.4, min=0.1, max=1.0, subtype='FACTOR')

    # -- scene ------------------------------------------------------------
    auto_orient: BoolProperty(
        name="Orient Scene", description="Turn the solved scene upright (Z up) after solving",
        default=True)
    detect_floor: BoolProperty(
        name="Detect Floor", description="Look for the ground plane in the point cloud and put it on Z = 0",
        default=True)
    use_camera_height: BoolProperty(
        name="Use Camera Height", description="Scale the scene so the camera is this high above the floor",
        default=True)
    camera_height: FloatProperty(
        name="Camera Height", description="Typical height of the camera above the floor",
        default=1.6, min=0.01, soft_max=200.0, subtype='DISTANCE', unit='LENGTH')

    # -- point cloud --------------------------------------------------------
    cloud_max_error: FloatProperty(
        name="Max Point Error", description="Points with a larger reprojection error (pixels) are left out of the point cloud. 0 "
                                          "keeps everything",
        default=2.0, min=0.0, max=100.0)
    use_footage_colors: BoolProperty(
        name="Footage Colors", description="Give every point the color of the footage at its track",
        default=True)
    densify_keyframes: IntProperty(
        name="Key Frames", description="Number of frames, spread over the shot, around which extra points are detected and "
                                            "tracked",
        default=8, min=1, max=200)
    densify_features: IntProperty(
        name="Points / Frame", description="Number of extra features detected on every key frame. Only the ones that triangulate "
                                             "precisely end up in the point cloud",
        default=1000, min=50, max=30000, soft_max=6000)
    densify_range: IntProperty(
        name="Track Range", description="Number of frames the extra points are tracked in each direction. 0 picks the range "
                                              "automatically from the camera motion",
        default=0, min=0, max=500)
    densify_parallax: FloatProperty(
        name="Parallax", description="Viewing angle (degrees) the automatic track range aims for. A larger angle gives more "
                                      "precise depth but takes longer",
        default=8.0, min=0.5, max=45.0)
    densify_min_angle: FloatProperty(
        name="Min Angle", description="Points seen under a smaller angle (degrees) are discarded: their depth is too uncertain",
        default=3.0, min=0.05, max=30.0)
    densify_max_error: FloatProperty(
        name="Max Error", description="Points with a larger reprojection error (pixels) are discarded",
        default=1.0, min=0.05, max=20.0)
    show_overlay: BoolProperty(
        name="Show Point Cloud", description="Draw the point cloud in the 3D viewports",
        default=True, update=_redraw)
    point_size: FloatProperty(
        name="Point Size", description="Size of the points in pixels",
        default=5.0, min=1.0, max=40.0, update=_redraw)
    color_mode: EnumProperty(
        name="Color", description="How the points are colored",
        items=[
            ('FOOTAGE', "Footage", "Color sampled from the footage"),
            ('ERROR', "Error", "Green for precise points, red for points with a large reprojection error"),
            ('HEIGHT', "Height", "Color ramp along the world Z axis"),
            ('UNIFORM', "Single Color", "One color for all points"),
        ],
        default='FOOTAGE', update=_invalidate)
    uniform_color: FloatVectorProperty(
        name="Point Color", subtype='COLOR', size=3, min=0.0, max=1.0,
        default=(1.0, 0.55, 0.1), update=_invalidate)
    in_front: BoolProperty(
        name="In Front", description="Draw the points on top of all geometry",
        default=False, update=_redraw)

    # -- depth mesh ----------------------------------------------------------
    depth_auto: BoolProperty(
        name="Build after Solve", description="Build the depth mesh right after Track & Solve (when the depth model is installed)",
        default=True)
    depth_model: EnumProperty(
        name="Model", description="AI model that estimates the depth of the key frames",
        items=[
            ('LARGE', "Large", "Depth Anything 3 Large: the most detailed and consistent depth (656 MB download, best "
                               "with a graphics card)"),
            ('SMALL', "Small", "Depth Anything 2 Small: quicker on the processor, less detail (95 MB download)"),
        ],
        default='LARGE')
    depth_frames: IntProperty(
        name="Key Frames", description="Frames of the shot, spread over its length and the camera path, whose depth is fused "
                                            "into the mesh. More frames cover more of the scene",
        default=30, min=2, max=300, soft_max=120)
    depth_detail: EnumProperty(
        name="Detail", description="Size of the cells the depth is fused in. Finer cells give a more detailed mesh with "
                                        "more faces and take longer",
        items=[
            ('LOW', "Low", "Coarse and quick (up to 8 million cells)"),
            ('MEDIUM', "Medium", "Up to 20 million cells"),
            ('HIGH', "High", "Fine (up to 40 million cells, about 0.5 GB of memory)"),
            ('ULTRA', "Ultra", "Finest (up to 80 million cells, about 1 GB of memory)"),
        ],
        default='HIGH')
    depth_range: FloatProperty(
        name="Range", description="How far the mesh reaches, as a multiple of the distance of the far solved points. "
                                    "Larger values keep more of the background",
        default=2.5, min=1.0, max=20.0)
    depth_use_gpu: BoolProperty(
        name="Use Graphics Card", description="Run the depth model on the graphics card (DirectML on Windows, CUDA on Linux with an "
                                            "NVIDIA card and the GPU runtime). Off: the processor, much slower",
        default=True)
    depth_show: BoolProperty(
        name="Show Depth Mesh", description="Show the depth mesh in the viewports and in renders",
        get=_get_depth_show, set=_set_depth_show)
    depth_shadow_catcher: BoolProperty(
        name="Shadow Catcher", description="The depth mesh is not rendered itself, it only catches the shadows of the objects you "
                                          "add, to put them over the footage (Cycles; turn on Film > Transparent). On for a new "
                                          "depth mesh",
        get=_get_depth_catcher, set=_set_depth_catcher)
    depth_keep_files: BoolProperty(
        name="Keep Files", description="Keep the key frames and the depth job in the work folder",
        default=False)

    # -- walls ---------------------------------------------------------------
    walls_sensitivity: FloatProperty(
        name="Sensitivity",
        description="How readily walls are detected from the depth mesh. A higher value finds more walls "
                    "(including less visible ones), a lower one finds only the most distinct",
        default=0.5, min=0.0, max=1.0, subtype='FACTOR', precision=2)

    walls_tidy: BoolProperty(
        name="Straighten Room", default=True,
        description="Sets walls straight, connects their pieces and corners, and extends them up from the "
                    "floor. Disable if the room has an unusual shape and walls drift from the image")

    # -- objects owned by the add-on ---------------------------------------
    collection: PointerProperty(type=bpy.types.Collection)
    root_object: PointerProperty(type=bpy.types.Object)
    camera_object: PointerProperty(type=bpy.types.Object)
    cloud_object: PointerProperty(type=bpy.types.Object)
    path_object: PointerProperty(type=bpy.types.Object)
    depth_object: PointerProperty(type=bpy.types.Object)
    depth_message: StringProperty(default="")
    cloud_has_color: BoolProperty(default=False)
    # Made before the last solve, whose camera differs in layout and scale. False by default: old files stay as they were.
    depth_outdated: BoolProperty(default=False)
    walls_outdated: BoolProperty(default=False)

    # -- last result --------------------------------------------------------
    result_valid: BoolProperty(default=False)
    result_error: FloatProperty(default=0.0)
    result_filled: IntProperty(default=0)
    result_frames: IntProperty(default=0)
    result_tracks: IntProperty(default=0)
    result_points: IntProperty(default=0)
    result_message: StringProperty(default="")
    result_focal_eq: FloatProperty(default=0.0)
    result_lens: StringProperty(default="")
    result_distortion: StringProperty(default="")
    result_device: StringProperty(default="")
    result_engine: StringProperty(default="")
    # The clip the current solve (camera, cloud) belongs to: Build Depth Mesh uses
    # its footage even when the Movie Clip Editor shows another clip.
    solved_clip: PointerProperty(type=bpy.types.MovieClip)


class AutoTrackPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    colmap_path: StringProperty(
        name="COLMAP", subtype='FILE_PATH',
        description="COLMAP folder, COLMAP.bat or the colmap program (https://colmap.github.io)")
    workspace_dir: StringProperty(
        name="Work Folder", subtype='DIR_PATH',
        description="Where the frames, the COLMAP project and the depth jobs are written while solving. "
                    "Empty: the system temporary folder on Windows, ~/.cache/autotrack on Linux, "
                    "~/Library/Caches/autotrack on macOS")
    depth_dir: StringProperty(
        name="Depth Folder", subtype='DIR_PATH',
        description="Where ONNX Runtime and the depth models are installed (the add-on's own data folder "
                    "when empty)")

    def draw(self, _context):
        from . import colmap_engine
        from . import depth
        from .utils import RunState
        layout = self.layout
        layout.prop(self, "colmap_path")
        layout.prop(self, "workspace_dir")
        found = colmap_engine.find_colmap()
        if found:
            layout.label(text=tr("COLMAP found: ") + found, icon='CHECKMARK')
        else:
            layout.label(text=tr("COLMAP not found: the built-in tracker is used"), icon='INFO')

        box = layout.box()
        box.label(text=tr("Depth Mesh"), icon='MESH_GRID')
        box.prop(self, "depth_dir")
        col = box.column(align=True)
        col.label(text=tr("Folder: ") + depth.depth_folder())
        nvidia = depth.nvidia_linux()
        if depth.runtime_ready():
            if depth.gpu_runtime_ready():
                col.label(text=tr("ONNX Runtime installed (NVIDIA CUDA)"), icon='CHECKMARK')
            elif nvidia:
                col.label(text=tr("ONNX Runtime installed (processor only, the NVIDIA card is not used)"),
                          icon='CHECKMARK')
            else:
                col.label(text=tr("ONNX Runtime installed"), icon='CHECKMARK')
        else:
            col.label(text=tr("ONNX Runtime not installed (about %d MB%s)") % (
                depth.runtime_size_mb(), tr(", with the NVIDIA CUDA libraries") if nvidia else ""), icon='ERROR')
        for key, info in depth.MODELS.items():
            if depth.model_ready(key):
                col.label(text=tr("%s: downloaded") % info["label"], icon='CHECKMARK')
            else:
                col.label(text=tr("%s not downloaded (%d MB)") % (info["label"], info["size_mb"]), icon='DOT')
        if RunState.running:
            box.progress(factor=max(0.0, min(1.0, RunState.progress)), text=RunState.message)
            return
        row = box.row(align=True)
        op = row.operator("autotrack.depth_setup", text=tr("Install Runtime"), icon='IMPORT')
        op.model = 'NONE'
        for key in depth.MODELS:
            op = row.operator("autotrack.depth_setup", text=tr("Download: %s") % key.title(), icon='IMPORT')
            op.model = key
        if nvidia and depth.runtime_ready() and not depth.gpu_runtime_ready():
            op = box.operator("autotrack.depth_setup", text=tr("Install GPU Runtime for NVIDIA (about %d MB)")
                              % depth.GPU_RUNTIME_MB, icon='IMPORT')
            op.model = 'GPU'
        box.label(text=tr("Models: Depth Anything 3 Mono Large and Depth Anything 2 Small, both Apache 2.0"), icon='INFO')


def register():
    bpy.utils.register_class(AutoTrackSettings)
    bpy.utils.register_class(AutoTrackPreferences)
    bpy.types.Scene.autotrack_pc = PointerProperty(type=AutoTrackSettings)


def unregister():
    del bpy.types.Scene.autotrack_pc
    bpy.utils.unregister_class(AutoTrackPreferences)
    bpy.utils.unregister_class(AutoTrackSettings)
