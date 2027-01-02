# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators of AutoTrack Point Cloud."""

import contextlib
import errno
import os
import time

import bpy
import numpy as np
from bpy.props import EnumProperty
from mathutils import Vector

from .i18n import tr
from . import colmap_engine
from . import depth
from . import overlay
from . import scene_setup
from . import utils
from . import wall_objects
from .pipeline import Pipeline, PipelineError
from .utils import RunState

# Events that stay usable while the job runs (viewport navigation only).
_PASS_THROUGH = {
    'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE',
    'WHEELINMOUSE', 'WHEELOUTMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM', 'MOUSEROTATE', 'MOUSESMARTZOOM',
    'TIMER_REPORT', 'TIMERREGION', 'WINDOW_DEACTIVATE',
}


def _solve_clip(context):
    """The clip the current solve belongs to (falls back to the clip that is shown)."""
    settings = context.scene.autotrack_pc
    if settings.result_valid and settings.solved_clip is not None:
        return settings.solved_clip
    return utils.get_clip(context)


def _blad_dysku(ex):
    """Readable message about missing disk space or other file error."""
    if getattr(ex, "errno", None) == errno.ENOSPC:
        return tr("Out of disk space. Free up space or select a different working folder and try again")
    return tr("Failed to write or read file (%s). Check that the disk is connected and the folder allows writing, then try again") % (ex.strerror or ex)


class AUTOTRACK_OT_track_solve(bpy.types.Operator):
    bl_idname = "autotrack.track_solve"
    bl_label = "Track & Solve"
    bl_description = ("Detect features, track them through the whole clip, solve the camera motion and build "
                      "the camera and the point cloud in the 3D viewport")
    bl_options = {'UNDO'}

    mode: EnumProperty(
        items=[
            ('ALL', "Do Everything", "One Click: camera motion, depth mesh, and walls"),
            ('FULL', "Track & Solve", "Detect Points and Track, then Solve Camera"),
            ('SOLVE', "Solve Only", "Solve the camera again from the tracks now on the clip"),
            ('DENSIFY', "Densify Point Cloud", "Add thousands of additional points to the point cloud"),
            ('DEPTH', "Build Depth Mesh", "Build a cohesive, colored mesh of the filmed scene from AI depth"),
        ],
        default='FULL', options={'HIDDEN', 'SKIP_SAVE'})

    _timer = None
    _gen = None
    _pipe = None
    _ctx = None
    _summary = ""
    _note = ""
    _missing = None
    _depth_built = False
    _depth_ready = False

    @classmethod
    def description(cls, _context, properties):
        if properties.mode == 'ALL':
            return (tr("One Click: tracks camera, builds depth mesh from AI model, and detects floor, ceiling, "
                       "and walls as simple objects"))
        if properties.mode == 'SOLVE':
            return (tr("Solve camera again from tracks currently on the clip (use this after manual track "
                       "editing) and rebuild point cloud"))
        if properties.mode == 'DENSIFY':
            return (tr("Add thousands of additional points to the point cloud. They are tracked for a short "
                       "time around a few keyframes and triangulated using the solved camera, which remains "
                       "untouched"))
        if properties.mode == 'DEPTH':
            return (tr("Build a cohesive, colored mesh of the filmed scene: AI model estimates keyframe depth, "
                       "which is scaled to the camera solve and merged into a single surface"))
        return cls.bl_description

    @classmethod
    def poll(cls, context):
        return not RunState.running and utils.get_clip(context) is not None

    # -- life cycle ------------------------------------------------------

    def _begin(self, context):
        clip = utils.get_clip(context)
        settings = context.scene.autotrack_pc
        if self.mode in {'DEPTH', 'DENSIFY'} and settings.result_valid and settings.solved_clip is not None:
            clip = settings.solved_clip  # these add to the scene of the solve
        if clip is None:
            return "Open a movie clip first"
        problem = utils.footage_problem(clip)
        if problem:
            return problem
        settings.clip = clip
        pipe_mode = 'FULL' if self.mode == 'ALL' else self.mode
        use_colmap = pipe_mode == 'FULL' and colmap_engine.wants_colmap(settings)
        if self.mode == 'DENSIFY' and settings.result_engine == 'COLMAP':
            return "Densify is not needed here: the COLMAP solve already has its points"
        self._summary = ""
        self._note = ""
        self._missing = None
        self._depth_built = False
        self._depth_ready = depth.ready(settings)
        if self.mode == 'DEPTH':
            self._ctx = None
            self._pipe = depth.DepthPipeline(context.scene, clip, settings)
            self._gen = self._run_depth_only()
        else:
            self._ctx = utils.ClipContext(context, clip)
            self._ctx.acquire(context)
            if use_colmap:
                self._pipe = colmap_engine.ColmapPipeline(context.scene, clip, settings, self._ctx, mode=pipe_mode)
            else:
                self._pipe = Pipeline(context.scene, clip, settings, self._ctx, mode=pipe_mode)
            if self.mode == 'ALL':
                with_depth = self._depth_ready
            else:
                with_depth = self.mode in {'FULL', 'SOLVE'} and settings.depth_auto and self._depth_ready
            self._gen = self._run_all(context.scene, clip, settings, with_depth)
        RunState.running = True
        RunState.progress = 0.0
        RunState.message = "Starting"
        window_manager = context.window_manager
        RunState.abort = lambda: self._end_without_context(window_manager)
        return None

    def _end_without_context(self, window_manager):
        """_end() for an add-on that is being disabled: no context, no reports."""
        if self._timer is not None:
            window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._gen is not None:
            try:
                with self._override():
                    self._gen.close()
            except Exception:
                self._gen.close()
            self._gen = None
        if self._ctx is not None:
            self._ctx.release()
            self._ctx = None
        try:
            for window in window_manager.windows:
                if window.workspace is not None:
                    window.workspace.status_text_set(None)
        except Exception:  # never fail while unregistering
            pass

    def _override(self):
        return self._ctx.override() if self._ctx is not None else contextlib.nullcontext()

    def _copy_from_device(self, clip):
        """A movie on a phone (read over USB) is copied to the disk first and the clip uses the copy:
        the jobs read the footage many times, also in other processes, and the phone may lock or be
        unplugged meanwhile. The copy goes next to the saved .blend file (folder "footage"), else into
        the work folder. Generator."""
        source = utils.clip_path(clip)
        if clip.source != 'MOVIE' or not utils.on_device(source):
            return
        if bpy.data.filepath:
            folder = os.path.join(os.path.dirname(bpy.data.filepath), "footage")
        else:
            prefs = colmap_engine._preferences()
            folder = os.path.join(utils.work_base(getattr(prefs, "workspace_dir", ""), colmap_engine.ENV_WORKSPACE),
                                  "footage")
        target = os.path.join(folder, os.path.basename(source))
        part = target + ".part"
        try:
            size = os.path.getsize(source)
            if not (os.path.isfile(target) and os.path.getsize(target) == size):
                os.makedirs(folder, exist_ok=True)
                done = 0
                with open(source, "rb") as fin, open(part, "wb") as fout:
                    while True:
                        chunk = fin.read(8 << 20)
                        if not chunk:
                            break
                        fout.write(chunk)
                        done += len(chunk)
                        self._pipe._status(0.0, tr("Copying the video from the phone: %d of %d MB") % (
                            done >> 20, max(1, size >> 20)))
                        yield True
                if done != size:
                    raise OSError(tr("copy has %d of %d bytes") % (done, size))
                os.replace(part, target)
        except OSError as ex:
            if os.path.exists(part):
                os.remove(part)
            raise PipelineError(tr("Failed to copy video from phone (%s). Leave it unlocked and connected, or copy the "
                                   "video to the drive yourself") % (ex.strerror or ex))
        clip.filepath = bpy.path.relpath(target) if bpy.data.filepath else target
        self._note = tr("Video copied from phone to %s") % target
        utils.log(self._note)

    def _run_depth_only(self):
        yield from self._copy_from_device(self._pipe.clip)
        yield from self._pipe.run()
        self._summary = self._pipe.summary
        self._depth_built = self._pipe.succeeded

    def _run_all(self, scene, clip, settings, with_depth):
        """The solve, then (optionally) the depth mesh of the solved shot."""
        # The run may set the scene up for another video before it has a camera for it.
        render = scene.render
        before = [(render, name, getattr(render, name)) for name in
                  ("resolution_x", "resolution_y", "resolution_percentage", "fps", "fps_base")]
        # frame_start twice: Blender moves the other end of the range when one end passes it.
        before += [(scene, name, getattr(scene, name)) for name in ("frame_start", "frame_end")]
        before.append(before[-2])
        try:
            yield from self._copy_from_device(clip)
            yield from self._pipe.run()
        finally:
            if not getattr(self._pipe, "solved", False):  # Esc or an error before there was a new camera
                for owner, name, value in before:
                    setattr(owner, name, value)
        self._summary = self._pipe.summary
        self._missing = getattr(self._pipe, "missing", None)
        if not with_depth or not settings.result_valid:
            if self.mode == 'ALL' and not self._depth_ready:
                self._summary += tr(" | Walls require depth model: click Install Depth Model")
            return
        self._pipe = depth.DepthPipeline(scene, clip, settings)
        try:
            yield from self._pipe.run()
            self._summary += " | " + self._pipe.summary
            self._depth_built = self._pipe.succeeded
        except PipelineError as ex:
            # The solve stands; only the mesh is missing.
            self._summary += tr(" | Depth mesh not built: %s") % ex
            return
        except OSError as ex:
            self._summary += tr(" | Depth mesh not built: %s") % _blad_dysku(ex)
            return
        if self.mode == 'ALL' and self._depth_built:
            try:
                _created, message = wall_objects.detect_in_scene(scene)
                if message:
                    self._summary += " | " + message
            except Exception as ex:
                self._summary += tr(" | Walls not created: %s. Click Detect Walls to try again") % ex
                utils.log("Walls not created:", ex)

    def _end(self, context):
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        if self._gen is not None:
            # Closing runs the clean-up code of the pipeline, which still needs
            # the clip editor context (it may delete helper tracks).
            try:
                with self._override():
                    self._gen.close()
            except Exception:
                self._gen.close()
            self._gen = None
        if self._ctx is not None:
            self._ctx.release()
            self._ctx = None
        RunState.running = False
        RunState.progress = 0.0
        RunState.message = ""
        RunState.abort = None
        workspace = context.workspace
        if workspace is not None:
            workspace.status_text_set(None)
        overlay.invalidate()
        utils.redraw_all()

    def cancel(self, context):
        try:
            self._end(context)
        except Exception as ex:  # the window may already be gone
            RunState.running = False
            utils.log("clean-up after cancel failed:", ex)

    def _report_result(self, context):
        if self._depth_built and not bpy.app.background:
            depth.show_colors_in_solid_view(context)
        summary = self._summary or self._pipe.summary
        if self._note:
            summary = "%s | %s" % (self._note, summary)
        if self._missing:  # first, so that a narrow status bar does not cut it off
            summary = "%s | %s" % (tr("File %s is missing, so the footage ends there. Add the file and click "
                                      "again") % self._missing, summary)
        self.report({'WARNING'} if self._missing else {'INFO'}, "AutoTrack: " + summary)

    # -- blocking execution (scripts, background mode) --------------------

    def execute(self, context):
        error = self._begin(context)
        if error:
            self.report({'ERROR'}, error)
            return {'CANCELLED'}
        failure = None
        try:
            with self._override():
                for _ in self._gen:
                    pass
        except PipelineError as ex:
            failure = str(ex)
        except OSError as ex:
            failure = _blad_dysku(ex)
        finally:
            self._end(context)
        if failure:
            self.report({'ERROR'}, failure)
            return {'CANCELLED'}
        self._report_result(context)
        return {'FINISHED'}

    # -- interactive execution --------------------------------------------

    def invoke(self, context, _event):
        error = self._begin(context)
        if error:
            self.report({'ERROR'}, error)
            return {'CANCELLED'}
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.02, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'ESC' and event.value == 'PRESS':
            self._end(context)
            self.report({'WARNING'}, tr("AutoTrack cancelled"))
            return {'FINISHED'}
        if event.type != 'TIMER':
            return {'PASS_THROUGH'} if event.type in _PASS_THROUGH else {'RUNNING_MODAL'}

        finished = False
        deadline = time.perf_counter() + 0.06
        try:
            with self._override():
                while True:
                    flush = next(self._gen)
                    if flush or time.perf_counter() > deadline:
                        break
        except StopIteration:
            finished = True
        except PipelineError as ex:
            self._end(context)
            self.report({'ERROR'}, str(ex))
            return {'FINISHED'}
        except OSError as ex:
            self._end(context)
            self.report({'ERROR'}, _blad_dysku(ex))
            return {'FINISHED'}
        except Exception:
            self._end(context)
            raise

        if finished:
            self._end(context)
            self._report_result(context)
            return {'FINISHED'}

        RunState.progress = self._pipe.progress
        RunState.message = self._pipe.message
        workspace = context.workspace
        if workspace is not None:
            workspace.status_text_set(tr("AutoTrack  %d%%  |  %s  |  Esc: cancel") % (
                round(100.0 * self._pipe.progress), self._pipe.message))
        utils.redraw_all()
        return {'RUNNING_MODAL'}


class AUTOTRACK_OT_depth_setup(bpy.types.Operator):
    bl_idname = "autotrack.depth_setup"
    bl_label = "Install Depth Model"
    bl_description = ("Download ONNX Runtime and the depth model into the depth folder (set in the add-on "
                      "preferences). Needs an internet connection once")

    model: EnumProperty(
        items=[('NONE', "Runtime Only", ""), ('LARGE', "Large", ""), ('SMALL', "Small", ""),
               ('SCENE', "Model of the Scene", "The model chosen in the AutoTrack panel"),
               ('GPU', "GPU Runtime", "ONNX Runtime for NVIDIA graphics cards (CUDA, Linux); "
                "replaces an installed processor-only runtime")],
        default='SCENE', options={'HIDDEN', 'SKIP_SAVE'})

    _timer = None
    _gen = None
    _job = None

    @classmethod
    def poll(cls, context):
        return not RunState.running

    def _make(self, context):
        model = self.model
        if model == 'GPU':
            self._job = depth.DepthSetup(runtime=True, model=None, gpu=True)
            self._gen = self._job.run()
            return
        if model == 'SCENE':
            model = context.scene.autotrack_pc.depth_model
        self._job = depth.DepthSetup(runtime=True, model=None if model == 'NONE' else model)
        self._gen = self._job.run()

    def _finish(self, context):
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._gen is not None:
            self._gen.close()
            self._gen = None
        RunState.running = False
        RunState.progress = 0.0
        RunState.message = ""
        utils.redraw_all(('VIEW_3D', 'CLIP_EDITOR', 'PREFERENCES'))

    def execute(self, context):
        self._make(context)
        RunState.running = True
        try:
            for _ in self._gen:
                pass
        except PipelineError as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}
        except OSError as ex:
            self.report({'ERROR'}, _blad_dysku(ex))
            return {'CANCELLED'}
        finally:
            self._finish(context)
        self.report({'INFO'}, "AutoTrack: " + self._job.summary)
        return {'FINISHED'}

    def invoke(self, context, _event):
        self._make(context)
        RunState.running = True
        RunState.progress = 0.0
        RunState.message = "Starting"
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.1, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        # Blender ended the operator (its window was closed or a file was loaded).
        utils.log("the depth model setup was interrupted; click Install again to finish it")
        self._finish(context)

    def modal(self, context, event):
        if event.type == 'ESC' and event.value == 'PRESS':
            self._finish(context)
            self.report({'WARNING'}, tr("AutoTrack: download cancelled"))
            return {'FINISHED'}
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        try:
            next(self._gen)
        except StopIteration:
            self._finish(context)
            self.report({'INFO'}, "AutoTrack: " + self._job.summary)
            return {'FINISHED'}
        except PipelineError as ex:
            self._finish(context)
            self.report({'ERROR'}, str(ex))
            return {'FINISHED'}
        except OSError as ex:
            self._finish(context)
            self.report({'ERROR'}, _blad_dysku(ex))
            return {'FINISHED'}
        except Exception:
            self._finish(context)
            raise
        RunState.progress = self._job.progress
        RunState.message = self._job.message
        utils.redraw_all(('VIEW_3D', 'CLIP_EDITOR', 'PREFERENCES'))
        return {'PASS_THROUGH'}


class AUTOTRACK_OT_build_cloud(bpy.types.Operator):
    bl_idname = "autotrack.build_cloud"
    bl_label = "Rebuild Point Cloud"
    bl_description = "Create the point cloud and the camera path again from the current camera solve"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        clip = utils.get_clip(context)
        if clip is None or RunState.running:
            return False
        if context.scene.autotrack_pc.result_engine == 'COLMAP':
            cls.poll_message_set(tr("The scene comes from a COLMAP solve; run Track & Solve again instead"))
            return False
        return utils.camera_tracking_object(clip)[1].reconstruction.is_valid

    def execute(self, context):
        clip = utils.get_clip(context)
        settings = context.scene.autotrack_pc
        _, cam_ob = scene_setup.ensure_rig(context.scene, clip, settings)
        scene_setup.sync_camera(cam_ob.data, clip)
        count = scene_setup.build_cloud(context.scene, clip, settings)
        scene_setup.build_path(context.scene, clip, settings)
        settings.result_points = count
        settings.solved_clip = clip  # camera and cloud now come from this clip's solve
        utils.redraw_all()
        self.report({'INFO'}, tr("Point cloud rebuilt: %d points") % count)
        return {'FINISHED'}


class AUTOTRACK_OT_orient(bpy.types.Operator):
    bl_idname = "autotrack.orient"
    bl_label = "Orient Scene"
    bl_description = ("Turn the solved scene upright again: find the floor in the point cloud, put it on Z = 0 "
                      "and scale the scene by the camera height")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        settings = context.scene.autotrack_pc
        if settings.result_engine == 'COLMAP':
            # The COLMAP solve lives in the scene: camera path and point cloud.
            return (not RunState.running and _solve_clip(context) is not None
                    and scene_setup.can_orient_stored(settings))
        clip = _solve_clip(context)
        return (clip is not None and not RunState.running
                and utils.camera_tracking_object(clip)[1].reconstruction.is_valid)

    def execute(self, context):
        clip = _solve_clip(context)
        settings = context.scene.autotrack_pc
        if settings.result_engine == 'COLMAP':
            text = scene_setup.orient_stored(context.scene, clip, settings)
        else:
            text = scene_setup.auto_orient(context.scene, clip, settings)
        settings.result_message = text
        overlay.invalidate()
        utils.redraw_all()
        self.report({'INFO'}, text)
        return {'FINISHED'}


class AUTOTRACK_OT_frame_cloud(bpy.types.Operator):
    bl_idname = "autotrack.frame_cloud"
    bl_label = "Frame Point Cloud"
    bl_description = "Move the 3D viewports so the whole point cloud is visible"

    @classmethod
    def poll(cls, context):
        ob = context.scene.autotrack_pc.cloud_object
        return utils.scene_has_object(context.scene, ob) and ob.type == 'MESH' and len(ob.data.vertices) > 0

    def execute(self, context):
        ob = context.scene.autotrack_pc.cloud_object
        pos, _, _, _ = scene_setup.read_cloud(ob.data)
        if len(pos) == 0:
            return {'CANCELLED'}
        world = np.array(ob.matrix_world, dtype=np.float64)
        pts = pos.astype(np.float64) @ world[:3, :3].T + world[:3, 3]
        # Frame the bulk of the cloud around its median: a weak solve can leave a
        # few points almost at infinity (millions of units away), which must not
        # push the view so far out that nothing is drawn.
        mid = np.median(pts, axis=0)
        dist = np.linalg.norm(pts - mid, axis=1)
        bulk = pts[dist <= np.percentile(dist, 90.0)]
        lo = np.percentile(bulk, 2.0, axis=0)
        hi = np.percentile(bulk, 98.0, axis=0)
        center = Vector(((lo + hi) * 0.5).tolist())
        radius = max(float(np.linalg.norm(hi - lo)) * 0.5, 0.01)
        view_distance = radius * 2.4
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type != 'VIEW_3D':
                    continue
                space = area.spaces.active
                rv3d = space.region_3d
                if rv3d is None:
                    continue
                if rv3d.view_perspective == 'CAMERA':
                    rv3d.view_perspective = 'PERSP'
                rv3d.view_location = center
                rv3d.view_distance = view_distance
                # Large solves (scene units are arbitrary) would otherwise end beyond the far clipping plane.
                needed = 2.0 * (view_distance + radius)
                if needed > space.clip_end:
                    space.clip_end = needed
                    space.clip_start = max(space.clip_start, needed * 1e-5)
                area.tag_redraw()
        return {'FINISHED'}


class AUTOTRACK_OT_camera_view(bpy.types.Operator):
    bl_idname = "autotrack.camera_view"
    bl_label = "Camera View"
    bl_description = "Look through the solved camera in the 3D viewports (footage in the background)"

    @classmethod
    def poll(cls, context):
        return utils.scene_has_object(context.scene, context.scene.autotrack_pc.camera_object)

    def execute(self, context):
        settings = context.scene.autotrack_pc
        if utils.scene_has_object(context.scene, settings.camera_object):
            context.scene.camera = settings.camera_object
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type != 'VIEW_3D':
                    continue
                rv3d = area.spaces.active.region_3d
                if rv3d is not None:
                    rv3d.view_perspective = 'CAMERA'
                    area.tag_redraw()
        return {'FINISHED'}


class AUTOTRACK_OT_render_over_footage(bpy.types.Operator):
    bl_idname = "autotrack.render_over_footage"
    bl_label = "Render Over Footage"
    bl_description = ("Set up the compositor so that renders come out laid over the original footage, with the "
                      "lens distortion of the solve put back onto the rendered objects (otherwise they slide "
                      "against the footage towards the edges). Turns on Film > Transparent")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        s = context.scene.autotrack_pc
        return (s.solved_clip or s.clip) is not None

    def execute(self, context):
        s = context.scene.autotrack_pc
        clip = s.solved_clip or s.clip
        problem = utils.footage_problem(clip)
        if problem:
            self.report({'WARNING'}, problem)
            return {'CANCELLED'}
        scene_setup.setup_compositing(context.scene, clip)
        if utils.scene_has_object(context.scene, s.camera_object):
            context.scene.camera = s.camera_object
        cam = clip.tracking.camera
        msg = tr("AutoTrack: renders are laid over the footage, lens distortion k1 %.3f put back") % cam.k1
        if context.scene.render.engine != 'CYCLES':
            try:
                context.scene.render.engine = 'CYCLES'
            except TypeError:
                self.report({'WARNING'}, tr("Switch on the Cycles engine, otherwise the walls cover the footage"))
                return {'FINISHED'}
            msg += tr(". Cycles was switched on so that the walls do not cover the footage")
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class AUTOTRACK_OT_add_test_cones(bpy.types.Operator):
    bl_idname = "autotrack.add_test_cones"
    bl_label = "Add Test Cones"
    bl_description = ("Put small cones on well-solved points spread over the picture of the current frame "
                      "(corners, centre, near and far). Play the shot through the solved camera: if the cones "
                      "stay glued to the footage, the solve holds and a sliding object is placed at the wrong "
                      "depth")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        s = context.scene.autotrack_pc
        return utils.scene_has_object(context.scene, s.cloud_object) and \
            utils.scene_has_object(context.scene, s.camera_object)

    def execute(self, context):
        count = scene_setup.add_test_cones(context.scene, context.scene.autotrack_pc)
        if not count:
            self.report({'WARNING'}, tr("No solved points in view for test cones. Move to another frame and try again"))
            return {'CANCELLED'}
        self.report({'INFO'}, tr("AutoTrack: %d test cones on solved points (collection '%s')") % (
            count, scene_setup.TEST_CONES_NAME))
        return {'FINISHED'}


class AUTOTRACK_OT_place_on_points(bpy.types.Operator):
    bl_idname = "autotrack.place_on_points"
    bl_label = "Place on Solved Points"
    bl_description = ("Move the selected objects to the 3D cursor, put onto the plane of the nearest solved "
                      "points (they are accurate to a pixel; the depth mesh can be a few percent off, and on a "
                      "shot with much camera travel that makes objects slide). Set the cursor first, e.g. "
                      "Shift+Right-click on the depth mesh or the point cloud")
    bl_options = {'REGISTER', 'UNDO'}

    align: bpy.props.BoolProperty(name="Align to Surface", default=True,
                                  description="Turn the objects so that their Z axis follows the surface")

    @classmethod
    def poll(cls, context):
        s = context.scene.autotrack_pc
        own = {s.cloud_object, s.camera_object, s.root_object, s.path_object, s.depth_object}
        return utils.scene_has_object(context.scene, s.cloud_object) and \
            any(ob not in own for ob in context.selected_objects)

    def execute(self, context):
        s = context.scene.autotrack_pc
        points, err, length = scene_setup.solved_points(s)
        good = err <= max(1.0, float(np.percentile(err, 75))) if len(err) else err > 0
        target = np.array(context.scene.cursor.location, np.float64)
        found = scene_setup.surface_at(points[good], target)
        if found is None:
            self.report({'WARNING'}, tr("Too few solved points near the 3D cursor. Move the 3D cursor closer to the points"))
            return {'CANCELLED'}
        point, normal, count, spread = found
        cam = s.camera_object
        if cam is not None and float(normal @ (np.array(cam.matrix_world.translation) - point)) < 0.0:
            normal = -normal
        own = {s.cloud_object, s.camera_object, s.root_object, s.path_object, s.depth_object}
        moved = 0
        for ob in context.selected_objects:
            if ob in own:
                continue
            mw = ob.matrix_world.copy()
            if self.align:
                z = (mw.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
                rot = z.rotation_difference(Vector(normal)).to_matrix().to_4x4()
                mw = rot @ mw
            mw.translation = Vector(point)
            ob.matrix_world = mw
            moved += 1
        context.scene.cursor.location = Vector(point)
        self.report({'INFO'}, tr("AutoTrack: %d object(s) on the plane of %d solved points (spread %.3g, moved the cursor "
                                 "by %.3g)") % (moved, count, spread, float(np.linalg.norm(point - target))))
        return {'FINISHED'}


class AUTOTRACK_OT_plane_from_tracks(bpy.types.Operator):
    bl_idname = "autotrack.plane_from_tracks"
    bl_label = "Plane from Tracks"
    bl_description = ("Pin a plane to a surface with no solved points (a screen, a sign, a picture): track its "
                      "corners in the Clip Editor (add a marker on each corner, Ctrl+T), select those tracks "
                      "and click. Their 3D positions come from the solved camera, so the plane sticks to the "
                      "footage. Also adds an empty on every track to pin other objects to")
    bl_options = {'REGISTER', 'UNDO'}

    empties: bpy.props.BoolProperty(name="Empties on Tracks", default=True,
                                    description="Also add an empty at the 3D position of every track")
    follow: bpy.props.BoolProperty(name="Follow Tracks", default=True,
                                   description="Move the empties and the plane's corners in every frame so that they sit exactly on the "
                                               "markers (a corner pin in 3D): the plane covers the tracked corners even where the "
                                               "solved camera is a few pixels off over a long shot. Off: one fixed position for the "
                                               "whole shot")

    @staticmethod
    def _tracks(context):
        s = context.scene.autotrack_pc
        clip = s.solved_clip or s.clip
        if clip is None:
            return None, []
        tracks = utils.camera_tracking_object(clip)[1].tracks
        return clip, [t for t in tracks if t.select and sum(not m.mute for m in t.markers) >= 2]

    @classmethod
    def poll(cls, context):
        s = context.scene.autotrack_pc
        return utils.scene_has_object(context.scene, s.camera_object) and bool(cls._tracks(context)[1])

    @staticmethod
    def _empty(scene, name, location, size):
        old = scene_setup.find_old_object(scene, name)
        if old is not None and old.type == 'EMPTY':
            scene_setup.remove_scene_object(scene, old)
        ob = bpy.data.objects.new(name, None)
        ob.empty_display_type = 'SPHERE'
        ob.empty_display_size = size
        ob.location = Vector(location)
        scene_setup.mark_ours(ob, name)
        scene.collection.objects.link(ob)
        return ob

    def execute(self, context):
        s = context.scene.autotrack_pc
        scene = context.scene
        clip, tracks = self._tracks(context)
        found = scene_setup.triangulate_clip_tracks(scene, s, clip, tracks)
        if found is None:
            self.report({'WARNING'}, tr("Select tracks with markers on 2 or more frames (and a solved camera)"))
            return {'CANCELLED'}
        ok = found["ok"] & (found["angle"] >= 1.0)
        weak = [n for n, good in zip(found["names"], ok) if not good]
        index = np.nonzero(ok)[0]
        points = found["points"][index]
        names = [found["names"][i] for i in index]
        cam = s.camera_object
        cam_pos = np.array(cam.matrix_world.translation)
        frames = np.arange(scene.frame_start, scene.frame_end + 1)
        size = 0.01 * float(np.linalg.norm(points.mean(axis=0) - cam_pos)) if len(points) else 0.1
        follow = self.follow and len(frames) > 1
        made, empties, offsets = [], [], []
        if self.empties or (follow and 3 <= len(points) <= 4):
            for i, name, p in zip(index, names, points):
                ob = self._empty(scene, "%s %s" % (scene_setup.TRACKED_POINT_NAME, name), p, size)
                off = scene_setup.follow_offsets(found, i, clip, frames) if follow else None
                if off is not None:
                    scene_setup.keyframe_locations(ob, frames, p + off)
                made.append(ob)
                empties.append((ob, p))
                offsets.append(off)
        plane = ""
        if len(points) >= 3:
            if len(points) <= 4:
                corners, recipe = scene_setup.rectangle_corners(points)
                if len(points) == 3:
                    a, b, c = recipe[3]
                    ob = self._empty(scene, "%s (4th corner)" % scene_setup.TRACKED_POINT_NAME, corners[3], size)
                    if follow:
                        scene_setup.keyframe_locations(ob, frames, corners[3] + offsets[a] + offsets[c] - offsets[b])
                    made.append(ob)
                    empties.append((ob, corners[3]))
                centre = corners.mean(axis=0)
                normal = np.cross(corners[1] - corners[0], corners[3] - corners[0])
                bend = float(np.abs((corners - centre) @ (normal / np.linalg.norm(normal))).max())
            else:
                corners, normal, bend = scene_setup.plane_through(points)
            ob = scene_setup.add_tracked_plane(scene, corners, None, cam_pos)
            context.view_layer.update()
            if follow and len(points) <= 4:
                scene_setup.hook_vertices(ob, empties)
            made.append(ob)
            plane = tr("; plane %s (corners up to %.3g off one plane%s)") % (
                ob.name, bend, tr(", follows the markers") if follow and len(points) <= 4 else "")
        if not made:
            self.report({'WARNING'}, tr("No track could be placed: the camera barely moves while they are tracked (track them "
                                        "over more frames)"))
            return {'CANCELLED'}
        for ob in context.selected_objects:
            ob.select_set(False)
        for ob in made:
            ob.select_set(True)
        context.view_layer.objects.active = made[-1]
        err = found["error"][ok]
        msg = tr("AutoTrack: %d track(s) placed, error %.2f px (worst %.2f)%s") % (
            len(points), float(err.mean()), float(err.max()), plane)
        if weak:
            msg += "; skipped (seen from too few angles): " + ", ".join(weak)
        jumpy = [n for n, used in zip(np.array(found["names"])[ok], found["used"][ok]) if used < 0.7]
        if jumpy:
            msg += "; markers off their feature in many frames, check: " + ", ".join(jumpy)
        self.report({'WARNING'} if weak or jumpy or float(err.max()) > 3.0 else {'INFO'}, msg)
        return {'FINISHED'}


class AUTOTRACK_OT_detect_walls(bpy.types.Operator):
    bl_idname = "autotrack.detect_walls"
    bl_label = "Detect Walls"
    bl_description = ("Detects floor, ceiling, and walls in the depth mesh and creates simple mesh objects "
                      "from them in the Walls collection")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return not RunState.running

    def execute(self, context):
        if RunState.running:
            return {'CANCELLED'}
        created, message = wall_objects.detect_in_scene(context.scene)
        if not created:
            self.report({'WARNING'}, message)
            return {'CANCELLED'}
        self.report({'INFO'}, message)
        return {'FINISHED'}


CLASSES = (
    AUTOTRACK_OT_track_solve,
    AUTOTRACK_OT_depth_setup,
    AUTOTRACK_OT_build_cloud,
    AUTOTRACK_OT_orient,
    AUTOTRACK_OT_frame_cloud,
    AUTOTRACK_OT_camera_view,
    AUTOTRACK_OT_render_over_footage,
    AUTOTRACK_OT_add_test_cones,
    AUTOTRACK_OT_place_on_points,
    AUTOTRACK_OT_plane_from_tracks,
    AUTOTRACK_OT_detect_walls,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    utils.abort_running_job()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
