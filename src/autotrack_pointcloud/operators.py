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
    """Czytelny komunikat o braku miejsca lub innym błędzie pliku."""
    if getattr(ex, "errno", None) == errno.ENOSPC:
        return "Zabrakło miejsca na dysku. Zwolnij miejsce albo wybierz inny folder roboczy i spróbuj ponownie"
    return "Nie udało się zapisać lub odczytać pliku (%s)" % (ex.strerror or ex)


class AUTOTRACK_OT_track_solve(bpy.types.Operator):
    bl_idname = "autotrack.track_solve"
    bl_label = "Śledź i dopasuj"
    bl_description = ("Wykryj punkty, śledź je przez cały klip, dopasuj ruch kamery "
                      "i zbuduj kamerę oraz chmurę punktów w widoku 3D")
    bl_options = {'UNDO'}

    mode: EnumProperty(
        items=[
            ('ALL', "Zrób wszystko", "Jednym kliknięciem: ruch kamery, siatka głębi i ściany"),
            ('FULL', "Śledź i dopasuj", "Wykryj punkty i śledź je, a następnie dopasuj kamerę"),
            ('SOLVE', "Tylko dopasowanie", "Dopasuj kamerę ponownie ze ścieżek znajdujących się obecnie na klipie"),
            ('DENSIFY', "Zagęść chmurę punktów", "Dodaj tysiące dodatkowych punktów do chmury punktów"),
            ('DEPTH', "Zbuduj siatkę głębi", "Zbuduj spójną, kolorową siatkę filmowanej sceny z głębi AI"),
        ],
        default='FULL', options={'HIDDEN', 'SKIP_SAVE'})

    _timer = None
    _gen = None
    _pipe = None
    _ctx = None
    _summary = ""
    _note = ""
    _depth_built = False
    _depth_ready = False

    @classmethod
    def description(cls, _context, properties):
        if properties.mode == 'ALL':
            return ("Jednym kliknięciem: śledzi kamerę, buduje siatkę głębi z modelu AI "
                    "i wykrywa podłogę, sufit i ściany jako proste obiekty")
        if properties.mode == 'SOLVE':
            return ("Dopasuj kamerę ponownie ze ścieżek znajdujących się obecnie na klipie "
                    "(użyj tego po ręcznej edycji ścieżek) i przebuduj chmurę punktów")
        if properties.mode == 'DENSIFY':
            return ("Dodaj tysiące dodatkowych punktów do chmury punktów. Są one śledzone przez krótki "
                    "czas wokół kilku klatek kluczowych i triangulowane za pomocą dopasowanej kamery, "
                    "która pozostaje nienaruszona")
        if properties.mode == 'DEPTH':
            return ("Zbuduj spójną, kolorową siatkę filmowanej sceny: model AI szacuje głębię "
                    "klatek kluczowych, która jest skalowana do dopasowania kamery i łączona w jedną powierzchnię")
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
            return "Densify works on a solve of the built-in engine; the COLMAP solve already has its points"
        self._summary = ""
        self._note = ""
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
                        self._pipe._status(0.0, "Kopiowanie wideo z telefonu: %d z %d MB" % (
                            done >> 20, max(1, size >> 20)))
                        yield True
                if done != size:
                    raise OSError("kopia ma %d z %d bajtów" % (done, size))
                os.replace(part, target)
        except OSError as ex:
            if os.path.exists(part):
                os.remove(part)
            raise PipelineError("Nie udało się skopiować wideo z telefonu (%s). Zostaw go odblokowanego i podłączonego, "
                                "lub skopiuj wideo na dysk samodzielnie" % (ex.strerror or ex))
        clip.filepath = bpy.path.relpath(target) if bpy.data.filepath else target
        self._note = "Wideo skopiowane z telefonu do %s" % target
        utils.log(self._note)

    def _run_depth_only(self):
        yield from self._copy_from_device(self._pipe.clip)
        yield from self._pipe.run()
        self._summary = self._pipe.summary
        self._depth_built = self._pipe.succeeded

    def _run_all(self, scene, clip, settings, with_depth):
        """The solve, then (optionally) the depth mesh of the solved shot."""
        yield from self._copy_from_device(clip)
        yield from self._pipe.run()
        self._summary = self._pipe.summary
        if not with_depth or not settings.result_valid:
            if self.mode == 'ALL' and not self._depth_ready:
                self._summary += " | Ściany wymagają modelu głębi: kliknij Install Depth Model"
            return
        self._pipe = depth.DepthPipeline(scene, clip, settings)
        try:
            yield from self._pipe.run()
            self._summary += " | " + self._pipe.summary
            self._depth_built = self._pipe.succeeded
        except PipelineError as ex:
            # The solve stands; only the mesh is missing.
            self._summary += " | Nie zbudowano siatki głębi: %s" % ex
            return
        except OSError as ex:
            self._summary += " | Nie zbudowano siatki głębi: %s" % _blad_dysku(ex)
            return
        if self.mode == 'ALL' and self._depth_built:
            try:
                _created, message = wall_objects.detect_in_scene(scene)
                if message:
                    self._summary += " | " + message
            except Exception as ex:
                self._summary += " | Ściany nie powstały: %s" % ex
                utils.log("Ściany nie powstały:", ex)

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
        self.report({'INFO'}, "AutoTrack: " + summary)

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
            self.report({'WARNING'}, "Anulowano AutoTrack")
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
            workspace.status_text_set("AutoTrack  %d%%  |  %s  |  Esc: anuluj" % (
                round(100.0 * self._pipe.progress), self._pipe.message))
        utils.redraw_all()
        return {'RUNNING_MODAL'}


class AUTOTRACK_OT_depth_setup(bpy.types.Operator):
    bl_idname = "autotrack.depth_setup"
    bl_label = "Zainstaluj model głębi"
    bl_description = ("Pobierz środowisko ONNX Runtime oraz model głębi do folderu głębi "
                      "(ustawionego w preferencjach dodatku). Wymaga jednorazowego połączenia z internetem")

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
            self.report({'WARNING'}, "AutoTrack: pobieranie anulowane")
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
    bl_label = "Przebuduj chmurę punktów"
    bl_description = "Utwórz ponownie chmurę punktów oraz ścieżkę kamery z obecnego dopasowania kamery"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        clip = utils.get_clip(context)
        if clip is None or RunState.running:
            return False
        if context.scene.autotrack_pc.result_engine == 'COLMAP':
            cls.poll_message_set("Scena pochodzi z dopasowania COLMAP; zamiast tego uruchom ponownie Śledź i dopasuj")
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
        self.report({'INFO'}, "Chmura punktów przebudowana: %d punktów" % count)
        return {'FINISHED'}


class AUTOTRACK_OT_orient(bpy.types.Operator):
    bl_idname = "autotrack.orient"
    bl_label = "Ustaw orientację sceny"
    bl_description = ("Wyrównaj dopasowaną scenę do pionu: znajdź podłogę w chmurze punktów, "
                      "umieść ją na Z = 0 i wyskaluj scenę według wysokości kamery")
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
    bl_label = "Dopasuj widok chmury punktów"
    bl_description = "Przesuń widoki 3D, aby była widoczna cała chmura punktów"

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
    bl_label = "Widok kamery"
    bl_description = "Patrz przez dopasowaną kamerę w widokach 3D (wideo w tle)"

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
    bl_label = "Render na tle wideo"
    bl_description = ("Skonfiguruj kompozytor tak, aby rendery nakładały się na oryginalny materiał, z "
                      "przywróconą dystorsją obiektywu na renderowanych obiektach (w przeciwnym razie ślizgają się "
                      "po materiale w kierunku krawędzi). Włącza Film > Przezroczysty i silnik Cycles")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        s = context.scene.autotrack_pc
        return (s.solved_clip or s.clip) is not None

    def execute(self, context):
        s = context.scene.autotrack_pc
        clip = s.solved_clip or s.clip
        scene_setup.setup_compositing(context.scene, clip)
        if utils.scene_has_object(context.scene, s.camera_object):
            context.scene.camera = s.camera_object
        cam = clip.tracking.camera
        msg = "AutoTrack: rendery są nakładane na materiał filmowy, zniekształcenie obiektywu k1 %.3f przywrócone" % cam.k1
        if context.scene.render.engine != 'CYCLES':
            try:
                context.scene.render.engine = 'CYCLES'
            except TypeError:
                self.report({'WARNING'}, "Włącz silnik Cycles, bo inaczej ściany zasłonią film")
                return {'FINISHED'}
            msg += ". Włączono silnik Cycles, żeby ściany nie zasłaniały filmu"
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class AUTOTRACK_OT_add_test_cones(bpy.types.Operator):
    bl_idname = "autotrack.add_test_cones"
    bl_label = "Dodaj stożki testowe"
    bl_description = ("Umieść małe stożki na dobrze dopasowanych punktach rozproszonych po obrazie bieżącej klatki "
                      "(narożniki, środek, blisko i daleko). Odtwórz ujęcie przez dopasowaną kamerę: jeśli stożki pozostają "
                      "przyklejone do materiału filmowego, dopasowanie jest poprawne, a obiekt ślizgowy znajduje się na złej głębokości")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        s = context.scene.autotrack_pc
        return utils.scene_has_object(context.scene, s.cloud_object) and \
            utils.scene_has_object(context.scene, s.camera_object)

    def execute(self, context):
        count = scene_setup.add_test_cones(context.scene, context.scene.autotrack_pc)
        if not count:
            self.report({'WARNING'}, "Brak dopasowanych punktów w widoku dla stożków testowych")
            return {'CANCELLED'}
        self.report({'INFO'}, "AutoTrack: %d stożków testowych na dopasowanych punktach (kolekcja '%s')" % (
            count, scene_setup.TEST_CONES_NAME))
        return {'FINISHED'}


class AUTOTRACK_OT_place_on_points(bpy.types.Operator):
    bl_idname = "autotrack.place_on_points"
    bl_label = "Umieść na punktach"
    bl_description = ("Przesuń zaznaczone obiekty do kursora 3D, umieść je na płaszczyźnie najbliższych dopasowanych punktów "
                      "(są dokładne co do piksela; siatka głębi może odbiegać o kilka procent, a przy ujęciach z dużym "
                      "ruchem kamery powoduje to ślizganie się obiektów). Najpierw ustaw kursor, np. Shift+Prawy klik na "
                      "siatce głębi lub chmurze punktów")
    bl_options = {'REGISTER', 'UNDO'}

    align: bpy.props.BoolProperty(name="Wyrównaj do powierzchni", default=True,
                                  description="Obróć obiekty tak, aby ich oś Z była zgodna z powierzchnią")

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
            self.report({'WARNING'}, "Za mało dopasowanych punktów w pobliżu kursora 3D")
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
        self.report({'INFO'}, "AutoTrack: obiekty na płaszczyźnie: %d, z dopasowanych punktów: %d (rozrzut %.3g, przesunięto "
                              "kursor o %.3g)" % (moved, count, spread, float(np.linalg.norm(point - target))))
        return {'FINISHED'}


class AUTOTRACK_OT_plane_from_tracks(bpy.types.Operator):
    bl_idname = "autotrack.plane_from_tracks"
    bl_label = "Płaszczyzna ze ścieżek"
    bl_description = ("Przypnij płaszczyznę do powierzchni bez dopasowanych punktów (ekran, szyld, obraz): śledź jej "
                      "narożniki w Edytorze Klipów (dodaj znacznik na każdym narożniku, Ctrl+T), zaznacz te ścieżki i "
                      "kliknij. Ich pozycje 3D pochodzą z dopasowanej kamery, dzięki czemu płaszczyzna trzyma się materiału filmowego. "
                      "Dodaje również pusty obiekt na każdej ścieżce, aby przypiąć do nich inne obiekty")
    bl_options = {'REGISTER', 'UNDO'}

    empties: bpy.props.BoolProperty(name="Puste obiekty na ścieżkach", default=True,
                                    description="Dodaj również pusty obiekt w pozycji 3D każdej ścieżki")
    follow: bpy.props.BoolProperty(name="Podążaj za ścieżkami", default=True,
                                   description="Przesuwaj puste obiekty i narożniki płaszczyzny w każdej klatce, aby "
                                               "znajdowały się dokładnie na znacznikach (przypięcie narożnika w 3D): płaszczyzna pokrywa "
                                               "śledzone narożniki nawet tam, gdzie dopasowana kamera myli się o kilka pikseli na "
                                               "przestrzeni długiego ujęcia. Wyłączone: jedna stała pozycja dla całego ujęcia")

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
        old = bpy.data.objects.get(name)
        if old is not None and old.type == 'EMPTY':
            bpy.data.objects.remove(old)
        ob = bpy.data.objects.new(name, None)
        ob.empty_display_type = 'SPHERE'
        ob.empty_display_size = size
        ob.location = Vector(location)
        scene.collection.objects.link(ob)
        return ob

    def execute(self, context):
        s = context.scene.autotrack_pc
        scene = context.scene
        clip, tracks = self._tracks(context)
        found = scene_setup.triangulate_clip_tracks(scene, s, clip, tracks)
        if found is None:
            self.report({'WARNING'}, "Zaznacz ścieżki ze znacznikami na co najmniej 2 klatkach (kamera musi być dopasowana)")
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
            plane = "; płaszczyzna %s (narożniki odchylone do %.3g od jednej płaszczyzny%s)" % (
                ob.name, bend, ", śledzi znaczniki" if follow and len(points) <= 4 else "")
        if not made:
            self.report({'WARNING'}, "Nie udało się umieścić żadnej ścieżki: kamera prawie się na nich nie porusza "
                                     "(śledź je przez większą liczbę klatek)")
            return {'CANCELLED'}
        for ob in context.selected_objects:
            ob.select_set(False)
        for ob in made:
            ob.select_set(True)
        context.view_layer.objects.active = made[-1]
        err = found["error"][ok]
        msg = "AutoTrack: umieszczone ścieżki: %d, błąd %.2f px (najgorszy %.2f)%s" % (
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
    bl_label = "Wykryj ściany"
    bl_description = ("Wykrywa podłogę, sufit i ściany w siatce głębi i tworzy z nich "
                      "proste obiekty siatkowe w kolekcji Sciany")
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
