"""Blender test: old walls must not be shown as done for a new camera, and a run that did not
finish must not leave the scene set up for the other video.

The real operator, Pipeline._prepare, Pipeline._finish, scene_setup.finish and DepthPipeline._import
run; only the heavy computing inside them is replaced.

  blender -b --factory-startup --python-exit-code 1 -P tests/blender_outdated_walls.py
"""

import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import depth, scene_setup, ui  # noqa: E402
from autotrack_pointcloud.operators import AUTOTRACK_OT_track_solve as Operator  # noqa: E402
from autotrack_pointcloud.pipeline import Pipeline  # noqa: E402
from autotrack_pointcloud.utils import PipelineError, RunState  # noqa: E402

BIG = 1.5
PANEL_WIDTH = 300
DONE = "Done: the walls are in the scene"

# Blender does not let a script create a modal operator: a plain class with the same methods.
Driver = type("Driver", (), {k: v for k, v in vars(Operator).items() if not k.startswith(("__", "bl_", "rna_"))})
Driver.report = lambda self, kind, text: print("report", kind, text, flush=True)


# -- recording layout ---------------------------------------------------------

class Layout:
    """Stands in for bpy.types.UILayout and keeps what was drawn, as a tree."""

    def __init__(self):
        self.items = []
        self.scale_y = 1.0
        self.enabled = True

    def _child(self, *args, **kwargs):
        child = Layout()
        self.items.append(("layout", child))
        return child

    column = row = box = split = grid_flow = column_flow = _child

    def panel(self, idname, default_closed=False):
        header = self._child()
        return header, None if default_closed else self._child()

    def label(self, text="", icon='NONE', **kwargs):
        self.items.append(("label", SimpleNamespace(text=text, icon=icon)))

    def operator(self, idname, text=None, **kwargs):
        props = SimpleNamespace()
        self.items.append(("operator", SimpleNamespace(idname=idname, props=props)))
        return props

    def __getattr__(self, name):  # prop, separator, template_ID, ...: not checked
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: None


def walk(layout, scale=1.0):
    """(kind, data, parent layout, effective scale_y) in screen order."""
    scale *= layout.scale_y
    for kind, data in layout.items:
        if kind == "layout":
            yield from walk(data, scale)
        else:
            yield kind, data, layout, scale


def glued_labels(items):
    """Label texts in screen order, with the wrapped lines of one text joined."""
    texts = []
    previous = None
    for kind, data, parent, _scale in items:
        if kind != "label":
            previous = None
            continue
        if previous is parent and data.icon == 'NONE':
            texts[-1] += " " + data.text
        else:
            texts.append(data.text)
        previous = parent
    return texts


class Context:
    def __init__(self, space_type, clip):
        self.scene = bpy.context.scene
        self.space_data = SimpleNamespace(type=space_type, clip=clip)
        self.screen = None
        self.region = SimpleNamespace(width=PANEL_WIDTH)

    def __getattr__(self, name):
        return getattr(bpy.context, name)


def draw(panel, clip):
    layout = Layout()
    space = panel.bl_space_type
    panel.draw(SimpleNamespace(layout=layout), Context(space, clip if space == 'CLIP_EDITOR' else None))
    return list(walk(layout))


# -- replaced heavy computing -------------------------------------------------

fail = {"solve": False, "depth": False}
solving = {"now": False}


def no_stage(self):
    yield True


def fake_solve(self):
    """Stands in for the camera solver; leaves what Pipeline._finish reads."""
    solving["now"] = True
    yield True
    if fail["solve"]:
        raise PipelineError("injected solve error")
    cameras = [SimpleNamespace(frame=f, average_error=0.4) for f in range(self.sfra, self.efra + 1)]
    self.tobj = SimpleNamespace(tracks=[], reconstruction=SimpleNamespace(cameras=cameras, is_valid=True))
    self.final_error = 0.4
    self.tripod_used = False


def room():
    """A floor and four walls, as vertices and quads."""
    verts, quads = [], []
    for origin, u, v in (((0, 0, 0), (4, 0, 0), (0, 5, 0)), ((0, 0, 0), (0, 5, 0), (0, 0, 2.5)),
                         ((4, 0, 0), (0, 0, 2.5), (0, 5, 0)), ((0, 0, 0), (0, 0, 2.5), (4, 0, 0)),
                         ((0, 5, 0), (4, 0, 0), (0, 0, 2.5))):
        n, first = 71, len(verts)
        for i in range(n):
            for j in range(n):
                verts.append(np.array(origin) + np.array(u) * i / (n - 1) + np.array(v) * j / (n - 1))
        for i in range(n - 1):
            for j in range(n - 1):
                k = first + i * n + j
                quads.append((k, k + n, k + n + 1, k + 1))
    return np.array(verts, dtype=np.float32), np.array(quads, dtype=np.int32)


def fake_depth_prepare(self):
    self.workspace = tempfile.mkdtemp(prefix="job_", dir=tempfile.mkdtemp(dir=self.test_folder))
    yield True


def fake_depth_worker(self):
    if fail["depth"]:
        raise PipelineError("injected depth error")
    verts, quads = room()
    np.savez(Path(self.workspace) / "mesh.npz", verts=verts, quads=quads,
             colors=np.full((len(verts), 3), 0.5, dtype=np.float32))
    yield True
    return {"faces": len(quads), "views": 2, "error": 0.01}


def install_fakes(folder):
    for name in ("_track_forward", "_track_backward", "_prefilter", "_thin_for_solve"):
        setattr(Pipeline, name, no_stage)
    Pipeline._solve = fake_solve
    scene_setup.auto_orient = lambda scene, clip, s: "Orientation unchanged"
    scene_setup.build_cloud = lambda scene, clip, s: 80
    scene_setup.build_path = lambda scene, clip, s: None
    scene_setup._fit_camera_clipping = lambda cam_ob, root, clip, s: None
    depth.DepthPipeline.test_folder = folder
    depth.DepthPipeline._prepare = fake_depth_prepare
    depth.DepthPipeline._frames = no_stage
    depth.DepthPipeline._worker = fake_depth_worker
    depth.ready = lambda settings: True


# -- scene --------------------------------------------------------------------

def load_clip(folder, name, width, height, frames):
    for n in range(1, frames + 1):
        image = bpy.data.images.new(name, width, height)
        image.filepath_raw = str(Path(folder) / ("%s_%04d.png" % (name, n)))
        image.file_format = 'PNG'
        image.save()
        bpy.data.images.remove(image)
    return bpy.data.movieclips.load(str(Path(folder) / (name + "_0001.png")))


def make_movie(folder, name, width, height, frames, fps):
    """A real video file: unlike an image sequence it has its own frame rate."""
    scene = bpy.data.scenes.new("movie")
    scene.collection.objects.link(bpy.data.objects.new("c", bpy.data.cameras.new("c")))
    scene.camera = scene.collection.objects[0]
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 1
    scene.cycles.device = 'CPU'
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.fps, scene.frame_start, scene.frame_end = fps, 1, frames
    scene.render.image_settings.media_type = 'VIDEO'
    scene.render.ffmpeg.format = 'MPEG4'
    scene.render.ffmpeg.codec = 'H264'
    path = str(Path(folder) / (name + ".mp4"))
    scene.render.filepath = path
    bpy.ops.render.render(animation=True, scene=scene.name)
    bpy.data.scenes.remove(scene)
    return path


def run_op(mode, clip):
    """One click. Returns the error text, or None."""
    bpy.context.scene.autotrack_pc.clip = clip
    try:
        result = bpy.ops.autotrack.track_solve(mode=mode)
    except RuntimeError as ex:  # an ERROR report of the operator
        return str(ex)
    assert result == {'FINISHED'}, result
    return None


def new_scene(folder):
    """A finished scene made from video A by "Do Everything", and a second video B."""
    for collection in (bpy.data.objects, bpy.data.meshes, bpy.data.cameras,
                       bpy.data.collections, bpy.data.movieclips):
        for item in list(collection):
            collection.remove(item)
    fail["solve"] = fail["depth"] = False
    s = bpy.context.scene.autotrack_pc
    s.result_valid = False
    s.engine = 'BLENDER'
    s.depth_auto = False
    s.upright_refine_depth = False
    clips = load_clip(folder, "first", 64, 48, 8), bpy.data.movieclips.load(str(Path(folder) / "second.mp4"))
    error = run_op('ALL', clips[0])
    assert error is None, error
    assert walls(), "setup: no walls were made"
    return clips


def walls():
    """The wall objects and the depth mesh, with their geometry."""
    s = bpy.context.scene.autotrack_pc
    found = [o for o in bpy.context.scene.objects if o.get("autotrack_surface")]
    if not found:
        return {}
    bpy.context.view_layer.update()
    return {o.name: (o.as_pointer(), [tuple(v.co) for v in o.data.vertices], tuple(map(tuple, o.matrix_world)))
            for o in found + [s.depth_object]}


def render_settings():
    scene = bpy.context.scene
    r = scene.render
    return {"resolution_x": r.resolution_x, "resolution_y": r.resolution_y,
            "resolution_percentage": r.resolution_percentage, "fps": r.fps, "fps_base": round(r.fps_base, 5),
            "frame_start": scene.frame_start, "frame_end": scene.frame_end}


# -- checks -------------------------------------------------------------------

failures = []


def check(name, ok, detail=""):
    print("%s %s%s" % ("PASS" if ok else "FAIL", name, "" if ok or not detail else ": %s" % (detail,)), flush=True)
    if not ok:
        failures.append(name)


def check_panel(tag, clip, step):
    for panel in (ui.AUTOTRACK_PT_view3d, ui.AUTOTRACK_PT_clip):
        bpy.context.scene.autotrack_pc.clip = clip
        items = draw(panel, clip)
        texts = glued_labels(items)
        big = [(data.idname, vars(data.props)) for kind, data, _p, scale in items
               if kind == "operator" and scale >= BIG]
        name = "%s %s" % (tag, panel.bl_space_type)
        if step == "DONE":
            check(name + ": panel says Done", texts[:1] == [DONE] and not big, (texts[:2], big))
            continue
        button = {"DEPTH": ("autotrack.track_solve", {"mode": 'DEPTH'}),
                  "DETECT": ("autotrack.detect_walls", {})}[step]
        check(name + ": no Done text", DONE not in texts, texts[:2])
        check(name + ": big button is %s %s" % button, big == [button], big)


def outdated(folder, tag, mode, depth_fails):
    """A new solve of the same video that leaves no new depth mesh. Returns the clip."""
    clip_a, _clip_b = new_scene(folder)
    before = walls()
    check_panel(tag + " before", clip_a, "DONE")
    fail["depth"] = depth_fails
    error = run_op(mode, clip_a)
    assert error is None, error
    fail["depth"] = False
    check_panel(tag, clip_a, "DEPTH")
    after = walls()
    check("D %s: old walls and depth mesh are kept unchanged" % tag, after == before,
          [n for n in set(before) | set(after) if before.get(n) != after.get(n)])
    return clip_a


def unfinished(folder, tag, how):
    """"Do Everything" on video B that stops after the scene was set up for B."""
    _clip_a, clip_b = new_scene(folder)
    scene = bpy.context.scene
    # The settings of the user's scene, each different from what video B would set.
    scene.render.resolution_x, scene.render.resolution_y = 640, 360
    scene.render.resolution_percentage = 50
    scene.render.fps, scene.render.fps_base = 30, 1.001
    scene.frame_start, scene.frame_end = 3, 7
    before = render_settings()
    during = None
    solving["now"] = False
    if how == "Esc":
        scene.autotrack_pc.clip = clip_b
        op = Driver()
        op.mode = 'ALL'
        error = op._begin(bpy.context)
        assert error is None, error
        with op._override():
            for _ in op._gen:
                if solving["now"]:
                    break
        during = render_settings()
        op.modal(bpy.context, SimpleNamespace(type='ESC', value='PRESS'))
        assert not RunState.running
    else:
        fail["solve"] = True
        error = run_op('ALL', clip_b)
        assert error and "injected solve error" in error, error
    assert solving["now"], "the solve was never reached"
    after = render_settings()
    changed = {k: (before[k], after[k]) for k in before if before[k] != after[k]}
    print("%s: before %s, during %s" % (tag, before, during), flush=True)
    check("%s: scene settings as before the click" % tag, not changed, changed)


def run():
    addon.register()
    with tempfile.TemporaryDirectory(prefix="autotrack_outdated_") as folder:
        install_fakes(folder)
        make_movie(folder, "second", 96, 72, 12, 24)

        clip_a = outdated(folder, "A camera only", 'FULL', False)
        error = run_op('DEPTH', clip_a)
        assert error is None, error
        check_panel("C new depth mesh", clip_a, "DETECT")
        assert bpy.ops.autotrack.detect_walls() == {'FINISHED'}
        check_panel("C walls detected again", clip_a, "DONE")

        outdated(folder, "B depth error after ALL", 'ALL', True)

        unfinished(folder, "E Esc", "Esc")
        unfinished(folder, "E solve error", "error")

        clip_a, clip_b = new_scene(folder)
        check_panel("F successful ALL", clip_a, "DONE")
        fail["solve"] = True
        assert run_op('ALL', clip_a), "the injected solve error did not reach the operator"
        check_panel("F failed solve of the same video", clip_a, "DONE")
        fail["solve"] = False
        error = run_op('ALL', clip_b)
        assert error is None, error
        got = render_settings()
        want = {"resolution_x": 96, "resolution_y": 72, "resolution_percentage": 100, "fps": 24, "fps_base": 1.0,
                "frame_start": clip_b.frame_start, "frame_end": clip_b.frame_start + 11}
        check("F successful solve of video B sets the scene for B", all(got[k] == v for k, v in want.items()), got)
        check_panel("F successful ALL of video B", clip_b, "DONE")
    addon.unregister()


try:
    run()
except Exception:
    traceback.print_exc()
    sys.exit(1)
if failures:
    print("OUTDATED WALLS FAILED: %d" % len(failures))
    sys.exit(1)
print("OUTDATED WALLS PASSED")
