"""Blender test: a result made from one video must not be shown as done for another one.

Both panels (3D view and clip editor), English and Polish. Only draw() is run,
with a recording layout.

  blender -b --factory-startup --python-exit-code 1 -P tests/blender_other_clip_step.py
"""

import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import depth, ui, wall_objects  # noqa: E402

BIG = 1.5
PANEL_WIDTH = 300
DONE = "Done: the walls are in the scene"
RATINGS = ("Camera: good", "Camera: OK", "Camera: poor")

# name: (model_ready, has_walls, solved_clip, selected video, expected step)
CASES = {
    "A_other_video": (True, True, "A", "B", "RUN"),
    "B_other_video_no_model": (False, True, "A", "B", "INSTALL_MODEL"),
    "C_other_video_no_walls": (True, False, "A", "B", "RUN"),
    "D_back_to_solved_video": (True, True, "A", "A", "DONE"),
    "E_solved_video_unknown": (True, True, None, "B", "DONE"),
}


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


# -- real scene ---------------------------------------------------------------

def load_clip(folder, name):
    path = str(Path(folder) / (name + "_0001.png"))
    image = bpy.data.images.new(name, 64, 48)
    image.filepath_raw = path
    image.file_format = 'PNG'
    image.save()
    bpy.data.images.remove(image)
    return bpy.data.movieclips.load(path)


def build(folder, has_walls):
    """A scene solved from video A, and a second video B."""
    for collection in (bpy.data.objects, bpy.data.meshes, bpy.data.cameras,
                       bpy.data.collections, bpy.data.movieclips):
        for item in list(collection):
            collection.remove(item)
    scene = bpy.context.scene
    s = scene.autotrack_pc
    clips = {"A": load_clip(folder, "first"), "B": load_clip(folder, "second")}
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(camera)
    scene.camera = s.camera_object = camera
    mesh = bpy.data.meshes.new("Depth")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    s.depth_object = bpy.data.objects.new("Depth", mesh)
    scene.collection.objects.link(s.depth_object)
    s.result_valid = True
    s.result_error = 0.4
    s.result_tracks, s.result_points = 100, 80
    if has_walls:
        floor = np.array([[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]], dtype=float)
        wall = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 2], [0, 0, 2]], dtype=float)
        wall_objects.create_objects(scene, [
            {"kind": "floor", "normal": np.array([0.0, 0.0, 1.0]), "corners": floor},
            {"kind": "wall", "normal": np.array([0.0, 1.0, 0.0]), "corners": wall}])
    bpy.context.view_layer.update()
    return clips


# -- checks -------------------------------------------------------------------

failures = []


def check(name, ok, detail=""):
    print("%s %s%s" % ("PASS" if ok else "FAIL", name, "" if ok or not detail else ": %s" % detail))
    if not ok:
        failures.append(name)


def check_panel(tag, step, items):
    """Texts are compared in the current interface language."""
    s = bpy.context.scene.autotrack_pc
    texts = glued_labels(items)
    first = texts[0] if texts else ""
    ratings = [t for t in texts if t in [ui.tr(r) for r in RATINGS]]
    big = [(data.idname, vars(data.props)) for kind, data, _p, scale in items
           if kind == "operator" and scale >= BIG]
    if step == "DONE":
        check(tag + " step is Done", first == ui.tr(DONE), repr(first))
        check(tag + " no big button", not big, big)
        check(tag + " camera rating shown", len(ratings) == 1, texts)
        return
    if step == "RUN":
        text = ui.tr("Next step: make the camera and walls")
        button = ("autotrack.track_solve", {"mode": 'ALL'})
    else:
        text = ui.tr("Next step: install the depth model (%d MB, once)") % ui._depth_install_mb(s)
        button = ("autotrack.depth_setup", {"model": 'SCENE'})
    check(tag + " step is " + step, first == text, repr(first))
    check(tag + " one big button %s %s" % button, big == [button], big)
    check(tag + " no Done text", ui.tr(DONE) not in texts, texts[:3])
    check(tag + " no rating of the other video", not ratings, ratings)


def set_language(language):
    view = bpy.context.preferences.view
    view.language = language
    if language != 'en_US':
        view.use_translate_interface = view.use_translate_tooltips = True


def run():
    addon.register()
    real_ready = depth.ready
    with tempfile.TemporaryDirectory() as folder:
        for name, (model_ready, has_walls, solved, selected, step) in CASES.items():
            clips = build(folder, has_walls)
            scene = bpy.context.scene
            s = scene.autotrack_pc
            s.solved_clip = clips[solved] if solved else None
            depth.ready = lambda settings, value=model_ready: value
            for panel in (ui.AUTOTRACK_PT_view3d, ui.AUTOTRACK_PT_clip):
                space = panel.bl_space_type
                # The 3D view takes the video from the settings. The clip editor takes the
                # open clip, so there the settings keep pointing at the other video.
                other = "A" if selected == "B" else "B"
                s.clip = scene.active_clip = clips[selected if space == 'VIEW_3D' else other]
                for language in ('en_US', 'pl_PL'):
                    set_language(language)
                    if language == 'pl_PL':
                        check("[%s] Polish is on" % name, ui.tr(DONE) != DONE)
                    check_panel("[%s %s %s]" % (name, space, language), step, draw(panel, clips[selected]))
                set_language('en_US')
    depth.ready = real_ready
    addon.unregister()


try:
    run()
except Exception:
    traceback.print_exc()
    sys.exit(1)
if failures:
    print("OTHER CLIP STEP FAILED: %d" % len(failures))
    sys.exit(1)
print("OTHER CLIP STEP PASSED")
