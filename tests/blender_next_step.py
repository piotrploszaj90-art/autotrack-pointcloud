"""Blender test: both panels lead a beginner by the hand (one next step, one big button).

Describes only what is visible: draw() of both panels runs with a recording layout.

  blender -b --factory-startup --python-exit-code 1 -P tests/blender_next_step.py

The script starts itself twice, with --offline-mode and with --online-mode.
"""

import os
import subprocess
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
from autotrack_pointcloud.utils import RunState  # noqa: E402

POLISH_LETTERS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
BIG = 1.5
PANEL_WIDTH = 300  # narrow enough that long texts are wrapped, as in a real sidebar

# name: (has_clip, model_ready, running, has_result, has_walls, step)
STATES = {
    "OPEN_CLIP": (False, True, False, False, False, "OPEN_CLIP"),
    "INSTALL_MODEL": (True, False, False, False, False, "INSTALL_MODEL"),
    "INSTALL_MODEL_after_solve": (True, False, False, True, False, "INSTALL_MODEL"),
    "RUN": (True, True, False, False, False, "RUN"),
    "DETECT_WALLS": (True, True, False, True, False, "DETECT_WALLS"),
    "DONE": (True, True, False, True, True, "DONE"),
    "WAIT": (True, True, True, False, False, "WAIT"),
}
BIG_BUTTON = {
    "OPEN_CLIP": ("clip.open", {}),
    "INSTALL_MODEL": ("autotrack.depth_setup", {"model": 'SCENE'}),
    "RUN": ("autotrack.track_solve", {"mode": 'ALL'}),
    "DETECT_WALLS": ("autotrack.detect_walls", {}),
}


# -- recording layout ---------------------------------------------------------

class Layout:
    """Stands in for bpy.types.UILayout and keeps what was drawn, as a tree."""

    def __init__(self):
        self.items = []  # (kind, data) in the order they appear on screen
        self.scale_y = 1.0
        self.enabled = True

    def _child(self, *args, **kwargs):
        child = Layout()
        self.items.append(("layout", child))
        return child

    column = row = box = split = grid_flow = column_flow = _child

    def panel(self, idname, default_closed=False):
        header = self._child()
        # A closed sub-panel shows nothing but its header.
        return header, None if default_closed else self._child()

    def label(self, text="", icon='NONE', **kwargs):
        self.items.append(("label", SimpleNamespace(text=text, icon=icon)))

    def operator(self, idname, text=None, **kwargs):
        props = SimpleNamespace()
        self.items.append(("operator", SimpleNamespace(idname=idname, text=text, props=props)))
        return props

    def progress(self, **kwargs):
        self.items.append(("progress", SimpleNamespace(**kwargs)))

    def __getattr__(self, name):  # prop, separator, template_ID, ...: not checked
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: None


def walk(layout, scale=1.0, enabled=True):
    """(kind, data, parent layout, effective scale_y, effective enabled) in screen order."""
    scale *= layout.scale_y
    enabled = enabled and bool(layout.enabled)
    for kind, data in layout.items:
        if kind == "layout":
            yield from walk(data, scale, enabled)
        else:
            yield kind, data, layout, scale, enabled


def glued_labels(items):
    """Label texts in screen order, with the wrapped lines of one text joined."""
    texts = []
    previous = None  # parent layout of the label right before
    for kind, data, parent, _scale, _enabled in items:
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
        self.space_data = SimpleNamespace(type=space_type, clip=clip if space_type == 'CLIP_EDITOR' else None)
        self.screen = None
        self.region = SimpleNamespace(width=PANEL_WIDTH)

    def __getattr__(self, name):
        return getattr(bpy.context, name)


def draw(panel, clip):
    layout = Layout()
    space = panel.bl_space_type
    panel.draw(SimpleNamespace(layout=layout), Context(space, clip))
    return list(walk(layout))


# -- real scene ---------------------------------------------------------------

def clear_scene():
    for collection in (bpy.data.objects, bpy.data.meshes, bpy.data.cameras,
                       bpy.data.collections, bpy.data.movieclips):
        for item in list(collection):
            collection.remove(item)
    s = bpy.context.scene.autotrack_pc
    s.result_valid = False
    s.result_error = 0.0


def load_clip(folder):
    path = os.path.join(folder, "frame_0001.png")
    if not os.path.exists(path):
        image = bpy.data.images.new("frame", 64, 48)
        image.filepath_raw = path
        image.file_format = 'PNG'
        image.save()
        bpy.data.images.remove(image)
    return bpy.data.movieclips.load(path)


def build(folder, has_clip, has_result, has_walls):
    clear_scene()
    scene = bpy.context.scene
    s = scene.autotrack_pc
    clip = None
    if has_clip:
        clip = load_clip(folder)
        s.clip = scene.active_clip = clip
    if has_result:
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
    return clip


# -- checks -------------------------------------------------------------------

failures = []


def check(name, ok, detail=""):
    print("%s %s%s" % ("PASS" if ok else "FAIL", name, "" if ok or not detail else ": %s" % detail))
    if not ok:
        failures.append(name)


def matches(op, idname, props):
    return op.idname == idname and all(getattr(op.props, k, None) == v for k, v in props.items())


def describe(buttons):
    return [(op.idname, vars(op.props), round(scale, 2), enabled) for op, scale, enabled in buttons]


def check_panel(tag, step, items, online):
    texts = glued_labels(items)
    first = texts[0] if texts else ""
    next_steps = [t for t in texts if t.startswith("Next step: ")]
    dones = [t for t in texts if t.startswith("Done: ")]
    buttons = [(data, scale, enabled) for kind, data, _p, scale, enabled in items if kind == "operator"]
    big = [b for b in buttons if b[1] >= BIG - 1e-6]
    run_all = [b for b in buttons if matches(b[0], "autotrack.track_solve", {"mode": 'ALL'})]

    if step == "WAIT":
        check(tag + " progress bar shown", any(k == "progress" for k, *_ in items))
        check(tag + " no next step", not next_steps and not dones, next_steps + dones)
    else:
        prefix = "Done: " if step == "DONE" else "Next step: "
        check(tag + " first text starts with %r" % prefix, first.startswith(prefix), repr(first))
        check(tag + " exactly one step text",
              len(next_steps) + len(dones) == 1 and len(dones if step == "DONE" else next_steps) == 1,
              next_steps + dones)
        check(tag + " step text has no Polish letters",
              first.startswith(prefix) and not POLISH_LETTERS & set(first), repr(first))

    if step in BIG_BUTTON:
        idname, props = BIG_BUTTON[step]
        good = len(big) == 1 and matches(big[0][0], idname, props)
        check(tag + " one big button is %s %s" % (idname, props), good, describe(big))
        check(tag + " big button enabled", good and big[0][2], describe(big))
        check(tag + " big button before all others", good and buttons[0] is big[0], describe(buttons[:2]))
    else:
        check(tag + " no big button", not big, describe(big))

    if step == "INSTALL_MODEL":
        installs = [b for b in buttons if matches(b[0], "autotrack.depth_setup", {"model": 'SCENE'})]
        check(tag + " install button only once", len(installs) == 1, describe(installs))
        check(tag + " Do Everything still there, not big",
              any(enabled and scale < BIG for _op, scale, enabled in run_all), describe(run_all))
        hint = "Allow Online Access" in " ".join(texts)
        check(tag + (" no online hint" if online else " online access hint"), hint != online, texts)
    if step == "DONE":
        check(tag + " Do Everything can run again", any(enabled for _op, _s, enabled in run_all), describe(run_all))
    return first if first.startswith(("Next step: ", "Done: ")) else None


def set_language(language):
    view = bpy.context.preferences.view
    view.language = language
    if language != 'en_US':
        view.use_translate_interface = view.use_translate_tooltips = True


def run_child(online):
    check("network flag took effect", bpy.app.online_access == online, bpy.app.online_access)
    addon.register()
    real_ready = depth.ready
    net = "online" if online else "offline"
    with tempfile.TemporaryDirectory() as folder:
        for name, (has_clip, model_ready, running, has_result, has_walls, step) in STATES.items():
            clip = build(folder, has_clip, has_result, has_walls)
            depth.ready = lambda settings, value=model_ready: value
            RunState.running = running
            RunState.progress = 0.5 if running else 0.0
            RunState.message = "Tracking" if running else ""
            for panel in (ui.AUTOTRACK_PT_clip, ui.AUTOTRACK_PT_view3d):
                tag = "[%s %s %s]" % (net, name, panel.bl_space_type)
                set_language('en_US')
                items = draw(panel, clip)
                if name == "RUN":
                    # Self-check of the recorder: it must see the buttons of the panel.
                    seen = {data.idname for kind, data, *_ in items if kind == "operator"}
                    check(tag + " recorder sees the buttons",
                          {"autotrack.track_solve", "autotrack.detect_walls"} <= seen, seen)
                english = check_panel(tag, step, items, online)
                if step != "WAIT":
                    set_language('pl_PL')
                    polish = (glued_labels(draw(panel, clip)) or [""])[0]
                    set_language('en_US')
                    check(tag + " Polish step text differs from English",
                          english is not None and bool(polish.strip()) and polish != english,
                          "en=%r pl=%r" % (english, polish))
    depth.ready = real_ready
    RunState.running = False
    RunState.progress = 0.0
    RunState.message = ""
    addon.unregister()
    print("NEXT STEP %s: %d failed" % (net, len(failures)))


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if args:
        run_child(args[0] == "online")
        return bool(failures)
    codes = []
    for net in ("offline", "online"):
        sys.stdout.flush()
        codes.append(subprocess.run([
            bpy.app.binary_path, "-b", "--factory-startup", "--%s-mode" % net,
            "--python-exit-code", "1", "-P", os.path.abspath(__file__), "--", net]).returncode)
    failed = any(codes)
    print("NEXT STEP FAILED" if failed else "NEXT STEP PASSED")
    return failed


if __name__ == "__main__":
    try:
        failed = main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    if failed:
        sys.exit(1)
