"""Blender test: "Render Over Footage" warns and leaves the scene alone when the footage is gone.

  blender -b --factory-startup --python-exit-code 1 --python tests/blender_render_missing_footage.py
"""

import ctypes
import os
import sys
import tempfile
import traceback
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import utils  # noqa: E402


def _save_frame(path):
    image = bpy.data.images.new("klatka", 64, 48)
    image.filepath_raw = str(path)
    image.file_format = 'PNG'
    image.save()
    bpy.data.images.remove(image)


class WarningProbe(bpy.types.Operator):
    bl_idname = "test.warning_probe"
    bl_label = "Warning Probe"

    def execute(self, context):
        self.report({'WARNING'}, "PROBE")
        return {'FINISHED'}


def _click(log, button):
    """Run an operator; return (result, what Blender printed, which holds the operator's reports)."""
    libc = ctypes.CDLL(None)
    sys.stdout.flush()
    libc.fflush(None)
    saved = os.dup(1), os.dup(2)
    with open(log, "w+b") as out:
        os.dup2(out.fileno(), 1)
        os.dup2(out.fileno(), 2)
        try:
            result = button()
        finally:
            sys.stdout.flush()
            libc.fflush(None)
            for fd, old in zip((1, 2), saved):
                os.dup2(old, fd)
                os.close(old)
        out.seek(0)
        text = out.read().decode("utf-8", "replace")
    print(text, end="")
    return result, text


def _state(scene):
    return {"engine": scene.render.engine, "film_transparent": scene.render.film_transparent,
            "compositor": scene.compositing_node_group, "camera": scene.camera}


def _reset(scene, camera):
    """The scene as before any click, so that every change the button makes shows."""
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.film_transparent = False
    scene.compositing_node_group = None
    scene.camera = camera


def check_works(scene, log):
    result, text = _click(log, bpy.ops.autotrack.render_over_footage)
    assert result == {'FINISHED'}, "result %s, printed %r" % (result, text)
    assert scene.compositing_node_group is not None, "the compositor was not set up"


def check_missing(scene, log, clip, path):
    problem = utils.footage_problem(clip)
    assert problem and str(path) in problem, "footage_problem gave %r" % problem
    # Blender translates the "Warning" prefix too, so take it from a real warning.
    prefix = _click(log, bpy.ops.test.warning_probe)[1].strip().removesuffix("PROBE")
    assert prefix, "the probe warning was not printed"
    before = _state(scene)
    result, text = _click(log, bpy.ops.autotrack.render_over_footage)
    after = _state(scene)
    wrong = []
    if prefix + problem not in text:
        wrong.append("no warning %r, printed %r" % (problem, text))
    if result != {'CANCELLED'}:
        wrong.append("result %s, not CANCELLED" % result)
    wrong += ["%s changed: %r -> %r" % (k, before[k], after[k]) for k in before if before[k] != after[k]]
    assert not wrong, "; ".join(wrong)


def run(folder):
    scene = bpy.context.scene
    addon.register()
    bpy.utils.register_class(WarningProbe)
    settings = scene.autotrack_pc
    cameras = [bpy.data.objects.new(n, bpy.data.cameras.new(n)) for n in ("Przed", "Z_dopasowania")]
    for ob in cameras:
        scene.collection.objects.link(ob)
    settings.camera_object = cameras[1]
    log = folder / "wydruk.txt"
    failures = []

    def case(name, check, *args):
        _reset(scene, cameras[0])
        try:
            check(scene, log, *args)
            print("OK  ", name)
        except Exception as e:
            traceback.print_exc()
            failures.append("%s: %s" % (name, e))

    film, moved = folder / "film.png", folder / "przeniesiony.png"
    _save_frame(film)
    clip = settings.clip = bpy.data.movieclips.load(str(film))
    case("1 file on disk", check_works)
    film.rename(moved)
    case("2 file moved", check_missing, clip, film)
    moved.rename(film)
    case("3 file back", check_works)

    frames = [folder / "seria" / ("klatka_%04d.png" % i) for i in (1, 2, 3)]
    frames[0].parent.mkdir()
    for frame in frames:
        _save_frame(frame)
    series = settings.clip = bpy.data.movieclips.load(str(frames[0]))
    assert series.source == 'SEQUENCE', series.source
    for frame in frames:
        frame.unlink()
    case("4 image series deleted", check_missing, series, frames[0])

    view = bpy.context.preferences.view
    english = utils.footage_problem(series)
    view.language = 'pl_PL'
    view.use_translate_interface = view.use_translate_tooltips = view.use_translate_reports = True
    assert utils.footage_problem(series) != english, "the expected text is not Polish"
    settings.clip = clip
    film.rename(moved)
    case("5 Polish", check_missing, clip, film)

    addon.unregister()
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("RENDER_MISSING_FOOTAGE PASSED")


if __name__ == "__main__":
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
