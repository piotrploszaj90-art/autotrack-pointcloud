"""The preview choice in the Clip Editor (proxy size) must not change what the built-in engine computes.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_proxy_preview.py
"""

import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import bpy

# Synthetic footage helpers come from the engine test; its bottom "try:" block is cut off.
_ENGINE = Path(__file__).resolve().with_name("blender_engine_full.py")
exec(compile(_ENGINE.read_text().split("\ntry:\n")[0], str(_ENGINE), "exec"))

WIDTH, HEIGHT, FRAMES = 640, 360, 24  # smaller than the engine test: this one solves several times
FOCAL = 480.0

FAILED = []


def _check(name, ok, detail=""):
    print("%s: %s %s" % ("OK" if ok else "ZLE", name, detail), flush=True)
    if not ok:
        FAILED.append(name)


def _gray_footage(folder):
    for frame in range(FRAMES):
        image = bpy.data.images.new("gray", WIDTH, HEIGHT)
        image.generated_color = (0.5, 0.5, 0.5, 1.0)
        image.filepath_raw = os.path.join(folder, "gray_%04d.png" % (frame + 1))
        image.file_format = 'PNG'
        image.save()
        bpy.data.images.remove(image)
    return os.path.join(folder, "gray_0001.png")


def _build_proxy(first, size):
    """Write the proxy frames where Blender looks for them by default."""
    folder = os.path.dirname(first)
    target = os.path.join(folder, "BL_proxy", os.path.basename(first), "proxy_%d" % size)
    os.makedirs(target)
    for n in range(1, FRAMES + 1):
        image = bpy.data.images.load(os.path.join(folder, "shot_%04d.png" % n))
        image.scale(WIDTH * size // 100, HEIGHT * size // 100)
        image.filepath_raw = os.path.join(target, "%08d.jpg" % n)
        image.file_format = 'JPEG'
        image.save()
        bpy.data.images.remove(image)


def _scene(first):
    """Fresh file with the clip open in a Clip Editor."""
    bpy.ops.wm.read_factory_settings()
    if not hasattr(bpy.types.Scene, "autotrack_pc"):
        addon.register()
    settings = bpy.context.scene.autotrack_pc
    clip = bpy.data.movieclips.load(first)
    settings.clip = clip
    settings.engine = 'BLENDER'
    settings.depth_auto = False
    area = bpy.context.window_manager.windows[0].screen.areas[0]
    area.type = 'CLIP_EDITOR'
    space = area.spaces.active
    space.clip = clip
    return settings, clip, space


def _preview(clip, space, size):
    clip.use_proxy = True
    clip.proxy.build_25 = clip.proxy.build_50 = True
    space.clip_user.proxy_render_size = 'PROXY_%d' % size


def _solve(mode):
    """Return None on success, otherwise the operator's message."""
    try:
        result = bpy.ops.autotrack.track_solve(mode=mode)
    except RuntimeError as ex:
        return str(ex).strip()
    return None if result == {'FINISHED'} else "returned %s" % result


def _values(settings):
    return settings.result_error, settings.result_points, settings.camera_object.data.lens


def _compare(name, error, settings, control):
    if error:
        _check(name, False, error)
        return
    got = _values(settings)
    same = abs(got[0] - control[0]) <= 0.01 and got[1] == control[1] and abs(got[2] - control[2]) <= 0.01
    _check(name, same, "(error %.3f px, points %d, lens %.3f mm)" % got
           + ("" if same else " expected (%.3f, %d, %.3f)" % control))


def _kept(name, clip, space, size):
    now = space.clip_user.proxy_render_size, clip.use_proxy
    _check(name, now == ('PROXY_%d' % size, True), "(preview %s, use_proxy %s)" % now)


def case_control(first, state):
    settings, _clip, _space = _scene(first)
    error = _solve('FULL')
    assert not error, error
    state["full"] = _values(settings)
    _check("1 control FULL without proxy", True, "(error %.3f px, points %d, lens %.3f mm)" % state["full"])
    error = _solve('DENSIFY')
    assert not error, error
    state["dense"] = _values(settings)
    _check("1 control DENSIFY without proxy", True, "(error %.3f px, points %d, lens %.3f mm)" % state["dense"])


def _case_full(number, size, first, state):
    settings, clip, space = _scene(first)
    _preview(clip, space, size)
    error = _solve('FULL')
    _compare("%s FULL with %d%% preview" % (number, size), error, settings, state["full"])
    _kept("4 preview kept after FULL (%d%%, %s)" % (size, "failed" if error else "succeeded"), clip, space, size)


def case_missing_files(first, state):
    _case_full("2 (no proxy files)", 25, first, state)


def case_built_files(first, state):
    _build_proxy(first, 50)
    _case_full("3 (proxy files built)", 50, first, state)


def case_failure(first, state):
    _settings, clip, space = _scene(state["gray"])
    _preview(clip, space, 25)
    error = _solve('FULL')
    _check("4 gray footage does not solve", bool(error), error or "")
    _kept("4 preview kept after failed FULL (gray footage)", clip, space, 25)


def case_densify(first, state):
    settings, clip, space = _scene(first)
    error = _solve('FULL')
    assert not error, error
    _preview(clip, space, 25)
    error = _solve('DENSIFY')
    _compare("5 DENSIFY with 25% preview, no proxy files", error, settings, state["dense"])
    _kept("5 preview kept after DENSIFY", clip, space, 25)


start = time.time()
with tempfile.TemporaryDirectory(prefix="autotrack_proxy_") as tmp:
    state = {"gray": _gray_footage(tmp)}
    first = _make_footage(tmp)
    for case in (case_control, case_missing_files, case_failure, case_densify, case_built_files):
        try:
            case(first, state)
        except Exception as ex:
            traceback.print_exc()
            _check(case.__name__, False, str(ex).strip())
print("time: %.0f s, failed: %d" % (time.time() - start, len(FAILED)), flush=True)
if FAILED:
    sys.exit(1)
