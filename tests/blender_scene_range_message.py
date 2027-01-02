"""Blender test: when the scene range misses the clip, the error of _prepare says so.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_scene_range_message.py
"""

import os
import re
import sys
import tempfile
from pathlib import Path

import bpy

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import colmap_engine, pipeline  # noqa: E402
from autotrack_pointcloud.translations_pl import POLISH  # noqa: E402
from autotrack_pointcloud.utils import PipelineError  # noqa: E402

ENGINES = {"built-in": pipeline.Pipeline, "colmap": colmap_engine.ColmapPipeline}
TOO_FEW = {"built-in": "At least 5 frames are needed (found %d)", "colmap": "At least 3 frames are needed"}
# name: clip start, scene range
MISSES = {"range before the film": (1000, 1, 250),
          "range after the film": (1, 500, 600),
          "range covers 2 frames": (1, 29, 100)}

failed = []


def report(name, problems):
    print("%s %s%s" % ("FAIL" if problems else "PASS", name,
                       "".join("\n     " + p for p in problems)), flush=True)
    if problems:
        failed.append(name)


def load_film(folder, count):
    os.makedirs(folder)
    image = bpy.data.images.new("frame", 64, 48)
    image.file_format = 'PNG'
    for frame in range(1, count + 1):
        image.filepath_raw = os.path.join(folder, "shot_%04d.png" % frame)
        image.save()
    bpy.data.images.remove(image)
    clip = bpy.data.movieclips.load(os.path.join(folder, "shot_0001.png"))
    assert clip.frame_duration == count, "sequence has %d frames" % clip.frame_duration
    return clip


def prepare(engine, clip, clip_start, start, end, use_range=True):
    """Run _prepare of one engine. Returns (error text or None, range before, range after)."""
    scene = bpy.context.scene
    settings = scene.autotrack_pc
    settings.clip = clip
    settings.use_scene_range = use_range
    clip.frame_start = clip_start
    scene.frame_end = end
    scene.frame_start = start
    scene.frame_end = end
    before = scene.frame_start, scene.frame_end
    assert before == (start, end), before
    error = None
    try:
        next(ENGINES[engine](scene, clip, settings, None)._prepare())
    except PipelineError as ex:
        error = str(ex)
    return error, before, (scene.frame_start, scene.frame_end)


def check_miss(text, language, clip_start):
    if text is None:
        return ["no error"]
    if language == "en":
        words, switch = ("scene", "range"), "Scene Range"
    else:
        words, switch = ("scen", "zakres"), POLISH["Scene Range"]
    problems = ["no word %r" % w for w in words if w not in text.lower()]
    problems += ["no film frame %d" % n for n in (clip_start, clip_start + 29)
                 if not re.search(r"(?<!\d)%d(?!\d)" % n, text)]
    if switch not in text:
        problems.append("no switch name %r" % switch)
    return problems + ["text: " + text] if problems else []


def run(folder):
    os.environ[colmap_engine.ENV_WORKSPACE] = folder
    colmap_engine.find_colmap = lambda: "fake-colmap"
    addon.register()
    view = bpy.context.preferences.view
    film = load_film(os.path.join(folder, "film"), 30)
    short = load_film(os.path.join(folder, "short"), 2)
    ranges = []  # (case name, before, after) of every error

    for language, locale in (("en", "en_US"), ("pl", "pl_PL")):
        view.language = locale
        view.use_translate_interface = view.use_translate_tooltips = True
        for engine in ENGINES:
            tag = "[%s, %s]" % (engine, language)
            for name, (clip_start, start, end) in MISSES.items():
                text, before, after = prepare(engine, film, clip_start, start, end)
                report("1 %s %s" % (name, tag), check_miss(text, language, clip_start))
                if text is not None:
                    ranges.append(("%s %s" % (name, tag), before, after))

            expected = TOO_FEW[engine] if language == "en" else POLISH[TOO_FEW[engine]]
            if engine == "built-in":
                expected %= 2
            for use_range in (True, False):
                name = "2-frame film, Scene Range %s %s" % ("on" if use_range else "off", tag)
                text, before, after = prepare(engine, short, 1, 1, 250, use_range)
                # Exact text, so nothing about the scene range can be added.
                report("2 " + name, [] if text == expected else ["expected %r, got %r" % (expected, text)])
                if text is not None:
                    ranges.append((name, before, after))

            text = prepare(engine, film, 1, 1, 10)[0]
            report("3 range covers 10 frames " + tag, [] if text is None else ["error: " + text])

    for name, before, after in ranges:
        report("4 scene range unchanged after " + name,
               [] if before == after else ["before %s, after %s" % (before, after)])
    addon.unregister()


with tempfile.TemporaryDirectory(prefix="scene_range_") as tmp:
    run(tmp)
if failed:
    print("SCENE RANGE MESSAGE FAILED: %d cases" % len(failed), flush=True)
    sys.exit(1)
print("SCENE RANGE MESSAGE PASSED")
