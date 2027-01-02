"""Blender test: a Work Folder that cannot be used is named in the error, with the place to change it.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_work_folder_message.py

Only what the user sees is checked: the report of the operator, the job folder, the running state and
the user's files. The program checks and the steps after the job folder is made are replaced. Do not run as root.
"""

import errno
import os
import re
import sys
import tempfile
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import addon_utils  # noqa: E402

MODULE = "autotrack_pointcloud"
# Enabled before the imports: enabling loads the modules anew, and the replacements below must hit them.
addon_utils.enable(MODULE, default_set=True, handle_error=None)

from autotrack_pointcloud import colmap_engine, depth  # noqa: E402
from autotrack_pointcloud.translations_pl import POLISH  # noqa: E402
from autotrack_pointcloud.utils import PipelineError, RunState  # noqa: E402

# name: (operator mode, class of the pipeline, folder of the jobs inside the Work Folder)
PLACES = {"colmap": ('FULL', colmap_engine.ColmapPipeline, "autotrack_colmap"),
          "depth": ('DEPTH', depth.DepthPipeline, "autotrack_depth")}
NO_SPACE = "Out of disk space. Free up space or select a different working folder and try again"
CONTENT = b"user data, do not touch\n"
STOP = "stopped by the test after the job folder"

failed = []
made = []  # (job folder, whether it existed) of every job that got past its folder


def report(name, problems):
    print("%s %s%s" % ("FAIL" if problems else "PASS", name,
                       "".join("\n     " + p for p in problems)), flush=True)
    if problems:
        failed.append(name)


def stop_after_folder(self):
    made.append((self.workspace, os.path.isdir(self.workspace)))
    raise PipelineError(STOP)
    yield


def make_film(folder):
    os.makedirs(folder)
    image = bpy.data.images.new("frame", 64, 48)
    image.file_format = 'PNG'
    for frame in range(1, 11):
        image.filepath_raw = os.path.join(folder, "shot_%04d.png" % frame)
        image.save()
    bpy.data.images.remove(image)
    return bpy.data.movieclips.load(os.path.join(folder, "shot_0001.png"))


def run_operator(mode, work_folder):
    """Run the operator as the user does. Returns the text of its report."""
    bpy.context.preferences.addons[MODULE].preferences.workspace_dir = work_folder
    made.clear()
    try:
        result = bpy.ops.autotrack.track_solve(mode=mode)
    except RuntimeError as ex:  # an ERROR report
        return re.sub(r"^\S+: ", "", str(ex).strip())
    return "no error report, result %s" % result


def check_message(text, language, path):
    problems = [] if path in text else ["no path of the Work Folder"]
    if language == "en":
        problems += ["no words %r" % w for w in ("Work Folder", "preferences") if w not in text]
    else:
        problems += ["no words %r" % w for w in ("folder roboczy", "ustawieniach") if w not in text.lower()]
    return problems + ["text: " + text] if problems else []


def check_state(file):
    problems = ["RunState.running is True"] if RunState.running else []
    if file.read_bytes() != CONTENT:
        problems.append("the user's file changed")
    return problems


def run_language(language, folder):
    for place, (mode, _, jobs) in PLACES.items():
        tag = "[%s, %s]" % (place, language)
        user_file = folder / "plik.txt"
        user_file.write_bytes(CONTENT)
        read_only = folder / ("tylko_odczyt_" + place)
        read_only.mkdir(exist_ok=True)
        inside = read_only / "plik.txt"
        inside.write_bytes(CONTENT)

        os.chmod(read_only, 0o555)
        try:
            for name, work_folder, file in (("is a file", user_file, user_file),
                                            ("is read only", read_only, inside)):
                text = run_operator(mode, str(work_folder))
                report("A Work Folder %s %s" % (name, tag), check_message(text, language, str(work_folder)))
                report("D state after: Work Folder %s %s" % (name, tag), check_state(file))
        finally:
            os.chmod(read_only, 0o755)

        real_makedirs = os.makedirs

        def full_disk(path, *args, **kwargs):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), path)

        os.makedirs = full_disk
        try:
            text = run_operator(mode, str(folder / "pelny"))
        finally:
            os.makedirs = real_makedirs
        expected = NO_SPACE if language == "en" else POLISH[NO_SPACE]
        report("B disk full " + tag, [] if text == expected else ["expected %r, got %r" % (expected, text)])
        report("D state after: disk full " + tag, check_state(user_file))

        good = folder / ("dobry_" + place)
        good.mkdir()
        for name, work_folder in (("existing folder", good), ("new folder", folder / ("nowy_" + place) / "glebiej")):
            text = run_operator(mode, str(work_folder))
            problems = []
            if not text.startswith(STOP):
                problems.append("text: " + text)
            if not made or not made[0][1] or Path(made[0][0]).parent != work_folder / jobs:
                problems.append("job folder not made: %s" % made)
            report("C %s %s" % (name, tag), problems)
            report("D state after: %s %s" % (name, tag), check_state(user_file))


def run(folder):
    assert not hasattr(os, "geteuid") or os.geteuid() != 0, "root may write into a read-only folder"
    for name in (colmap_engine.ENV_WORKSPACE, depth.ENV_WORKSPACE):
        os.environ.pop(name, None)
    colmap_engine.find_colmap = lambda: "fake-colmap"
    depth.runtime_ready = lambda: True
    depth.model_ready = lambda key: True
    for _, pipeline_class, _ in PLACES.values():
        pipeline_class._frames = stop_after_folder

    scene = bpy.context.scene
    settings = scene.autotrack_pc
    settings.clip = make_film(str(folder / "film"))
    settings.engine = 'COLMAP'
    settings.depth_auto = False
    scene.frame_start, scene.frame_end = 1, 10
    # A finished solve, as Build Depth Mesh needs it.
    for prop, data in (("camera_object", bpy.data.cameras.new("solved")), ("cloud_object", None)):
        ob = bpy.data.objects.new(prop, data)
        scene.collection.objects.link(ob)
        setattr(settings, prop, ob)
    settings.result_engine = 'COLMAP'
    settings.solved_clip = settings.clip

    view = bpy.context.preferences.view
    for language, locale in (("en", "en_US"), ("pl", "pl_PL")):
        view.language = locale
        view.use_translate_interface = view.use_translate_tooltips = view.use_translate_reports = True
        settings.result_valid = True
        sub = folder / language
        sub.mkdir()
        run_language(language, sub)


with tempfile.TemporaryDirectory(prefix="wf_message_") as tmp:
    run(Path(tmp))
if failed:
    print("WORK FOLDER MESSAGE FAILED: %d cases" % len(failed), flush=True)
    sys.exit(1)
print("WORK FOLDER MESSAGE PASSED")
