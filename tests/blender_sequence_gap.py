"""Blender test: an image sequence with a missing file must end with a warning that names it.

Blender ends the clip just before the gap, so without a warning the user does not know that the
rest of the footage was not used. The real operator and Pipeline._prepare / _finish run; only the
heavy computing is replaced.

  blender -b --factory-startup --python-exit-code 1 -P tests/blender_sequence_gap.py
"""

import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import depth, scene_setup  # noqa: E402
from autotrack_pointcloud.operators import AUTOTRACK_OT_track_solve as Operator  # noqa: E402
from autotrack_pointcloud.pipeline import Pipeline  # noqa: E402

reports = []

# Blender does not let a script create a modal operator: a plain class with the same methods.
Driver = type("Driver", (), {k: v for k, v in vars(Operator).items() if not k.startswith(("__", "bl_", "rna_"))})
Driver.report = lambda self, kind, text: reports.append((set(kind), text))


def no_stage(self):
    yield True


def fake_solve(self):
    """Stands in for the camera solver; leaves what Pipeline._finish reads."""
    yield True
    cameras = [SimpleNamespace(frame=f, average_error=0.4) for f in range(self.sfra, self.efra + 1)]
    self.tobj = SimpleNamespace(tracks=[], reconstruction=SimpleNamespace(cameras=cameras, is_valid=True))
    self.final_error = 0.4
    self.tripod_used = False


def install_fakes():
    for name in ("_track_forward", "_track_backward", "_prefilter", "_thin_for_solve"):
        setattr(Pipeline, name, no_stage)
    Pipeline._solve = fake_solve
    scene_setup.auto_orient = lambda scene, clip, s: "Orientation unchanged"
    scene_setup.build_cloud = lambda scene, clip, s: 80
    scene_setup.build_path = lambda scene, clip, s: None
    scene_setup._fit_camera_clipping = lambda cam_ob, root, clip, s: None
    depth.ready = lambda settings: False


# -- footage ------------------------------------------------------------------

def series(folder, numbers, digits=4):
    """Small PNG files shot_<number>.png. Returns the path of the first one."""
    paths = [folder / ("shot_%0*d.png" % (digits, n)) for n in numbers]
    image = bpy.data.images.new("frame", 64, 48)
    image.filepath_raw = str(paths[0])
    image.file_format = 'PNG'
    image.save()
    bpy.data.images.remove(image)
    for path in paths[1:]:
        shutil.copy(paths[0], path)
    return paths[0]


def movie(path):
    scene = bpy.data.scenes.new("movie")
    scene.camera = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    scene.collection.objects.link(scene.camera)
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 1
    scene.cycles.device = 'CPU'
    scene.render.resolution_x, scene.render.resolution_y = 64, 48
    scene.frame_start, scene.frame_end = 1, 12
    scene.render.image_settings.media_type = 'VIDEO'
    scene.render.ffmpeg.format = 'MPEG4'
    scene.render.ffmpeg.codec = 'H264'
    scene.render.filepath = str(path)
    bpy.ops.render.render(animation=True, scene=scene.name)
    bpy.data.scenes.remove(scene)


# -- cases --------------------------------------------------------------------

def solve(path, mode, frames, scene_range=None):
    """One click on a fresh clip. Returns the reports of the operator."""
    # Removing only the clip of a finished scene crashes the next solve: clear what it made too.
    for collection in (bpy.data.objects, bpy.data.meshes, bpy.data.cameras,
                       bpy.data.collections, bpy.data.movieclips):
        for item in list(collection):
            collection.remove(item)
    clip = bpy.data.movieclips.load(str(path))
    assert clip.frame_duration == frames, "setup: clip has %d frames, not %d" % (clip.frame_duration, frames)
    scene = bpy.context.scene
    s = scene.autotrack_pc
    s.clip = clip
    s.engine = 'BLENDER'
    s.depth_auto = False
    s.result_valid = False
    s.use_scene_range = scene_range is not None
    if scene_range:
        scene.frame_start, scene.frame_end = scene_range
    reports.clear()
    op = Driver()
    op.mode = mode
    result = op.execute(bpy.context)
    assert result == {'FINISHED'} and s.result_valid, (result, reports)
    return list(reports)


def expect_warning(got, missing):
    kind, text = got[-1]
    assert kind == {'WARNING'} and missing in text and "missing" in text, \
        "wanted a WARNING with %r and 'missing', got %s %r" % (missing, kind, text)


def expect_quiet(got):
    assert got[-1][0] == {'INFO'} and not any('WARNING' in kind for kind, _text in got), got


def gap(folder, mode):
    first = series(folder, [n for n in range(1, 41) if n != 15])
    expect_warning(solve(first, mode, 14), "shot_0015.png")


def complete(folder):
    first = series(folder, range(1, 41))
    for mode in ('FULL', 'ALL'):
        expect_quiet(solve(first, mode, 40))


def other_files(folder):
    first = series(folder, range(1, 41))
    for name in ("shot_0041_old.png", "other_0050.png", "shot_0060.txt"):
        shutil.copy(first, folder / name)
    expect_quiet(solve(first, 'FULL', 40))


def six_digits(folder):
    first = series(folder, [n for n in range(87, 127) if n != 101], digits=6)
    expect_warning(solve(first, 'FULL', 14), "shot_000101.png")


def video(folder):
    path = folder / "shot_0001.mp4"
    movie(path)
    shutil.copy(path, folder / "shot_0003.mp4")
    series(folder, (1, 2, 16))
    expect_quiet(solve(path, 'FULL', 12))


def range_before_gap(folder):
    first = series(folder, [n for n in range(1, 41) if n != 15])
    expect_quiet(solve(first, 'FULL', 14, scene_range=(1, 10)))


CASES = (("1 gap in the middle, FULL", lambda folder: gap(folder, 'FULL')),
         ("1 gap in the middle, ALL", lambda folder: gap(folder, 'ALL')),
         ("2 complete series", complete),
         ("3 other files in the folder", other_files),
         ("4 gap, numbers from 000087", six_digits),
         ("5 video file", video),
         ("6 scene range ends before the gap", range_before_gap))


def run():
    addon.register()
    install_fakes()
    failed = 0
    with tempfile.TemporaryDirectory(prefix="autotrack_gap_") as folder:
        for number, (name, case) in enumerate(CASES):
            sub = Path(folder) / str(number)
            sub.mkdir()
            try:
                case(sub)
                print("PASS %s" % name, flush=True)
            except Exception:
                failed += 1
                traceback.print_exc()
                print("FAIL %s" % name, flush=True)
    addon.unregister()
    return failed


failed = run()
if failed:
    print("SEQUENCE GAP FAILED: %d" % failed)
    sys.exit(1)
print("SEQUENCE GAP PASSED")
