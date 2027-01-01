"""Blender test: distortion of a known lens on short clips, and linear camera keys.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_known_lens.py
"""

import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import bpy

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autotrack_pointcloud import colmap_engine as engine  # noqa: E402


def write_model(folder, k1, images):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "cameras.txt"), "w") as fh:
        fh.write("# cameras\n1 SIMPLE_RADIAL 1080 1920 1339.0569 540 960 %r\n" % k1)
    with open(os.path.join(folder, "images.txt"), "w") as fh:
        for i in range(images):
            fh.write("%d 1 0 0 0 0 0 0 1 f_%06d.png\n1 1 -1\n" % (i + 1, i + 1))


def solve(k1, images_after=10, fail=False):
    """_reconstruct with COLMAP replaced: returns (k1 of the result, its images, pipeline, commands)."""
    ws = tempfile.mkdtemp(prefix="known_lens_")
    try:
        p = engine.ColmapPipeline.__new__(engine.ColmapPipeline)
        p.workspace, p.images_dir, p.image_list = ws, ws, None
        p.width, p.height, p.colmap = 1080, 1920, "colmap"
        p.frame_of = {"f_%06d.png" % i: i for i in range(1, 11)}
        p.notes, p.last_error = [], ""
        p.s = types.SimpleNamespace(focal_mode='SEARCH', refine_distortion=True, colmap_features='SIFT',
                                    colmap_overlap=10, colmap_max_error=2.0, colmap_lightglue=False)
        p.clip = types.SimpleNamespace(tracking=types.SimpleNamespace(camera=None), source='MOVIE',
                                       filepath="x.mp4", library=None)
        p._log = lambda text: None
        commands = []

        def colmap(label, title, command, options, p0, p1, total=0, stages=None):
            options = dict(options)
            commands.append((command, options))
            yield True
            if command in ("bundle_adjuster", "point_filtering"):
                if fail:
                    return 1
                write_model(options["output_path"], engine._camera_k1(options["input_path"]), images_after)
            elif command == "model_converter":
                shutil.copytree(options["input_path"], options["output_path"], dirs_exist_ok=True)
            return 0

        def solved(database, names, long_shot, total):
            yield True
            write_model(os.path.join(ws, "solved"), k1, 10)
            return os.path.join(ws, "solved")

        p._colmap = p._colmap_gpu = colmap
        p._solve_matched = solved
        steps = p._reconstruct()
        while True:
            try:
                next(steps)
            except StopIteration as stop:
                text = stop.value
                break
        assert os.path.basename(text) == "text", text
        return engine._camera_k1(text), engine._text_model_images(text), p, commands
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def test_distortion():
    engine.metadata.read_device = lambda path: "Google Pixel 10a"
    engine.feature_check.features_ok = lambda database, total: (True, "")

    # A longer clip: its small measured distortion stays, nothing is adjusted again.
    for good in (-0.012, 0.021):
        k1, images, p, commands = solve(good)
        assert (k1, images) == (good, 10), (k1, images)
        assert not any(c == "bundle_adjuster" for c, _o in commands)
        assert not p.fixed_distortion

    # The short clip of a room: adjusted again with k1 = 0 kept, focal length kept.
    for bad in (0.0604, -0.08):
        k1, images, p, commands = solve(bad)
        assert (k1, images) == (0.0, 10), (k1, images)
        adjusted = [o for c, o in commands if c == "bundle_adjuster"]
        assert len(adjusted) == 2
        for options in adjusted:
            assert options["BundleAdjustment.refine_extra_params"] == 0
            assert options["BundleAdjustment.refine_focal_length"] == 0

    # Failing or losing frames: the first solve stays.
    for problem in ({"fail": True}, {"images_after": 5}):
        k1, images, p, _commands = solve(0.0604, **problem)
        assert (k1, images) == (0.0604, 10), (problem, k1, images)
        assert not p.fixed_distortion


def test_linear_keys():
    ob = bpy.data.objects.new("cam", None)
    bpy.context.scene.collection.objects.link(ob)
    for frame, x in ((1, 0.0), (2, 1.0), (10, 9.0), (11, 0.0)):
        ob.location.x = x
        ob.keyframe_insert("location", frame=frame)
    engine._linear_keys(ob)
    for frame in range(2, 11):
        bpy.context.scene.frame_set(frame)
        assert abs(ob.location.x - (frame - 1.0)) < 1e-4, (frame, ob.location.x)


test_distortion()
test_linear_keys()
print("KNOWN_LENS PASSED")
