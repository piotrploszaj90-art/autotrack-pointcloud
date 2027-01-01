"""Blender test: repeated frames are left out for a movie and for an image sequence.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_duplicate_frames.py
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autotrack_pointcloud import colmap_engine as engine  # noqa: E402


def make_png(path, arr):
    h, w = arr.shape
    img = bpy.data.images.new("tmp", width=w, height=h)
    pixels = np.ones((h, w, 4), dtype=np.float32)
    pixels[:, :, :3] = arr[:, :, None]
    img.pixels.foreach_set(pixels.ravel())
    img.filepath_raw, img.file_format = path, 'PNG'
    img.save()
    bpy.data.images.remove(img)


def check(count, repeated=(), sequence=False, size=(12, 8), break_frame=None):
    """Run the check on `count` images where those in `repeated` show the picture before them."""
    ws = tempfile.mkdtemp(prefix="dup_test_")
    try:
        names = ["f_%06d.png" % (i + 1) for i in range(count)]
        for i, name in enumerate(names):
            if i not in repeated:
                arr = np.random.default_rng(i).random(size)
            make_png(os.path.join(ws, name), arr)
        if break_frame is not None:
            with open(os.path.join(ws, names[break_frame]), "w") as fh:
                fh.write("not a png")
        p = engine.ColmapPipeline.__new__(engine.ColmapPipeline)
        p.workspace = p.images_dir = ws
        p.frame_of = {name: i + 1 for i, name in enumerate(names)}
        p.repeat_of = {}
        p.image_list = None  # a movie: COLMAP reads the whole folder
        if sequence:
            p.image_list = os.path.join(ws, "images.txt")
            with open(p.image_list, "w") as fh:
                fh.write("\n".join(names) + "\n")
        logs = []
        p._log = logs.append
        before = len(bpy.data.images)
        most = 0
        steps = p._exclude_duplicate_frames()
        while True:
            try:
                assert next(steps) is True
                most = max(most, len(bpy.data.images) - before)
            except StopIteration as stop:
                skipped = stop.value
                break
        assert most == 0 and len(bpy.data.images) == before, "images stay in memory"
        listed = None
        if p.image_list:
            with open(p.image_list) as fh:
                listed = fh.read().split()
        return names, skipped, listed, p, logs
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def test_repeated():
    for sequence in (False, True):
        for size in ((12, 8), (90, 160)):
            names, skipped, listed, p, logs = check(12, (3, 7, 8, 11), sequence, size)
            kept = [n for i, n in enumerate(names) if i not in (3, 7, 8, 11)]
            assert skipped == [names[i] for i in (3, 7, 8, 11)], (sequence, size, skipped)
            assert listed == kept and list(p.frame_of) == kept, (sequence, listed)
            assert p.repeat_of == {4: 3, 8: 7, 9: 7, 12: 11}, p.repeat_of
            assert any("skipped: 4 of 12" in text for text in logs), logs


def test_all_kept():
    for sequence in (False, True):
        for case in ({}, {"break_frame": 2}, {"repeated": (2, 3, 4)}):
            names, skipped, listed, p, logs = check(5, sequence=sequence, **case)
            assert skipped == [] and list(p.frame_of) == names and p.repeat_of == {}, (case, skipped)
            assert listed == (names if sequence else None), (case, listed)
            if case:
                assert "all kept" in logs[-1], logs
            if "break_frame" in case:
                assert names[2] in logs[-1], logs


def test_camera_of_repeats():
    p = engine.ColmapPipeline.__new__(engine.ColmapPipeline)
    p.repeat_of = {2: 1, 6: 5}
    # Frame 5 got no camera, so the frame repeating it gets none either.
    assert p._with_repeats([1, 3, 7], ["a", "b", "c"]) == [(1, "a"), (2, "a"), (3, "b"), (7, "c")]


test_repeated()
test_all_kept()
test_camera_of_repeats()
print("DUPLICATE_FRAMES PASSED")
