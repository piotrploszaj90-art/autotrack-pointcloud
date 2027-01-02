"""Built-in engine with cameras in only part of the frames: result_filled must say so.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_engine_partial.py
"""

import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud.result_rating import rate  # noqa: E402

WIDTH, HEIGHT, FRAMES = 768, 432, 40
FOCAL = 576.0  # pixels
TEXEL = 0.005  # metres


def _texture(rng):
    """Grey noise covered with sharp dots of random size and brightness."""
    size = 2048
    tex = np.kron(rng.uniform(0.35, 0.65, (size // 16, size // 16)), np.ones((16, 16))).astype(np.float32)
    for _ in range(9000):
        r = int(rng.integers(3, 14))
        x, y = rng.integers(r, size - r, 2)
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        tex[y - r:y + r + 1, x - r:x + r + 1][xx * xx + yy * yy <= r * r] = rng.choice((0.05, 0.2, 0.8, 0.95))
    return tex


def _sample(tex, a, b):
    """Bilinear lookup at plane coordinates in metres (wraps around)."""
    size = tex.shape[0]
    a, b = a / TEXEL, b / TEXEL
    i, j = np.floor(a).astype(np.int64), np.floor(b).astype(np.int64)
    fa, fb = a - i, b - j
    i0, j0, i1, j1 = i % size, j % size, (i + 1) % size, (j + 1) % size
    return ((tex[j0, i0] * (1 - fa) + tex[j0, i1] * fa) * (1 - fb)
            + (tex[j1, i0] * (1 - fa) + tex[j1, i1] * fa) * fb)


def _save(path, image):
    rgba = np.ones((HEIGHT, WIDTH, 4), np.float32)
    rgba[..., :3] = image[..., None]
    out = bpy.data.images.new("frame", WIDTH, HEIGHT, alpha=True)
    out.pixels.foreach_set(rgba.ravel())
    out.filepath_raw = path
    out.file_format = 'PNG'
    out.save()
    bpy.data.images.remove(out)


def _make_footage(folder):
    """Floor z=0, back wall y=5, left wall x=-2.5; the camera moves sideways and turns a little."""
    rng = np.random.default_rng(1)
    textures = [_texture(rng) for _ in range(3)]
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5 - WIDTH / 2, np.arange(HEIGHT) + 0.5 - HEIGHT / 2)
    u, v = u / FOCAL, v / FOCAL  # v grows upwards, like the rows of a Blender image
    pitch = np.radians(-14.0)
    first = None
    for frame in range(FRAMES):
        t = frame / (FRAMES - 1)
        origin = np.array([-0.6 + 1.6 * t, 0.25 * t, 1.5 + 0.1 * t])
        yaw = np.radians(8.0 * t)  # positive turns towards the left wall
        forward = np.array([-np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
        right = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        up = np.cross(right, forward)
        d = forward + u[..., None] * right + v[..., None] * up
        image = np.full((HEIGHT, WIDTH), 0.5, np.float32)
        nearest = np.full((HEIGHT, WIDTH), np.inf)
        for tex, axis, value in zip(textures, (2, 1, 0), (0.0, 5.0, -2.5)):
            with np.errstate(divide="ignore", invalid="ignore"):
                dist = (value - origin[axis]) / d[..., axis]
            hit = (dist > 0) & (dist < nearest)
            points = origin + dist[hit][:, None] * d[hit]
            a, b = (points[:, k] for k in range(3) if k != axis)
            image[hit] = _sample(tex, a, b)
            nearest[hit] = dist[hit]
        path = os.path.join(folder, "shot_%04d.png" % (frame + 1))
        _save(path, image)
        first = first or path
    return first


def _case(name, clean, folder, noise):
    """Solve a copy of the clean film with the frames in `noise` replaced; True if the result is honest."""
    shutil.copytree(clean, folder)
    for frame in noise:
        grain = np.random.default_rng(frame).uniform(0.3, 0.7, (HEIGHT, WIDTH)).astype(np.float32)
        _save(os.path.join(folder, "shot_%04d.png" % frame), grain)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    settings = bpy.context.scene.autotrack_pc
    clip = bpy.data.movieclips.load(os.path.join(folder, "shot_0001.png"))
    settings.clip = clip
    settings.engine = 'BLENDER'
    settings.depth_auto = False
    result = bpy.ops.autotrack.track_solve(mode='FULL')
    assert result == {'FINISHED'} and settings.result_valid, "solve failed: %s" % result

    cameras = len(clip.tracking.objects.active.reconstruction.cameras)
    filled, frames = settings.result_filled, settings.result_frames
    level = rate(settings.result_error, filled, frames)[0]
    wrong = []
    if frames != FRAMES:
        wrong.append("result_frames != %d" % FRAMES)
    if noise:
        if cameras >= 32:
            wrong.append("film not broken enough, cameras >= 32")
        if filled != FRAMES - cameras:
            wrong.append("result_filled != %d" % (FRAMES - cameras))
        if level == "GOOD":
            wrong.append("rating is GOOD")
    else:
        if filled != 0:
            wrong.append("result_filled != 0")
        if level != "GOOD":
            wrong.append("rating is not GOOD")
    print("%s %s: cameras=%d, result_filled=%d, result_frames=%d, error=%.3f, rating=%s%s" % (
        "BAD" if wrong else "OK", name, cameras, filled, frames, settings.result_error, level,
        " (%s)" % "; ".join(wrong) if wrong else ""), flush=True)
    return not wrong


good = True
with tempfile.TemporaryDirectory(prefix="autotrack_partial_") as tmp:
    addon.register()
    clean = os.path.join(tmp, "clean")
    os.mkdir(clean)
    _make_footage(clean)
    for name, noise in (("A", range(0)), ("B", range(23, 41)), ("C", range(16, 26))):
        try:
            good = _case(name, clean, os.path.join(tmp, name), noise) and good
        except Exception:
            traceback.print_exc()
            print("BAD %s: exception" % name, flush=True)
            good = False
sys.exit(0 if good else 1)
