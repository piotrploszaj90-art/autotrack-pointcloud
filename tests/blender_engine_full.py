"""Whole-path Blender test of the built-in engine: FULL solve, then DENSIFY, no fakes.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_engine_full.py
"""

import os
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
        rgba = np.ones((HEIGHT, WIDTH, 4), np.float32)
        rgba[..., :3] = image[..., None]
        path = os.path.join(folder, "shot_%04d.png" % (frame + 1))
        out = bpy.data.images.new("frame", WIDTH, HEIGHT, alpha=True)
        out.pixels.foreach_set(rgba.ravel())
        out.filepath_raw = path
        out.file_format = 'PNG'
        out.save()
        bpy.data.images.remove(out)
        first = first or path
    return first


def _run_operator(mode):
    """Run the operator behind the button. A program exception fails with its full traceback."""
    try:
        result = bpy.ops.autotrack.track_solve(mode=mode)
    except RuntimeError as ex:
        raise AssertionError("%s failed:\n%s" % (mode, ex)) from None
    assert result == {'FINISHED'}, "%s returned %s" % (mode, result)


def run(folder):
    scene = bpy.context.scene
    addon.register()
    settings = scene.autotrack_pc
    clip = bpy.data.movieclips.load(_make_footage(folder))
    assert clip.frame_duration == FRAMES, "sequence has %d frames" % clip.frame_duration
    settings.clip = clip
    settings.engine = 'BLENDER'
    settings.depth_auto = False

    try:
        _run_operator('FULL')
    finally:
        # Printed also on failure: shows whether the footage itself was solvable.
        tracking = clip.tracking.objects.active
        print("solve: valid=%s, error=%.3f px, tracks=%d, bundles=%d" % (
            tracking.reconstruction.is_valid, tracking.reconstruction.average_error,
            len(tracking.tracks), sum(t.has_bundle for t in tracking.tracks)), flush=True)

    assert settings.result_valid, "result_valid is False"
    assert settings.result_engine == 'BLENDER', "result_engine is %r" % settings.result_engine
    assert settings.solved_clip == clip, "solved_clip is %r" % settings.solved_clip
    assert settings.camera_object is not None, "no camera_object"
    cloud = settings.cloud_object
    assert cloud is not None, "no point cloud"
    points = cloud.data.vertices if cloud.type == 'MESH' else cloud.data.points
    assert len(points) > 0, "the point cloud is empty"
    assert settings.result_points > 0, "result_points is %d" % settings.result_points
    assert 0.0 < settings.result_error < 1.0, "result_error is %.3f px" % settings.result_error

    _run_operator('DENSIFY')
    assert settings.result_valid, "result_valid is False after DENSIFY"
    print("densify: points=%d" % settings.result_points)


try:
    with tempfile.TemporaryDirectory(prefix="autotrack_engine_") as tmp:
        run(tmp)
    print("OK: built-in engine, FULL and DENSIFY")
except Exception:
    traceback.print_exc()
    sys.exit(1)
