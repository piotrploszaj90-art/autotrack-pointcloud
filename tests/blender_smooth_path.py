"""Blender test: the solved camera path is smoothed and the points stay in their places.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_smooth_path.py
"""

import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from mathutils import Euler

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autotrack_pointcloud import camera_smooth, colmap_engine as engine  # noqa: E402

LENS = (1300.0, 540.0, 960.0, 0.02, 0.0)
FLIP = np.diag([1.0, -1.0, -1.0])


def write_model(folder, frames, true_position, solved_position):
    """A COLMAP text model whose cameras were solved at `solved_position`, turned to fit the points."""
    rng = np.random.default_rng(1)
    xyz = rng.uniform((-3.0, -4.0, 5.0), (3.0, 4.0, 7.0), (200, 3))
    ids = rng.permutation(1000)[:200] + 1  # COLMAP's point ids have gaps and any order
    with open(os.path.join(folder, "cameras.txt"), "w") as fh:
        fh.write("1 SIMPLE_RADIAL 1080 1920 1300 540 960 0.02\n")
    with open(os.path.join(folder, "points3D.txt"), "w") as fh:
        for i, point in zip(ids, xyz):
            fh.write("%d %r %r %r 9 9 9 0.1 %s\n" % (
                i, *map(float, point), " ".join("%d 0" % (k + 1) for k in range(len(frames)))))
    with open(os.path.join(folder, "images.txt"), "w") as fh:
        for k, frame in enumerate(frames):
            rotation = np.array(Euler((0.0, 0.003 * frame, 0.0)).to_matrix())
            _, xy = camera_smooth._project(LENS, rotation, true_position[k], xyz)
            rotation = camera_smooth.hold_view(LENS, rotation, solved_position[k], xyz, xy)
            q = engine.Matrix(rotation.tolist()).to_quaternion()
            t = -np.array(q.to_matrix()) @ solved_position[k]
            fh.write("%d %r %r %r %r %r %r %r 1 f_%06d.png\n" % (k + 1, *q, *map(float, t), frame))
            fh.write("5 5 -1 " + " ".join("%r %r %d" % (float(x), float(y), i) for (x, y), i in zip(xy, ids)) + "\n")


def run(frames, true_position, solved_position, repeat_of=None, broken=False):
    folder = tempfile.mkdtemp(prefix="smooth_path_")
    try:
        write_model(folder, frames, true_position, solved_position)
        data = engine.read_model(folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    p = engine.ColmapPipeline.__new__(engine.ColmapPipeline)
    p.frame_of = {"f_%06d.png" % f: int(f) for f in frames}
    p.repeat_of = repeat_of or {}
    p.clip = types.SimpleNamespace(fps=60.0)
    logs = []
    p._log = logs.append
    matrices = []
    for rot, trans in data["poses"].values():
        world = np.eye(4)
        world[:3, :3], world[:3, 3] = rot.T @ FLIP, -rot.T @ trans
        matrices.append(world)
    if broken:
        data["views"] = None
    out = p._smooth_camera(data, [int(f) for f in frames], matrices, [200] * len(frames))

    def error(cameras):
        return np.mean([camera_smooth.view_error(LENS, (m[:3, :3] @ FLIP).T, m[:3, 3], data["points"][0][index], xy)
                        for m, (index, xy) in zip(cameras, data["views"].values())])
    return p, matrices, out, logs, error


def test_jitter():
    for step in (1, 2):  # 2: every other frame was a skipped repeat
        frames = np.arange(1, 1 + 40 * step, step)
        path = np.column_stack([0.02 * frames, 0.1 * np.sin(0.05 * frames), 0.0 * frames])
        solved = path + np.random.default_rng(2).normal(0.0, 0.003, path.shape)
        repeats = {int(f) + 1: int(f) for f in frames} if step == 2 else {}
        p, raw, out, logs, error = run(frames, path, solved, repeats)
        away = [np.linalg.norm(np.array([m[:3, 3] for m in ms]) - path, axis=1).mean() for ms in (raw, out)]
        assert away[1] < 0.7 * away[0], (step, away)
        assert error(out) < error(raw) + 0.1, (step, error(raw), error(out))
        assert "smoothed" in logs[-1], logs
        for frame, matrix in p._with_repeats([int(f) for f in frames], out):
            if frame in repeats:
                assert matrix is out[list(frames).index(repeats[frame])]


def test_real_jolt_stays():
    """A one-frame move that the footage shows is not a solve error."""
    frames = np.arange(1, 41)
    path = np.column_stack([0.02 * frames, 0.0 * frames, 0.0 * frames])
    path[20, 0] += 0.5
    _p, _raw, out, _logs, _error = run(frames, path, path)
    assert np.linalg.norm(out[20][:3, 3] - path[20]) < 0.26, out[20][:3, 3] - path[20]


def test_final_error_budget():
    """Shaking that the footage really shows is smoothed only as far as the final error allows."""
    frames = np.arange(1, 61)
    path = np.column_stack([0.02 * frames, 0.1 * np.sin(0.05 * frames), 0.0 * frames])
    path += np.random.default_rng(3).normal(0.0, 0.01, path.shape)
    budget = engine.SMOOTH_FINAL_ERROR, engine.SMOOTH_FINAL_EXTRA
    results = []
    try:
        for final, extra in ((np.inf, np.inf), (0.0, 0.1)):
            engine.SMOOTH_FINAL_ERROR, engine.SMOOTH_FINAL_EXTRA = final, extra
            p, raw, out, logs, error = run(frames, path, path)
            moved = np.linalg.norm([a[:3, 3] - b[:3, 3] for a, b in zip(raw, out)], axis=1).sum()
            results.append((error(out) - error(raw), moved))
            assert "smoothed over" in logs[-1], logs
    finally:
        engine.SMOOTH_FINAL_ERROR, engine.SMOOTH_FINAL_EXTRA = budget
    (free, _), (kept, moved) = results
    assert free > 0.1, results  # without the budget this path breaks it
    assert 0.05 < kept <= 0.1 + 1e-6 and moved > 0.0, results


def test_failure_keeps_the_solve():
    frames = np.arange(1, 21)
    path = np.column_stack([0.02 * frames, 0.0 * frames, 0.0 * frames])
    _p, raw, out, logs, _error = run(frames, path, path, broken=True)
    assert out is raw and "not smoothed" in logs[-1], logs


test_jitter()
test_real_jolt_stays()
test_final_error_budget()
test_failure_keeps_the_solve()
print("SMOOTH_PATH PASSED")
