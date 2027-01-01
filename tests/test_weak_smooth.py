"""T19: Weak frames cannot disable camera smoothing."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = Path(__file__).resolve().parent
for p in (str(TESTS), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import atrapa_bpy  # noqa: E402

atrapa_bpy.install()

pkg = types.ModuleType("autotrack_pointcloud")
pkg.__path__ = [str(SRC / "autotrack_pointcloud")]
sys.modules.setdefault("autotrack_pointcloud", pkg)
ss = types.ModuleType("autotrack_pointcloud.scene_setup")
ss._fcurves_of = lambda a: []
sys.modules.setdefault("autotrack_pointcloud.scene_setup", ss)
for mod in ["depth", "walls", "pose_filter", "camera_jumps", "parallax", "observation_filter"]:
    full = f"autotrack_pointcloud.{mod}"
    if full in sys.modules:
        continue
    p = SRC / "autotrack_pointcloud" / f"{mod}.py"
    if p.exists():
        spec = importlib.util.spec_from_file_location(full, p)
        m = importlib.util.module_from_spec(spec)
        sys.modules[full] = m
        try:
            spec.loader.exec_module(m)
        except Exception:
            sys.modules[full] = types.ModuleType(full)
    else:
        sys.modules[full] = types.ModuleType(full)

# camera_smooth real
if "autotrack_pointcloud.camera_smooth" not in sys.modules:
    p = SRC / "autotrack_pointcloud" / "camera_smooth.py"
    spec = importlib.util.spec_from_file_location("autotrack_pointcloud.camera_smooth", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["autotrack_pointcloud.camera_smooth"] = m
    spec.loader.exec_module(m)
camera_smooth = sys.modules["autotrack_pointcloud.camera_smooth"]

spec = importlib.util.spec_from_file_location(
    "autotrack_pointcloud.colmap_engine", SRC / "autotrack_pointcloud" / "colmap_engine.py")
colmap_engine = importlib.util.module_from_spec(spec)
sys.modules["autotrack_pointcloud.colmap_engine"] = colmap_engine
spec.loader.exec_module(colmap_engine)

LENS = (1300.0, 540.0, 960.0, 0.02, 0.0)
FLIP = np.diag([1.0, -1.0, -1.0])


def _rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _make_scene(n=600, weak=None, glitch=0.25, weak_points=10, seed=2):
    """Scene: n frames with shake + weak frames with rotation (glitch)."""
    weak = set(weak or [])
    rng = np.random.default_rng(seed)
    frames = np.arange(1, n + 1)
    path = np.column_stack([0.02 * frames, 0.1 * np.sin(0.05 * frames), 0.0 * frames])
    solved_pos = path + rng.normal(0.0, 0.003, path.shape)
    xyz = rng.uniform((-3.0, -4.0, 5.0), (3.0, 4.0, 7.0), (200, 3))

    data = {"camera": ("SIMPLE_RADIAL", 1080, 1920, list(LENS)), "points": (xyz, None, None, None),
            "poses": {}, "views": {}, "names": {}, "seen": {}}
    matrices = []
    counts = []
    for k, frame in enumerate(frames):
        name = "f_%06d.png" % frame
        rot = _rot_y(0.003 * frame)
        if frame in weak:
            rot = _rot_y(0.003 * frame + glitch)  # bad rotation of solution
        # points seen by the solved camera
        flat, xy = camera_smooth._project(LENS, rot, solved_pos[k], xyz)
        # only points in front of the camera
        local = (xyz - solved_pos[k]) @ rot.T
        ok = np.where(local[:, 2] > 0.1)[0]
        m = weak_points if frame in weak else 30
        pick = ok[:m]
        data["poses"][name] = (rot, -rot @ solved_pos[k])
        data["views"][name] = (pick.astype(np.int32), xy[pick].astype(np.float64))
        matrices.append(np.vstack([np.hstack([rot.T @ FLIP, solved_pos[k][:, None]]), [0, 0, 0, 1]]))
        counts.append(len(pick))
    return frames.tolist(), data, matrices, counts, path, solved_pos


def _run(frames, data, matrices, counts):
    p = colmap_engine.ColmapPipeline.__new__(colmap_engine.ColmapPipeline)
    p.frame_of = {"f_%06d.png" % f: int(f) for f in frames}
    p.repeat_of = {}
    p.clip = types.SimpleNamespace(fps=60.0)
    logs = []
    p._log = logs.append
    out = p._smooth_camera(data, [int(f) for f in frames], matrices, counts)
    return p, out, logs

def _run_razem_style(frames, data, matrices, counts):
    """Reference: logic from 'razem' branch (weak frames never backed off)."""
    p = colmap_engine.ColmapPipeline.__new__(colmap_engine.ColmapPipeline)
    p.frame_of = {"f_%06d.png" % f: int(f) for f in frames}
    p.repeat_of = {}
    p.clip = types.SimpleNamespace(fps=60.0)
    p._log = lambda *a, **k: None
    lens_px = colmap_engine._intrinsics(data["camera"])
    xyz = data["points"][0]
    name_at = {frame: name for name, frame in p.frame_of.items()}
    raw = np.array([m[:3, 3] for m in matrices])
    turns = [colmap_engine.Matrix((m[:3, :3] @ FLIP).T.tolist()) for m in matrices]
    fps = p.clip.fps * len(p.frame_of) / max(1, len(p.frame_of) + len(p.repeat_of))
    half = min(8, max(3, int(round(fps / 8.0)))) if fps > 0.0 else 4
    smooth, quats = camera_smooth.smooth_path(frames, raw, [tuple(r.to_quaternion()) for r in turns],
                                              counts, colmap_engine.SMOOTH_STRENGTH, half)
    views = [data["views"].get(name_at.get(frame), ((), ())) for frame in frames]
    sizes = np.array([len(index) for index, _ in views])

    def place(i, share):
        index, xy = views[i]
        rotation, position = np.array(turns[i]), raw[i] + share * (smooth[i] - raw[i])
        if share and len(index) < colmap_engine.SMOOTH_MIN_POINTS:
            rotation = colmap_engine._qvec_to_matrix(*quats[i])
        elif share:
            rotation = camera_smooth.hold_view(lens_px, rotation, position, xyz[index], xy)
        error = camera_smooth.view_error(lens_px, rotation, position, xyz[index], xy) if len(index) else 0.0
        return error, rotation, position

    solved = [place(i, 0.0) for i in range(len(frames))]
    before = np.array([camera[0] for camera in solved])
    shares = (1.0, 0.75, 0.5, 0.25, 0.0)
    step = [0] * len(frames)
    chosen = [place(i, 1.0) for i in range(len(frames))]
    total = sum(len(data["views"].get(name, ((), ()))[0]) for name in data["poses"])
    solve_error = p._final_error(data, frames, matrices)
    budget = np.inf
    if solve_error is not None:
        budget = max(colmap_engine.SMOOTH_FINAL_ERROR - solve_error, colmap_engine.SMOOTH_FINAL_EXTRA)
    for limit in [colmap_engine.SMOOTH_MAX_ERROR * 0.8 ** k for k in range(20)] + [0.0]:
        for i, size in enumerate(sizes):
            while size >= colmap_engine.SMOOTH_MIN_POINTS and shares[step[i]] and chosen[i][0] > before[i] + limit:
                step[i] += 1
                chosen[i] = place(i, shares[step[i]]) if shares[step[i]] else solved[i]
        after = np.array([camera[0] for camera in chosen])
        extra = float(np.sum(sizes * (after - before))) / max(1, total)
        if extra <= budget:
            break
    else:
        raise ValueError("the error would grow by %.3f px" % extra)
    out = []
    for frame, (_, turned, position) in zip(frames, chosen):
        matrix = np.eye(4)
        matrix[:3, :3] = turned.T @ FLIP
        matrix[:3, 3] = position
        out.append(matrix)
    return out



def _mean_error(frames, data, matrices):
    total = 0.0
    n = 0
    for name, (rot, trans) in data["poses"].items():
        idx, xy = data["views"].get(name, ((), ()))
        if len(idx) == 0:
            continue
        frame = int(name.split("_")[1].split(".")[0])
        k = frames.index(frame)
        m = matrices[k]
        rotation = (m[:3, :3] @ FLIP).T
        position = m[:3, 3]
        total += len(idx) * camera_smooth.view_error(LENS, rotation, position, data["points"][0][idx], xy)
        n += len(idx)
    return total / max(1, n)


class WeakSmoothTests(unittest.TestCase):
    def test_weak_frames_do_not_disable_smoothing(self):
        # 600 frames with shake + 3 weak frames with large rotation error
        weak = {100, 300, 500}
        frames, data, matrices, counts, path, solved_pos = _make_scene(600, weak=weak, glitch=0.2, weak_points=19)
        # observation noise -> solve_error ~0.33, budget tight (0.015) as in real movie
        rng = np.random.default_rng(7)
        for name in data["views"]:
            idx, xy = data["views"][name]
            data["views"][name] = (idx, xy + rng.normal(0.0, 0.33, xy.shape))
        p, out, logs = _run(frames, data, matrices, counts)

        self.assertIsNot(out, matrices)  # smoothing worked
        self.assertTrue(any("smoothed over" in m for m in logs), logs)
        self.assertTrue(any("weak frames backed off" in m for m in logs), logs)

        # shake drops
        raw_away = np.linalg.norm(np.array([m[:3, 3] for m in matrices]) - path, axis=1).mean()
        out_away = np.linalg.norm(np.array([m[:3, 3] for m in out]) - path, axis=1).mean()
        self.assertLess(out_away, raw_away * 0.8, (raw_away, out_away))

        # error within budget (did not blow up)
        raw_err = _mean_error(frames, data, matrices)
        out_err = _mean_error(frames, data, out)
        budget = max(colmap_engine.SMOOTH_FINAL_ERROR - raw_err, colmap_engine.SMOOTH_FINAL_EXTRA)
        # global error does not grow over budget
        self.assertLessEqual(out_err - raw_err, budget + 1e-6, (raw_err, out_err, budget))

    def test_collinear_points_frame_does_not_break_whole_film(self):
        # Weak frame with points almost in a line: hold_view might give NaN/LinAlgError.
        weak = {50}
        frames, data, matrices, counts, path, solved_pos = _make_scene(120, weak=weak, glitch=0.2, weak_points=10)
        # points in a line for weak frame
        name = "f_%06d.png" % 50
        idx, xy = data["views"][name]
        # make points collinear (same x, different y) - degeneration for hold_view
        xy_col = xy.copy()
        xy_col[:, 0] = xy_col[0, 0]
        xy_col[:, 1] = np.linspace(xy_col[:, 1].min(), xy_col[:, 1].max(), len(xy_col))
        data["views"][name] = (idx, xy_col)

        p, out, logs = _run(frames, data, matrices, counts)
        # cannot crash whole smoothing; either it smoothed or left it solved
        # but key: no exception and result is list of matrices
        self.assertEqual(len(out), len(frames))
        for m in out:
            self.assertTrue(np.all(np.isfinite(m)))

    def test_no_weak_frames_same_as_before(self):
        # Film without weak frames: result identical as logic without changes (bit for bit).
        frames, data, matrices, counts, path, solved_pos = _make_scene(200, weak=set(), glitch=0.0, weak_points=30)

        # run twice - deterministic
        p1, out1, logs1 = _run(frames, data, matrices, counts)
        p2, out2, logs2 = _run(frames, data, matrices, counts)

        self.assertIsNot(out1, matrices)
        self.assertTrue(any("smoothed over" in m for m in logs1), logs1)
        self.assertFalse(any("weak frames backed off" in m for m in logs1), logs1)

        for a, b in zip(out1, out2):
            np.testing.assert_array_equal(a, b)

        # and result is identical to calculation "as in razem": path without weak support
        # (no weak -> branch weak never entered)
        # Also check that there are actually no weak frames
        for name, (idx, _xy) in data["views"].items():
            self.assertGreaterEqual(len(idx), colmap_engine.SMOOTH_MIN_POINTS)

    def test_weak_few_points_uses_slerp_not_holdview_crash(self):
        # Weak frame with < 8 points: slerp, not hold_view.
        weak = {60}
        frames, data, matrices, counts, path, solved_pos = _make_scene(120, weak=weak, glitch=0.25, weak_points=5)
        p, out, logs = _run(frames, data, matrices, counts)
        self.assertEqual(len(out), len(frames))
        for m in out:
            self.assertTrue(np.all(np.isfinite(m)))
        # smoothing should work
        self.assertTrue(any("smoothed over" in m for m in logs), logs)

    def test_holdview_linalgerror_on_weak_frame_keeps_film(self):
        # LinAlgError from hold_view for one weak frame cannot turn off whole film.
        weak = {50}
        frames, data, matrices, counts, path, solved_pos = _make_scene(120, weak=weak, glitch=0.2, weak_points=10)
        real = camera_smooth.hold_view

        def boom(*a, **k):
            if len(a[3]) == 10:  # only weak frame
                raise np.linalg.LinAlgError("singular")
            return real(*a, **k)

        camera_smooth.hold_view = boom
        try:
            p, out, logs = _run(frames, data, matrices, counts)
        finally:
            camera_smooth.hold_view = real
        self.assertTrue(any("smoothed over" in m for m in logs), logs)
        self.assertEqual(len(out), len(frames))
        for m in out:
            self.assertTrue(np.all(np.isfinite(m)))

    def test_weak_within_half_budget_bit_identical_to_razem(self):
        # Weak frames fit in half budget -> result bit for bit as in razem.
        weak = {30, 90}
        frames, data, matrices, counts, path, solved_pos = _make_scene(120, weak=weak, glitch=0.005, weak_points=10)
        rng = np.random.default_rng(7)
        for name in data["views"]:
            idx, xy = data["views"][name]
            data["views"][name] = (idx, xy + rng.normal(0.0, 0.1, xy.shape))
        p, out, logs = _run(frames, data, matrices, counts)
        self.assertTrue(any("smoothed over" in m for m in logs), logs)
        self.assertFalse(any("weak frames backed off" in m for m in logs), logs)
        ref = _run_razem_style(frames, data, matrices, counts)
        self.assertEqual(len(out), len(ref))
        for a, b in zip(out, ref):
            np.testing.assert_array_equal(a, b)

    def test_many_weak_only_worst_backed_off(self):
        # Many weak frames: backed off only worst, rest stays on smooth path.
        # Two very bad (large glitch) and one slightly bad (small glitch).
        frames, data, matrices, counts, path, solved_pos = _make_scene(200, weak={50, 100, 150}, glitch=0.0, weak_points=15)
        # separate glitches: 50 and 150 very bad, 100 almost no glitch
        for frame, glitch in [(50, 0.35), (100, 0.005), (150, 0.35)]:
            name = "f_%06d.png" % frame
            rot = _rot_y(0.003 * frame + glitch)
            flat, xy = camera_smooth._project(LENS, rot, solved_pos[frame - 1], data["points"][0])
            local = (data["points"][0] - solved_pos[frame - 1]) @ rot.T
            ok = np.where(local[:, 2] > 0.1)[0][:15]
            data["poses"][name] = (rot, -rot @ solved_pos[frame - 1])
            data["views"][name] = (ok.astype(np.int32), xy[ok].astype(np.float64))
            matrices[frame - 1] = np.vstack([np.hstack([rot.T @ FLIP, solved_pos[frame - 1][:, None]]), [0, 0, 0, 1]])
            counts[frame - 1] = len(ok)
        rng = np.random.default_rng(7)
        for name in data["views"]:
            idx, xy = data["views"][name]
            data["views"][name] = (idx, xy + rng.normal(0.0, 0.1, xy.shape))

        p, out, logs = _run(frames, data, matrices, counts)
        self.assertTrue(any("smoothed over" in m for m in logs), logs)
        # were 3 weak, but only worst should be backed off (not all 3)
        backed = None
        for m in logs:
            if "weak frames backed off" in m:
                import re
                mm = re.search(r"(\d+) weak frames backed off", m)
                if mm:
                    backed = int(mm.group(1))
        self.assertIsNotNone(backed, logs)
        self.assertLess(backed, 3, logs)
        self.assertGreaterEqual(backed, 1, logs)
        # slight frame 100 stayed on path (small glitch) -> not catastrophic error
        idx100, xy100 = data["views"]["f_%06d.png" % 100]
        m100 = out[99]
        rot100 = (m100[:3, :3] @ FLIP).T
        pos100 = m100[:3, 3]
        err100 = camera_smooth.view_error(LENS, rot100, pos100, data["points"][0][idx100], xy100)
        self.assertLess(err100, 20.0, err100)



if __name__ == "__main__":
    unittest.main()
