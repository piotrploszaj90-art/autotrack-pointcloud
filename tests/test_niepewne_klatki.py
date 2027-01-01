"""P10: klatki z małą liczbą punktów, które po wygładzeniu dalej leżą poza torem, są uzupełniane z sąsiadów."""

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_weak_smooth as scene  # noqa: E402

from autotrack_pointcloud import camera_smooth, pair_check, pose_filter  # noqa: E402

UP = (0.0, 5.0, 0.0)
DOWN = (0.0, -5.0, 0.0)
NONE = (0.0, 0.0, 0.0)


def _keep(offsets, count=20, frames=None, n=101, **more):
    frames = frames or list(range(1, n + 1))
    return pose_filter.uncertain_frames(frames, [count] * len(frames),
                                        [offsets.get(f, NONE) for f in frames], **more)


def _dropped(keep):
    return [i + 1 for i, kept in enumerate(keep) if not kept]


class UncertainFramesTests(unittest.TestCase):
    def test_lonely_jump_is_dropped(self):
        self.assertEqual(_dropped(_keep({40: UP})), [40])

    def test_many_points_keep_the_frame(self):
        self.assertEqual(_dropped(_keep({40: UP}, count=50)), [])

    def test_small_offset_keeps_the_frame(self):
        self.assertEqual(_dropped(_keep({40: (0.0, 2.9, 0.0)})), [])

    def test_jump_confirmed_by_the_next_frame_stays(self):
        self.assertEqual(_dropped(_keep({40: UP, 41: (0.0, 4.5, 0.0)})), [])

    def test_opposite_jumps_do_not_confirm_each_other(self):
        self.assertEqual(_dropped(_keep({40: UP, 41: DOWN})), [40, 41])

    def test_hole_is_never_longer_than_max_gap_and_best_frame_stays(self):
        offsets = {f: (0.0, (5.0 + 0.1 * abs(f - 50)) * (-1) ** f, 0.0) for f in range(40, 61)}
        keep = _keep(offsets, max_share=1.0)
        kept = [i + 1 for i, k in enumerate(keep) if k]
        self.assertGreater(keep.count(False), 10)
        self.assertLessEqual(max(np.diff(kept)), 12)
        self.assertIn(50, kept)

    def test_existing_holes_count(self):
        frames = [f for f in range(1, 102) if not 41 <= f <= 51]
        self.assertTrue(all(_keep({40: UP}, frames=frames)))

    def test_share_limit_counts_already_dropped_and_takes_the_worst(self):
        offsets = {f: (0.0, float(f), 0.0) for f in range(10, 100, 5)}
        self.assertEqual(_dropped(_keep(offsets)), list(range(50, 100, 5)))
        self.assertEqual(_dropped(_keep(offsets, already=9)), [90, 95])

    def test_first_and_last_stay(self):
        self.assertEqual(_dropped(_keep({1: UP, 101: UP})), [])


def _film(jumps):
    """120 klatek po 30 punktów; `jumps` przesuwa kamerę rozwiązania razem z jej punktami."""
    frames, data, matrices, counts, path, _ = scene._make_scene(n=120)
    for frame, jump in jumps.items():
        name = "f_%06d.png" % frame
        rot, _ = data["poses"][name]
        place = matrices[frame - 1][:3, 3] + jump
        index, _ = data["views"][name]
        xy = camera_smooth._project(scene.LENS, rot, place, data["points"][0][index])[1]
        data["poses"][name] = (rot, -rot @ place)
        data["views"][name] = (index, xy)
        matrices[frame - 1][:3, 3] = place
    return frames, data, matrices, counts, path


def _write_database(folder, cameras):
    """Baza jak z COLMAP-a: każda klatka dopasowana do 6 następnych, punkty obrazu widziane z `cameras`."""
    xyz = np.random.default_rng(5).uniform((-3.0, -4.0, 5.0), (3.0, 4.0, 7.0), (60, 3))
    con = sqlite3.connect(os.path.join(folder, "database.db"))
    con.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
    con.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    con.execute("CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    same = np.column_stack([np.arange(60)] * 2).astype(np.uint32).tobytes()
    for i, (rotation, place) in enumerate(cameras, 1):
        xy = camera_smooth._project(scene.LENS, rotation, place, xyz)[1]
        keys = np.column_stack([xy, np.zeros((60, 4))]).astype(np.float32)
        con.execute("INSERT INTO images VALUES (?, ?)", (i, "f_%06d.png" % i))
        con.execute("INSERT INTO keypoints VALUES (?, 60, 6, ?)", (i, keys.tobytes()))
        for j in range(i + 1, min(i + 6, len(cameras)) + 1):
            con.execute("INSERT INTO two_view_geometries VALUES (?, 60, 2, ?)", (i * 2147483647 + j, same))
    con.commit()
    con.close()


class SmoothReliableTests(unittest.TestCase):
    def _run(self, jumps, real=(), database=True):
        """`real`: klatki, w których kamera naprawdę skoczyła (tak mówią dopasowania)."""
        frames, data, matrices, counts, path = _film(jumps)
        p, before, _ = scene._run(frames, data, matrices, counts)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        p.workspace = folder.name
        if database:
            _write_database(folder.name, [
                (data["poses"]["f_%06d.png" % f][0], path[f - 1] + (np.array(jumps[f]) if f in real else 0.0))
                for f in frames])
        return (p, data, path, before) + p._smooth_reliable(data, frames, matrices, counts)

    def test_wrong_cameras_leave_the_path(self):
        jumps = {50: (0.0, 0.6, 0.3), 51: (0.0, -0.6, 0.3), 70: (0.3, 0.5, 0.0)}
        p, data, path, before, kept, after, dropped = self._run(jumps)
        # Bez odrzucania ta klatka zostaje daleko od toru.
        self.assertGreater(np.linalg.norm(before[49][:3, 3] - path[49]), 0.1)
        self.assertEqual(dropped, [50, 51, 70])
        self.assertEqual(len(kept), 117)
        self.assertEqual(len(after), 117)
        miss = [np.linalg.norm(m[:3, 3] - path[f - 1]) for f, m in zip(kept, after)]
        self.assertLess(max(miss), 0.02)
        self.assertLessEqual(p._final_error(data, kept, after), 0.345)

    def test_jump_seen_by_the_matches_keeps_its_camera(self):
        jumps = {50: (0.0, 0.6, 0.3), 70: (0.3, 0.5, 0.0)}
        *_, kept, _after, dropped = self._run(jumps, real=(50,))
        self.assertEqual(dropped, [70])
        self.assertIn(50, kept)

    def test_without_matches_nothing_is_filled(self):
        *_, before, kept, after, dropped = self._run({50: (0.0, 0.6, 0.3)}, database=False)
        self.assertEqual((dropped, len(kept)), ([], 120))
        np.testing.assert_array_equal(np.array(before), np.array(after))

    def test_error_counts_own_cameras_and_the_second_one_all(self):
        p, data, _path, _before, kept, after, dropped = self._run({50: (0.0, 0.6, 0.3)})
        self.assertEqual(dropped, [50])
        own, every = (p._final_error(data, kept, after, filled=f) for f in (False, True))
        self.assertLess(own, 0.345)
        self.assertGreater(every, own + 0.1)  # punkty klatki 50 pasują tylko do jej złej kamery

    def test_median_of_the_filled_frames_ignores_one_point_at_the_camera(self):
        frames, data, matrices, _counts, _path = _film({})
        p, _before, _ = scene._run(frames, data, matrices, _counts)
        kept = [f for f in frames if f != 50]
        cameras = [matrices[f - 1] for f in kept]
        self.assertIsNone(p._filled_median(data, frames, matrices))
        plain = p._filled_median(data, kept, cameras)
        index, xy = data["views"]["f_000050.png"]
        xy = xy.copy()
        xy[0] += 50000.0  # rzut punktu leżącego prawie w kamerze
        data["views"]["f_000050.png"] = (index, xy)
        self.assertGreater(p._final_error(data, kept, cameras, filled=True), 10.0)
        self.assertLess(abs(p._filled_median(data, kept, cameras) - plain), 0.5)

    def test_real_jolt_stays(self):
        *_, kept, _after, dropped = self._run({50: (0.0, 0.5, 0.0), 51: (0.0, 0.5, 0.0), 52: (0.0, 0.5, 0.0)})
        self.assertEqual(dropped, [])
        self.assertEqual(len(kept), 120)

    def test_clean_film_is_unchanged(self):
        *_, before, kept, after, dropped = self._run({})
        self.assertEqual(dropped, [])
        np.testing.assert_array_equal(np.array(before), np.array(after))


class EpipolarTests(unittest.TestCase):
    def test_error_is_in_pixels_and_zero_for_the_true_camera(self):
        xyz = np.random.default_rng(1).uniform((-2.0, -2.0, 5.0), (2.0, 2.0, 8.0), (50, 3))
        first, second = (np.eye(3), np.zeros(3)), (scene._rot_y(0.02), np.array([0.3, 0.0, 0.0]))
        a, b = (camera_smooth._project(scene.LENS, *camera, xyz)[1] for camera in (first, second))
        self.assertLess(pair_check.epipolar_errors(scene.LENS, first, second, a, b).max(), 1e-3)
        shifted = np.median(pair_check.epipolar_errors(scene.LENS, first, second, a, b + (0.0, 2.0)))
        self.assertTrue(1.0 < shifted < 2.0, shifted)  # 2 px w poprzek linii, rozłożone na oba obrazy
        self.assertEqual(len(pair_check.epipolar_errors(scene.LENS, first, first, a, a)), 0)


if __name__ == "__main__":
    unittest.main()
