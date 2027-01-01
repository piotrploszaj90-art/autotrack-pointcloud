"""Tests for walls.find_surfaces on real-like synthetic scenes."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PKG = SRC / "autotrack_pointcloud"
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))
import walls

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
import test_walls as base


def _concat(parts):
    pts = np.concatenate([p for p, _ in parts], axis=0)
    nrm = np.concatenate([n for _, n in parts], axis=0)
    return pts, nrm


def _patch(rng, origin, u, v, su, sv, normal, count):
    p, n = base._patch(rng, origin, u, v, su, sv, normal, count)
    return (p, n)


def _room_parts(rng, floor_count=12000, ceiling_count=12000, wall_counts=None):
    if wall_counts is None:
        wall_counts = [9000, 9000, 9000, 9000]
    parts = []
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, 1], floor_count))
    parts.append(_patch(rng, [0, 0, 2.5], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, -1], ceiling_count))
    # wall_x0
    parts.append(_patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [1, 0, 0], wall_counts[0]))
    # wall_xw
    parts.append(_patch(rng, [4, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [-1, 0, 0], wall_counts[1]))
    # wall_y0
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, 1, 0], wall_counts[2]))
    # wall_yl
    parts.append(_patch(rng, [0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, -1, 0], wall_counts[3]))
    return parts


def base_room():
    rng = np.random.default_rng(1234)
    parts = _room_parts(rng)
    return _concat(parts)


def room_with_split_wall():
    rng = np.random.default_rng(1234)
    parts = []
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, 1], 12000))
    parts.append(_patch(rng, [0, 0, 2.5], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, -1], 12000))
    # three layers at x=0, 0.05, 0.1
    for x0 in [0.0, 0.05, 0.1]:
        parts.append(_patch(rng, [x0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [1, 0, 0], 3000))
    parts.append(_patch(rng, [4, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [-1, 0, 0], 9000))
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, 1, 0], 9000))
    parts.append(_patch(rng, [0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, -1, 0], 9000))
    return _concat(parts)


def room_with_occluded_wall():
    rng = np.random.default_rng(1234)
    parts = []
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, 1], 12000))
    parts.append(_patch(rng, [0, 0, 2.5], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, -1], 12000))
    parts.append(_patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [1, 0, 0], 9000))
    parts.append(_patch(rng, [4, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [-1, 0, 0], 9000))
    # wall_y0 only upper half
    parts.append(_patch(rng, [0, 0, 1.0], [1, 0, 0], [0, 0, 1], 4.0, 1.5, [0, 1, 0], 9000))
    parts.append(_patch(rng, [0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, -1, 0], 9000))
    return _concat(parts)


def room_with_windowed_wall():
    rng = np.random.default_rng(1234)
    parts = []
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, 1], 12000))
    parts.append(_patch(rng, [0, 0, 2.5], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, -1], 12000))
    # wall_x0 with window mask
    p, n = base._patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [1, 0, 0], 9000)
    mask = ~((p[:, 1] >= 1.5) & (p[:, 1] <= 3.5) & (p[:, 2] >= 1.0) & (p[:, 2] <= 1.5))
    p = p[mask]
    n = n[mask]
    parts.append((p, n))
    parts.append(_patch(rng, [4, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [-1, 0, 0], 9000))
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, 1, 0], 9000))
    parts.append(_patch(rng, [0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, -1, 0], 9000))
    return _concat(parts)


def room_with_bent_wall():
    rng = np.random.default_rng(1234)
    parts = []
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, 1], 12000))
    parts.append(_patch(rng, [0, 0, 2.5], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, -1], 12000))
    # wall_x0, bend in x: x += 0.05 * sin(pi * y / 5)
    p, n = base._patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [1, 0, 0], 9000)
    p = p.copy()
    p[:, 0] += 0.05 * np.sin(np.pi * p[:, 1] / 5.0)
    parts.append((p, n))
    parts.append(_patch(rng, [4, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [-1, 0, 0], 9000))
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, 1, 0], 9000))
    parts.append(_patch(rng, [0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, -1, 0], 9000))
    return _concat(parts)


def room_L_shape():
    rng = np.random.default_rng(1234)
    parts = []
    # floor rect A: x 0..4, y 0..2
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 2.0, [0, 0, 1], 8000))
    # floor rect B: x 0..2, y 2..5
    parts.append(_patch(rng, [0, 2, 0], [1, 0, 0], [0, 1, 0], 2.0, 3.0, [0, 0, 1], 6000))
    # ceiling rect A
    parts.append(_patch(rng, [0, 0, 2.5], [1, 0, 0], [0, 1, 0], 4.0, 2.0, [0, 0, -1], 8000))
    # ceiling rect B
    parts.append(_patch(rng, [0, 2, 2.5], [1, 0, 0], [0, 1, 0], 2.0, 3.0, [0, 0, -1], 6000))
    # wall bottom: y=0, x 0..4
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, -1, 0], 3000))
    # wall right of A: x=4, y 0..2
    parts.append(_patch(rng, [4, 0, 0], [0, 1, 0], [0, 0, 1], 2.0, 2.5, [-1, 0, 0], 3000))
    # wall top of A (y=2, x 2..4)
    parts.append(_patch(rng, [2, 2, 0], [1, 0, 0], [0, 0, 1], 2.0, 2.5, [0, 1, 0], 3000))
    # wall right of B: x=2, y 2..5
    parts.append(_patch(rng, [2, 2, 0], [0, 1, 0], [0, 0, 1], 3.0, 2.5, [-1, 0, 0], 3000))
    # wall top of B: y=5, x 0..2
    parts.append(_patch(rng, [0, 5, 0], [1, 0, 0], [0, 0, 1], 2.0, 2.5, [0, -1, 0], 3000))
    # wall left: x=0, y 0..5
    parts.append(_patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [1, 0, 0], 3000))
    return _concat(parts)


def room_with_monitor():
    rng = np.random.default_rng(1234)
    parts = []
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, 1], 12000))
    parts.append(_patch(rng, [0, 0, 2.5], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, -1], 12000))
    parts.append(_patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [1, 0, 0], 9000))
    parts.append(_patch(rng, [4, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [-1, 0, 0], 9000))
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, 1, 0], 9000))
    parts.append(_patch(rng, [0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, -1, 0], 9000))
    # desk top
    parts.append(_patch(rng, [0, 0, 0.75], [1, 0, 0], [0, 1, 0], 1.5, 0.8, [0, 0, 1], 5000))
    # monitor top
    parts.append(_patch(rng, [1.4, 1.6, 1.05], [1, 0, 0], [0, 1, 0], 0.6, 0.4, [0, 0, 1], 1000))
    # monitor side at x=2.0
    parts.append(_patch(rng, [2.0, 1.6, 0.75], [0, 1, 0], [0, 0, 1], 0.4, 0.3, [-1, 0, 0], 500))
    # monitor side at y=2.0
    parts.append(_patch(rng, [1.4, 2.0, 0.75], [1, 0, 0], [0, 0, 1], 0.6, 0.3, [0, -1, 0], 500))
    return _concat(parts)


def room_tilted(deg):
    pts, nrm = base_room()
    rot = base._rot_x(deg)
    pts = base._apply(rot, pts)
    nrm = base._apply(rot, nrm)
    return pts, nrm


def room_uneven():
    rng = np.random.default_rng(1234)
    parts = []
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, 1], 12000))
    parts.append(_patch(rng, [0, 0, 2.5], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, -1], 12000))
    parts.append(_patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [1, 0, 0], 9000))
    parts.append(_patch(rng, [4, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [-1, 0, 0], 9000))
    # wall_y0 with only 100 points
    parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, 1, 0], 100))
    parts.append(_patch(rng, [0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, -1, 0], 9000))
    return _concat(parts)


class TestRealLikeScenes(unittest.TestCase):
    def test_base_room(self):
        pts, nrm = base_room()
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual([s["kind"] for s in res],
                         ["floor", "ceiling", "wall", "wall", "wall", "wall"])

    def test_wall_with_three_layers(self):
        """Wall layers 5 cm apart are merged into one wall."""
        pts, nrm = room_with_split_wall()
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual([s["kind"] for s in res],
                         ["floor", "ceiling", "wall", "wall", "wall", "wall"])

    def test_wall_visible_only_in_upper_half(self):
        pts, nrm = room_with_occluded_wall()
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual([s["kind"] for s in res],
                         ["floor", "ceiling", "wall", "wall", "wall", "wall"])

    def test_wall_with_window(self):
        pts, nrm = room_with_windowed_wall()
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual([s["kind"] for s in res],
                         ["floor", "ceiling", "wall", "wall", "wall", "wall"])

    def test_wall_slightly_bent(self):
        pts, nrm = room_with_bent_wall()
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual([s["kind"] for s in res],
                         ["floor", "ceiling", "wall", "wall", "wall", "wall"])

    def test_room_L_shape(self):
        pts, nrm = room_L_shape()
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual([s["kind"] for s in res],
                         ["floor", "ceiling", "wall", "wall", "wall",
                          "wall", "wall", "wall"])
        wall_d = sorted({round(abs(float(s["d"])), 1)
                         for s in res if s["kind"] == "wall"})
        self.assertEqual(wall_d, [0.0, 2.0, 4.0, 5.0])

    def test_monitor_on_desk_is_not_a_wall(self):
        pts, nrm = room_with_monitor()
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual([s["kind"] for s in res],
                         ["floor", "ceiling", "wall", "wall", "wall", "wall"])

    def test_room_tilted_5_degrees(self):
        pts, nrm = room_tilted(5.0)
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual([s["kind"] for s in res],
                         ["floor", "ceiling", "wall", "wall", "wall", "wall"])

    def test_room_tilted_10_degrees(self):
        pts, nrm = room_tilted(10.0)
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual([s["kind"] for s in res],
                         ["floor", "ceiling", "wall", "wall", "wall", "wall"])

    @unittest.expectedFailure
    def test_very_uneven_density(self):
        """The sparse wall has 0.2% of the points, far below min_share (2%)."""
        pts, nrm = room_uneven()
        res = walls.find_surfaces(pts, nrm)
        # Expected: all walls detected, but implementation may miss the sparse one.
        self.assertEqual([s["kind"] for s in res],
                         ["floor", "ceiling", "wall", "wall", "wall", "wall"])

    def test_leaning_wall_is_found_whole(self):
        """One wall leans, the others stand: it keeps its points and its lean."""
        rng = np.random.default_rng(1234)
        for lean in (3.4, -8.0, 13.6):
            parts = _room_parts(rng)
            p, n = parts[2]
            rot = _rot_y(lean)
            parts[2] = (base._apply(rot, p), base._apply(rot, n))
            res = walls.find_surfaces(*_concat(parts))
            self.assertEqual([s["kind"] for s in res], ["floor", "ceiling", "wall", "wall", "wall", "wall"])
            tilts = [abs(np.degrees(np.arcsin(s["normal"][2]))) for s in res[2:]]
            self.assertAlmostEqual(max(tilts), abs(lean), delta=0.3)
            self.assertEqual(sorted(tilts)[:3], [0.0, 0.0, 0.0])
            self.assertGreater(min(s["share"] for s in res[2:]), 0.9 * 9000 / 60000)
            for s in res:
                self.assertLess(np.abs(s["corners"] @ s["normal"] + s["d"]).max(), 1e-9)

    def test_tilted_room_keeps_true_normals(self):
        for deg in (5.0, 10.0):
            res = walls.find_surfaces(*room_tilted(deg))
            up = base._apply(base._rot_x(deg), np.array([[0.0, 0.0, 1.0]]))[0]
            self.assertGreater(float(res[0]["normal"] @ up), np.cos(np.radians(0.3)))
            self.assertLess(float(res[1]["normal"] @ up), -np.cos(np.radians(0.3)))

    def test_perfectly_flat_floor_below_a_table(self):
        rng = np.random.default_rng(3)
        for height in (0.0, -1.0, 0.37):
            floor = np.column_stack([rng.uniform(0, 4, 6000), rng.uniform(0, 5, 6000), np.full(6000, height)])
            table = np.column_stack([rng.uniform(1, 3, 6000), rng.uniform(1, 3, 6000), np.full(6000, height + 0.8)])
            up = np.tile([0.0, 0.0, 1.0], (6000, 1))
            parts = [(floor, up), (table, up)] + _room_parts(rng)[2:]
            for p, _n in parts[2:]:
                p[:, 2] += height
            res = walls.find_surfaces(*_concat(parts))
            self.assertEqual(res[0]["kind"], "floor")
            self.assertAlmostEqual(-res[0]["d"], height, delta=0.001)

    def test_table_is_not_the_floor(self):
        """No floor to be seen, but walls going on below the table top."""
        parts = _room_parts(np.random.default_rng(4))
        parts[0] = (parts[0][0] * (0.4, 0.4, 1.0) + (1.0, 1.0, 0.8), parts[0][1])
        self.assertNotIn("floor", [s["kind"] for s in walls.find_surfaces(*_concat(parts))])

    def test_bent_piece_of_floor_is_laid_level(self):
        """Only a corner of the floor is seen and it came out bent by 16 degrees."""
        parts = _room_parts(np.random.default_rng(6))
        p, n = parts[0]
        near = (p[:, 0] < 2.0) & (p[:, 1] < 2.0)
        rot, middle = _rot_y(16.0), np.array([1.0, 1.0, 0.0])
        parts[0] = (base._apply(rot, p[near] - middle) + middle, base._apply(rot, n[near]))
        res = walls.find_surfaces(*_concat(parts))
        self.assertEqual(res[0]["kind"], "floor")
        self.assertEqual(res[0]["normal"].tolist(), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(res[0]["d"], 0.0, delta=0.1)
        self.assertAlmostEqual(np.degrees(np.arccos(res[0]["fitted"][2])), 16.0, delta=1.5)

    def test_far_points_change_nothing(self):
        pts, nrm = base_room()
        expected = walls.find_surfaces(pts, nrm)
        for far in (1e3, 1e7, 1e8, 1e300):
            p = np.concatenate([pts, [[far, 0.0, 0.0], [0.0, -far, far]]])
            n = np.concatenate([nrm, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
            res = walls.find_surfaces(p, n)
            self.assertEqual([s["kind"] for s in res], [s["kind"] for s in expected])
            for a, b in zip(res, expected):
                self.assertTrue(np.allclose(a["corners"], b["corners"], atol=0.01))

    def test_points_on_a_line_are_no_surface(self):
        x = np.linspace(0.0, 5.0, 2000)
        for normal in ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]):
            for pts in (np.column_stack([x, 0 * x, 0 * x]), np.column_stack([x, 0 * x, x])):
                self.assertEqual(walls.find_surfaces(pts, np.tile(normal, (2000, 1))), [])


def _rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])


if __name__ == "__main__":
    unittest.main()
