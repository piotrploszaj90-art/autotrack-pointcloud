"""Tests for walls.find_surfaces (NumPy only, no Blender)."""

import importlib.util
import math
import sys
import time
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_WALLS_PATH = SRC / "autotrack_pointcloud" / "walls.py"
_spec = importlib.util.spec_from_file_location("autotrack_walls", _WALLS_PATH)
walls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(walls)

_UPRIGHT_PATH = SRC / "autotrack_pointcloud" / "upright.py"
_uspec = importlib.util.spec_from_file_location("autotrack_upright", _UPRIGHT_PATH)
upright = importlib.util.module_from_spec(_uspec)
_uspec.loader.exec_module(upright)


def _normalize(v):
    v = np.asarray(v, dtype=np.float64)
    length = np.sqrt((v * v).sum(axis=-1, keepdims=True))
    return v / np.maximum(length, 1e-12)


def _rot_z(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_x(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _apply(matrix, points):
    return (
        points[:, 0:1] * matrix[0][None, :]
        + points[:, 1:2] * matrix[1][None, :]
        + points[:, 2:3] * matrix[2][None, :]
    )


def _patch(rng, origin, u, v, size_u, size_v, normal, count,
           point_noise=0.01, normal_noise_deg=5.0, flip_frac=0.5):
    a = rng.random(count) * size_u
    b = rng.random(count) * size_v
    origin = np.asarray(origin, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    pts = (
        origin[None, :]
        + a[:, None] * u[None, :]
        + b[:, None] * v[None, :]
        + rng.normal(0.0, point_noise, size=(count, 3))
    )
    sigma = math.radians(normal_noise_deg)
    nrm = normal[None, :] + rng.normal(0.0, sigma, size=(count, 3))
    nrm = _normalize(nrm)
    flips = rng.random(count) < flip_frac
    nrm[flips] *= -1.0
    return pts, nrm


def _room_data(rng, width=4.0, length=5.0, height=2.5, rot_deg=0.0,
               floor_count=12000, ceiling_count=12000, wall_count=9000,
               wall_counts=None, point_noise=0.01, normal_noise_deg=5.0,
               flip_frac=0.5):
    """Room [0,w] x [0,l] x [0,h], rotated around z. Returns pts, nrm, info."""
    parts = []
    info = {}

    def add(name, origin, u, v, su, sv, normal, count):
        p, n = _patch(rng, origin, u, v, su, sv, normal, count,
                      point_noise, normal_noise_deg, flip_frac)
        parts.append((p, n))
        info[name] = {"origin": np.asarray(origin, dtype=np.float64),
                      "normal": np.asarray(normal, dtype=np.float64)}

    if wall_counts is None:
        wall_counts = [wall_count] * 4
    add("floor", [0, 0, 0], [1, 0, 0], [0, 1, 0], width, length,
        [0, 0, 1], floor_count)
    add("ceiling", [0, 0, height], [1, 0, 0], [0, 1, 0], width, length,
        [0, 0, -1], ceiling_count)
    add("wall_x0", [0, 0, 0], [0, 1, 0], [0, 0, 1], length, height,
        [1, 0, 0], wall_counts[0])
    add("wall_xw", [width, 0, 0], [0, 1, 0], [0, 0, 1], length, height,
        [-1, 0, 0], wall_counts[1])
    add("wall_y0", [0, 0, 0], [1, 0, 0], [0, 0, 1], width, height,
        [0, 1, 0], wall_counts[2])
    add("wall_yl", [0, length, 0], [1, 0, 0], [0, 0, 1], width, height,
        [0, -1, 0], wall_counts[3])

    pts = np.concatenate([p for p, _ in parts], axis=0)
    nrm = np.concatenate([n for _, n in parts], axis=0)
    rot = _rot_z(rot_deg)
    if rot_deg != 0.0:
        pts = _apply(rot, pts)
        nrm = _apply(rot, nrm)
        for item in info.values():
            item["origin"] = _apply(rot, item["origin"][None, :])[0]
            item["normal"] = _apply(rot, item["normal"][None, :])[0]
    return pts, nrm, info


def _angle_between(a, b):
    a = _normalize(np.asarray(a, dtype=np.float64))
    b = _normalize(np.asarray(b, dtype=np.float64))
    dot = abs(float((a * b).sum()))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def _plane_distance(surface, origin):
    origin = np.asarray(origin, dtype=np.float64)
    return abs(float((surface["normal"] * origin).sum()) + surface["d"])


class TestWalls(unittest.TestCase):
    def _find(self, name, surfaces, kind):
        return [s for s in surfaces if s["kind"] == kind]

    def _assert_matches(self, surfaces, info, names, kind="wall",
                        angle_deg=2.0, dist=0.05):
        found = self._find("", surfaces, kind)
        self.assertEqual(len(found), len(names), f"count of {kind}: {len(found)}")
        used = set()
        for name in names:
            expected = info[name]
            best = None
            for i, surf in enumerate(found):
                if i in used:
                    continue
                angle = _angle_between(surf["normal"], expected["normal"])
                distance = _plane_distance(surf, expected["origin"])
                if angle <= angle_deg and distance <= dist:
                    best = i
                    break
            self.assertIsNotNone(best, f"no matching surface for {name}")
            used.add(best)

    def test_rotated_room(self):
        rng = np.random.default_rng(1234)
        pts, nrm, info = _room_data(rng, rot_deg=30.0)
        res = walls.find_surfaces(pts, nrm)
        kinds = [s["kind"] for s in res]
        self.assertEqual(kinds[0], "floor")
        self.assertEqual(kinds[1], "ceiling")
        self.assertEqual(kinds.count("floor"), 1)
        self.assertEqual(kinds.count("ceiling"), 1)
        self.assertEqual(kinds.count("wall"), 4)
        floor = res[0]
        ceiling = res[1]
        self.assertGreater(float(floor["normal"][2]), 1.0 - 1e-9)
        self.assertLess(float(ceiling["normal"][2]), -(1.0 - 1e-9))
        self.assertAlmostEqual(floor["d"], 0.0, delta=0.05)
        self.assertAlmostEqual(ceiling["d"], 2.5, delta=0.05)
        self._assert_matches(res, info, ["floor"], "floor")
        self._assert_matches(res, info, ["ceiling"], "ceiling")
        self._assert_matches(
            res, info, ["wall_x0", "wall_xw", "wall_y0", "wall_yl"]
        )
        for surf in res:
            self.assertEqual(surf["corners"].shape, (4, 3))
            self.assertGreater(surf["share"], 0.0)
            self.assertLessEqual(surf["share"], 1.0)
            for corner in surf["corners"]:
                self.assertAlmostEqual(_plane_distance(surf, corner), 0.0, places=6)
        # Walls sorted from largest share.
        shares = [s["share"] for s in res[2:]]
        self.assertEqual(shares, sorted(shares, reverse=True))

    def test_room_with_table_and_cabinet(self):
        rng = np.random.default_rng(99)
        pts, nrm, info = _room_data(rng)
        extras_pts = []
        extras_nrm = []
        # Table top at 0.75: 1.2 x 0.8.
        p, n = _patch(rng, [1.4, 1.6, 0.75], [1, 0, 0], [0, 1, 0],
                      1.2, 0.8, [0, 0, 1], 5000)
        extras_pts.append(p)
        extras_nrm.append(n)
        # Table legs: vertical thin faces.
        for ox, oy in [(1.4, 1.6), (2.6, 1.6), (1.4, 2.4), (2.6, 2.4)]:
            p, n = _patch(rng, [ox, oy, 0.0], [1, 0, 0], [0, 0, 1],
                          0.05, 0.72, [0, 1, 0], 200)
            extras_pts.append(p)
            extras_nrm.append(n)
        # Cabinet 0.7 x 0.4, height 0.8: top plus vertical sides.
        p, n = _patch(rng, [3.1, 0.5, 0.8], [1, 0, 0], [0, 1, 0],
                      0.7, 0.4, [0, 0, 1], 5000)
        extras_pts.append(p)
        extras_nrm.append(n)
        for origin, u, size_u, normal in [
            ([3.1, 0.5, 0.0], [0, 1, 0], 0.4, [1, 0, 0]),
            ([3.8, 0.5, 0.0], [0, 1, 0], 0.4, [-1, 0, 0]),
            ([3.1, 0.5, 0.0], [1, 0, 0], 0.7, [0, 1, 0]),
            ([3.1, 0.9, 0.0], [1, 0, 0], 0.7, [0, -1, 0]),
        ]:
            p, n = _patch(rng, origin, u, [0, 0, 1], size_u, 0.8, normal, 1000)
            extras_pts.append(p)
            extras_nrm.append(n)
        pts = np.concatenate([pts] + extras_pts, axis=0)
        nrm = np.concatenate([nrm] + extras_nrm, axis=0)

        res = walls.find_surfaces(pts, nrm)
        self.assertEqual(len(self._find("", res, "wall")), 4)
        self.assertEqual(len(self._find("", res, "floor")), 1)
        self.assertAlmostEqual(res[0]["d"], 0.0, delta=0.05)
        self._assert_matches(res, info, ["wall_x0", "wall_xw", "wall_y0", "wall_yl"])

    def test_floor_and_two_perpendicular_walls(self):
        rng = np.random.default_rng(7)
        parts = []
        parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0,
                            [0, 0, 1], 10000))
        parts.append(_patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5,
                            [1, 0, 0], 9000))
        parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5,
                            [0, 1, 0], 9000))
        pts = np.concatenate([p for p, _ in parts], axis=0)
        nrm = np.concatenate([n for _, n in parts], axis=0)
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual(len(self._find("", res, "floor")), 1)
        self.assertEqual(len(self._find("", res, "ceiling")), 0)
        self.assertEqual(len(self._find("", res, "wall")), 2)
        info = {
            "w1": {"origin": np.array([0.0, 0.0, 0.0]),
                   "normal": np.array([1.0, 0.0, 0.0])},
            "w2": {"origin": np.array([0.0, 0.0, 0.0]),
                   "normal": np.array([0.0, 1.0, 0.0])},
        }
        self._assert_matches(res, info, ["w1", "w2"])
        wall_list = self._find("", res, "wall")
        angles = [_angle_between(wall_list[0]["normal"], info["w1"]["normal"]),
                  _angle_between(wall_list[1]["normal"], info["w2"]["normal"])]
        self.assertTrue(max(angles) <= 2.0)

    def test_slanted_wall_60_degrees(self):
        rng = np.random.default_rng(2025)
        parts = []
        parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0,
                            [0, 0, 1], 10000))
        parts.append(_patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5,
                            [1, 0, 0], 9000))
        angle = math.radians(60.0)
        normal2 = np.array([math.cos(angle), math.sin(angle), 0.0])
        tangent2 = np.array([-math.sin(angle), math.cos(angle), 0.0])
        parts.append(_patch(rng, [0, 0, 0], tangent2, [0, 0, 1], 4.0, 2.5,
                            normal2, 9000))
        pts = np.concatenate([p for p, _ in parts], axis=0)
        nrm = np.concatenate([n for _, n in parts], axis=0)
        res = walls.find_surfaces(pts, nrm)
        walls_found = self._find("", res, "wall")
        self.assertEqual(len(walls_found), 2)
        info = {
            "w1": {"origin": np.array([0.0, 0.0, 0.0]),
                   "normal": np.array([1.0, 0.0, 0.0])},
            "w2": {"origin": np.array([0.0, 0.0, 0.0]), "normal": normal2},
        }
        self._assert_matches(res, info, ["w1", "w2"])
        found_angle = _angle_between(walls_found[0]["normal"],
                                     walls_found[1]["normal"])
        self.assertAlmostEqual(found_angle, 60.0, delta=2.0)

    def test_random_sphere_has_no_walls(self):
        rng = np.random.default_rng(42)
        p = rng.normal(size=(5000, 3))
        p = _normalize(p) * (rng.random((5000, 1)) ** (1.0 / 3.0))
        n = _normalize(rng.normal(size=(5000, 3)))
        res = walls.find_surfaces(p, n)
        self.assertEqual(len(self._find("", res, "wall")), 0)

    def test_degenerate_inputs(self):
        self.assertEqual(walls.find_surfaces(np.zeros((0, 3)), np.zeros((0, 3))), [])
        rng = np.random.default_rng(3)
        p50 = rng.normal(size=(50, 3))
        n50 = _normalize(rng.normal(size=(50, 3)))
        self.assertEqual(walls.find_surfaces(p50, n50), [])

        pts, nrm, _ = _room_data(np.random.default_rng(5), floor_count=3000,
                                 ceiling_count=3000, wall_count=2000)
        pts = pts.copy()
        nrm = nrm.copy()
        pts[::17] = np.nan
        nrm[::23] = np.nan
        nrm[::29] = 0.0
        before_p = pts.copy()
        before_n = nrm.copy()
        res = walls.find_surfaces(pts, nrm)
        self.assertIsInstance(res, list)
        self.assertGreater(len(res), 0)
        self.assertTrue(np.array_equal(pts, before_p, equal_nan=True))
        self.assertTrue(np.array_equal(nrm, before_n, equal_nan=True))

    def test_up_equals_rotated_room(self):
        rng = np.random.default_rng(77)
        pts, nrm, info = _room_data(
            rng, rot_deg=30.0, wall_counts=[9000, 9300, 9600, 9900]
        )
        res_z = walls.find_surfaces(pts, nrm, up=(0, 0, 1))

        rot = _rot_x(90.0)  # maps z to y
        pts_y = _apply(rot, pts)
        nrm_y = _apply(rot, nrm)
        res_y = walls.find_surfaces(pts_y, nrm_y, up=(0, 1, 0))

        self.assertEqual([s["kind"] for s in res_z],
                         [s["kind"] for s in res_y])
        inv = rot.T
        for a, b in zip(res_z, res_y):
            self.assertAlmostEqual(a["d"], b["d"], delta=1e-6)
            self.assertAlmostEqual(a["share"], b["share"], delta=1e-9)
            self.assertLess(
                _angle_between(a["normal"], _apply(inv, b["normal"][None, :])[0]),
                1e-4,
            )
            self.assertTrue(
                np.allclose(_apply(inv, b["corners"]), a["corners"], atol=1e-4)
            )

    def test_450k_points_under_5_seconds(self):
        rng = np.random.default_rng(450)
        total = 450000
        # Shares: floor 20/65, ceiling 20/65, walls 45/65.
        floor_count = 140000
        ceiling_count = 140000
        wall_counts = [42500, 42500, 42500, 42500]  # sum 170000
        # Build the big cloud directly with exact counts.
        parts = []
        patches = [
            ("floor", [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, 1], floor_count),
            ("ceiling", [0, 0, 2.5], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, -1], ceiling_count),
            ("wall_x0", [0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [1, 0, 0], wall_counts[0]),
            ("wall_xw", [4, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [-1, 0, 0], wall_counts[1]),
            ("wall_y0", [0, 0, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, 1, 0], wall_counts[2]),
            ("wall_yl", [0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, -1, 0], wall_counts[3]),
        ]
        info2 = {}
        rot = _rot_z(17.0)
        for name, origin, u, v, su, sv, normal, count in patches:
            p, n = _patch(rng, origin, u, v, su, sv, normal, count)
            parts.append((p, n))
            info2[name] = {
                "origin": _apply(rot, np.asarray(origin, dtype=np.float64)[None, :])[0],
                "normal": _apply(rot, np.asarray(normal, dtype=np.float64)[None, :])[0],
            }
        pts = np.concatenate([p for p, _ in parts], axis=0)
        nrm = np.concatenate([n for _, n in parts], axis=0)
        pts = _apply(rot, pts)
        nrm = _apply(rot, nrm)
        self.assertEqual(pts.shape[0], total)

        start = time.perf_counter()
        res = walls.find_surfaces(pts, nrm)
        elapsed = time.perf_counter() - start
        print(f"\n450000 points: {elapsed:.3f} s")
        self.assertLess(elapsed, 5.0)
        self.assertEqual(len(self._find("", res, "floor")), 1)
        self.assertEqual(len(self._find("", res, "ceiling")), 1)
        self.assertEqual(len(self._find("", res, "wall")), 4)
        self._assert_matches(res, info2, ["wall_x0", "wall_xw", "wall_y0", "wall_yl"])


def _ceiling_walls_room(rng, floor=False, ceiling=True, table=False):
    """Room 4x5x2.5 with selected plates: floor, ceiling, table top."""
    parts = []
    if floor:
        parts.append(_patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0],
                            4.0, 5.0, [0, 0, 1], 12000))
    if ceiling:
        parts.append(_patch(rng, [0, 0, 2.5], [1, 0, 0], [0, 1, 0],
                            4.0, 5.0, [0, 0, -1], 12000))
    for origin, u, v, su, sv, normal in (
        ([0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [1, 0, 0]),
        ([4, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [-1, 0, 0]),
        ([0, 0, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, 1, 0]),
        ([0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, -1, 0]),
    ):
        parts.append(_patch(rng, origin, u, v, su, sv, normal, 9000))
    if table:
        parts.append(_patch(rng, [1.4, 1.6, 0.75], [1, 0, 0], [0, 1, 0],
                            1.5, 0.8, [0, 0, 1], 5000))
    pts = np.concatenate([p for p, _ in parts])
    nrm = np.concatenate([n for _, n in parts])
    return pts, nrm


class CeilingWithoutFloorTests(unittest.TestCase):
    def _room(self, **kwargs):
        return _ceiling_walls_room(np.random.default_rng(1234), **kwargs)

    def test_ceiling_and_four_walls_without_floor(self):
        pts, nrm = self._room()
        res = walls.find_surfaces(pts, nrm)
        kinds = [s["kind"] for s in res]
        self.assertEqual(kinds.count("ceiling"), 1, kinds)
        self.assertEqual(kinds.count("floor"), 0, kinds)
        self.assertEqual(kinds.count("wall"), 4, kinds)
        ceiling = next(s for s in res if s["kind"] == "ceiling")
        self.assertLess(float(ceiling["normal"][2]), -0.99)
        self.assertAlmostEqual(float(ceiling["d"]), 2.5, delta=0.05)

    def test_table_top_is_not_a_ceiling_without_floor_and_ceiling(self):
        pts, nrm = self._room(ceiling=False, table=True)
        res = walls.find_surfaces(pts, nrm)
        kinds = [s["kind"] for s in res]
        self.assertNotIn("ceiling", kinds, kinds)
        self.assertNotIn("floor", kinds, kinds)
        self.assertEqual(kinds.count("wall"), 4, kinds)

    def test_floor_without_ceiling_stays_without_ceiling(self):
        pts, nrm = self._room(floor=True, ceiling=False)
        res = walls.find_surfaces(pts, nrm)
        kinds = [s["kind"] for s in res]
        self.assertEqual(kinds.count("floor"), 1, kinds)
        self.assertEqual(kinds.count("ceiling"), 0, kinds)
        self.assertEqual(kinds.count("wall"), 4, kinds)

    def test_upright_does_not_flip_for_ceiling_and_walls_only(self):
        pts, nrm = self._room()
        up, confidence = upright.estimate_up(
            lambda candidate: walls.find_surfaces(pts, nrm, up=candidate),
            (0.0, 0.0, 1.0))
        self.assertGreater(float(up[2]), 0.0)
        self.assertLess(upright.angle(up, (0.0, 0.0, 1.0)), 1.0)
        self.assertGreaterEqual(confidence, 0.5)


class TestFurnitureFronts(unittest.TestCase):
    """W5: Cabinet/door fronts in front of the wall get kind="front", but nothing is removed."""

    def _kinds(self, res):
        return [s["kind"] for s in res]

    def _walls(self, res):
        return [s for s in res if s["kind"] == "wall"]

    def _fronts(self, res):
        return [s for s in res if s["kind"] == "front"]

    def test_wardrobe_60cm_in_front_of_wall_is_front(self):
        rng = np.random.default_rng(2024)
        pts, nrm, info = _room_data(rng)
        # Wardrobe front 1.2 x 2.4 m, 60 cm in front of wall x=0, parallel to it.
        fp, fn = _patch(rng, [0.6, 1.9, 0.05], [0, 1, 0], [0, 0, 1],
                        1.2, 2.4, [1, 0, 0], 4000)
        res = walls.find_surfaces(np.concatenate([pts, fp]),
                                  np.concatenate([nrm, fn]))
        self.assertEqual(len(self._fronts(res)), 1, self._kinds(res))
        self.assertEqual(len(self._walls(res)), 4, self._kinds(res))
        front = self._fronts(res)[0]
        # Front plane is at x ~= 0.6 and is parallel to wall_x0.
        self.assertGreater(abs(float(front["normal"][0])), 0.9)
        self.assertLess(abs(float(front["normal"] @ np.array([0.6, 2.0, 1.2])) + front["d"]), 0.05)
        # Original four walls are still classified as walls in their places.
        tw = TestWalls()
        tw._assert_matches(res, info, ["wall_x0", "wall_xw", "wall_y0", "wall_yl"])

    def test_corridor_opposite_walls_both_stay_wall(self):
        rng = np.random.default_rng(11)
        parts = [
            _patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 1.5, 6.0, [0, 0, 1], 8000),
            _patch(rng, [0, 0, 2.5], [1, 0, 0], [0, 1, 0], 1.5, 6.0, [0, 0, -1], 8000),
            _patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1], 6.0, 2.5, [1, 0, 0], 9000),
            _patch(rng, [1.5, 0, 0], [0, 1, 0], [0, 0, 1], 6.0, 2.5, [-1, 0, 0], 9000),
        ]
        pts = np.concatenate([p for p, _ in parts])
        nrm = np.concatenate([n for _, n in parts])
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual(self._fronts(res), [])
        corridor = self._walls(res)
        self.assertEqual(len(corridor), 2, self._kinds(res))
        # Opposite walls have opposite normals (both oriented towards the corridor).
        self.assertLess(float(corridor[0]["normal"] @ corridor[1]["normal"]), -0.9)

    def test_doorway_pieces_of_one_wall_both_stay_wall(self):
        rng = np.random.default_rng(12)
        # Two parts of the same wall on either side of the doorway (x 0..1.4 and 2.3..4),
        # right one in the reveal offset by 30 cm: they do not obscure each other.
        parts = [
            _patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, 1], 10000),
            _patch(rng, [0, 0, 0], [1, 0, 0], [0, 0, 1], 1.4, 2.5, [0, 1, 0], 4000),
            _patch(rng, [2.3, 0.30, 0], [1, 0, 0], [0, 0, 1], 1.7, 2.5, [0, 1, 0], 4500),
        ]
        pts = np.concatenate([p for p, _ in parts])
        nrm = np.concatenate([n for _, n in parts])
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual(self._fronts(res), [], self._kinds(res))
        self.assertEqual(len(self._walls(res)), 2, self._kinds(res))

        # Two overlapping pieces of one wall offset only by a dozen or so cm
        # are also not a front: interval is too small to consider them a wardrobe.
        rng2 = np.random.default_rng(13)
        overlap = [
            _patch(rng2, [0, 0, 0], [1, 0, 0], [0, 1, 0], 5.0, 2.5, [0, 1, 0], 9000),
            _patch(rng2, [1.75, 0.15, 0.05], [1, 0, 0], [0, 0, 1], 1.5, 2.4, [0, 1, 0], 3500),
            _patch(rng2, [0, 0, 0], [1, 0, 0], [0, 1, 0], 5.0, 4.0, [0, 0, 1], 10000),
        ]
        pts2 = np.concatenate([p for p, _ in overlap])
        nrm2 = np.concatenate([n for _, n in overlap])
        res2 = walls.find_surfaces(pts2, nrm2)
        self.assertEqual(self._fronts(res2), [], self._kinds(res2))
        self.assertGreaterEqual(len(self._walls(res2)), 1)

    def test_plain_room_has_no_fronts(self):
        rng = np.random.default_rng(1234)
        pts, nrm, _ = _room_data(rng)
        res = walls.find_surfaces(pts, nrm)
        self.assertEqual(self._fronts(res), [])
        self.assertEqual(len(self._walls(res)), 4)

    def test_front_kinds_are_scale_invariant(self):
        # Same scene with a wardrobe scaled 0.1x and 10x (normals unchanged):
        # thresholds are relative to scene height and tolerance, so surface types
        # must stay identical.
        rng = np.random.default_rng(2024)
        pts, nrm, _ = _room_data(rng)
        fp, fn = _patch(rng, [0.6, 1.9, 0.05], [0, 1, 0], [0, 0, 1],
                        1.2, 2.4, [1, 0, 0], 4000)
        pts = np.concatenate([pts, fp])
        nrm = np.concatenate([nrm, fn])
        base = [s["kind"] for s in walls.find_surfaces(pts, nrm)]
        self.assertEqual(base.count("front"), 1, base)
        self.assertEqual(base.count("wall"), 4, base)
        for factor in (0.1, 10.0):
            scaled = [s["kind"] for s in walls.find_surfaces(pts * factor, nrm)]
            self.assertEqual(scaled, base, f"scale {factor}: {scaled} != {base}")


class LoneSurfaceOrientationTests(unittest.TestCase):
    def test_lone_ceiling_is_ceiling_not_floor(self):
        rng = np.random.default_rng(7)
        # Lone ceiling: normals point downwards (towards the camera/room).
        pts, nrm = _patch(rng, [0, 0, 2.5], [1, 0, 0], [0, 1, 0],
                          4.0, 5.0, [0, 0, -1], 12000, flip_frac=0.0)
        res = walls.find_surfaces(pts, nrm)
        kinds = [s["kind"] for s in res]
        self.assertEqual(kinds.count("ceiling"), 1, kinds)
        self.assertEqual(kinds.count("floor"), 0, kinds)
        ceiling = next(s for s in res if s["kind"] == "ceiling")
        self.assertLess(float(ceiling["normal"][2]), -0.9)

    def test_lone_floor_stays_floor(self):
        rng = np.random.default_rng(8)
        # Lone floor: normals point upwards.
        pts, nrm = _patch(rng, [0, 0, 0.0], [1, 0, 0], [0, 1, 0],
                          4.0, 5.0, [0, 0, 1], 12000, flip_frac=0.0)
        res = walls.find_surfaces(pts, nrm)
        kinds = [s["kind"] for s in res]
        self.assertEqual(kinds.count("floor"), 1, kinds)
        self.assertEqual(kinds.count("ceiling"), 0, kinds)
        floor = next(s for s in res if s["kind"] == "floor")
        self.assertGreater(float(floor["normal"][2]), 0.9)

    def test_lone_mixed_normals_stays_floor(self):
        rng = np.random.default_rng(9)
        # Mixed normals 50/50: former behavior, stays floor.
        pts, nrm = _patch(rng, [0, 0, 0.0], [1, 0, 0], [0, 1, 0],
                          4.0, 5.0, [0, 0, 1], 12000, flip_frac=0.5)
        res = walls.find_surfaces(pts, nrm)
        kinds = [s["kind"] for s in res]
        self.assertEqual(kinds.count("floor"), 1, kinds)
        self.assertEqual(kinds.count("ceiling"), 0, kinds)

    def test_single_vertical_wall_no_warnings(self):
        rng = np.random.default_rng(10)
        # Only vertical wall, no horizontal points: should come out without NaN/warnings.
        pts, nrm = _patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1],
                          4.0, 2.5, [1, 0, 0], 12000, flip_frac=0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = walls.find_surfaces(pts, nrm)
        kinds = [s["kind"] for s in res]
        self.assertNotIn("floor", kinds, kinds)
        self.assertNotIn("ceiling", kinds, kinds)

    def test_room_unchanged(self):
        rng = np.random.default_rng(1234)
        pts, nrm, info = _room_data(rng, rot_deg=30.0)
        res = walls.find_surfaces(pts, nrm)
        kinds = [s["kind"] for s in res]
        self.assertEqual(kinds[0], "floor")
        self.assertEqual(kinds[1], "ceiling")
        self.assertEqual(kinds.count("wall"), 4)
        tw = TestWalls()
        tw._assert_matches(res, info, ["floor"], "floor")
        tw._assert_matches(res, info, ["ceiling"], "ceiling")
        tw._assert_matches(res, info, ["wall_x0", "wall_xw", "wall_y0", "wall_yl"])


class FloorDirectionTests(unittest.TestCase):
    def test_floor_follows_most_walls_not_the_largest_slanted_one(self):
        rng = np.random.default_rng(7)
        lean = math.radians(30.0)
        along = [-math.sin(lean), math.cos(lean), 0.0]
        floor, floor_n = _patch(rng, [0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, [0, 0, 1], 16000, flip_frac=0.0)
        inside = floor[:, 0] < 4.0 - floor[:, 1] * math.tan(lean)
        parts = [
            (floor[inside], floor_n[inside]),
            _patch(rng, [0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, [1, 0, 0], 8000),
            _patch(rng, [0, 0, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, [0, 1, 0], 7000),
            _patch(rng, [4, 0, 0], along, [0, 0, 1], 5.0 / math.cos(lean), 2.5,
                   [-math.cos(lean), -math.sin(lean), 0.0], 12000),
        ]
        found = walls.find_surfaces(np.concatenate([p for p, _ in parts]), np.concatenate([n for _, n in parts]),
                                    up=(0, 0, 1))
        largest = max((s for s in found if s["kind"] != "floor"), key=lambda s: s["share"])
        self.assertLess(_angle_between(largest["normal"], [math.cos(lean), math.sin(lean), 0.0]), 2.0)
        corners = next(s for s in found if s["kind"] == "floor")["corners"]
        self.assertGreater(float(corners[:, :2].min()), -0.15)
        self.assertLess(float(corners[:, 0].max()), 4.15)
        self.assertLess(float(corners[:, 1].max()), 5.15)


if __name__ == "__main__":
    unittest.main()
