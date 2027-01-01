# SPDX-License-Identifier: GPL-3.0-or-later
"""Układanie wykrytych ścian w równy pokój."""

import copy
import importlib
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np

# Sam katalog modułów jako pakiet: __init__ dodatku wymaga Blendera.
_package = types.ModuleType("autotrack_bez_bpy")
_package.__path__ = [str(Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud")]
sys.modules[_package.__name__] = _package
tidy_room = importlib.import_module("autotrack_bez_bpy.room_shape").tidy_room

UP = np.array([0.0, 0.0, 1.0])


def upright(a, b, z0=0.0, z1=2.5, share=0.1, tilt=0.0, kind="wall"):
    """Ściana od a do b; wnętrze po lewej stronie kierunku a -> b. tilt w stopniach."""
    a, b = np.array([*a, 0.0]), np.array([*b, 0.0])
    u = (b - a) / np.linalg.norm(b - a)
    flat = np.cross(UP, u)
    t = math.radians(tilt)
    normal = math.cos(t) * flat + math.sin(t) * UP
    v = np.cross(normal, -u)
    v = v if v[2] > 0 else -v
    middle = 0.5 * (a + b) + 0.5 * (z0 + z1) * UP
    half_u, half_v = 0.5 * np.linalg.norm(b - a) * -u, 0.5 * (z1 - z0) / v[2] * v
    corners = np.array([middle - half_u - half_v, middle + half_u - half_v,
                        middle + half_u + half_v, middle - half_u + half_v])
    return {"kind": kind, "normal": normal, "d": -float(normal @ middle), "corners": corners,
            "share": share, "fitted": normal.copy()}


def level(kind, x0, x1, y0, y1, z, lean=0.0):
    t = math.radians(lean)
    normal = np.array([math.sin(t), 0.0, math.cos(t)]) * (1 if kind == "floor" else -1)
    cx = 0.5 * (x0 + x1)
    corners = np.array([[x, y, z - math.tan(t) * (x - cx)]
                        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    return {"kind": kind, "normal": normal, "d": -float(normal @ corners[0]), "corners": corners,
            "share": 0.2, "fitted": normal.copy()}


def of_kind(surfaces, kind):
    return [s for s in surfaces if s["kind"] == kind]


def heights(surface):
    return float(surface["corners"][:, 2].min()), float(surface["corners"][:, 2].max())


def length(surface):
    return float(np.linalg.norm(surface["corners"][1] - surface["corners"][0]))


def crooked_room():
    """Pokój 4 x 3 x 2,5 z pochyłymi ścianami, złymi kątami i dziurami w rogach."""
    return [
        level("floor", 0.5, 3.0, 0.4, 2.5, 0.0, lean=6.0),
        level("ceiling", 0.5, 3.0, 0.4, 2.5, 2.5, lean=-4.0),
        upright((0.3, 0.05), (3.7, -0.05), 0.3, 2.2, 0.20, tilt=8.0),
        upright((4.1, 0.2), (3.9, 2.8), 0.1, 2.0, 0.15, tilt=-6.0),
        upright((3.8, 3.1), (0.2, 2.9), 0.4, 2.4, 0.18, tilt=4.0),
        upright((0.1, 2.7), (-0.1, 0.4), 0.2, 2.1, 0.12, tilt=11.0),
    ]


class TidyRoomTest(unittest.TestCase):
    def assert_consistent(self, surfaces):
        for s in surfaces:
            self.assertEqual(s["corners"].shape, (4, 3))
            self.assertAlmostEqual(float(np.linalg.norm(s["normal"])), 1.0)
            np.testing.assert_allclose(s["corners"] @ s["normal"] + s["d"], 0.0, atol=1e-9)

    def test_crooked_room_becomes_a_box(self):
        out = tidy_room(crooked_room())
        self.assert_consistent(out)
        self.assertEqual([s["kind"] for s in out], ["floor", "ceiling"] + ["wall"] * 4)
        walls = of_kind(out, "wall")
        for w in walls:
            self.assertAlmostEqual(w["normal"][2], 0.0, places=12)
            np.testing.assert_allclose(heights(w), (0.0, 2.5), atol=1e-9)
            for other in walls:
                dot = abs(float(w["normal"] @ other["normal"]))
                self.assertAlmostEqual(min(dot, 1.0 - dot), 0.0, places=9)
        # Każdy koniec ściany jest dokładnie w rogu dokładnie jednej innej.
        ends = [c for w in walls for c in w["corners"][:2]]
        for i, end in enumerate(ends):
            same = [j for j, e in enumerate(ends) if j != i and np.linalg.norm(e - end) < 1e-9]
            self.assertEqual(len(same), 1)
        floor, ceiling = out[:2]
        np.testing.assert_allclose(floor["normal"], UP, atol=1e-12)
        np.testing.assert_allclose(ceiling["normal"], -UP, atol=1e-12)
        for flat in (floor, ceiling):  # rogi podłogi i sufitu to rogi pokoju
            for c in flat["corners"]:
                self.assertLess(min(np.linalg.norm((c - e)[:2]) for e in ends), 1e-9)

    def test_plane_stays_in_the_middle_of_its_rectangle(self):
        wall = upright((0, 0), (3, 0), tilt=10.0)
        out, = tidy_room([wall])
        self.assertAlmostEqual(float(out["normal"] @ wall["corners"].mean(axis=0)) + out["d"], 0.0)

    def test_interior_side_is_kept(self):
        for before, after in zip(crooked_room()[2:], sorted(
                of_kind(tidy_room(crooked_room()), "wall"), key=lambda s: [0.2, 0.15, 0.18, 0.12].index(s["share"]))):
            self.assertGreater(float(before["normal"] @ after["normal"]), 0.9)

    def test_slanted_wall_stays_slanted(self):
        slanted = upright((6, 1), (5, 2), share=0.05)
        out = tidy_room([upright((0, 0), (4, 0), share=0.3), upright((0, 3), (0, 0.5), share=0.2), slanted])
        kept = [w for w in out if w["share"] == 0.05][0]
        np.testing.assert_allclose(kept["normal"], slanted["normal"], atol=1e-9)

    def test_main_direction_follows_the_larger_walls(self):
        out = tidy_room([upright((0, 0), (4, 0), share=0.5), upright((5, 1), (4.8, 3), share=0.001)])
        self.assertLess(abs(float(out[0]["normal"][0])), 0.001)

    def test_pieces_of_one_wall_become_one(self):
        out = tidy_room([upright((0, 0), (2, 0), share=0.2), upright((1.5, 0.1), (3, 0.1), share=0.1),
                         upright((3.3, 0.05), (4, 0), share=0.05)])
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0]["share"], 0.35)
        self.assertAlmostEqual(length(out[0]), 4.0, delta=0.05)

    def test_corridor_front_step_and_doorway_are_not_merged(self):
        wall = upright((0, 0), (4, 0), share=0.3)
        for name, other in (
                ("korytarz", upright((4, 0.15), (0, 0.15))),
                ("front", upright((1, 0.15), (2, 0.15), kind="front")),
                ("uskok", upright((0, 0.5), (4, 0.5))),
                ("drzwi", upright((4.9, 0), (6, 0)))):
            with self.subTest(name):
                self.assertEqual(len(tidy_room([wall, other])), 2)

    def test_one_tall_wall_does_not_set_the_height(self):
        walls = [upright((0, 0), (4, 0), z1=6.0, share=0.9), upright((4, 0), (4, 3), share=0.1),
                 upright((4, 3), (0, 3), share=0.1), upright((0, 3), (0, 0), share=0.1)]
        for w in tidy_room(walls):
            np.testing.assert_allclose(heights(w), (0.0, 2.5), atol=1e-9)

    def test_front_keeps_its_top_and_reaches_a_near_floor(self):
        room = [level("floor", 0, 4, 0, 3, 0.0), upright((0, 0), (4, 0), share=0.3)]
        low = upright((1, 0.6), (2, 0.6), 0.2, 2.0, kind="front")
        high = upright((1, 0.6), (2, 0.6), 1.4, 2.2, kind="front")
        for front, expected in ((low, (0.0, 2.0)), (high, (1.4, 2.2))):
            out = of_kind(tidy_room(room + [front]), "front")
            np.testing.assert_allclose(heights(out[0]), expected, atol=1e-9)

    def test_overlong_wall_is_trimmed_to_the_corner(self):
        out = tidy_room([upright((0, 0), (4.3, 0), share=0.3), upright((4, -0.3), (4, 3), share=0.2)])
        for w in out:
            self.assertLess(min(np.linalg.norm(c - [4, 0, 0]) for c in w["corners"]), 1e-9)

    def test_wall_ending_at_the_middle_of_another_leaves_it_whole(self):
        for start in (0.2, -0.2):  # nie dochodzi, przechodzi na drugą stronę
            out = tidy_room([upright((0, 0), (4, 0), share=0.3), upright((2.5, start), (2.5, 3), share=0.2)])
            self.assertAlmostEqual(length(out[0]), 4.0)
            self.assertAlmostEqual(length(out[1]), 3.0)

    def test_front_does_not_stand_out_above_the_walls(self):
        out = tidy_room([upright((0, 0), (4, 0), share=0.3), upright((1, 0.6), (2, 0.6), 0.0, 2.6, kind="front")])
        self.assertAlmostEqual(heights(of_kind(out, "front")[0])[1], 2.5)

    def test_large_gap_stays_open(self):
        out = tidy_room([upright((0, 0), (3, 0), share=0.3), upright((4, 0), (4, 3), share=0.2)])
        self.assertAlmostEqual(length(out[0]), 3.0)
        self.assertAlmostEqual(length(out[1]), 3.0)

    def test_floor_and_ceiling_are_not_invented(self):
        out = tidy_room(crooked_room()[2:])
        self.assertEqual({s["kind"] for s in out}, {"wall"})

    def test_floor_behind_a_doorway_is_kept(self):
        room = crooked_room()
        room[0] = level("floor", 0.5, 7.0, 0.4, 2.5, 0.0)
        self.assertGreater(float(tidy_room(room)[0]["corners"][:, 0].max()), 6.5)

    def test_same_room_at_any_scale_and_up(self):
        plain = tidy_room(crooked_room())
        turn = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # z -> x
        moved = []
        for s in crooked_room():
            moved.append(dict(s, normal=turn @ s["normal"], d=s["d"] * 0.01,
                              corners=s["corners"] @ turn.T * 0.01))
        out = tidy_room(moved, up=turn @ UP)
        self.assert_consistent(out)
        for a, b in zip(plain, out):
            np.testing.assert_allclose(b["normal"], turn @ a["normal"], atol=1e-9)
            self.assertAlmostEqual(b["d"], a["d"] * 0.01)

    def test_input_is_not_changed(self):
        room = crooked_room()
        before = copy.deepcopy(room)
        for s in tidy_room(room):
            s["corners"][:] = 0.0
            s["fitted"][:] = 0.0
        for a, b in zip(before, room):
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_narrow_passage_stays_open(self):
        # A 0.8 m gap is a passage, not a corner to close (height 2.8 m).
        out = tidy_room([upright((0, 0), (3.2, 0), z1=2.8, share=0.3),
                         upright((4, 0), (4, 3), z1=2.8, share=0.2)])
        walls = of_kind(out, "wall")
        self.assertAlmostEqual(length(walls[0]), 3.2, delta=0.05)
        self.assertAlmostEqual(length(walls[1]), 3.0, delta=0.05)

    def test_floor_is_not_clipped_to_a_single_wall(self):
        # Floor extends past the only wall line; keep its real area.
        out = tidy_room([upright((0, 0), (4, 0), share=0.3),
                         level("floor", 0, 4, 0, 0.7, 0.0)])
        floor = of_kind(out, "floor")[0]
        xs, ys = floor["corners"][:, 0], floor["corners"][:, 1]
        area = float((xs.max() - xs.min()) * (ys.max() - ys.min()))
        self.assertGreater(area, 1.5)

    def test_two_wall_tops_use_the_higher_one_without_ceiling(self):
        # No ceiling: the lower top is noise, both walls reach the higher one.
        out = tidy_room([upright((0, 0), (4, 0), z1=1.17, share=0.3),
                         upright((4, 0), (4, 3), z1=2.45, share=0.2)])
        for wall in of_kind(out, "wall"):
            np.testing.assert_allclose(heights(wall), (0.0, 2.45), atol=1e-9)

    def test_pieces_of_one_slanted_wall_merge_into_one(self):
        # Two 3 m pieces at 10 and 11 degrees, end to end, form one wall.
        a, b = math.radians(10.0), math.radians(11.0)
        end = np.array([3 * math.cos(a), 3 * math.sin(a)])
        p1 = upright((0, 0), (3 * math.cos(a), 3 * math.sin(a)), share=0.1)
        p2 = upright(end, end + 3 * np.array([math.cos(b), math.sin(b)]), share=0.1)
        out = tidy_room([upright((0, -2), (8, -2), share=0.5), p1, p2])
        walls = of_kind(out, "wall")
        self.assertEqual(len(walls), 2)
        slanted = [w for w in walls if w["share"] < 0.3]
        self.assertEqual(len(slanted), 1)
        self.assertAlmostEqual(length(slanted[0]), 6.0, delta=0.1)

    def test_little_or_broken_input(self):
        self.assertEqual(tidy_room([]), [])
        self.assertEqual(tidy_room(None), [])
        floor = level("floor", 0, 4, 0, 3, 0.0, lean=5.0)
        only_floor = tidy_room([floor])
        self.assert_consistent(only_floor)
        np.testing.assert_allclose(only_floor[0]["normal"], UP, atol=1e-12)
        self.assertEqual(len(tidy_room([upright((0, 0), (1, 0), share=float("nan"))])), 1)
        broken = upright((0, 0), (1, 0))
        broken["corners"][0, 0] = float("nan")
        no_normal = dict(upright((0, 0), (1, 0)), normal=np.full(3, np.nan))
        self.assertEqual(tidy_room([broken, no_normal]), [])
        self.assertEqual(len(tidy_room([broken, no_normal] + crooked_room())), 6)
        point = dict(upright((0, 0), (1, 0)), corners=np.zeros((4, 3)))
        self.assert_consistent(tidy_room([point, floor]))


if __name__ == "__main__":
    unittest.main()
