# SPDX-License-Identifier: GPL-3.0-or-later
"""One crooked wall with a high share must not drag the good walls of a room."""

import math
import unittest

import numpy as np

from tests.test_room_shape import level, of_kind, tidy_room, upright

HEADINGS = (0.0, 17.0, 44.0, 91.0, 203.0, 315.0)  # turns of the whole room, degrees
LIMIT = 1.5  # degrees
SEEDS = 5


def turn(points, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.asarray(points) @ np.array([[c, s], [-s, c]])


def wall(tag, a, b, height, share, error):
    """Wall a -> b detected ``error`` degrees off, turned around its middle."""
    middle = 0.5 * (a + b)
    a, b = (middle + turn(p - middle, error) for p in (a, b))
    return dict(upright(a, b, 0.0, height, share=share), tag=tag)


def room(rng, heading, shares, errors):
    """Floor, ceiling and the first len(shares) walls of a rectangular room."""
    width, depth, height = rng.uniform(3.0, 8.0), rng.uniform(3.0, 8.0), rng.uniform(2.2, 3.2)
    points = turn([(0, 0), (width, 0), (width, depth), (0, depth)], heading) + rng.uniform(-5.0, 5.0, 2)
    surfaces = [level(kind, -12.0, 12.0, -12.0, 12.0, z) for kind, z in (("floor", 0.0), ("ceiling", height))]
    return surfaces + [wall(i, points[i], points[(i + 1) % 4], height, share, error)
                       for i, (share, error) in enumerate(zip(shares, errors))]


def angle(surface):
    return math.degrees(math.atan2(surface["normal"][1], surface["normal"][0]))


def off(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def tidied(surfaces):
    """Wall angles after tidy_room, by tag."""
    return {s["tag"]: angle(s) for s in of_kind(tidy_room(surfaces), "wall")}


def true_angle(tag, heading):
    return heading + 90.0 + 90.0 * tag


class RoomDirectionTest(unittest.TestCase):
    def test_crooked_wall_does_not_drag_good_walls(self):
        for bad_share in (0.3, 0.4, 0.5, 0.7):
            for bad_error in (-11.5, -11.0, -8.0, 8.0, 11.0, 11.5):
                with self.subTest(share=bad_share, error=bad_error):
                    worst = 0.0
                    for seed in range(SEEDS):
                        rng = np.random.default_rng(seed)
                        for heading in HEADINGS:
                            errors = [bad_error, *rng.uniform(-1.0, 1.0, 3)]
                            shares = [bad_share] + [(1.0 - bad_share) / 3.0] * 3
                            out = tidied(room(rng, heading, shares, errors))
                            self.assertEqual(set(out), {0, 1, 2, 3})
                            worst = max([worst] + [off(out[i], true_angle(i, heading)) for i in (1, 2, 3)])
                    self.assertLessEqual(worst, LIMIT, f"good wall {worst:.2f} deg from the truth")

    def test_good_room_stays_true(self):
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            for heading in HEADINGS:
                out = tidied(room(rng, heading, [0.4, 0.2, 0.2, 0.2], rng.uniform(-1.0, 1.0, 4)))
                self.assertEqual(set(out), {0, 1, 2, 3})
                for tag, got in out.items():
                    self.assertLessEqual(off(got, true_angle(tag, heading)), LIMIT)

    def test_real_slanted_wall_keeps_its_angle(self):
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            for heading in HEADINGS:
                surfaces = room(rng, heading, [0.2] * 4, rng.uniform(-1.0, 1.0, 4))
                # A separate partition far from the room corners, 30 degrees off the room axes.
                a, b = turn([(0.0, 0.0), (2.0, 0.0)], heading + 30.0) + (20.0, 20.0)
                slanted = wall("slanted", a, b, 2.5, 0.3, 0.0)
                out = tidied(surfaces + [slanted])
                self.assertLessEqual(off(out["slanted"], angle(slanted)), LIMIT)

    def test_two_walls_turn_no_more_than_the_noise(self):
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            for heading in HEADINGS:
                surfaces = room(rng, heading, [0.6, 0.3], rng.uniform(-1.0, 1.0, 2))
                before = {s["tag"]: angle(s) for s in of_kind(surfaces, "wall")}
                out = tidied(surfaces)
                self.assertEqual(set(out), {0, 1})
                for tag, got in out.items():
                    # Each wall is at most 1 degree off, so they disagree by at most 2.
                    self.assertLessEqual(off(got, before[tag]), 2.0)


if __name__ == "__main__":
    unittest.main()
