"""A well visible but small wall of a real-like room must be found by walls.find_surfaces."""

import unittest

import numpy as np

from tests import test_walls as base
from tests.test_walls_real_like import walls

# detect_in_scene at the default sensitivity of 0.5
MIN_SHARE = 0.04 * (0.25 ** 0.5)
HEIGHT = 2.5


def _patch(rng, origin, u, v, su, sv, normal, count, noise):
    """`count` points of a rectangle, thinning out towards one end."""
    p, n = base._patch(rng, origin, u, v, su, sv, normal, 2 * count, noise, 10.0)
    along = (p - np.asarray(origin, float)) @ np.asarray(u, float) / su
    weight = np.clip(1.0 - 0.7 * along, 0.3, 1.0)
    keep = rng.choice(len(p), count, replace=False, p=weight / weight.sum())
    return p[keep], n[keep]


def _sides(w, l):
    """(start on the floor, direction along, length, inward normal) of the four walls."""
    return [((0, 0, 0), (0, 1, 0), l, (1, 0, 0)), ((w, 0, 0), (0, 1, 0), l, (-1, 0, 0)),
            ((0, 0, 0), (1, 0, 0), w, (0, 1, 0)), ((0, l, 0), (1, 0, 0), w, (0, -1, 0))]


def _room(seed, w, l, noise, weak=None, extra=()):
    """Returns points, normals and the true walls as (centre, normal).

    `weak` = (side, width, visible share of height, lean in degrees, share of all points).
    `extra` = (origin, u, v, size u, size v, normal, share of all points).
    """
    rng = np.random.default_rng(seed)
    parts = [_patch(rng, (0, 0, 0), (1, 0, 0), (0, 1, 0), w, l, (0, 0, 1), 12000, noise),
             _patch(rng, (0, 0, HEIGHT), (1, 0, 0), (0, 1, 0), w, l, (0, 0, -1), 7000, noise)]
    truth = []
    weak_wall = None
    for side, (start, along, length, normal) in enumerate(_sides(w, l)):
        start, along, normal = (np.array(x, float) for x in (start, along, normal))
        if weak and side == weak[0]:
            weak_wall = (start, along, length, normal)
            continue
        p, n = _patch(rng, start, along, (0, 0, 1), length, HEIGHT, normal, int(1700 * length), noise)
        if side in (0, 2):  # furniture hides the bottom of the middle part
            t = p @ along / length
            seen = ~((t > 0.25) & (t < 0.65) & (p[:, 2] < 0.85))
            p, n = p[seen], n[seen]
            foot = start + along * 0.25 * length + normal * 0.5
            parts.append(_patch(rng, foot, along, (0, 0, 1), 0.4 * length, 0.8, normal, 900, noise))
            parts.append(_patch(rng, foot - normal * 0.5 + (0, 0, 0.8), along, normal,
                                0.4 * length, 0.5, (0, 0, 1), 900, noise))
        parts.append((p, n))
        truth.append((start + along * length / 2 + (0, 0, HEIGHT / 2), normal))
    for origin, u, v, su, sv, normal, share in extra:
        count = int(share * sum(len(p) for p, _ in parts) / (1 - share))
        parts.append(_patch(rng, origin, u, v, su, sv, normal, count, noise))
    if weak:
        side, width, seen, lean, share = weak
        start, along, length, normal = weak_wall
        a = np.radians(lean)
        up = np.array([0.0, 0.0, np.cos(a)]) + normal * np.sin(a)
        facing = normal * np.cos(a) - np.array([0.0, 0.0, np.sin(a)])
        origin = start + along * (length - width) / 2 + up * HEIGHT * (1 - seen)
        count = int(round(share * sum(len(p) for p, _ in parts) / (1 - share)))
        parts.append(_patch(rng, origin, along, up, width, HEIGHT * seen, facing, count, noise))
        truth.append((origin + along * width / 2 + up * HEIGHT * seen / 2, facing))
    return (np.concatenate([p for p, _ in parts]), np.concatenate([n for _, n in parts]), truth)


class TestMissingWall(unittest.TestCase):
    def check(self, scene):
        """Every true wall is found, and nothing else is called a wall."""
        points, normals, truth = scene
        found = [s for s in walls.find_surfaces(points, normals, min_share=MIN_SHARE)
                 if s["kind"] in ("wall", "front")]
        missed = []
        for centre, normal in truth:
            for i, s in enumerate(found):
                if (abs(float(s["normal"] @ normal)) >= np.cos(np.radians(5.0))
                        and np.linalg.norm(s["corners"].mean(axis=0) - centre) <= 0.10):
                    del found[i]
                    break
            else:
                missed.append(np.round(centre, 2).tolist())
        extra = [np.round(s["corners"].mean(axis=0), 2).tolist() for s in found]
        self.assertEqual((missed, extra), ([], []), "(missed walls, extra walls), by centre")

    # --- a weak wall: 1.2-2 m wide, 50-70% of the height, 1-3% of the points

    def test_weak_wall_1_percent(self):
        self.check(_room(1, 4.0, 5.0, 0.015, weak=(3, 1.5, 0.6, 0.0, 0.010)))

    def test_weak_wall_1_5_percent_leaning(self):
        self.check(_room(2, 3.5, 4.5, 0.02, weak=(1, 1.2, 0.7, 8.0, 0.015)))

    def test_weak_wall_1_8_percent_half_height_noisy(self):
        self.check(_room(3, 5.0, 4.0, 0.03, weak=(2, 2.0, 0.5, -5.0, 0.018)))

    def test_weak_wall_1_2_percent_small_room(self):
        self.check(_room(4, 3.0, 3.5, 0.01, weak=(0, 1.3, 0.55, -8.0, 0.012)))

    def test_weak_wall_3_percent(self):
        self.check(_room(5, 4.5, 5.0, 0.02, weak=(3, 2.0, 0.7, 4.0, 0.030)))

    # --- controls: none of these is a wall

    def test_furnished_room_has_four_walls(self):
        self.check(_room(6, 4.0, 5.0, 0.02))

    def test_bed_is_no_wall(self):
        self.check(_room(7, 4.0, 5.0, 0.02, extra=[
            ((1.5, 1.5, 0.55), (1, 0, 0), (0, 1, 0), 1.6, 2.0, (0, 0, 1), 0.05),
            ((1.5, 1.5, 0.0), (0, 1, 0), (0, 0, 1), 2.0, 0.55, (-1, 0, 0), 0.02),
            ((1.5, 1.5, 0.0), (1, 0, 0), (0, 0, 1), 1.6, 0.55, (0, -1, 0), 0.015)]))

    def test_desk_is_no_wall(self):
        self.check(_room(8, 4.0, 5.0, 0.02, extra=[
            ((1.5, 2.0, 0.75), (1, 0, 0), (0, 1, 0), 1.4, 0.7, (0, 0, 1), 0.03),
            ((1.5, 2.0, 0.0), (1, 0, 0), (0, 0, 1), 1.4, 0.75, (0, -1, 0), 0.018)]))

    def test_open_wardrobe_door_is_no_wall(self):
        c, s = np.cos(np.radians(60.0)), np.sin(np.radians(60.0))
        self.check(_room(9, 4.0, 5.0, 0.02, extra=[
            ((0.6, 3.0, 0.05), (c, s, 0), (0, 0, 1), 0.5, 2.0, (s, -c, 0), 0.015)]))

    def test_curtain_half_a_metre_wide_is_no_wall(self):
        self.check(_room(10, 4.0, 5.0, 0.02, extra=[
            ((1.8, 4.7, 0.1), (1, 0, 0), (0, 0, 1), 0.5, 2.2, (0, -1, 0), 0.015)]))


if __name__ == "__main__":
    unittest.main()
