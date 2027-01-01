"""A wardrobe hiding much of a wall must not be taken for the wall (find_surfaces, then tidy_room).

The scenes hold only the points a camera standing in the room can see: nothing behind the wardrobe.
"""

import unittest

import numpy as np

from tests import test_walls  # noqa: F401  (puts the package on the path the same way)
from tests.test_walls_real_like import walls
from tests.test_room_shape import tidy_room

MIN_SHARE = 0.04 * (0.25 ** 0.5)  # default sensitivity of the panel
HEIGHT, WIDTH, DEPTH = 2.5, 4.5, 4.0  # the checked wall is y = 0 and is WIDTH long
NOISE = 0.01
DENSITY, CLOSE_DENSITY = 500, 1500  # points per square metre; a wardrobe front has more texture
EYE = 1.5
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def _rect(rng, origin, u, v, su, sv, normal, density=DENSITY):
    """Points, normals and the noise-free points (for visibility) of a rectangle."""
    count = int(density * su * sv)
    a, b = rng.uniform(0, su, count), rng.uniform(0, sv, count)
    exact = np.asarray(origin, float) + np.outer(a, u) + np.outer(b, v)
    p = exact + np.outer(rng.normal(0, NOISE, count), normal)
    n = np.asarray(normal, float) + rng.normal(0, 0.05, (count, 3))
    return p, n / np.linalg.norm(n, axis=1)[:, None], exact


def _hidden_by_box(camera, points, lo, hi):
    """Whether the line from the camera to each point passes through the box before reaching it."""
    ray = points - camera
    ray[ray == 0] = 1e-12
    t1, t2 = (np.asarray(lo) - camera) / ray, (np.asarray(hi) - camera) / ray
    enter, leave = np.minimum(t1, t2).max(axis=1), np.maximum(t1, t2).min(axis=1)
    return (enter < leave) & (leave > 0) & (enter < 1 - 1e-6)


def _scene(parts, camera, box=None, door=None):
    p, n, exact = (np.concatenate(c) for c in zip(*parts))
    camera = np.asarray(camera, float)
    seen = np.ones(len(p), bool)
    if box:
        seen &= ~_hidden_by_box(camera, exact, *box)
    if door:  # behind the wall y = 0 only what shows through the opening x0..x1 up to the top
        x0, x1, top = door
        behind = exact[:, 1] < -1e-6
        t = camera[1] / (camera[1] - np.where(behind, exact[:, 1], 0.0))
        at = camera + (exact - camera) * t[:, None]
        seen &= ~behind | ((at[:, 0] > x0) & (at[:, 0] < x1) & (at[:, 2] < top))
    return p[seen], n[seen]


def _shell(rng, back=True):
    """Floor, ceiling and the walls; without `back` the wall y = 0 is left to the caller."""
    parts = [_rect(rng, (0, 0, 0), X, Y, WIDTH, DEPTH, Z),
             _rect(rng, (0, 0, HEIGHT), X, Y, WIDTH, DEPTH, (0, 0, -1)),
             _rect(rng, (0, 0, 0), Y, Z, DEPTH, HEIGHT, X),
             _rect(rng, (WIDTH, 0, 0), Y, Z, DEPTH, HEIGHT, (-1, 0, 0)),
             _rect(rng, (0, DEPTH, 0), X, Z, WIDTH, HEIGHT, (0, -1, 0))]
    if back:
        parts.append(_rect(rng, (0, 0, 0), X, Z, WIDTH, HEIGHT, Y))
    return parts


def _wardrobe(seed, x0, height, camera, width=2.0, deep=0.6):
    rng = np.random.default_rng(seed)
    parts = _shell(rng) + [_rect(rng, (x0, deep, 0), X, Z, width, height, Y, CLOSE_DENSITY)]
    # a side face is seen only from its own side of the wardrobe
    if camera[0] < x0:
        parts.append(_rect(rng, (x0, 0, 0), Y, Z, deep, height, (-1, 0, 0)))
    if camera[0] > x0 + width:
        parts.append(_rect(rng, (x0 + width, 0, 0), Y, Z, deep, height, X))
    return _scene(parts, camera, box=((x0, 0, 0), (x0 + width, deep, height)))


def _surfaces(points, normals):
    """As the program calls them."""
    found = walls.find_surfaces(points, normals, min_share=MIN_SHARE)
    return tidy_room(found) or found


class TestWardrobeBeforeWall(unittest.TestCase):
    def wall_at(self, surfaces, axis, value, inward):
        """Walls facing `inward` within 5 cm of the plane point[axis] = value."""
        return [s for s in surfaces if s["kind"] == "wall" and float(s["normal"] @ inward) > 0.99
                and abs(float(s["corners"][:, axis].mean()) - value) <= 0.05]

    def describe(self, surfaces):
        return "; ".join("%s n=%s at %s" % (s["kind"], np.round(s["normal"], 1).tolist(),
                                            np.round(s["corners"].mean(axis=0), 2).tolist())
                         for s in surfaces if s["kind"] in ("wall", "front"))

    def check_wardrobe(self, scene):
        surfaces = _surfaces(*scene)
        self.assertTrue(self.wall_at(surfaces, 1, 0.0, Y), "wall y=0 missing: " + self.describe(surfaces))
        fronts = [s for s in surfaces if s["kind"] == "wall" and float(s["normal"] @ Y) > 0.9
                  and 0.4 < float(s["corners"][:, 1].mean()) < 0.8]
        self.assertEqual(len(fronts), 0, "wardrobe front is a wall: " + self.describe(surfaces))

    def test_wardrobe_with_denser_points(self):
        self.check_wardrobe(_wardrobe(1, 1.0, 2.1, (3.8, 3.0, EYE)))

    def test_wardrobe_up_to_ceiling(self):
        self.check_wardrobe(_wardrobe(2, 1.25, HEIGHT, (2.6, 3.0, EYE)))

    # --- controls

    def test_wall_with_open_door_stays_wall(self):
        for back in (0.6, 1.0):
            with self.subTest(back=back):
                rng = np.random.default_rng(3)
                parts = _shell(rng, back=False) + [
                    _rect(rng, (0, 0, 0), X, Z, 1.8, HEIGHT, Y),
                    _rect(rng, (2.7, 0, 0), X, Z, WIDTH - 2.7, HEIGHT, Y),
                    _rect(rng, (1.8, 0, 2.1), X, Z, 0.9, HEIGHT - 2.1, Y),
                    _rect(rng, (0, -back, 0), X, Z, WIDTH, HEIGHT, Y)]
                surfaces = _surfaces(*_scene(parts, (2.25, 3.0, EYE), door=(1.8, 2.7, 2.1)))
                self.assertTrue(self.wall_at(surfaces, 1, 0.0, Y), self.describe(surfaces))

    def test_l_shaped_room_keeps_both_walls(self):
        rng = np.random.default_rng(4)
        right = WIDTH - 2.5
        parts = [_rect(rng, (0, 0, 0), X, Y, 2.5, DEPTH, Z),
                 _rect(rng, (2.5, 0.8, 0), X, Y, right, DEPTH - 0.8, Z),
                 _rect(rng, (0, 0, HEIGHT), X, Y, 2.5, DEPTH, (0, 0, -1)),
                 _rect(rng, (2.5, 0.8, HEIGHT), X, Y, right, DEPTH - 0.8, (0, 0, -1)),
                 _rect(rng, (0, 0, 0), X, Z, 2.5, HEIGHT, Y),
                 _rect(rng, (2.5, 0.8, 0), X, Z, right, HEIGHT, Y),
                 _rect(rng, (2.5, 0, 0), Y, Z, 0.8, HEIGHT, (-1, 0, 0)),
                 _rect(rng, (0, 0, 0), Y, Z, DEPTH, HEIGHT, X),
                 _rect(rng, (WIDTH, 0.8, 0), Y, Z, DEPTH - 0.8, HEIGHT, (-1, 0, 0)),
                 _rect(rng, (0, DEPTH, 0), X, Z, WIDTH, HEIGHT, (0, -1, 0))]
        surfaces = _surfaces(*_scene(parts, (1.5, 3.0, EYE)))
        for value in (0.0, 0.8):
            self.assertTrue(self.wall_at(surfaces, 1, value, Y), "y=%s: %s" % (value, self.describe(surfaces)))

    def test_empty_room_has_four_walls(self):
        surfaces = _surfaces(*_scene(_shell(np.random.default_rng(5)), (2.25, 2.0, EYE)))
        self.assertEqual(len([s for s in surfaces if s["kind"] in ("wall", "front")]), 4,
                         self.describe(surfaces))
        for axis, value, inward in ((0, 0.0, X), (0, WIDTH, (-1, 0, 0)), (1, 0.0, Y), (1, DEPTH, (0, -1, 0))):
            self.assertTrue(self.wall_at(surfaces, axis, value, inward), self.describe(surfaces))


if __name__ == "__main__":
    unittest.main()
