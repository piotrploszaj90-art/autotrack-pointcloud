"""A door standing ajar must not remove the whole wall (NumPy only, no Blender).

The wall has a fixed doorway and a door leaf turned on one of its jambs. Points are kept only
where some camera really sees them: the wall and the leaf hide what is behind them.
"""

import unittest

import numpy as np

from tests.test_krawedzie_otworow import H, W, Y, _cameras, _scene, _sheet, _wall, visibility

TOP = 2.05         # height of the doorway and of the leaf
STEP = 0.06        # point spacing, metres
NOISE = 0.02       # largest relative error of the distance from the camera
MAX_LOSS = 0.2     # square metres of the real wall that may be missing
MIN_CUT = 0.6      # part of the doorway that an open door must cut out
TOWARDS, AWAY = -1, 1      # where the leaf swings, seen from the camera
LEFT, RIGHT = True, False  # the jamb with the hinge

# (angle, swing, hinge, seed); the seed fixes the doorway position and width.
# Except for the two 30 degree TOWARDS scenes, each one loses the whole wall without a fix.
AJAR = ((30, TOWARDS, LEFT, 0), (30, TOWARDS, RIGHT, 0),
        (30, AWAY, LEFT, 1), (30, AWAY, RIGHT, 1),
        (45, TOWARDS, LEFT, 0), (45, TOWARDS, LEFT, 2), (45, TOWARDS, RIGHT, 0),
        (45, AWAY, LEFT, 0), (45, AWAY, LEFT, 3), (45, AWAY, RIGHT, 0), (45, AWAY, RIGHT, 2))


def _visible(points, position, x0, x1, hinge, leaf):
    """Which points the camera sees: in the picture and hidden by neither the wall nor the leaf."""
    ray = points - position
    depth = ray[:, 1]
    with np.errstate(all="ignore"):
        seen = (depth > 0.1) & (np.abs(ray[:, 0] / depth) < 0.9) & (np.abs(ray[:, 2] / depth) < 0.7)
        k = (Y - position[1]) / depth  # where the ray meets the wall plane
        x, z = position[0] + k * ray[:, 0], position[2] + k * ray[:, 2]
        wall = (x > 0) & (x < W) & (z > 0) & (z < H) & ~((x > x0) & (x < x1) & (z < TOP))
        seen &= ~((k > 0) & (k < 0.999) & wall)
        normal = np.cross(leaf, (0, 0, 1))
        k = ((hinge - position) @ normal) / (ray @ normal)  # where the ray meets the leaf plane
        hit = position + k[:, None] * ray
        along = (hit - hinge) @ leaf / (leaf @ leaf)
        seen &= ~((k > 0) & (k < 0.999) & (along > 0) & (along < 1) & (hit[:, 2] > 0) & (hit[:, 2] < TOP))
    return seen


def _open(angle, swing, left_hinge, seed):
    """Missing area of the real wall, cut part of the doorway and the number of pieces."""
    random = np.random.default_rng(seed)
    x0 = random.uniform(0.8, 2.3)
    x1 = x0 + random.uniform(0.8, 1.0)
    turn = np.radians(angle)
    leaf = np.array([(1 if left_hinge else -1) * np.cos(turn), swing * np.sin(turn), 0.0]) * (x1 - x0)
    hinge = np.array([x0 if left_hinge else x1, Y, 0.0])
    wall = _sheet((0, Y, 0), (W, 0, 0), (0, 0, H), STEP)
    wall = wall[~((wall[:, 0] > x0) & (wall[:, 0] < x1) & (wall[:, 2] < TOP))]
    points = np.concatenate([wall,
                             _sheet(hinge, leaf, (0, 0, TOP), STEP),
                             _sheet((-1, 0, 0), (W + 2, 0, 0), (0, 5.0, 0), STEP),     # floor
                             _sheet((-3, 5.0, 0), (W + 10, 0, 0), (0, 0, 3.5), STEP)])  # wall behind
    cameras = _cameras()
    seen = np.array([_visible(points, camera[0], x0, x1, hinge, leaf) for camera in cameras])
    kept = seen.any(axis=0)
    points, seen = points[kept], seen[:, kept]
    source = np.argmax(seen * random.random(seen.shape), axis=0)  # the camera that measured a point
    error = random.normal(0, NOISE / 2, (len(points), 1)).clip(-NOISE, NOISE)
    points = points + (points - np.array([c[0] for c in cameras])[source]) * error

    pieces = visibility.open_walls([_wall()], points, cameras)
    x, z = (g.ravel() for g in np.meshgrid(np.arange(0.025, W, 0.05), np.arange(0.025, H, 0.05)))
    covered = np.zeros(len(x), bool)
    for piece in pieces:
        corners = piece["corners"]
        covered |= ((x >= corners[:, 0].min()) & (x <= corners[:, 0].max())
                    & (z >= corners[:, 2].min()) & (z <= corners[:, 2].max()))
    doorway = (x > x0) & (x < x1) & (z < TOP)
    return (~covered & ~doorway).sum() * 0.05 ** 2, (~covered & doorway).sum() / doorway.sum(), len(pieces)


class DoorAjarTest(unittest.TestCase):
    def _check_wall_kept(self, scene):
        loss, cut, count = _open(*scene)
        self.assertTrue(count, "the whole wall is gone")
        self.assertLessEqual(loss, MAX_LOSS, f"{loss:.2f} m2 of the wall is missing")
        return cut

    def test_door_ajar_keeps_the_wall(self):
        for scene in AJAR:
            with self.subTest(angle=scene[0], swing=scene[1], left_hinge=scene[2], seed=scene[3]):
                self._check_wall_kept(scene)

    def test_nearly_closed_door_keeps_the_wall(self):
        for angle in (0, 10):
            for swing in (TOWARDS, AWAY):
                for hinge in (LEFT, RIGHT):
                    with self.subTest(angle=angle, swing=swing, left_hinge=hinge):
                        self._check_wall_kept((angle, swing, hinge, 0))

    def test_open_door_cuts_the_doorway(self):
        for angle in (60, 90):
            for swing in (TOWARDS, AWAY):
                for hinge in (LEFT, RIGHT):
                    with self.subTest(angle=angle, swing=swing, left_hinge=hinge):
                        cut = self._check_wall_kept((angle, swing, hinge, 0))
                        self.assertGreaterEqual(cut, MIN_CUT, f"only {cut:.0%} of the doorway is cut")

    def test_false_wall_is_removed(self):
        """Seen through almost everywhere: the only points of its own are one small clump."""
        clump = _sheet((0.2, Y, 0.2), (0.2, 0, 0), (0, 0, 0.2), 0.05)
        self.assertEqual(visibility.open_walls([_wall()], _scene([clump], 0.05), _cameras()), [])


if __name__ == "__main__":
    unittest.main()
