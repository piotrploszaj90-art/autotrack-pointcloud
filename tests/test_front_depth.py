"""A front stands close before its wall; a wall of a U-shaped room does not."""

import unittest

import numpy as np

from tests.test_walls import _patch, _room_data, walls

H = 2.5
DENSITY = 300  # points per square metre

# origin, u, v, inward normal, size along u, size along v
U_ROOM = [
    *[((x, y, z), (1, 0, 0), (0, 1, 0), (0, 0, 1 if z == 0 else -1), w, d)
      for z in (0, H) for x, y, w, d in ((0, 0, 7, 2), (0, 2, 2, 3), (5, 2, 2, 3))],
    ((0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), 7, H),
    ((7, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 5, H),
    ((5, 5, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0), 2, H),
    ((5, 2, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), 3, H),
    ((2, 2, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0), 3, H),
    ((2, 2, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 3, H),
    ((0, 5, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0), 2, H),
    ((0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), 5, H),
]

# name, inward normal, a point on the wall
INNER = (("x=2", (-1, 0, 0), (2, 3.5, 1.25)),
         ("x=5", (1, 0, 0), (5, 3.5, 1.25)),
         ("y=2", (0, -1, 0), (3.5, 2, 1.25)))


def _kind_at(surfaces, normal, point, scale=1.0):
    """Kind of the vertical surface through ``point``, None if there is none."""
    for s in surfaces:
        if (s["kind"] in ("wall", "front") and abs(float(np.dot(s["normal"], normal))) > 0.99
                and abs(float(np.dot(s["normal"], point)) * scale + s["d"]) < 0.05 * scale):
            return s["kind"]
    return None


class FrontDepthTest(unittest.TestCase):
    def _check_u_room(self, scale):
        rng = np.random.default_rng(7)
        parts = [_patch(rng, o, u, v, su, sv, n, int(su * sv * DENSITY), flip_frac=0.0)
                 for o, u, v, n, su, sv in U_ROOM]
        points = np.concatenate([p for p, _ in parts]) * scale
        normals = np.concatenate([n for _, n in parts])
        surfaces = walls.find_surfaces(points, normals)
        kinds = {name: _kind_at(surfaces, n, p, scale) for name, n, p in INNER}
        self.assertEqual(kinds, {name: "wall" for name, _, _ in INNER})

    def test_inner_walls_of_u_room_are_walls(self):
        self._check_u_room(1.0)

    def test_inner_walls_of_u_room_are_walls_at_other_scales(self):
        for scale in (0.1, 20.0):
            with self.subTest(scale=scale):
                self._check_u_room(scale)

    def test_cabinet_front_stays_front(self):
        for gap in (0.6, 1.6):
            with self.subTest(gap=gap):
                rng = np.random.default_rng(11)
                points, normals, _ = _room_data(rng)
                p, n = _patch(rng, (1.4, 5 - gap, 0), (1, 0, 0), (0, 0, 1), 1.2, 2.4,
                              (0, -1, 0), 3000)
                surfaces = walls.find_surfaces(np.concatenate([points, p]),
                                               np.concatenate([normals, n]))
                self.assertEqual(_kind_at(surfaces, (0, -1, 0), (2, 5 - gap, 1.2)), "front")


if __name__ == "__main__":
    unittest.main()
