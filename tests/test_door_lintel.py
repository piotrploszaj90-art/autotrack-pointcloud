"""The wall above a door must not hang down over it (NumPy only, no Blender).

With only a floor seen through the door, the lintel piece of visibility.open_walls used to start
far below the real top of the door.
"""

import unittest

import numpy as np

from tests.test_krawedzie_otworow import DEPTH, H, W, Y, _cameras, _covered, _sheet, _wall, visibility

TOLERANCE = 0.15
NOISE = 0.005  # standard deviation of the point noise, metres
STEPS = (0.02, 0.05, 0.08)

# (left edge, width, top edge)
DOORS = ((1.6, 0.8, 2.0), (0.7, 0.8, 1.9), (2.5, 0.8, 2.2))
WINDOW = (1.4, 1.2, 0.9, 2.0)  # left edge, width, sill, top edge


def _holed_wall(left, width, sill, top, step, back):
    """Floor, optionally a wall behind, and the tested wall with one opening."""
    right = left + width
    sheets = [_sheet((0, 0, 0), (W, 0, 0), (0, DEPTH, 0), step),
              _sheet((0, Y, 0), (left, 0, 0), (0, 0, H), step),
              _sheet((right, Y, 0), (W - right, 0, 0), (0, 0, H), step),
              _sheet((left, Y, top), (width, 0, 0), (0, 0, H - top), step)]
    if sill:
        sheets.append(_sheet((left, Y, 0), (width, 0, 0), (0, 0, sill), step))
    if back:
        sheets.append(_sheet((0, DEPTH, 0), (W, 0, 0), (0, 0, 3.5), step))
    points = np.concatenate(sheets)
    return points + np.random.default_rng(0).normal(0.0, NOISE, points.shape)


class DoorLintelTest(unittest.TestCase):
    def _check_doors(self, back):
        for left, width, top in DOORS:
            for step in STEPS:
                with self.subTest(left=left, top=top, step=step):
                    pieces = visibility.open_walls([_wall()], _holed_wall(left, width, 0.0, top, step, back), _cameras())
                    middle = left + width / 2
                    zs = [z for z in np.arange(0.0025, H, 0.005) if _covered(pieces, middle, z)]
                    self.assertTrue(_covered(pieces, middle, H - 0.02), "no wall above the door")
                    self.assertLessEqual(abs(zs[0] - top), TOLERANCE,
                                         f"wall above the door starts at {zs[0]:.2f} m, door top {top} m")

    def test_only_floor_behind_the_door(self):
        self._check_doors(back=False)

    def test_wall_behind_the_door(self):
        self._check_doors(back=True)

    def test_window_keeps_sill_and_lintel(self):
        left, width, sill, top = WINDOW
        middle, height = left + width / 2, (sill + top) / 2
        xs, zs = np.arange(0.0025, W, 0.005), np.arange(0.0025, H, 0.005)
        # Only with a wall behind: a camera at 1.5 m sees no floor through a window with a 0.9 m sill,
        # so with a floor alone nothing shows that there is an opening.
        for step in STEPS:
            with self.subTest(step=step):
                pieces = visibility.open_walls([_wall()], _holed_wall(left, width, sill, top, step, True),
                                               _cameras())
                self.assertFalse(_covered(pieces, middle, height), "no opening at all")
                self.assertTrue(_covered(pieces, middle, 0.1), "no wall below the window")
                self.assertTrue(_covered(pieces, middle, H - 0.02), "no wall above the window")
                across = np.array([x for x in xs if _covered(pieces, x, height)])
                upward = np.array([z for z in zs if not _covered(pieces, middle, z)])
                found = {"left": across[across < middle].max(), "right": across[across > middle].min(),
                         "sill": upward.min(), "top": upward.max()}
                true = {"left": left, "right": left + width, "sill": sill, "top": top}
                errors = {edge: float(found[edge] - true[edge]) for edge in true}
                self.assertLessEqual(max(map(abs, errors.values())), TOLERANCE,
                                     ", ".join(f"{e} {100 * v:+.1f} cm" for e, v in errors.items()))

    def test_full_wall_stays_in_one_piece(self):
        for back in (False, True):
            for step in STEPS:
                with self.subTest(back=back, step=step):
                    # an opening of zero width leaves the wall solid
                    pieces = visibility.open_walls([_wall()], _holed_wall(2.0, 0.0, 0.0, 2.0, step, back), _cameras())
                    self.assertEqual(len(pieces), 1)
                    np.testing.assert_allclose(pieces[0]["corners"], _wall()["corners"], atol=0.01)


if __name__ == "__main__":
    unittest.main()
