"""find_floor must not sink below a noisy floor (random rooms, no Blender)."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_PATH = ROOT / "src" / "autotrack_pointcloud" / "geometry.py"


def _load_geometry():
    spec = importlib.util.spec_from_file_location("geometry", GEOMETRY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


geometry = _load_geometry()

SEEDS = 40


def _error(seed, noise, table=False):
    """One random room in metres (floor at z=0): true camera height minus the found one, or None."""
    r = np.random.default_rng(seed)
    w, d = r.uniform(6.0, 10.0, 2)
    n = int(r.integers(800, 2501))
    parts = [
        np.c_[r.uniform(0, w, n), r.uniform(0, d, n), np.zeros(n)],
        np.c_[r.uniform(0, w, n), np.full(n, d), r.uniform(0.0, 2.6, n)],
    ]
    if table:
        nt = int(n * r.uniform(1.1, 2.5))
        th = r.uniform(0.4, 0.8)
        parts.append(np.c_[w * 0.4 + r.uniform(0, 1.6, nt), d * 0.5 + r.uniform(0, 1.0, nt), np.full(nt, th)])
    points = np.vstack(parts)
    points += r.normal(0, noise, points.shape)

    cam = np.c_[r.uniform(w * 0.2, w * 0.8, 20), r.uniform(d * 0.05, d * 0.3, 20), r.uniform(1.3, 1.8, 20)]
    fwd = np.tile([0.0, np.cos(0.3), -np.sin(0.3)], (20, 1))
    up = np.tile([0.0, np.sin(0.3), np.cos(0.3)], (20, 1))
    res = geometry.find_floor(points, cam, up, fwd)
    return None if res is None else float(np.median(cam[:, 2]) - res["height"])


class TestFloorNoise(unittest.TestCase):
    def _check(self, most, limit, noise, table=False):
        errors = [_error(s, noise, table) for s in range(SEEDS)]
        bad = [s for s, e in enumerate(errors) if e is None or abs(e) > limit]
        worst = max((abs(e) for e in errors if e is not None), default=None)
        message = f"{len(bad)} of {SEEDS} rooms off by more than {limit} m (worst {worst:.3f} m)"
        print(f"\n{self._testMethodName}: {message}", flush=True)
        self.assertLessEqual(len(bad), most, message)

    def test_1_empty_room_heavy_noise(self):
        self._check(8, 0.04, 0.08)

    def test_2_empty_room_light_noise(self):
        self._check(1, 0.04, 0.03)

    def test_3_dense_table_is_not_the_floor(self):
        self._check(0, 0.20, 0.03, table=True)


if __name__ == "__main__":
    unittest.main()
