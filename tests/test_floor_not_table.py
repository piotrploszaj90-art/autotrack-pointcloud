"""find_floor must pick the floor, not a table top or a bed (random rooms, no Blender)."""

import collections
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


def _room(seed, floor, table, extra=None):
    """One random room in metres (floor at z=0), then rotated and scaled as a whole.

    floor, table: shares of all points. extra: None or (kind, share) of points under the floor/table.
    Returns find_floor's answer as "floor", "table", "below_table", "none" or "other".
    """
    r = np.random.default_rng(seed)
    w, d = r.uniform(2.5, 6.0, 2)
    h = 2.6
    n = int(r.integers(600, 3001))
    noise = r.uniform(0.002, 0.02)
    th = r.uniform(0.45, 0.95)
    nf, nt, junk = int(n * floor), int(n * table), int(n * 0.1)
    kind, share = extra or (None, 0.0)
    ne = int(n * share)

    parts = [
        np.c_[r.uniform(0, w, nf), r.uniform(0, d, nf), np.zeros(nf)],
        np.c_[w * 0.3 + r.uniform(0, 1.4, nt), d * 0.5 + r.uniform(0, 0.7, nt), np.full(nt, th)],
        r.uniform(0, 1, (junk, 3)) * [w, d, h],
    ]
    k = n - nf - nt - junk - ne
    a = k // 2
    parts.append(np.c_[r.uniform(0, w, a), np.full(a, d), r.uniform(0.1, h, a)])
    parts.append(np.c_[np.zeros(k - a), r.uniform(0, d, k - a), r.uniform(0.1, h, k - a)])

    if kind == "mirrored_walls":
        b = ne // 2
        parts.append(np.c_[r.uniform(0, w, b), np.full(b, d), -r.uniform(0.1, h, b)])
        parts.append(np.c_[np.zeros(ne - b), r.uniform(0, d, ne - b), -r.uniform(0.1, h, ne - b)])
    elif kind == "mirrored_ceiling":
        parts.append(np.c_[r.uniform(0, w, ne), r.uniform(0, d, ne), np.full(ne, -2.6)])
    elif kind == "under_table":
        parts.append(np.c_[w * 0.3 + r.uniform(0, 1.4, ne), d * 0.5 + r.uniform(0, 0.7, ne),
                           r.uniform(0.0, th - 0.15, ne)])
    elif kind == "tilted":
        x = r.uniform(0, w, ne)
        parts.append(np.c_[x, r.uniform(0, d, ne), -0.2 - np.tan(np.radians(20.0)) * x])

    points = np.vstack(parts)
    points += r.normal(0, noise, points.shape)

    cam = np.array([w * 0.7, d * 0.15, 1.5]) + np.cumsum(r.normal(0, 0.02, (60, 3)), 0)
    yaw = np.linspace(0, r.uniform(0.2, 1.2), 60) + r.uniform(0, 0.5)
    pitch = r.uniform(-0.6, 0.15)
    roll = r.uniform(-0.12, 0.12)
    fwd = np.c_[-np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.full(60, np.sin(pitch))]
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right, axis=1)[:, None]
    up = np.cross(right, fwd) * np.cos(roll) + right * np.sin(roll)

    q, _ = np.linalg.qr(r.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    scale = r.uniform(0.1, 9.0)
    res = geometry.find_floor(points @ q.T * scale, cam @ q.T * scale, up @ q.T, fwd @ q.T)
    if res is None:
        return "none"
    normal = res["normal"] @ q
    if np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))) >= 5.0:
        return "other"
    # Height of the found plane in the middle of the room, in metres.
    height = -(res["d"] / scale + normal[0] * w / 2 + normal[1] * d / 2) / normal[2]
    if abs(height) < 0.1:
        return "floor"
    if nt and abs(height - th) < 0.1:
        return "table"
    return "below_table" if height < th else "other"


class TestFloorNotTable(unittest.TestCase):
    def _run_rooms(self, floor, table, extra=None):
        counts = collections.Counter(_room(s, floor, table, extra) for s in range(SEEDS))
        print(f"\n{self._testMethodName}: {dict(counts)}", flush=True)
        return counts

    def _check_floor(self, minimum, floor, table, extra=None):
        counts = self._run_rooms(floor, table, extra)
        self.assertGreaterEqual(counts["floor"], minimum, dict(counts))

    def test_1a_table_25_floor_10(self):
        self._check_floor(36, 0.10, 0.25)

    def test_1b_table_30_floor_12(self):
        self._check_floor(36, 0.12, 0.30)

    def test_2_table_25_floor_20(self):
        self._check_floor(38, 0.20, 0.25)

    def test_3a_floor_40_table_10(self):
        self._check_floor(40, 0.40, 0.10)

    def test_3b_floor_30_no_table(self):
        self._check_floor(40, 0.30, 0.0)

    def test_4_glossy_floor_mirrored_walls(self):
        self._check_floor(40, 0.30, 0.0, ("mirrored_walls", 0.06))

    def test_5_glossy_floor_mirrored_ceiling(self):
        self._check_floor(40, 0.30, 0.0, ("mirrored_ceiling", 0.05))

    def test_6_hidden_floor_never_below_table(self):
        counts = self._run_rooms(0.0, 0.25, ("under_table", 0.03))
        self.assertEqual(counts["below_table"] + counts["floor"], 0, dict(counts))
        self.assertGreaterEqual(counts["table"] + counts["none"], 38, dict(counts))

    def test_7_floor_above_tilted_plane(self):
        self._check_floor(40, 0.30, 0.0, ("tilted", 0.08))


if __name__ == "__main__":
    unittest.main()
