"""Scene orientation scale without detected floor (S1).

Tests load the real ``scene_setup.py`` without Blender, mocking only
``bpy`` and ``mathutils`` (as in ``test_read_model.py``). They verify:

* a scene in x1 and x100 units results in the same scene in meters,
* the median distance of points from the camera average is 3 m,
* the position of the first camera above the approximate floor scales with the scene,
* NaN/Inf and zero median do not break the scale (falls back to 1.0),
* disabled ``use_camera_height`` leaves the scale at 1.0 and displays the old message,
* the tripod does not receive a new scale,
* ``fit_clipping`` considers the root scale.
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "src" / "autotrack_pointcloud"
PKG_NAME = "autotrack_pointcloud"
TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
import atrapa_bpy  # noqa: E402

MANAGED = [
    "bpy",
    "mathutils",
    PKG_NAME,
    f"{PKG_NAME}.geometry",
    f"{PKG_NAME}.utils",
    f"{PKG_NAME}.scene_setup",
]


def _install_scene_setup():
    """Load real scene_setup with bpy/mathutils mocks. Returns the module."""
    atrapa_bpy.install()

    package = types.ModuleType(PKG_NAME)
    package.__path__ = [str(PKG_DIR)]
    sys.modules[PKG_NAME] = package

    def load(subname, filename):
        full = f"{PKG_NAME}.{subname}"
        spec = importlib.util.spec_from_file_location(full, PKG_DIR / filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
        return module

    load("geometry", "geometry.py")
    load("utils", "utils.py")
    return load("scene_setup", "scene_setup.py")


class _Settings:
    def __init__(self, use_camera_height=True, detect_floor=False, camera_height=1.6):
        self.use_camera_height = use_camera_height
        self.detect_floor = detect_floor
        self.camera_height = camera_height


class _Root:
    def __init__(self):
        self.matrix_world = None


def _scene(factor=1.0, count=60, seed=7):
    """Room in reconstruction units; factor=100 is the same scene x100."""
    rng = np.random.default_rng(seed)
    points = np.column_stack([
        rng.uniform(-4.0, 4.0, count),
        rng.uniform(-3.0, 3.0, count),
        rng.uniform(0.0, 2.7, count),
    ])
    cameras = np.array([[x, -3.2, 1.6] for x in np.linspace(-2.0, 2.0, 5)])
    points = points * factor
    cameras = cameras * factor
    up = np.tile([0.0, 0.0, 1.0], (len(cameras), 1))
    forward = np.tile([1.0, 0.0, 0.0], (len(cameras), 1))
    return points, cameras, up, forward


def _matrix(root):
    return np.asarray(root.matrix_world.rows, dtype=np.float64)


def _apply(matrix, points):
    points = np.asarray(points, dtype=np.float64)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _root_scale(matrix):
    return float(np.linalg.norm(matrix[:3, 0]))


class OrientSkalaTest(unittest.TestCase):
    def setUp(self):
        self._before = set(sys.modules)
        self._saved = {key: sys.modules[key] for key in MANAGED if key in sys.modules}
        self.ss = _install_scene_setup()
        self.addCleanup(self._restore)

    def _restore(self):
        for key in list(sys.modules):
            if key not in self._before:
                del sys.modules[key]
        for key, value in self._saved.items():
            sys.modules[key] = value

    def _orient(self, factor=1.0, settings=None, tripod=False, scene=None):
        points, cameras, up, forward = scene if scene is not None else _scene(factor)
        root = _Root()
        text = self.ss.orient_root(
            root, settings or _Settings(), cameras, up, forward, points, tripod)
        return root, text, points, cameras, up

    # --- skala zasadnicza -------------------------------------------------

    def test_mediana_odleglosci_to_3_metry(self):
        root, text, points, cameras, _ = self._orient()
        matrix = _matrix(root)
        world_points = _apply(matrix, points)
        world_cams = _apply(matrix, cameras)
        center = world_cams.mean(axis=0)
        median = float(np.median(np.linalg.norm(world_points - center, axis=1)))
        self.assertAlmostEqual(median, self.ss.NO_FLOOR_DISTANCE, places=5)
        self.assertEqual(
            text, "Floor not found: oriented by camera, approximate scale")

    def test_x1_i_x100_daja_ten_sam_wynik_w_metrach(self):
        r1, _, p1, c1, up1 = self._orient(factor=1.0)
        r100, _, p100, c100, up100 = self._orient(factor=100.0)
        m1, m100 = _matrix(r1), _matrix(r100)

        # Reconstruction scale differs by 100x, but the world in meters is the same.
        self.assertAlmostEqual(_root_scale(m100), _root_scale(m1) / 100.0, places=9)
        np.testing.assert_allclose(_apply(m1, p1), _apply(m100, p100), rtol=1e-7, atol=1e-6)
        np.testing.assert_allclose(_apply(m1, c1), _apply(m100, c100), rtol=1e-7, atol=1e-6)

        # W obu przypadkach mediana odległości kamery od punktów to 3 m.
        for matrix, points, cameras in ((m1, p1, c1), (m100, p100, c100)):
            wp = _apply(matrix, points)
            wc = _apply(matrix, cameras)
            median = np.median(np.linalg.norm(wp - wc.mean(axis=0), axis=1))
            self.assertAlmostEqual(float(median), 3.0, places=5)

        # Both cameras are above the approximate floor at the same height in meters
        # and scale with the scene (they are not rigidly fixed to camera_height).
        h1 = float(_apply(m1, c1[0])[2])
        h100 = float(_apply(m100, c100[0])[2])
        self.assertGreater(h1, 0.0)
        self.assertAlmostEqual(h1, h100, places=5)

        floor_h1 = float(np.percentile(p1 @ up1[0], 3.0))
        expected_h1 = _root_scale(m1) * (float(c1[0] @ up1[0]) - floor_h1)
        self.assertAlmostEqual(h1, expected_h1, places=5)

    def test_wylaczone_use_camera_height_zostawia_skale_1(self):
        settings = _Settings(use_camera_height=False)
        root, text, _, _, _ = self._orient(settings=settings)
        matrix = _matrix(root)
        self.assertAlmostEqual(_root_scale(matrix), 1.0, places=9)
        self.assertEqual(text, "Floor not found: oriented by camera")

    def test_statyw_nie_dostaje_skali(self):
        root, text, _, _, _ = self._orient(tripod=True)
        matrix = _matrix(root)
        self.assertAlmostEqual(_root_scale(matrix), 1.0, places=9)
        self.assertEqual(text, "Tripod shot: oriented by camera")

    def test_domyslne_wykrywanie_podlogi_bez_podlogi_też_skaluje(self):
        # Less than 12 points: find_floor doesn't trigger, but it's still the "not found" branch.
        scene = _scene(factor=10.0, count=10)
        settings = _Settings(detect_floor=True)
        root, text, points, cameras, _ = self._orient(settings=settings, scene=scene)
        self.assertIn("approximate scale", text)
        matrix = _matrix(root)
        world_points = _apply(matrix, points)
        world_cams = _apply(matrix, cameras)
        median = np.median(
            np.linalg.norm(world_points - world_cams.mean(axis=0), axis=1))
        self.assertAlmostEqual(float(median), 3.0, places=5)

    # --- odporność --------------------------------------------------------

    def test_nan_i_inf_w_danych_nie_wywracaja(self):
        points, cameras, up, forward = _scene()
        points[:5] = np.nan
        points[5:8] = np.inf
        root = _Root()
        text = self.ss.orient_root(
            root, _Settings(), cameras, up, forward, points, False)
        matrix = _matrix(root)
        self.assertTrue(np.all(np.isfinite(matrix)))
        self.assertIn("approximate scale", text)
        # Good points still result in a median of 3 m.
        good = points[np.all(np.isfinite(points), axis=1)]
        world_good = _apply(matrix, good)
        world_cams = _apply(matrix, cameras)
        median = np.median(
            np.linalg.norm(world_good - world_cams.mean(axis=0), axis=1))
        self.assertAlmostEqual(float(median), 3.0, places=5)

    def test_same_nan_daja_skale_1(self):
        points, cameras, up, forward = _scene()
        points[:] = np.nan
        root = _Root()
        self.ss.orient_root(root, _Settings(), cameras, up, forward, points, False)
        self.assertAlmostEqual(_root_scale(_matrix(root)), 1.0, places=9)

    def test_zerowa_mediana_daje_skale_1(self):
        cameras = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0]])
        points = np.tile(cameras.mean(axis=0), (12, 1))  # wszystkie w centrum kamery
        up = np.tile([0.0, 0.0, 1.0], (3, 1))
        forward = np.tile([1.0, 0.0, 0.0], (3, 1))
        root = _Root()
        self.ss.orient_root(root, _Settings(), cameras, up, forward, points, False)
        self.assertAlmostEqual(_root_scale(_matrix(root)), 1.0, places=9)

    def test_pomocnicza_funkcja_skali(self):
        cameras = np.zeros((1, 3))
        points = np.column_stack([np.arange(1.0, 10.0), np.zeros(9), np.zeros(9)])
        # Distances 1..9, median 5 -> scale 3/5.
        self.assertAlmostEqual(self.ss.no_floor_scale(points, cameras), 0.6, places=9)
        self.assertAlmostEqual(
            self.ss.no_floor_scale(points * 100.0, cameras * 100.0), 0.006, places=9)
        self.assertEqual(self.ss.no_floor_scale(np.full((9, 3), np.nan), cameras), 1.0)
        self.assertEqual(self.ss.no_floor_scale(np.full((9, 3), np.inf), cameras), 1.0)
        self.assertEqual(self.ss.no_floor_scale(points * 0.0, cameras), 1.0)
        self.assertEqual(self.ss.no_floor_scale(np.zeros((0, 3)), cameras), 1.0)
        self.assertEqual(self.ss.no_floor_scale(points, np.zeros((0, 3))), 1.0)

    # --- podłoga (regresja skali) ----------------------------------------

    def test_galaz_z_podloga_nadal_skaluje_wedlug_wysokosci_kamery(self):
        rng = np.random.default_rng(1)
        xy = rng.uniform(-5.0, 5.0, (400, 2))
        points = np.column_stack([xy, rng.normal(0.0, 0.01, 400)])
        cameras = np.array([[x, -6.0, 1.5] for x in np.linspace(-3.0, 3.0, 7)])
        up = np.tile([0.0, 0.0, 1.0], (7, 1))
        forward = np.tile([0.0, 1.0, 0.0], (7, 1))
        root = _Root()
        text = self.ss.orient_root(
            root, _Settings(detect_floor=True), cameras, up, forward, points, False)
        self.assertTrue(text.startswith("Floor found"), text)
        matrix = _matrix(root)
        world_cams = _apply(matrix, cameras)
        world_points = _apply(matrix, points)
        self.assertAlmostEqual(float(world_cams[0, 2]), 1.6, delta=0.05)
        self.assertAlmostEqual(float(np.median(world_points[:, 2])), 0.0, delta=0.02)

    # --- fit_clipping -----------------------------------------------------

    def test_fit_clipping_mnozy_przez_skale_roota(self):
        points = np.array([[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0],
                           [0.0, 1000.0, 0.0], [0.0, 0.0, 1000.0]])
        cameras = np.zeros((1, 3))

        class _Cam:
            clip_start = 0.0
            clip_end = 0.0

        class _World:
            def __init__(self, scale):
                self._scale = scale

            def to_scale(self):
                return (self._scale, self._scale, self._scale)

        class _Root:
            def __init__(self, scale):
                self.matrix_world = _World(scale)

        cam1, cam3 = _Cam(), _Cam()
        self.ss.fit_clipping(cam1, _Root(1.0), points, cameras)
        self.ss.fit_clipping(cam3, _Root(3.0), points, cameras)
        # max distance = 1000 -> clip_end = max(1000, 4*1000*scale)
        self.assertAlmostEqual(cam1.clip_end, 4000.0, places=5)
        self.assertAlmostEqual(cam3.clip_end, 12000.0, places=5)
        self.assertGreater(cam3.clip_start, 0.0)
        self.assertLessEqual(cam3.clip_start, 0.1)


if __name__ == "__main__":
    unittest.main()
