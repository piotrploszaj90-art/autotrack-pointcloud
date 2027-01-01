"""Testy zapisu modelu COLMAP w formacie binarnym (bez Blendera)."""

import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

mb_spec = importlib.util.spec_from_file_location(
    "autotrack_pointcloud.model_binary", SRC / "autotrack_pointcloud" / "model_binary.py")
model_binary = importlib.util.module_from_spec(mb_spec)
sys.modules["autotrack_pointcloud.model_binary"] = model_binary
mb_spec.loader.exec_module(model_binary)


def _model():
    cameras = {
        1: ("SIMPLE_RADIAL", 1920, 1080, [1200.5, 960.25, 540.75, -0.0123]),
        2: ("PINHOLE", 1280, 720, [900.0, 901.5, 640.0, 360.0]),
    }
    images = [
        {"image_id": 1,
         "q": [0.998, 0.01, -0.02, 0.03],
         "t": [0.1, -0.2, 0.3],
         "camera_id": 1,
         "name": "klatka_pierwsza ą.png",
         "xy": np.array([[100.5, 200.25], [300.125, 400.75], [55.5, 66.5]], dtype=np.float64),
         "point_ids": np.array([1, 2, 3], dtype=np.int64)},
        {"image_id": 2,
         "q": [1.0, 0.0, 0.0, 0.0],
         "t": [0.0, 0.0, 0.0],
         "camera_id": 2,
         "name": "klatka bez punktów.png",
         "xy": np.zeros((0, 2), dtype=np.float64),
         "point_ids": np.zeros(0, dtype=np.int64)},
    ]
    points = [
        {"point_id": 1, "xyz": [0.1, 0.2, 5.0], "rgb": [255, 0, 0], "error": 0.125,
         "track": np.array([[1, 0], [2, 2]], dtype=np.int64)},
        {"point_id": 2, "xyz": [-0.4, 0.3, 6.5], "rgb": [0, 255, 0], "error": 0.5,
         "track": np.array([[1, 1], [2, 0]], dtype=np.int64)},
        {"point_id": 3, "xyz": [1.2, -0.8, 8.0], "rgb": [0, 0, 255], "error": 1.25,
         "track": np.array([[1, 2], [2, 1]], dtype=np.int64)},
    ]
    return cameras, images, points


def _assert_arrays(test, a, b, msg=""):
    a = np.asarray(a)
    b = np.asarray(b)
    test.assertEqual(a.shape, b.shape, msg)
    test.assertTrue(np.allclose(a, b, rtol=0, atol=1e-12, equal_nan=True), msg)


def _check_cameras(test, a, b):
    test.assertEqual(set(a.keys()), set(b.keys()))
    for cid in a:
        test.assertEqual(a[cid][0], b[cid][0], "model %d" % cid)
        test.assertEqual(a[cid][1], b[cid][1], "width %d" % cid)
        test.assertEqual(a[cid][2], b[cid][2], "height %d" % cid)
        _assert_arrays(test, a[cid][3], b[cid][3], "params %d" % cid)


def _check_images(test, a, b):
    test.assertEqual(len(a), len(b))
    for i, (x, y) in enumerate(zip(a, b)):
        test.assertEqual(x["image_id"], y["image_id"], "i")
        _assert_arrays(test, x["q"], y["q"], "q")
        _assert_arrays(test, x["t"], y["t"], "t")
        test.assertEqual(x["camera_id"], y["camera_id"], "cid")
        test.assertEqual(x["name"], y["name"], "name")
        _assert_arrays(test, x["xy"], y["xy"], "xy")
        _assert_arrays(test, x["point_ids"], y["point_ids"], "point_ids")


def _check_points(test, a, b):
    test.assertEqual(len(a), len(b))
    for i, (x, y) in enumerate(zip(a, b)):
        test.assertEqual(x["point_id"], y["point_id"], "i")
        _assert_arrays(test, x["xyz"], y["xyz"], "xyz")
        _assert_arrays(test, x["rgb"], y["rgb"], "rgb")
        test.assertAlmostEqual(x["error"], y["error"], places=12, msg="error")
        _assert_arrays(test, x["track"], y["track"], "track")


class ModelBinaryWriteTests(unittest.TestCase):
    def test_write_read_roundtrip(self):
        cameras, images, points = _model()
        tmp = tempfile.mkdtemp(prefix="mbw_")
        try:
            cam_path = os.path.join(tmp, "cameras.bin")
            img_path = os.path.join(tmp, "images.bin")
            pt_path = os.path.join(tmp, "points3D.bin")
            model_binary.write_cameras_bin(cam_path, cameras)
            model_binary.write_images_bin(img_path, images)
            model_binary.write_points_bin(pt_path, points)

            read_cam = model_binary.read_cameras_bin(cam_path)
            read_img = model_binary.read_images_bin(img_path)
            read_pt = model_binary.read_points_bin(pt_path)
            _check_cameras(self, cameras, read_cam)
            _check_images(self, images, read_img)
            _check_points(self, points, read_pt)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_read_write_same_bytes(self):
        cameras, images, points = _model()
        tmp = tempfile.mkdtemp(prefix="mbw_")
        try:
            cam_path = os.path.join(tmp, "cameras.bin")
            img_path = os.path.join(tmp, "images.bin")
            pt_path = os.path.join(tmp, "points3D.bin")
            model_binary.write_cameras_bin(cam_path, cameras)
            model_binary.write_images_bin(img_path, images)
            model_binary.write_points_bin(pt_path, points)

            read_cam = model_binary.read_cameras_bin(cam_path)
            read_img = model_binary.read_images_bin(img_path)
            read_pt = model_binary.read_points_bin(pt_path)

            out_cam = os.path.join(tmp, "out_cameras.bin")
            out_img = os.path.join(tmp, "out_images.bin")
            out_pt = os.path.join(tmp, "out_points3D.bin")
            model_binary.write_cameras_bin(out_cam, read_cam)
            model_binary.write_images_bin(out_img, read_img)
            model_binary.write_points_bin(out_pt, read_pt)

            for path1, path2 in ((cam_path, out_cam), (img_path, out_img), (pt_path, out_pt)):
                with open(path1, "rb") as fh1, open(path2, "rb") as fh2:
                    self.assertEqual(fh1.read(), fh2.read(), os.path.basename(path1))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
