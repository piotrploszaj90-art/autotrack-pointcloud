"""Testy odczytu modelu COLMAP w formacie binarnym (bez Blendera)."""

import importlib.util
import os
import shutil
import struct
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests"
for path in (SRC, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import atrapa_bpy  # noqa: E402

# Wspólna atrapa bpy/mathutils potrzebna colmap_engine (jak w test_read_model).
atrapa_bpy.install()

pkg = types.ModuleType("autotrack_pointcloud")
pkg.__path__ = [str(SRC / "autotrack_pointcloud")]
sys.modules.setdefault("autotrack_pointcloud", pkg)
ss = types.ModuleType("autotrack_pointcloud.scene_setup")
ss._fcurves_of = lambda a: []
sys.modules.setdefault("autotrack_pointcloud.scene_setup", ss)
for mod in ["depth", "walls", "camera_smooth", "pose_filter", "camera_jumps", "parallax",
            "observation_filter"]:
    full = f"autotrack_pointcloud.{mod}"
    if full in sys.modules:
        continue
    p = SRC / "autotrack_pointcloud" / f"{mod}.py"
    if p.exists():
        spec = importlib.util.spec_from_file_location(full, p)
        m = importlib.util.module_from_spec(spec)
        sys.modules[full] = m
        try:
            spec.loader.exec_module(m)
        except Exception:
            sys.modules[full] = types.ModuleType(full)
    else:
        sys.modules[full] = types.ModuleType(full)

mb_spec = importlib.util.spec_from_file_location(
    "autotrack_pointcloud.model_binary", SRC / "autotrack_pointcloud" / "model_binary.py")
model_binary = importlib.util.module_from_spec(mb_spec)
sys.modules["autotrack_pointcloud.model_binary"] = model_binary
mb_spec.loader.exec_module(model_binary)

of_spec = importlib.util.spec_from_file_location(
    "autotrack_pointcloud.observation_filter", SRC / "autotrack_pointcloud" / "observation_filter.py")
observation_filter = importlib.util.module_from_spec(of_spec)
sys.modules["autotrack_pointcloud.observation_filter"] = observation_filter
of_spec.loader.exec_module(observation_filter)

ce_spec = importlib.util.spec_from_file_location(
    "autotrack_pointcloud.colmap_engine", SRC / "autotrack_pointcloud" / "colmap_engine.py")
colmap_engine = importlib.util.module_from_spec(ce_spec)
sys.modules["autotrack_pointcloud.colmap_engine"] = colmap_engine
ce_spec.loader.exec_module(colmap_engine)


# ---------------------------------------------------------------------------
# Zapis małego modelu w tekście i w formacie binarnym COLMAP 3.x/4.x
# ---------------------------------------------------------------------------

def _fmt(v):
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def _write_text_model(folder, cameras, images, points):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "cameras.txt"), "w", encoding="utf-8") as fh:
        fh.write("# Camera list\n")
        for (cid, model, w, h, params) in cameras:
            fh.write("%d %s %d %d %s\n" % (
                cid, model, w, h, " ".join(_fmt(float(x)) for x in params)))
    with open(os.path.join(folder, "images.txt"), "w", encoding="utf-8") as fh:
        fh.write("# Image list\n")
        for (iid, q, t, cid, name, obs) in images:
            fh.write("%d %s %s %s %s %s %s %s %d %s\n" % (
                iid, _fmt(q[0]), _fmt(q[1]), _fmt(q[2]), _fmt(q[3]),
                _fmt(t[0]), _fmt(t[1]), _fmt(t[2]), cid, name))
            flat = []
            for (x, y, pid) in obs:
                flat.extend([_fmt(x), _fmt(y), str(int(pid))])
            fh.write(" ".join(flat) + "\n")
    with open(os.path.join(folder, "points3D.txt"), "w", encoding="utf-8") as fh:
        fh.write("# Point list\n")
        for (pid, xyz, rgb, err, track) in points:
            parts = [str(int(pid)),
                     _fmt(xyz[0]), _fmt(xyz[1]), _fmt(xyz[2]),
                     str(int(rgb[0])), str(int(rgb[1])), str(int(rgb[2])),
                     _fmt(err)]
            for (img_id, pt_idx) in track:
                parts.extend([str(int(img_id)), str(int(pt_idx))])
            fh.write(" ".join(parts) + "\n")


def _write_binary_model(folder, cameras, images, points):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "cameras.bin"), "wb") as fh:
        fh.write(struct.pack("<Q", len(cameras)))
        for (cid, model, w, h, params) in cameras:
            model_id = model_binary.CAMERA_MODEL_IDS[model]
            fh.write(struct.pack("<IIQQ", int(cid), model_id, int(w), int(h)))
            fh.write(struct.pack("<" + "d" * len(params), *[float(x) for x in params]))
    with open(os.path.join(folder, "images.bin"), "wb") as fh:
        fh.write(struct.pack("<Q", len(images)))
        for (iid, q, t, cid, name, obs) in images:
            fh.write(struct.pack("<I7dI", int(iid), float(q[0]), float(q[1]), float(q[2]), float(q[3]),
                                 float(t[0]), float(t[1]), float(t[2]), int(cid)))
            fh.write(name.encode("utf-8") + b"\0")
            fh.write(struct.pack("<Q", len(obs)))
            for (x, y, pid) in obs:
                fh.write(struct.pack("<ddq", float(x), float(y), int(pid)))
    with open(os.path.join(folder, "points3D.bin"), "wb") as fh:
        fh.write(struct.pack("<Q", len(points)))
        for (pid, xyz, rgb, err, track) in points:
            fh.write(struct.pack("<Q3d3BdQ", int(pid), float(xyz[0]), float(xyz[1]), float(xyz[2]),
                                 int(rgb[0]), int(rgb[1]), int(rgb[2]), float(err), len(track)))
            for (img_id, pt_idx) in track:
                fh.write(struct.pack("<II", int(img_id), int(pt_idx)))


def _small_model():
    cameras = [
        (1, "SIMPLE_RADIAL", 1920, 1080, [1200.5, 960.25, 540.75, -0.0123]),
        (2, "PINHOLE", 1280, 720, [900.0, 901.5, 640.0, 360.0]),
    ]
    images = [
        (1, [0.998, 0.01, -0.02, 0.03], [0.1, -0.2, 0.3], 1, "frame_0001.png",
         [(100.5, 200.25, 1), (300.125, 400.75, 2), (10.0, 20.0, -1), (55.5, 66.5, 3)]),
        (2, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1, "frame_0002.png", []),
        (3, [0.99, 0.0, 0.14, 0.0], [0.25, 0.0, -0.1], 2, "frame_0003.png",
         [(700.0, 360.5, 2), (800.25, 210.75, 3), (1.5, 2.5, 999)]),
    ]
    points = [
        (1, [0.1, 0.2, 5.0], [255, 0, 0], 0.125, [(1, 0), (3, 0)]),
        (2, [-0.4, 0.3, 6.5], [0, 255, 0], 0.5, [(1, 1), (3, 0)]),
        (3, [1.2, -0.8, 8.0], [0, 0, 255], 1.25, [(1, 3), (3, 1)]),
    ]
    return cameras, images, points


def _assert_close(test, a, b, msg=""):
    a = np.asarray(a)
    b = np.asarray(b)
    test.assertEqual(a.shape, b.shape, msg)
    test.assertTrue(np.allclose(a, b, rtol=0, atol=1e-9, equal_nan=True), msg)


def _compare_model(test, a, b):
    test.assertEqual(set(a.keys()), set(b.keys()))
    # camera
    test.assertEqual(a["camera"][0], b["camera"][0])
    test.assertEqual(a["camera"][1], b["camera"][1])
    test.assertEqual(a["camera"][2], b["camera"][2])
    _assert_close(test, a["camera"][3], b["camera"][3], "camera params")
    # poses
    test.assertEqual(list(a["poses"].keys()), list(b["poses"].keys()))
    for name in a["poses"]:
        _assert_close(test, a["poses"][name][0], b["poses"][name][0], "R " + name)
        _assert_close(test, a["poses"][name][1], b["poses"][name][1], "t " + name)
    # points
    for k, label in enumerate(["xyz", "rgb", "err", "length"]):
        _assert_close(test, a["points"][k], b["points"][k], "points " + label)
    test.assertEqual(a["names"], b["names"])
    test.assertEqual(len(a["tracks"]), len(b["tracks"]))
    for i, (ta, tb) in enumerate(zip(a["tracks"], b["tracks"])):
        _assert_close(test, ta, tb, "track %d" % i)
    test.assertEqual(set(a["seen"].keys()), set(b["seen"].keys()))
    for key in a["seen"]:
        test.assertEqual(a["seen"][key][0], b["seen"][key][0])
        test.assertAlmostEqual(a["seen"][key][1], b["seen"][key][1], places=9)
    test.assertEqual(set(a["views"].keys()), set(b["views"].keys()))
    for name in a["views"]:
        _assert_close(test, a["views"][name][0], b["views"][name][0], "view ids " + name)
        _assert_close(test, a["views"][name][1], b["views"][name][1], "view xy " + name)


def _compare_parsers(test, txt_dir, bin_dir):
    txt_cam = observation_filter._parse_cameras(os.path.join(txt_dir, "cameras.txt"))
    bin_cam = observation_filter._parse_cameras(os.path.join(bin_dir, "cameras.txt"))
    test.assertEqual(set(txt_cam.keys()), set(bin_cam.keys()))
    for key in txt_cam:
        test.assertEqual(txt_cam[key][:3], bin_cam[key][:3])
        _assert_close(test, txt_cam[key][3], bin_cam[key][3], "parse cameras")

    txt_img = observation_filter._parse_images(os.path.join(txt_dir, "images.txt"))
    bin_img = observation_filter._parse_images(os.path.join(bin_dir, "images.txt"))
    test.assertEqual(len(txt_img), len(bin_img))
    for a, b in zip(txt_img, bin_img):
        for key in ("image_id", "q", "t", "camera_id", "name"):
            test.assertEqual(a[key], b[key], key)
        _assert_close(test, a["xy"], b["xy"], "parse images xy")
        _assert_close(test, a["point_ids"], b["point_ids"], "parse images ids")

    txt_pts = observation_filter._parse_points(os.path.join(txt_dir, "points3D.txt"))
    bin_pts = observation_filter._parse_points(os.path.join(bin_dir, "points3D.txt"))
    test.assertEqual(len(txt_pts), len(bin_pts))
    for a, b in zip(txt_pts, bin_pts):
        test.assertEqual(a["point_id"], b["point_id"])
        _assert_close(test, a["xyz"], b["xyz"], "parse points xyz")
        test.assertEqual(a["rgb"], b["rgb"])
        test.assertAlmostEqual(a["error"], b["error"], places=12)
        _assert_close(test, a["track"], b["track"], "parse points track")


class ModelBinaryTests(unittest.TestCase):
    def test_binary_equals_text_small_model(self):
        cameras, images, points = _small_model()
        tmp = tempfile.mkdtemp(prefix="mb_")
        try:
            txt = os.path.join(tmp, "txt")
            binf = os.path.join(tmp, "bin")
            _write_text_model(txt, cameras, images, points)
            _write_binary_model(binf, cameras, images, points)
            # COLMAP 4 dopisuje rigs.bin i frames.bin; odczyt ma je pomijać
            with open(os.path.join(binf, "rigs.bin"), "wb") as fh:
                fh.write(b"nieczytelne rigi")
            with open(os.path.join(binf, "frames.bin"), "wb") as fh:
                fh.write(b"nieczytelne klatki")

            a = colmap_engine.read_model(txt)
            b = colmap_engine.read_model(binf)
            _compare_model(self, a, b)
            _compare_parsers(self, txt, binf)

            # filtr czyta binarny model tak samo jak tekstowy i zapisuje txt
            dst_txt = os.path.join(tmp, "dst_txt")
            dst_bin = os.path.join(tmp, "dst_bin")
            res_txt = observation_filter.filter_text_model(txt, dst_txt, max_error=5.0, min_points=1, min_track=1)
            res_bin = observation_filter.filter_text_model(binf, dst_bin, max_error=5.0, min_points=1, min_track=1)
            self.assertEqual(res_txt, res_bin)
            for name in ("cameras.txt", "images.txt", "points3D.txt"):
                with open(os.path.join(dst_txt, name), encoding="utf-8") as fh1, \
                        open(os.path.join(dst_bin, name), encoding="utf-8") as fh2:
                    self.assertEqual(fh1.read(), fh2.read(), name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_truncated_binary_raises_value_error(self):
        cameras, images, points = _small_model()
        tmp = tempfile.mkdtemp(prefix="mb_")
        try:
            full = os.path.join(tmp, "full")
            _write_binary_model(full, cameras, images, points)
            for filename in ("cameras.bin", "images.bin", "points3D.bin"):
                cut = os.path.join(tmp, "cut_" + filename)
                os.makedirs(cut, exist_ok=True)
                for other in ("cameras.bin", "images.bin", "points3D.bin"):
                    src = os.path.join(full, other)
                    data = _read_bytes(src)
                    if other == filename:
                        data = data[:max(1, len(data) // 2)]
                    with open(os.path.join(cut, other), "wb") as fh:
                        fh.write(data)
                t0 = time.perf_counter()
                with self.assertRaises(ValueError):
                    model_binary.read_model_bin(cut)
                self.assertLess(time.perf_counter() - t0, 1.0)
            # każdy plik osobno: odczyt połówki też ma dać ValueError
            for filename, reader in (
                    ("cameras.bin", model_binary.read_cameras_bin),
                    ("images.bin", model_binary.read_images_bin),
                    ("points3D.bin", model_binary.read_points_bin)):
                data = _read_bytes(os.path.join(full, filename))
                path = os.path.join(tmp, "half_" + filename)
                with open(path, "wb") as fh:
                    fh.write(data[:len(data) // 2])
                t0 = time.perf_counter()
                with self.assertRaises(ValueError):
                    reader(path)
                self.assertLess(time.perf_counter() - t0, 1.0)
            # przycięcie o jeden bajt na końcu też jest wykrywane
            data = _read_bytes(os.path.join(full, "points3D.bin"))
            path = os.path.join(tmp, "minus1_points3D.bin")
            with open(path, "wb") as fh:
                fh.write(data[:-1])
            with self.assertRaises(ValueError):
                model_binary.read_points_bin(path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_speed_on_invented_model(self):
        n_frames, n_obs, n_points = 600, 1000, 5000
        rng = np.random.default_rng(1)
        cameras = [(1, "SIMPLE_RADIAL", 1920, 1080, [1200.0, 960.0, 540.0, -0.01])]
        points_xyz = rng.uniform(-2.0, 2.0, (n_points, 3))
        # każda klatka widzi 1000 różnych punktów; identyfikatory podobne do prawdziwych
        pids_by_frame = []
        tracks = [[] for _ in range(n_points)]
        all_images = []
        for i in range(n_frames):
            start = (i * 7) % n_points
            pids = ((np.arange(n_obs) * 5 + start) % n_points) + 1
            pids_by_frame.append(pids)
            for j, pid in enumerate(pids):
                tracks[int(pid) - 1].append((i + 1, j))
            xy = rng.uniform(0.0, 1900.0, (n_obs, 2))
            obs = [(float(xy[j, 0]), float(xy[j, 1]), int(pids[j])) for j in range(n_obs)]
            all_images.append((i + 1, [1.0, 0.0, 0.0, 0.0], [i * 0.001, 0.0, 0.0],
                               1, "f_%04d.png" % (i + 1), obs))
        all_points = []
        for idx in range(n_points):
            if not tracks[idx]:
                continue
            all_points.append((idx + 1, points_xyz[idx].tolist(), [100, 150, 200], 0.75, tracks[idx]))

        tmp = tempfile.mkdtemp(prefix="mb_speed_")
        try:
            txt = os.path.join(tmp, "txt")
            binf = os.path.join(tmp, "bin")
            _write_text_model(txt, cameras, all_images, all_points)
            _write_binary_model(binf, cameras, all_images, all_points)

            t0 = time.perf_counter()
            txt_model = colmap_engine.read_model(txt)
            t_txt = time.perf_counter() - t0
            t0 = time.perf_counter()
            bin_model = colmap_engine.read_model(binf)
            t_bin = time.perf_counter() - t0
            self.assertEqual(len(bin_model["poses"]), n_frames)
            self.assertEqual(len(bin_model["points"][0]), len(txt_model["points"][0]))

            t0 = time.perf_counter()
            observation_filter._parse_cameras(os.path.join(txt, "cameras.txt"))
            observation_filter._parse_images(os.path.join(txt, "images.txt"))
            observation_filter._parse_points(os.path.join(txt, "points3D.txt"))
            t_parse_txt = time.perf_counter() - t0
            t0 = time.perf_counter()
            observation_filter._parse_cameras(os.path.join(binf, "cameras.txt"))
            observation_filter._parse_images(os.path.join(binf, "images.txt"))
            observation_filter._parse_points(os.path.join(binf, "points3D.txt"))
            t_parse_bin = time.perf_counter() - t0

            print("SPEED read_model txt=%.3fs bin=%.3fs; parsers txt=%.3fs bin=%.3fs" % (
                t_txt, t_bin, t_parse_txt, t_parse_bin))
            self.assertLess(t_bin, 3.0)
            self.assertLess(t_parse_bin, 3.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
