"""Testy brzegowe odczytu binarnego modelu COLMAP (bez Blendera)."""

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


def _assert_close(test, a, b, msg=""):
    a = np.asarray(a)
    b = np.asarray(b)
    test.assertEqual(a.shape, b.shape, msg)
    test.assertTrue(np.allclose(a, b, rtol=0, atol=1e-9, equal_nan=True), msg)


def _compare_model(test, a, b):
    test.assertEqual(set(a.keys()), set(b.keys()))
    test.assertEqual(a["camera"][0], b["camera"][0])
    test.assertEqual(a["camera"][1], b["camera"][1])
    test.assertEqual(a["camera"][2], b["camera"][2])
    _assert_close(test, a["camera"][3], b["camera"][3], "camera params")
    test.assertEqual(list(a["poses"].keys()), list(b["poses"].keys()))
    for name in a["poses"]:
        _assert_close(test, a["poses"][name][0], b["poses"][name][0], "R " + name)
        _assert_close(test, a["poses"][name][1], b["poses"][name][1], "t " + name)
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


class ModelBinaryEdgeTests(unittest.TestCase):
    def _make_dirs(self, tmp):
        txt = os.path.join(tmp, "txt")
        binf = os.path.join(tmp, "bin")
        os.makedirs(txt, exist_ok=True)
        os.makedirs(binf, exist_ok=True)
        return txt, binf

    def test_empty_frame_and_all_minus_one(self):
        # 1. klatka bez żadnych punktów i klatka, w której wszystkie punkty mają id -1
        cameras = [(1, "SIMPLE_RADIAL", 1920, 1080, [1200.0, 960.0, 540.0, -0.01])]
        images = [
            (1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1, "pusta.png", []),
            (2, [0.998, 0.01, -0.02, 0.03], [0.1, -0.2, 0.3], 1, "same_minus1.png",
             [(10.0, 20.0, -1), (30.0, 40.0, -1), (50.0, 60.0, -1)]),
            (3, [0.99, 0.0, 0.14, 0.0], [0.25, 0.0, -0.1], 1, "mieszana.png",
             [(100.0, 200.0, -1), (300.0, 400.0, 1)]),
        ]
        points = [
            (1, [0.1, 0.2, 5.0], [255, 128, 0], 0.5, [(3, 1)]),
        ]
        tmp = tempfile.mkdtemp(prefix="mb_edge1_")
        try:
            txt, binf = self._make_dirs(tmp)
            _write_text_model(txt, cameras, images, points)
            _write_binary_model(binf, cameras, images, points)
            a = colmap_engine.read_model(txt)
            b = colmap_engine.read_model(binf)
            _compare_model(self, a, b)
            # sanity: pusta klatka i same -1 nie dają widocznych punktów
            self.assertEqual(len(a["views"]["pusta.png"][0]), 0)
            self.assertEqual(len(a["views"]["same_minus1.png"][0]), 0)
            self.assertEqual(len(a["views"]["mieszana.png"][0]), 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_polish_name_with_spaces(self):
        # 2. nazwa pliku klatki ze spacją i polskimi literami
        cameras = [(1, "PINHOLE", 1280, 720, [900.0, 901.5, 640.0, 360.0])]
        name = "ujęcie żółć 001.png"
        images = [
            (7, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1, name,
             [(1.5, 2.5, 5), (3.5, 4.5, -1)]),
            (8, [0.99, 0.0, 0.14, 0.0], [1.0, 2.0, 3.0], 1, "zażółć gęślą jaźń 002.png", []),
        ]
        points = [
            (5, [1.0, 2.0, 3.0], [10, 20, 30], 0.1, [(7, 0)]),
        ]
        tmp = tempfile.mkdtemp(prefix="mb_edge2_")
        try:
            txt, binf = self._make_dirs(tmp)
            _write_text_model(txt, cameras, images, points)
            _write_binary_model(binf, cameras, images, points)
            a = colmap_engine.read_model(txt)
            b = colmap_engine.read_model(binf)
            _compare_model(self, a, b)
            self.assertIn(name, a["poses"])
            self.assertIn("zażółć gęślą jaźń 002.png", a["poses"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_model_without_points(self):
        # 3a. model bez punktów 3D
        cameras = [(1, "SIMPLE_RADIAL", 640, 480, [500.0, 320.0, 240.0, 0.0])]
        images = [
            (1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1, "frame.png",
             [(10.0, 20.0, -1)]),
        ]
        points = []
        tmp = tempfile.mkdtemp(prefix="mb_edge3a_")
        try:
            txt, binf = self._make_dirs(tmp)
            _write_text_model(txt, cameras, images, points)
            _write_binary_model(binf, cameras, images, points)
            a = colmap_engine.read_model(txt)
            b = colmap_engine.read_model(binf)
            _compare_model(self, a, b)
            self.assertEqual(len(a["points"][0]), 0)
            self.assertEqual(len(a["tracks"]), 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_model_without_images(self):
        # 3b. model bez klatek
        cameras = [(1, "SIMPLE_RADIAL", 640, 480, [500.0, 320.0, 240.0, 0.0])]
        images = []
        points = [
            (1, [0.0, 0.0, 1.0], [255, 255, 255], 0.2, []),
        ]
        tmp = tempfile.mkdtemp(prefix="mb_edge3b_")
        try:
            txt, binf = self._make_dirs(tmp)
            _write_text_model(txt, cameras, images, points)
            _write_binary_model(binf, cameras, images, points)
            a = colmap_engine.read_model(txt)
            b = colmap_engine.read_model(binf)
            _compare_model(self, a, b)
            self.assertEqual(len(a["poses"]), 0)
            self.assertEqual(len(a["points"][0]), 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _assert_truncated_raises(self, reader, path):
        t0 = time.perf_counter()
        with self.assertRaises(ValueError):
            reader(path)
        dt = time.perf_counter() - t0
        self.assertLess(dt, 1.0, "odczyt trwał za długo (możliwe zawieszenie): %s" % path)

    def test_truncated_each_file_several_places(self):
        # 4. każdy z trzech plików ucięty w kilku miejscach = ValueError, nigdy
        # zawieszenie ani MemoryError (też gdy licznik na początku pliku jest absurdalnie duży)
        cameras = [
            (1, "SIMPLE_RADIAL", 1920, 1080, [1200.5, 960.25, 540.75, -0.0123]),
        ]
        images = [
            (1, [0.998, 0.01, -0.02, 0.03], [0.1, -0.2, 0.3], 1, "frame 001 żółć.png",
             [(100.5, 200.25, 1), (300.125, 400.75, 2)]),
            (2, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1, "pusta.png", []),
        ]
        points = [
            (1, [0.1, 0.2, 5.0], [255, 0, 0], 0.125, [(1, 0)]),
            (2, [-0.4, 0.3, 6.5], [0, 255, 0], 0.5, [(1, 1)]),
        ]
        readers = {
            "cameras.bin": model_binary.read_cameras_bin,
            "images.bin": model_binary.read_images_bin,
            "points3D.bin": model_binary.read_points_bin,
        }
        tmp = tempfile.mkdtemp(prefix="mb_edge4_")
        try:
            full = os.path.join(tmp, "full")
            _write_binary_model(full, cameras, images, points)

            for filename, reader in readers.items():
                data = _read_bytes(os.path.join(full, filename))
                size = len(data)
                # kilka miejsc cięcia: puste, częściowy nagłówek, sam nagłówek,
                # środek rekordu, tuż przed końcem, minus 1
                cut_points = sorted(set([
                    0, 1, 4, 7, 8, 9, 15, size // 4, size // 2, size - 2, size - 1
                ]))
                for cut in cut_points:
                    if cut < 0 or cut >= size:
                        continue
                    path = os.path.join(tmp, "cut_%s_%d.bin" % (filename[:-4], cut))
                    with open(path, "wb") as fh:
                        fh.write(data[:cut])
                    self._assert_truncated_raises(reader, path)

                # absurdalnie duży licznik na początku pliku
                for huge in (2**64 - 1, 2**63, 10**18, 10**9):
                    path = os.path.join(tmp, "huge_%s_%s.bin" % (filename[:-4], huge))
                    payload = struct.pack("<Q", huge) + data[8:32]
                    with open(path, "wb") as fh:
                        fh.write(payload)
                    self._assert_truncated_raises(reader, path)

                # licznik większy niż realny, ale plik kompletny rozmiarem "na oko" (mały)
                path = os.path.join(tmp, "count_plus1_%s" % filename)
                real_count = struct.unpack_from("<Q", data, 0)[0]
                with open(path, "wb") as fh:
                    fh.write(struct.pack("<Q", real_count + 1) + data[8:])
                self._assert_truncated_raises(reader, path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_truncated_model_bin_raises(self):
        # to samo, ale przez read_model_bin (czyta cały folder)
        cameras = [(1, "PINHOLE", 100, 100, [50.0, 50.0, 50.0, 50.0])]
        images = [(1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1, "f.png", [(1.0, 2.0, 1)])]
        points = [(1, [0.0, 0.0, 1.0], [0, 0, 0], 0.1, [(1, 0)])]
        tmp = tempfile.mkdtemp(prefix="mb_edge4m_")
        try:
            full = os.path.join(tmp, "full")
            _write_binary_model(full, cameras, images, points)
            for filename in ("cameras.bin", "images.bin", "points3D.bin"):
                data = _read_bytes(os.path.join(full, filename))
                cut_dir = os.path.join(tmp, "cutdir_" + filename)
                os.makedirs(cut_dir, exist_ok=True)
                for other in ("cameras.bin", "images.bin", "points3D.bin"):
                    other_data = _read_bytes(os.path.join(full, other))
                    if other == filename:
                        other_data = other_data[: max(1, len(other_data) // 2)]
                    with open(os.path.join(cut_dir, other), "wb") as fh:
                        fh.write(other_data)
                t0 = time.perf_counter()
                with self.assertRaises(ValueError):
                    model_binary.read_model_bin(cut_dir)
                self.assertLess(time.perf_counter() - t0, 1.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_filter_bin_and_txt_give_identical_files(self):
        # 5. filtr (observation_filter.filter_text_model) uruchomiony na modelu .bin i .txt
        # daje identyczne pliki.
        cameras = [
            (1, "SIMPLE_RADIAL", 1920, 1080, [1200.5, 960.25, 540.75, -0.0123]),
            (2, "PINHOLE", 1280, 720, [900.0, 901.5, 640.0, 360.0]),
        ]
        images = [
            (1, [0.998, 0.01, -0.02, 0.03], [0.1, -0.2, 0.3], 1, "klatka 001 żółć.png",
             [(100.5, 200.25, 1), (300.125, 400.75, 2), (10.0, 20.0, -1)]),
            (2, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1, "pusta.png", []),
            (3, [0.99, 0.0, 0.14, 0.0], [0.25, 0.0, -0.1], 2, "same minus1.png",
             [(-1.0, -2.0, -1), (-3.0, -4.0, -1)]),
            (4, [0.97, 0.01, 0.0, 0.02], [0.5, -0.1, 0.2], 2, "normalna.png",
             [(700.0, 360.5, 2), (800.25, 210.75, 3)]),
        ]
        points = [
            (1, [0.1, 0.2, 5.0], [255, 0, 0], 0.125, [(1, 0)]),
            (2, [-0.4, 0.3, 6.5], [0, 255, 0], 0.5, [(1, 1), (4, 0)]),
            (3, [1.2, -0.8, 8.0], [0, 0, 255], 1.25, [(4, 1)]),
        ]
        tmp = tempfile.mkdtemp(prefix="mb_edge5_")
        try:
            txt = os.path.join(tmp, "txt")
            binf = os.path.join(tmp, "bin")
            _write_text_model(txt, cameras, images, points)
            _write_binary_model(binf, cameras, images, points)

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


if __name__ == "__main__":
    unittest.main()
