"""Testy filtra obserwacji COLMAP (bez Blendera)."""

import importlib.util
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_PATH = SRC / "autotrack_pointcloud" / "observation_filter.py"
_spec = importlib.util.spec_from_file_location("autotrack_observation_filter", _PATH)
observation_filter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(observation_filter)


def _qvec_to_matrix(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def _project(model, params, R, t, xyz):
    Xw, Yw, Zw = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    Xc = R[0, 0] * Xw + R[0, 1] * Yw + R[0, 2] * Zw + t[0]
    Yc = R[1, 0] * Xw + R[1, 1] * Yw + R[1, 2] * Zw + t[1]
    Zc = R[2, 0] * Xw + R[2, 1] * Yw + R[2, 2] * Zw + t[2]
    valid = Zc > 1e-12
    zsafe = np.where(valid, Zc, 1.0)
    xn, yn = Xc / zsafe, Yc / zsafe
    if model == "SIMPLE_RADIAL":
        f, cx, cy, k = params
        r2 = xn * xn + yn * yn
        d = 1.0 + k * r2
        u, v = f * d * xn + cx, f * d * yn + cy
    elif model == "SIMPLE_PINHOLE":
        f, cx, cy = params
        u, v = f * xn + cx, f * yn + cy
    elif model == "PINHOLE":
        fx, fy, cx, cy = params
        u, v = fx * xn + cx, fy * yn + cy
    elif model == "RADIAL":
        f, cx, cy, k1, k2 = params
        r2 = xn * xn + yn * yn
        d = 1.0 + k1 * r2 + k2 * r2 * r2
        u, v = f * d * xn + cx, f * d * yn + cy
    else:
        raise ValueError(model)
    return u, v, valid


def _write_model(folder, camera, images, points):
    os.makedirs(folder, exist_ok=True)
    # cameras.txt
    with open(os.path.join(folder, "cameras.txt"), "w") as fh:
        fh.write("# Camera list with one line of data per camera:\n")
        fh.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        fh.write("# Number of cameras: 1\n")
        model, width, height, params = camera
        fh.write("1 %s %d %d %s\n" % (model, width, height, " ".join(str(x) for x in params)))
    # images.txt
    with open(os.path.join(folder, "images.txt"), "w") as fh:
        fh.write("# Image list with two lines of data per image:\n")
        fh.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        fh.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        total = sum(len(im["xys"]) for im in images)
        fh.write("# Number of images: %d, mean observations per image: %.1f\n" % (len(images), total / max(1, len(images))))
        for im in images:
            fh.write("%d %.9g %.9g %.9g %.9g %.9g %.9g %.9g 1 %s\n" % (
                im["id"], im["q"][0], im["q"][1], im["q"][2], im["q"][3],
                im["t"][0], im["t"][1], im["t"][2], im["name"]))
            flat = []
            for (x, y, pid) in im["xys"]:
                flat += [str(x), str(y), str(int(pid))]
            fh.write(" ".join(flat) + "\n")
    # points3D.txt
    with open(os.path.join(folder, "points3D.txt"), "w") as fh:
        fh.write("# 3D point list with one line of data per point:\n")
        fh.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        mean_track = (sum(len(p["track"]) for p in points) / len(points)) if points else 0
        fh.write("# Number of points: %d, mean track length: %.4g\n" % (len(points), mean_track))
        for p in points:
            flat = [str(p["id"]), str(p["xyz"][0]), str(p["xyz"][1]), str(p["xyz"][2]),
                    str(p["rgb"][0]), str(p["rgb"][1]), str(p["rgb"][2]), str(p["error"])]
            for (img_id, pt2d) in p["track"]:
                flat += [str(int(img_id)), str(int(pt2d))]
            fh.write(" ".join(flat) + "\n")


def _read_model_simple(folder):
    # prosty odczyt do asercji
    cameras = []
    with open(os.path.join(folder, "cameras.txt")) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            cameras.append(line.split())
    images = []
    with open(os.path.join(folder, "images.txt")) as fh:
        pose = None
        for line in fh:
            if line.startswith("#"):
                continue
            if pose is None:
                if not line.strip():
                    continue
                pose = line.split()
            else:
                vals = line.split()
                n = (len(vals) // 3) * 3
                arr = np.array(vals[:n], dtype=np.float64).reshape(-1, 3) if n else np.zeros((0, 3))
                images.append({"pose": pose, "xy": arr[:, :2], "pids": arr[:, 2].astype(np.int64)})
                pose = None
    points = []
    with open(os.path.join(folder, "points3D.txt")) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            track = np.array(parts[8:], dtype=np.int64).reshape(-1, 2) if len(parts) > 8 else np.zeros((0, 2), dtype=np.int64)
            points.append({"id": int(parts[0]), "xyz": np.array(parts[1:4], dtype=np.float64),
                           "error": float(parts[7]), "track": track})
    return cameras, images, points


def _make_synthetic_model(folder, n_good=30, n_weak=3, weak_points=20, good_points=120, seed=42):
    rng = np.random.default_rng(seed)
    model = "SIMPLE_RADIAL"
    width, height = 1920, 1080
    params = [1200.0, 960.0, 540.0, -0.01]
    camera = (model, width, height, params)

    # punkty 3D przed kamerami
    n_all_pts = 300
    pts_xyz = np.column_stack([
        rng.uniform(-2, 2, n_all_pts),
        rng.uniform(-1, 1, n_all_pts),
        rng.uniform(4, 8, n_all_pts),
    ])

    images = []
    # kamery patrzą w +Z, lekki ruch
    for i in range(n_good + n_weak):
        angle = (i - (n_good + n_weak) / 2) * 0.002
        # obrót wokół Y (mały) i przesunięcie X
        qw = np.cos(angle / 2)
        qx, qy, qz = 0.0, np.sin(angle / 2), 0.0
        R = _qvec_to_matrix(qw, qx, qy, qz)
        t = np.array([i * 0.01, 0.0, 0.0])
        is_weak = i >= n_good
        n_obs = weak_points if is_weak else good_points
        # wybierz punkty widoczne
        # rzut wszystkich, wybierz te w kadrze
        u, v, valid = _project(model, params, R, t, pts_xyz)
        inside = valid & (u >= 10) & (u < width - 10) & (v >= 10) & (v < height - 10)
        candidates = np.nonzero(inside)[0]
        rng.shuffle(candidates)
        chosen = candidates[:n_obs]
        xys = []
        for pi in chosen:
            xys.append((float(u[pi]), float(v[pi]), int(pi + 1)))  # point id = index+1
        images.append({"id": i + 1, "q": [qw, qx, qy, qz], "t": t.tolist(), "name": "frame_%04d.png" % (i + 1), "xys": xys, "R": R})

    # dodaj złe obserwacje (duży błąd reprojekcji) do dobrych klatek
    # przez przesunięcie współrzędnych 2D obserwacji
    for i in range(n_good):
        xys = images[i]["xys"]
        n_bad = max(5, len(xys) // 10)
        for j in range(n_bad):
            x, y, pid = xys[j]
            xys[j] = (x + 20.0, y + 20.0, pid)  # błąd 28 px

    # dla słabych klatek daj kilka bardzo złych obserwacji, żeby testować oszczędzanie
    for i in range(n_good, n_good + n_weak):
        xys = images[i]["xys"]
        # większość zrób bardzo złymi, ale część zostaw jako dobre (do oddania od najmniejszego błędu)
        for j in range(len(xys)):
            x, y, pid = xys[j]
            if j < 15:
                xys[j] = (x + 50.0, y + 0.0, pid)  # bardzo złe
            elif j < 18:
                xys[j] = (x + 3.0, y + 0.0, pid)   # ponad próg, ale małe (do ratowania)
            # reszta (2) zostaje dobra

    # zbuduj points3D tracki z images
    tracks = {pid + 1: [] for pid in range(n_all_pts)}
    for im in images:
        for pt2d_idx, (x, y, pid) in enumerate(im["xys"]):
            if pid >= 0:
                tracks[pid].append((im["id"], pt2d_idx))

    points = []
    for pid in range(1, n_all_pts + 1):
        tr = tracks[pid]
        if len(tr) == 0:
            continue
        points.append({"id": pid, "xyz": pts_xyz[pid - 1].tolist(), "rgb": [100, 150, 200], "error": 1.0, "track": tr})

    _write_model(folder, camera, images, points)
    return {"n_good": n_good, "n_weak": n_weak, "weak_points": weak_points}


GOLDEN_B64 = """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"""


class ObservationFilterTests(unittest.TestCase):
    def test_golden_output_identical(self):
        import base64, gzip, pickle
        golden = pickle.loads(gzip.decompress(base64.b64decode(GOLDEN_B64)))
        tmp = tempfile.mkdtemp(prefix="obsf_")
        src = os.path.join(tmp, "src")
        dst = os.path.join(tmp, "dst")
        try:
            _make_synthetic_model(src, n_good=10, n_weak=2, weak_points=20, good_points=80, seed=42)
            res = observation_filter.filter_text_model(src, dst, max_error=2.0, min_points=50, min_track=3)
            for k in ("mean_error", "share_kept", "min_points_per_frame", "saved_frames"):
                self.assertEqual(res[k], golden["result"][k], k)
            for name in ["cameras.txt", "images.txt", "points3D.txt"]:
                with open(os.path.join(dst, name)) as fh:
                    got = fh.read()
                self.assertEqual(got, golden[name], name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_basic_filter_saves_weak_frames(self):
        tmp = tempfile.mkdtemp(prefix="obsf_")
        src = os.path.join(tmp, "src")
        dst = os.path.join(tmp, "dst")
        try:
            info = _make_synthetic_model(src, n_good=30, n_weak=3, weak_points=20, good_points=120)
            res = observation_filter.filter_text_model(src, dst, max_error=2.0, min_points=100, min_track=3)

            _, imgs_src, pts_src = _read_model_simple(src)
            _, imgs_dst, pts_dst = _read_model_simple(dst)

            self.assertEqual(len(imgs_dst), 33)
            self.assertGreater(len(pts_dst), 0)

            # średni błąd spada
            src_errs = []
            for im in imgs_src:
                # policz błąd z grubsza nie mamy tu; użyjemy wyniku
                pass
            # wynik mówi średni błąd zachowanych
            self.assertLess(res["mean_error"], 2.0)
            self.assertGreater(res["share_kept"], 0.5)
            self.assertLess(res["share_kept"], 1.0)

            # słabe klatki trzymają próg (mniej niż min_points, więc próg = połowa wejścia)
            # ostatnie 3 to słabe
            for im in imgs_dst[-3:]:
                n_keep = int(np.count_nonzero(im["pids"] >= 0))
                # miały 20 punktów -> próg 10
                self.assertGreaterEqual(n_keep, 10)

            # dobre klatki straciły złe obserwacje, ale zostały >= min_points
            for im in imgs_dst[:30]:
                n_keep = int(np.count_nonzero(im["pids"] >= 0))
                self.assertGreaterEqual(n_keep, 100)

            # są klatki oszczędzone (słabe miały połowę złych)
            self.assertGreaterEqual(res["saved_frames"], 1)

            # min_points_per_frame sensowne
            self.assertGreaterEqual(res["min_points_per_frame"], 10)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_consistency_images_points_tracks(self):
        tmp = tempfile.mkdtemp(prefix="obsf_")
        src = os.path.join(tmp, "src")
        dst = os.path.join(tmp, "dst")
        try:
            _make_synthetic_model(src, n_good=10, n_weak=2, weak_points=20, good_points=80)
            observation_filter.filter_text_model(src, dst, max_error=2.0, min_points=50, min_track=3)
            _, images, points = _read_model_simple(dst)

            # mapa obraz -> zestaw (point2d_idx, point3d_id)
            obs_from_images = {}  # point3d_id -> list of (image_id, point2d_idx)
            for im in images:
                image_id = int(im["pose"][0])
                for pt2d_idx, pid in enumerate(im["pids"]):
                    if pid >= 0:
                        obs_from_images.setdefault(int(pid), []).append((image_id, pt2d_idx))

            obs_from_points = {}
            for p in points:
                pid = p["id"]
                obs_from_points[pid] = [(int(a), int(b)) for a, b in p["track"]]

            # te same klucze
            self.assertEqual(set(obs_from_images.keys()), set(obs_from_points.keys()))
            # te same obserwacje
            for pid in obs_from_images:
                self.assertEqual(sorted(obs_from_images[pid]), sorted(obs_from_points[pid]),
                                 "niespójny track dla punktu %s" % pid)

            # błąd punktu przeliczony (nie ujemny, skończony)
            for p in points:
                self.assertTrue(np.isfinite(p["error"]))
                self.assertGreaterEqual(p["error"], 0.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_second_pass_stable(self):
        tmp = tempfile.mkdtemp(prefix="obsf_")
        src = os.path.join(tmp, "src")
        dst1 = os.path.join(tmp, "dst1")
        dst2 = os.path.join(tmp, "dst2")
        try:
            _make_synthetic_model(src, n_good=15, n_weak=3, weak_points=20, good_points=80)
            res1 = observation_filter.filter_text_model(src, dst1, max_error=2.0, min_points=50, min_track=3)
            res2 = observation_filter.filter_text_model(dst1, dst2, max_error=2.0, min_points=50, min_track=3)

            _, imgs1, pts1 = _read_model_simple(dst1)
            _, imgs2, pts2 = _read_model_simple(dst2)

            # ten sam zestaw punktów i obserwacji
            self.assertEqual([p["id"] for p in pts1], [p["id"] for p in pts2])
            for a, b in zip(imgs1, imgs2):
                self.assertTrue(np.array_equal(a["pids"], b["pids"]))

            # model identyczny (statystyki liczone względem wejścia mogą się różnić)
            self.assertAlmostEqual(res1["mean_error"], res2["mean_error"], places=10)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_weak_frame_track1_gets_second_observation(self):
        # słaba klatka: wszystkie jej punkty są "oszczędzone" progiem klatki,
        # a ich inne obserwacje są powyżej progu błędu -> bez poprawki tor=1.
        tmp = tempfile.mkdtemp(prefix="obsf_")
        src = os.path.join(tmp, "src")
        dst = os.path.join(tmp, "dst")
        try:
            model = "SIMPLE_PINHOLE"
            params = [1000.0, 640.0, 360.0]
            camera = (model, 1280, 720, params)
            # 4 dobre klatki + 1 słaba
            rng = np.random.default_rng(7)
            n_good = 4
            # wspólne punkty 3D widoczne wszędzie
            shared_xyz = np.column_stack([
                rng.uniform(-0.5, 0.5, 30),
                rng.uniform(-0.3, 0.3, 30),
                np.full(30, 5.0),
            ])
            # dodatkowe punkty tylko dla dobrych klatek (żeby dobre miały >= min_points)
            extra_xyz = np.column_stack([
                rng.uniform(-0.5, 0.5, 120),
                rng.uniform(-0.3, 0.3, 120),
                np.full(120, 5.0),
            ])
            all_xyz = np.vstack([shared_xyz, extra_xyz])
            images = []
            for i in range(n_good + 1):
                q = [1.0, 0.0, 0.0, 0.0]
                t = [i * 0.01, 0.0, 0.0]
                R = _qvec_to_matrix(*q)
                if i < n_good:
                    # dobre klatki: widzą extra + shared
                    xyz = all_xyz
                    u, v, valid = _project(model, params, R, np.array(t), xyz)
                    xys = []
                    for pi in range(len(xyz)):
                        if not valid[pi]:
                            continue
                        uu, vv = float(u[pi]), float(v[pi])
                        pid = pi + 1
                        # obserwacje shared są ZŁE w dobrych klatkach (powyżej progu)
                        if pi < len(shared_xyz):
                            uu += 50.0
                        xys.append((uu, vv, pid))
                else:
                    # słaba klatka: widzi tylko shared (mało punktów < min_points)
                    xyz = shared_xyz
                    u, v, valid = _project(model, params, R, np.array(t), xyz)
                    xys = []
                    for pi in range(len(xyz)):
                        if not valid[pi]:
                            continue
                        xys.append((float(u[pi]), float(v[pi]), pi + 1))
                images.append({"id": i + 1, "q": q, "t": t, "name": "im_%d.jpg" % (i + 1), "xys": xys})

            # tracki
            tracks = {pid + 1: [] for pid in range(len(all_xyz))}
            for im in images:
                for pt2d_idx, (_x, _y, pid) in enumerate(im["xys"]):
                    tracks[pid].append((im["id"], pt2d_idx))
            points = []
            for pid in range(1, len(all_xyz) + 1):
                tr = tracks[pid]
                if not tr:
                    continue
                points.append({"id": pid, "xyz": all_xyz[pid - 1].tolist(), "rgb": [0, 0, 0], "error": 1.0, "track": tr})

            _write_model(src, camera, images, points)
            res = observation_filter.filter_text_model(src, dst, max_error=2.0, min_points=50, min_track=3)
            _, imgs, pts = _read_model_simple(dst)

            # żaden punkt nie ma toru < 2
            for p in pts:
                self.assertGreaterEqual(len(p["track"]), 2, "punkt %s ma tor %s" % (p["id"], len(p["track"])))
            # słaba klatka (ostatnia) ma dotrzymany próg (30 punktów na wejściu < 50 => próg 30)
            n_keep_weak = int(np.count_nonzero(imgs[-1]["pids"] >= 0))
            self.assertGreaterEqual(n_keep_weak, 30)
            # spójność images <-> points3D
            obs_from_images = {}
            for im in imgs:
                image_id = int(im["pose"][0])
                for pt2d_idx, pid in enumerate(im["pids"]):
                    if pid >= 0:
                        obs_from_images.setdefault(int(pid), []).append((image_id, pt2d_idx))
            obs_from_points = {p["id"]: [(int(a), int(b)) for a, b in p["track"]] for p in pts}
            self.assertEqual(set(obs_from_images.keys()), set(obs_from_points.keys()))
            for pid in obs_from_images:
                self.assertEqual(sorted(obs_from_images[pid]), sorted(obs_from_points[pid]))
            # min_points_per_frame respektuje próg słabej klatki
            self.assertGreaterEqual(res["min_points_per_frame"], 30)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_random_models_invariants(self):
        # kilka ziaren: min tor >= 2, progi klatek, spójność, drugi przebieg ostrzejszy
        for seed in (1, 2, 3, 5, 13):
            tmp = tempfile.mkdtemp(prefix="obsf_")
            src = os.path.join(tmp, "src")
            dst = os.path.join(tmp, "dst")
            dst2 = os.path.join(tmp, "dst2")
            try:
                _make_synthetic_model(src, n_good=12, n_weak=4, weak_points=15, good_points=70, seed=seed)
                res = observation_filter.filter_text_model(src, dst, max_error=2.0, min_points=40, min_track=3)
                _, imgs_src, _ = _read_model_simple(src)
                _, imgs, pts = _read_model_simple(dst)

                # min tor >= 2 bez wyjątków
                for p in pts:
                    self.assertGreaterEqual(len(p["track"]), 2, "seed=%s pid=%s tor=%s" % (seed, p["id"], len(p["track"])))

                # progi klatek (dotrzymane gdy możliwe; tor>=2 jest niezmiennikiem twardym)
                for im_s, im_d in zip(imgs_src, imgs):
                    n_src = int(np.count_nonzero(im_s["pids"] >= 0))
                    n_dst = int(np.count_nonzero(im_d["pids"] >= 0))
                    threshold = n_src if n_src < 40 else 40
                    if n_dst < threshold:
                        # dopuszczalne tylko gdy nie da się dobić bez tworzenia toru 1:
                        # każda odrzucona obserwacja należy do punktu o torze 0 w wyniku.
                        kept_pids = set(int(x) for x in im_d["pids"] if x >= 0)
                        src_pids = [int(x) for x in im_s["pids"] if x >= 0]
                        dst_point_ids = {p["id"] for p in pts}
                        for pid in src_pids:
                            if pid not in kept_pids:
                                self.assertNotIn(pid, dst_point_ids,
                                                 "seed=%s img=%s pid=%s dałoby się uratować próg" % (seed, im_s["pose"][0], pid))

                # spójność
                obs_from_images = {}
                for im in imgs:
                    image_id = int(im["pose"][0])
                    for pt2d_idx, pid in enumerate(im["pids"]):
                        if pid >= 0:
                            obs_from_images.setdefault(int(pid), []).append((image_id, pt2d_idx))
                obs_from_points = {p["id"]: [(int(a), int(b)) for a, b in p["track"]] for p in pts}
                self.assertEqual(set(obs_from_images.keys()), set(obs_from_points.keys()), "seed=%s" % seed)
                for pid in obs_from_images:
                    self.assertEqual(sorted(obs_from_images[pid]), sorted(obs_from_points[pid]), "seed=%s pid=%s" % (seed, pid))

                # drugi przebieg z ostrzejszym progiem na wyniku pierwszego
                res2 = observation_filter.filter_text_model(dst, dst2, max_error=1.0, min_points=40, min_track=3)
                _, imgs2, pts2 = _read_model_simple(dst2)
                for p in pts2:
                    self.assertGreaterEqual(len(p["track"]), 2, "seed=%s pass2 pid=%s" % (seed, p["id"]))
                # spójność po 2. przebiegu
                obs2i = {}
                for im in imgs2:
                    image_id = int(im["pose"][0])
                    for pt2d_idx, pid in enumerate(im["pids"]):
                        if pid >= 0:
                            obs2i.setdefault(int(pid), []).append((image_id, pt2d_idx))
                obs2p = {p["id"]: [(int(a), int(b)) for a, b in p["track"]] for p in pts2}
                self.assertEqual(set(obs2i.keys()), set(obs2p.keys()), "seed=%s pass2" % seed)
                for pid in obs2i:
                    self.assertEqual(sorted(obs2i[pid]), sorted(obs2p[pid]), "seed=%s pass2 pid=%s" % (seed, pid))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

    def test_camera_models_and_invalid(self):
        tmp = tempfile.mkdtemp(prefix="obsf_")
        try:
            for model, params in [
                ("SIMPLE_PINHOLE", [1200.0, 960.0, 540.0]),
                ("PINHOLE", [1200.0, 1180.0, 960.0, 540.0]),
                ("RADIAL", [1200.0, 960.0, 540.0, -0.01, 0.001]),
            ]:
                src = os.path.join(tmp, "src_" + model)
                dst = os.path.join(tmp, "dst_" + model)
                _write_model(src, (model, 1920, 1080, params), [], [])
                # pusty model
                res = observation_filter.filter_text_model(src, dst, max_error=2.0)
                self.assertEqual(res["min_points_per_frame"], 0)

            # nieobsługiwany model
            src = os.path.join(tmp, "src_bad")
            dst = os.path.join(tmp, "dst_bad")
            os.makedirs(src, exist_ok=True)
            with open(os.path.join(src, "cameras.txt"), "w") as fh:
                fh.write("# Camera list with one line of data per camera:\n")
                fh.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
                fh.write("# Number of cameras: 1\n")
                fh.write("1 OPENCV 1920 1080 1200 1200 960 540 0 0 0 0\n")
            with open(os.path.join(src, "images.txt"), "w") as fh:
                fh.write("# Image list with two lines of data per image:\n")
                fh.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
                fh.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
                fh.write("# Number of images: 0, mean observations per image: 0\n")
            with open(os.path.join(src, "points3D.txt"), "w") as fh:
                fh.write("# 3D point list with one line of data per point:\n")
                fh.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
                fh.write("# Number of points: 0, mean track length: 0\n")
            with self.assertRaises(ValueError):
                observation_filter.filter_text_model(src, dst, max_error=2.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_binary_output_is_the_same_model(self):
        tmp = tempfile.mkdtemp(prefix="obsf_bin_")
        src, txt, binary = (os.path.join(tmp, n) for n in ("src", "txt", "bin"))
        try:
            _make_synthetic_model(src, n_good=10, n_weak=2, weak_points=20, good_points=80, seed=42)
            kwargs = {"max_error": 0.5, "min_points": 50, "min_track": 3}
            first = observation_filter.filter_text_model(src, txt, **kwargs)
            second = observation_filter.filter_text_model(src, binary, binary=True, **kwargs)
            self.assertEqual(first, second)
            self.assertEqual(sorted(os.listdir(binary)), ["cameras.bin", "images.bin", "points3D.bin"])
            a, b = ([parse(os.path.join(folder, name + ".txt")) for parse, name in (
                (observation_filter._parse_cameras, "cameras"), (observation_filter._parse_images, "images"),
                (observation_filter._parse_points, "points3D"))] for folder in (txt, binary))
            self.assertEqual(a[0].keys(), b[0].keys())
            for x, y in zip(a[1] + a[2], b[1] + b[2], strict=True):
                self.assertEqual(x.keys(), y.keys())
                for key in x:
                    np.testing.assert_array_equal(np.asarray(x[key]), np.asarray(y[key]), err_msg=key)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_stop_interrupts_every_stage(self):
        """Esc: filtr kończy się przy najbliższym sprawdzeniu, na każdym etapie, także przy zapisie."""
        tmp = tempfile.mkdtemp(prefix="obsf_stop_")
        src = os.path.join(tmp, "src")
        dst = os.path.join(tmp, "dst")
        calls = [0]

        def stop_after(limit):
            calls[0] = 0

            def stop():
                calls[0] += 1
                return calls[0] > limit
            return stop
        try:
            _make_synthetic_model(src, n_good=10, n_weak=2, weak_points=20, good_points=80, seed=42)
            kwargs = {"max_error": 2.0, "min_points": 50, "min_track": 3}
            observation_filter.filter_text_model(src, dst, cancelled=stop_after(10 ** 9), **kwargs)
            total = calls[0]
            self.assertGreater(total, 100)
            for limit in (0, total // 4, total // 2, 3 * total // 4, total - 1):
                with self.assertRaises(RuntimeError):
                    observation_filter.filter_text_model(src, dst, cancelled=stop_after(limit), **kwargs)
                self.assertEqual(calls[0], limit + 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_large_model_speed(self):
        tmp = tempfile.mkdtemp(prefix="obsf_")
        src = os.path.join(tmp, "src")
        dst = os.path.join(tmp, "dst")
        try:
            # model testowy (mniejszy, żeby cały plik <8s; proporcja 500x3000 mierzona osobno)
            rng = np.random.default_rng(0)
            model = "SIMPLE_RADIAL"
            width, height = 1920, 1080
            params = [1200.0, 960.0, 540.0, -0.01]
            camera = (model, width, height, params)
            n_frames = 200
            n_obs = 1500
            n_pts = 30000
            pts_xyz = np.column_stack([rng.uniform(-2, 2, n_pts), rng.uniform(-1, 1, n_pts), rng.uniform(4, 8, n_pts)])

            os.makedirs(src, exist_ok=True)
            with open(os.path.join(src, "cameras.txt"), "w") as fh:
                fh.write("# Camera list with one line of data per camera:\n")
                fh.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
                fh.write("# Number of cameras: 1\n")
                fh.write("1 %s %d %d %s\n" % (model, width, height, " ".join(str(x) for x in params)))

            # images
            all_tracks = {pid + 1: [] for pid in range(n_pts)}
            with open(os.path.join(src, "images.txt"), "w") as fh:
                fh.write("# Image list with two lines of data per image:\n")
                fh.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
                fh.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
                fh.write("# Number of images: %d, mean observations per image: %d\n" % (n_frames, n_obs))
                for i in range(n_frames):
                    qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
                    t = [i * 0.001, 0.0, 0.0]
                    R = _qvec_to_matrix(qw, qx, qy, qz)
                    chosen = rng.choice(n_pts, size=n_obs, replace=False)
                    u, v, valid = _project(model, params, R, t, pts_xyz[chosen])
                    u = np.where(valid, u, 100.0)
                    v = np.where(valid, v, 100.0)
                    bad = (np.arange(n_obs) % 20 == 0)
                    u = np.where(bad, u + 30.0, u)
                    fh.write("%d 1 0 0 0 %.9g 0 0 1 f_%04d.png\n" % (i + 1, t[0], i + 1))
                    pids = (chosen + 1).astype(np.int64)
                    # zapis hurtowy
                    flat = np.empty(n_obs * 3, dtype=object)
                    flat[0::3] = np.round(u, 3)
                    flat[1::3] = np.round(v, 3)
                    flat[2::3] = pids
                    fh.write(" ".join(flat.astype(str)) + "\n")
                    for pt2d_idx, pid in enumerate(pids):
                        all_tracks[int(pid)].append((i + 1, pt2d_idx))

            # points
            with open(os.path.join(src, "points3D.txt"), "w") as fh:
                fh.write("# 3D point list with one line of data per point:\n")
                fh.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
                # count
                used = [pid for pid in range(1, n_pts + 1) if all_tracks[pid]]
                fh.write("# Number of points: %d, mean track length: 0\n" % len(used))
                for pid in used:
                    xyz = pts_xyz[pid - 1]
                    tr = all_tracks[pid]
                    parts = [str(pid), str(xyz[0]), str(xyz[1]), str(xyz[2]), "1", "2", "3", "1.0"]
                    for (img_id, pt2d) in tr:
                        parts.append(str(img_id)); parts.append(str(pt2d))
                    fh.write(" ".join(parts) + "\n")

            t0 = time.process_time()
            res = observation_filter.filter_text_model(src, dst, max_error=2.0, min_points=100, min_track=3)
            dt = time.process_time() - t0
            self.assertGreater(res["share_kept"], 0.8)
            self.assertLess(dt, 4.0)
            print("LARGE_MODEL_TIME %.2fs" % dt)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
