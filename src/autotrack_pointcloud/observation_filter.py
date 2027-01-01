# SPDX-License-Identifier: GPL-3.0-or-later
"""Filtr obserwacji modelu COLMAP (tekst lub binarny), oszczędzający słabe klatki (bez bpy)."""

import importlib.util
import os
import shutil

import numpy as np

try:
    from . import model_binary
except ImportError:
    _mb_spec = importlib.util.spec_from_file_location(
        "autotrack_model_binary", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_binary.py"))
    model_binary = importlib.util.module_from_spec(_mb_spec)
    _mb_spec.loader.exec_module(model_binary)

_SUPPORTED = {"SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL"}


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise RuntimeError("przerwano filtr obserwacji")


def _qvec_to_matrix(qw, qx, qy, qz):
    # world -> camera (COLMAP), wzór na składowych, bez @
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def _binary_fallback(path):
    if not os.path.exists(path) and path.endswith(".txt"):
        binary = path[:-4] + ".bin"
        if os.path.exists(binary):
            return binary
    return None


def _parse_cameras(path, cancelled=None):
    binary = _binary_fallback(path)
    if binary is not None:
        cameras = model_binary.read_cameras_bin(binary)
        for model, _w, _h, _params in cameras.values():
            if model not in _SUPPORTED:
                raise ValueError("nieobsługiwany model kamery: %s" % model)
        return cameras
    cameras = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            _check_cancelled(cancelled)
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            model = p[1]
            if model not in _SUPPORTED:
                raise ValueError("nieobsługiwany model kamery: %s" % model)
            cameras[int(p[0])] = (model, int(p[2]), int(p[3]), [float(x) for x in p[4:]])
    return cameras


def _parse_images(path, cancelled=None):
    binary = _binary_fallback(path)
    if binary is not None:
        return model_binary.read_images_bin(binary)
    images = []
    with open(path, "r", encoding="utf-8") as fh:
        pose = None
        for line in fh:
            _check_cancelled(cancelled)
            if line.startswith("#"):
                continue
            if pose is None:
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) < 10:
                    continue
                image_id = int(parts[0])
                q = [float(x) for x in parts[1:5]]
                t = [float(x) for x in parts[5:8]]
                cam_id = int(parts[8])
                name = " ".join(parts[9:])
                pose = (image_id, q, t, cam_id, name)
            else:
                arr = np.fromstring(line, sep=" ", dtype=np.float64)
                n = (len(arr) // 3) * 3
                arr = arr[:n].reshape(-1, 3) if n else np.zeros((0, 3), dtype=np.float64)
                xy = arr[:, :2]
                pids = arr[:, 2].astype(np.int64)
                image_id, q, t, cam_id, name = pose
                images.append({
                    "image_id": image_id,
                    "q": q, "t": t,
                    "camera_id": cam_id,
                    "name": name,
                    "xy": xy,
                    "point_ids": pids,
                })
                pose = None
    return images


def _parse_points(path, cancelled=None):
    binary = _binary_fallback(path)
    if binary is not None:
        return model_binary.read_points_bin(binary)
    points = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            _check_cancelled(cancelled)
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split(None, 8)
            if len(parts) < 8:
                continue
            pid = int(parts[0])
            xyz = [float(parts[1]), float(parts[2]), float(parts[3])]
            rgb = [int(parts[4]), int(parts[5]), int(parts[6])]
            err = float(parts[7])
            if len(parts) > 8:
                tr = np.fromstring(parts[8], sep=" ", dtype=np.int64)
                m = (len(tr) // 2) * 2
                track = tr[:m].reshape(-1, 2) if m else np.zeros((0, 2), dtype=np.int64)
            else:
                track = np.zeros((0, 2), dtype=np.int64)
            points.append({
                "point_id": pid,
                "xyz": xyz,
                "rgb": rgb,
                "error": err,
                "track": track,
            })
    return points


def _project(model, params, R, t, xyz):
    """Rzut punktów świata do obrazu. Zwraca (u, v, valid). Bez @/np.dot."""
    x = xyz[:, 0] - t[0]
    y = xyz[:, 1] - t[1]
    z = xyz[:, 2] - t[2]
    # Xc = R * (Xw - t_colmap?) COLMAP stores t such that Xc = R*Xw + t
    # but read_model gives t as the vector from images.txt directly.
    # In COLMAP: X_cam = R * X_world + t.
    # So use world coords directly:
    Xw = xyz[:, 0]
    Yw = xyz[:, 1]
    Zw = xyz[:, 2]
    Xc = R[0, 0] * Xw + R[0, 1] * Yw + R[0, 2] * Zw + t[0]
    Yc = R[1, 0] * Xw + R[1, 1] * Yw + R[1, 2] * Zw + t[1]
    Zc = R[2, 0] * Xw + R[2, 1] * Yw + R[2, 2] * Zw + t[2]
    valid = Zc > 1e-12

    # unikaj dzielenia przez 0
    zsafe = np.where(valid, Zc, 1.0)
    xn = Xc / zsafe
    yn = Yc / zsafe

    if model == "SIMPLE_PINHOLE":
        f, cx, cy = params[0], params[1], params[2]
        u = f * xn + cx
        v = f * yn + cy
    elif model == "PINHOLE":
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        u = fx * xn + cx
        v = fy * yn + cy
    elif model == "SIMPLE_RADIAL":
        f, cx, cy, k = params[0], params[1], params[2], params[3]
        r2 = xn * xn + yn * yn
        d = 1.0 + k * r2
        u = f * d * xn + cx
        v = f * d * yn + cy
    elif model == "RADIAL":
        f, cx, cy, k1, k2 = params[0], params[1], params[2], params[3], params[4]
        r2 = xn * xn + yn * yn
        d = 1.0 + k1 * r2 + k2 * r2 * r2
        u = f * d * xn + cx
        v = f * d * yn + cy
    else:
        raise ValueError("nieobsługiwany model kamery: %s" % model)
    return u, v, valid


def _frame_threshold(n_obs, min_points):
    # klatka nie może zejść poniżej min(min_points, połowa punktów na wejściu,
    # gdy miała ich mniej niż min_points).
    # Słabe klatki (< min_points): próg = liczba punktów na wejściu (nic nie usuwamy),
    # co spełnia warunek połowy i daje stabilny drugi przebieg.
    if n_obs < min_points:
        return int(n_obs)
    return int(min_points)


def filter_text_model(src, dst, max_error, min_points=100, min_track=3, cancelled=None, binary=False):
    """Filtruje obserwacje modelu COLMAP (tekst) i zapisuje do dst."""
    if os.path.abspath(src) != os.path.abspath(dst):
        if os.path.exists(dst):
            shutil.rmtree(dst)
        os.makedirs(dst, exist_ok=True)

    cameras = _parse_cameras(os.path.join(src, "cameras.txt"), cancelled)
    images = _parse_images(os.path.join(src, "images.txt"), cancelled)
    points = _parse_points(os.path.join(src, "points3D.txt"), cancelled)

    # indeks punktu po id
    pid_to_index = {p["point_id"]: i for i, p in enumerate(points)}
    n_points = len(points)
    max_pid = max(pid_to_index.keys()) if pid_to_index else -1
    pid_lookup = np.full(max_pid + 1, -1, dtype=np.int64)
    for pid, idx in pid_to_index.items():
        if 0 <= pid <= max_pid:
            pid_lookup[pid] = idx

    # liczba obserwacji na wejściu na klatkę (tylko ważne point3d_id)
    frame_obs_count = []
    for img in images:
        _check_cancelled(cancelled)
        frame_obs_count.append(int(np.count_nonzero(img["point_ids"] >= 0)))
    frame_obs_count = np.array(frame_obs_count, dtype=np.int32)

    thresholds = np.array([_frame_threshold(int(n), min_points) for n in frame_obs_count], dtype=np.int32)

    # dla każdej obserwacji (obraz, lokalny indeks punktu 2D) liczymy błąd
    # przechowujemy per-obraz: maska keep i błędy
    per_image_keep = []
    per_image_err = []
    per_image_pidindex = []  # indeks w tablicy points, -1 gdy brak

    # przygotuj xyz punktów jako tablica
    if n_points:
        xyz_all = np.array([p["xyz"] for p in points], dtype=np.float64)
    else:
        xyz_all = np.zeros((0, 3), dtype=np.float64)

    for img in images:
        _check_cancelled(cancelled)
        pids = img["point_ids"]
        xy = img["xy"]
        m = len(pids)
        keep = np.zeros(m, dtype=bool)
        errs = np.full(m, np.inf, dtype=np.float64)
        pidx = np.full(m, -1, dtype=np.int64)

        valid = pids >= 0
        if np.any(valid):
            # mapuj id -> indeks (wektorowo)
            valid_idx = np.nonzero(valid)[0]
            valid_pids = pids[valid_idx]
            valid_pindex = np.full(len(valid_pids), -1, dtype=np.int64)
            in_range = (valid_pids >= 0) & (valid_pids <= max_pid)
            if np.any(in_range):
                valid_pindex[in_range] = pid_lookup[valid_pids[in_range]]
            ok = valid_pindex >= 0
            valid_idx = valid_idx[ok]
            valid_pindex = valid_pindex[ok]
            if len(valid_idx):
                cam = cameras.get(img["camera_id"])
                if cam is None:
                    raise ValueError("brak kamery dla obrazu: %s" % img["image_id"])
                model, _w, _h, params = cam
                if model not in _SUPPORTED:
                    raise ValueError("nieobsługiwany model kamery: %s" % model)
                R = _qvec_to_matrix(img["q"][0], img["q"][1], img["q"][2], img["q"][3])
                t = np.array(img["t"], dtype=np.float64)
                pts = xyz_all[valid_pindex]
                u, v, infront = _project(model, params, R, t, pts)
                dx = u - xy[valid_idx, 0]
                dy = v - xy[valid_idx, 1]
                e = np.sqrt(dx * dx + dy * dy)
                e = np.where(infront, e, np.inf)
                errs[valid_idx] = e
                pidx[valid_idx] = valid_pindex
                # wstępnie: zachowaj te w progu błędu
                keep[valid_idx] = e <= float(max_error)

        per_image_keep.append(keep)
        per_image_err.append(errs)
        per_image_pidindex.append(pidx)

    # Reguła 1: klatka nie może zejść poniżej progu — oddaj obserwacje o najmniejszym błędzie.
    saved_frames = 0
    for i, img in enumerate(images):
        _check_cancelled(cancelled)
        keep = per_image_keep[i]
        errs = per_image_err[i]
        pidx = per_image_pidindex[i]
        valid_obs = pidx >= 0
        n_valid = int(np.count_nonzero(valid_obs))
        if n_valid == 0:
            continue
        threshold = int(thresholds[i])
        n_keep = int(np.count_nonzero(keep & valid_obs))
        if n_keep < threshold:
            # oddaj od najmniejszego błędu (spośród odrzuconych, ale realnych obserwacji)
            dropped = np.nonzero(valid_obs & (~keep))[0]
            if len(dropped):
                order = dropped[np.argsort(errs[dropped], kind="mergesort")]
                need = min(threshold - n_keep, len(order))
                keep[order[:need]] = True
                if need > 0:
                    saved_frames += 1
        per_image_keep[i] = keep

    def _recompute_track_len():
        tl = np.zeros(n_points, dtype=np.int32)
        for ii in range(len(images)):
            _check_cancelled(cancelled)
            k = per_image_keep[ii]; px = per_image_pidindex[ii]
            sel = k & (px >= 0)
            if np.any(sel):
                np.add.at(tl, px[sel], 1)
        return tl

    def _frame_keep_count(ii):
        k = per_image_keep[ii]; px = per_image_pidindex[ii]
        return int(np.count_nonzero(k & (px >= 0)))

    # Reguła 2: punkt z torem krótszym niż min_track wypada w całości,
    # CHYBA że klatka spadłaby przez to poniżej swojego progu.
    track_len = _recompute_track_len()

    short_points = np.nonzero((track_len > 0) & (track_len < int(min_track)))[0]
    if len(short_points):
        short_set = set(short_points.tolist())
        obs_by_point = {int(pi): [] for pi in short_points}
        for i in range(len(images)):
            _check_cancelled(cancelled)
            keep = per_image_keep[i]; pidx = per_image_pidindex[i]
            sel = keep & (pidx >= 0)
            if not np.any(sel):
                continue
            idxs = np.nonzero(sel)[0]
            for j in idxs:
                pi = int(pidx[j])
                if pi in short_set:
                    obs_by_point[pi].append((i, int(j)))
        for pi in short_points.tolist():
            obs = obs_by_point.get(int(pi))
            if not obs:
                continue
            can_drop = True
            for (i, j) in obs:
                keep = per_image_keep[i]; pidx = per_image_pidindex[i]
                n_keep = int(np.count_nonzero(keep & (pidx >= 0)))
                if n_keep - 1 < int(thresholds[i]):
                    can_drop = False
                    break
            if can_drop:
                for (i, j) in obs:
                    per_image_keep[i][j] = False

    # Niezmiennik twardy: każdy zachowany punkt ma tor >= 2 (w różnych klatkach).
    # Punkt z torem 1: oddaj mu najlepszą odrzuconą obserwację z innej klatki
    # (najmniejszy błąd, skończony); gdy brak -> usuń punkt.
    track_len = _recompute_track_len()
    ones = np.nonzero(track_len == 1)[0]
    if len(ones):
        ones_set = set(ones.tolist())
        kept_one = {int(pi): None for pi in ones}
        best_drop = {int(pi): (np.inf, -1, -1) for pi in ones}  # (err, img_i, local_j)
        for i in range(len(images)):
            _check_cancelled(cancelled)
            keep = per_image_keep[i]; pidx = per_image_pidindex[i]; errs = per_image_err[i]
            valid_obs = pidx >= 0
            sel_k = keep & valid_obs
            if np.any(sel_k):
                for j in np.nonzero(sel_k)[0]:
                    pi = int(pidx[j])
                    if pi in ones_set:
                        kept_one[pi] = (i, int(j))
            sel_d = (~keep) & valid_obs
            if np.any(sel_d):
                for j in np.nonzero(sel_d)[0]:
                    pi = int(pidx[j])
                    if pi in ones_set:
                        e = float(errs[j])
                        if np.isfinite(e):
                            be = best_drop[pi][0]
                            if e < be:
                                best_drop[pi] = (e, i, int(j))
        for pi in ones.tolist():
            ko = kept_one.get(pi)
            if ko is None:
                continue
            be, bi, bj = best_drop.get(pi, (np.inf, -1, -1))
            if bi >= 0 and bi != ko[0]:
                per_image_keep[bi][bj] = True
            else:
                # brak innej obserwacji -> usuń punkt (może naruszyć próg klatki)
                i, j = ko
                per_image_keep[i][j] = False

    # Ratowanie progów klatek po usunięciach: oddawaj odrzucone obserwacje od
    # najmniejszego błędu, tylko takie, których punkt ma po tym tor >= 2.
    # (punkt z torem 0 dostałby tor 1 -> niedozwolone; z torem 1 -> tor 2, OK;
    #  z torem >=2 -> zostaje >=2).
    track_len = _recompute_track_len()
    # kilka przejść (przywrócenie może zmienić track_len punktów o torze 1)
    for _pass in range(3):
        changed = False
        for i in range(len(images)):
            _check_cancelled(cancelled)
            keep = per_image_keep[i]; pidx = per_image_pidindex[i]; errs = per_image_err[i]
            valid_obs = pidx >= 0
            n_keep = int(np.count_nonzero(keep & valid_obs))
            threshold = int(thresholds[i])
            if n_keep >= threshold:
                continue
            dropped = np.nonzero(valid_obs & (~keep))[0]
            if len(dropped) == 0:
                continue
            order = dropped[np.argsort(errs[dropped], kind="mergesort")]
            for j in order:
                if n_keep >= threshold:
                    break
                pi = int(pidx[j])
                tl = int(track_len[pi])
                if tl >= 2:
                    # bezpieczne: punkt dalej ma tor >=2
                    pass
                elif tl == 1:
                    # stanie się 2 (inna klatka niż ta jedna zachowana) -> OK
                    pass
                else:
                    # tl == 0 -> dałoby tor 1, zakazane
                    continue
                if not np.isfinite(errs[j]):
                    # preferuj skończone, ale jeśli nic innego nie ma, i tak lepsze niż brak progu?
                    # trzymaj się skończonych najpierw; nieskończone na końcu
                    continue
                per_image_keep[i][j] = True
                track_len[pi] = tl + 1
                n_keep += 1
                changed = True
            # jeśli nadal brakuje, dopuść nieskończone błędy (rzadkie), nadal z warunkiem toru
            if n_keep < threshold:
                for j in order:
                    if n_keep >= threshold:
                        break
                    if per_image_keep[i][j]:
                        continue
                    pi = int(pidx[j])
                    tl = int(track_len[pi])
                    if tl < 1:
                        continue
                    per_image_keep[i][j] = True
                    track_len[pi] = tl + 1
                    n_keep += 1
                    changed = True
        if not changed:
            break

    # Ostateczne wymuszenie: żaden punkt o torze < 2 nie zostaje (bez wyjątków).
    # (Jeśli usunięcie znowu zepchnie klatkę poniżej progu, próg i tak nie może
    # być spełniony punktami o torze 1; zostawiamy klatkę jak jest — ale to skrajny przypadek.)
    track_len = _recompute_track_len()
    bad = np.nonzero((track_len > 0) & (track_len < 2))[0]
    if len(bad):
        bad_set = set(bad.tolist())
        for i in range(len(images)):
            _check_cancelled(cancelled)
            keep = per_image_keep[i]; pidx = per_image_pidindex[i]
            sel = keep & (pidx >= 0)
            if not np.any(sel):
                continue
            idxs = np.nonzero(sel)[0]
            for j in idxs:
                if int(pidx[j]) in bad_set:
                    keep[j] = False
        track_len = _recompute_track_len()

    # Wylicz finalne keep i statystyki.
    total_kept_err_sum = 0.0
    total_kept_count = 0
    total_input_count = 0
    min_points_frame = None

    # buduj nowe images.txt dane
    new_images = []
    for i, img in enumerate(images):
        _check_cancelled(cancelled)
        keep = per_image_keep[i]
        pidx = per_image_pidindex[i]
        errs = per_image_err[i]
        valid_obs = pidx >= 0
        n_valid = int(np.count_nonzero(valid_obs))
        n_keep = int(np.count_nonzero(keep & valid_obs))
        total_input_count += n_valid
        total_kept_count += n_keep
        if n_keep > 0:
            total_kept_err_sum += float(np.sum(errs[keep & valid_obs]))
        if min_points_frame is None or n_keep < min_points_frame:
            min_points_frame = n_keep

        new_pids = img["point_ids"].copy()
        # odrzucone obserwacje -> -1
        drop = valid_obs & (~keep)
        new_pids[drop] = -1
        new_images.append((img, new_pids, keep, pidx, errs))

    mean_error = (total_kept_err_sum / total_kept_count) if total_kept_count > 0 else 0.0
    share_kept = (total_kept_count / total_input_count) if total_input_count > 0 else 1.0
    if min_points_frame is None:
        min_points_frame = 0

    # Buduj nowe tracki punktów i filtruj punkty bez toru
    # potrzebujemy mapę (image_id, point2d_idx) -> kept? ale łatwiej zbudować z images
    # Zbuduj track per point z zachowanych obserwacji
    kept_tracks = [[] for _ in range(n_points)]
    # do przeliczenia błędu punktu potrzebujemy błędy obserwacji
    kept_errs_for_point = [[] for _ in range(n_points)]

    image_id_by_index = [img["image_id"] for img in images]
    for i, img in enumerate(images):
        _check_cancelled(cancelled)
        keep = per_image_keep[i]
        pidx = per_image_pidindex[i]
        errs = per_image_err[i]
        kept_idx = np.nonzero(keep & (pidx >= 0))[0]
        image_id = image_id_by_index[i]
        for j in kept_idx:
            pi = int(pidx[j])
            kept_tracks[pi].append((int(image_id), int(j)))
            kept_errs_for_point[pi].append(float(errs[j]))

    new_points = []
    for pi, p in enumerate(points):
        tr = kept_tracks[pi]
        if len(tr) == 0:
            continue
        # przelicz ERROR punktu jako średni błąd obserwacji
        e = float(np.mean(kept_errs_for_point[pi])) if kept_errs_for_point[pi] else float(p["error"])
        new_points.append({
            "point_id": p["point_id"],
            "xyz": p["xyz"],
            "rgb": p["rgb"],
            "error": e,
            "track": tr,
        })

    # Zapisz
    if binary:
        _check_cancelled(cancelled)
        model_binary.write_cameras_bin(os.path.join(dst, "cameras.bin"), cameras)
        _check_cancelled(cancelled)
        model_binary.write_images_bin(os.path.join(dst, "images.bin"),
                                      [dict(img, point_ids=np.asarray(new_pids)) for img, new_pids, *_ in new_images])
        _check_cancelled(cancelled)
        new_points_bin = []
        for p in new_points:
            tr = np.asarray(p["track"], dtype=np.int64).reshape(-1, 2)
            new_points_bin.append({"point_id": p["point_id"], "xyz": p["xyz"], "rgb": p["rgb"],
                                  "error": p["error"], "track": tr})
        model_binary.write_points_bin(os.path.join(dst, "points3D.bin"), new_points_bin)
    else:
        _write_cameras(os.path.join(dst, "cameras.txt"), cameras)
        _write_images(os.path.join(dst, "images.txt"), new_images, cancelled)
        _write_points(os.path.join(dst, "points3D.txt"), new_points, cancelled)

    return {
        "mean_error": mean_error,
        "share_kept": share_kept,
        "min_points_per_frame": int(min_points_frame),
        "saved_frames": int(saved_frames),
    }


def _write_cameras(path, cameras):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Camera list with one line of data per camera:\n")
        fh.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        fh.write("# Number of cameras: %d\n" % len(cameras))
        for cam_id in sorted(cameras.keys()):
            model, width, height, params = cameras[cam_id]
            fh.write("%d %s %d %d %s\n" % (cam_id, model, width, height, " ".join(_fmt(x) for x in params)))


def _write_images(path, new_images, cancelled=None):
    # new_images: (img, new_pids, keep, pidx, errs)
    with open(path, "w", encoding="utf-8", buffering=1024 * 1024) as fh:
        fh.write("# Image list with two lines of data per image:\n")
        fh.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        fh.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        total_obs = 0
        for _img, new_pids, _keep, _pidx, _errs in new_images:
            total_obs += int(np.count_nonzero(new_pids >= 0))
        fh.write("# Number of images: %d, mean observations per image: %s\n" % (
            len(new_images), _fmt(total_obs / max(1, len(new_images)))))
        for img, new_pids, _keep, _pidx, _errs in new_images:
            _check_cancelled(cancelled)
            q = img["q"]; t = img["t"]
            fh.write("%d %s %s %s %s %s %s %s %d %s\n" % (
                img["image_id"], _fmt(q[0]), _fmt(q[1]), _fmt(q[2]), _fmt(q[3]),
                _fmt(t[0]), _fmt(t[1]), _fmt(t[2]), img["camera_id"], img["name"]))
            xy = img["xy"]
            n = len(new_pids)
            if n == 0:
                fh.write("\n")
                continue
            xs = xy[:, 0].tolist()
            ys = xy[:, 1].tolist()
            ps = new_pids.tolist()
            flat = [None] * (n * 3)
            for k in range(n):
                flat[3 * k] = repr(xs[k])
                flat[3 * k + 1] = repr(ys[k])
                flat[3 * k + 2] = str(ps[k])
            fh.write(" ".join(flat) + "\n")


def _write_points(path, new_points, cancelled=None):
    with open(path, "w", encoding="utf-8", buffering=1024 * 1024) as fh:
        fh.write("# 3D point list with one line of data per point:\n")
        fh.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        mean_track = (sum(len(p["track"]) for p in new_points) / len(new_points)) if new_points else 0
        fh.write("# Number of points: %d, mean track length: %s\n" % (len(new_points), _fmt(mean_track)))
        for p in new_points:
            _check_cancelled(cancelled)
            xyz = p["xyz"]; rgb = p["rgb"]
            tr = p["track"]
            parts = [str(int(p["point_id"])),
                     _fmt(xyz[0]), _fmt(xyz[1]), _fmt(xyz[2]),
                     str(int(rgb[0])), str(int(rgb[1])), str(int(rgb[2])),
                     _fmt(p["error"])]
            # track jako płaska lista
            if isinstance(tr, np.ndarray):
                flat = tr.reshape(-1).astype(np.int64).tolist()
                parts.extend([str(x) for x in flat])
            else:
                for (img_id, pt_idx) in tr:
                    parts.append(str(int(img_id)))
                    parts.append(str(int(pt_idx)))
            fh.write(" ".join(parts) + "\n")


def _fmt(v):
    # stabilny, czytelny zapis liczb
    if isinstance(v, float):
        if not np.isfinite(v):
            return "0"
        return repr(float(v))
    return str(v)
