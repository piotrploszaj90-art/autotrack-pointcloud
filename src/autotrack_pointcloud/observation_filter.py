# SPDX-License-Identifier: GPL-3.0-or-later
"""COLMAP model observation filter (text or binary), sparing weak frames (without bpy)."""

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
        raise RuntimeError("observation filter aborted")


def _qvec_to_matrix(qw, qx, qy, qz):
    # world -> camera (COLMAP), formula on components, without @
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
                raise ValueError("unsupported camera model: %s" % model)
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
                raise ValueError("unsupported camera model: %s" % model)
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
    """Project world points to image. Returns (u, v, valid). Without @/np.dot."""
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
        raise ValueError("unsupported camera model: %s" % model)
    return u, v, valid


def _frame_threshold(n_obs, min_points):
    # frame cannot drop below min(min_points, half of input points,
    # when it had fewer than min_points).
    # Weak frames (< min_points): threshold = input point count (remove nothing),
    # which satisfies the half condition and gives a stable second pass.
    if n_obs < min_points:
        return int(n_obs)
    return int(min_points)


def filter_text_model(src, dst, max_error, min_points=100, min_track=3, cancelled=None, binary=False):
    """Filters COLMAP model observations (text) and writes to dst."""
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

    # input observations count per frame (only valid point3d_id)
    frame_obs_count = []
    for img in images:
        _check_cancelled(cancelled)
        frame_obs_count.append(int(np.count_nonzero(img["point_ids"] >= 0)))
    frame_obs_count = np.array(frame_obs_count, dtype=np.int32)

    thresholds = np.array([_frame_threshold(int(n), min_points) for n in frame_obs_count], dtype=np.int32)

    # for each observation (image, local 2D point index) compute error
    # store per-image: keep mask and errors
    per_image_keep = []
    per_image_err = []
    per_image_pidindex = []  # index in points array, -1 if none

    # prepare point xyz as array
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
                    raise ValueError("missing camera for image: %s" % img["image_id"])
                model, _w, _h, params = cam
                if model not in _SUPPORTED:
                    raise ValueError("unsupported camera model: %s" % model)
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
                # preliminary: keep those within error threshold
                keep[valid_idx] = e <= float(max_error)

        per_image_keep.append(keep)
        per_image_err.append(errs)
        per_image_pidindex.append(pidx)

    # Rule 1: frame cannot drop below threshold — give back the observations with the smallest error.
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
            # give back starting from the smallest error (among dropped, but real observations)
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

    # Rule 2: point with track shorter than min_track drops entirely,
    # UNLESS frame would drop below its threshold because of this.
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

    # Hard invariant: every kept point has track >= 2 (in different frames).
    # Point with track 1: give back its best dropped observation from another frame
    # (smallest error, finite); if none -> delete point.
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
                # no other observation -> delete point (may violate frame threshold)
                i, j = ko
                per_image_keep[i][j] = False

    # Saving frame thresholds after deletions: give back dropped observations from
    # smallest error, only those whose point has track >= 2 after this.
    # (point with track 0 would get track 1 -> disallowed; with track 1 -> track 2, OK;
    #  with track >=2 -> stays >=2).
    track_len = _recompute_track_len()
    # several passes (restoration may change track_len of points with track 1)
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
                    # safe: point still has track >= 2
                    pass
                elif tl == 1:
                    # will become 2 (different frame than that single kept one) -> OK
                    pass
                else:
                    # tl == 0 -> would give track 1, forbidden
                    continue
                if not np.isfinite(errs[j]):
                    # prefer finite, but if nothing else, still better than no threshold?
                    # stick to finite first; infinite at the end
                    continue
                per_image_keep[i][j] = True
                track_len[pi] = tl + 1
                n_keep += 1
                changed = True
            # if still missing, allow infinite errors (rare), still with track condition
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

    # Final enforcement: no point with track < 2 remains (without exceptions).
    # (If deletion again pushes frame below threshold, threshold cannot be met
    # anyway with points of track 1; we leave frame as is — but this is an extreme case.)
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

    # Build new point tracks and filter points without track
    # we need map (image_id, point2d_idx) -> kept? but easier to build from images
    # Build track per point from kept observations
    kept_tracks = [[] for _ in range(n_points)]
    # to recompute point error we need observation errors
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
        # recompute point ERROR as mean observation error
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
            # track as flat list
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
