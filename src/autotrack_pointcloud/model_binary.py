# SPDX-License-Identifier: GPL-3.0-or-later
"""Read COLMAP binary model (cameras/images/points3D.bin).

COLMAP 3.x/4.x also saves rigs.bin and frames.bin next to them; these are
skipped (only cameras, images and points are needed). This module does not use bpy
ani mathutils.

Returned structures are the same as in text parsers:
- read_cameras_bin: {camera_id: (model, width, height, params)}
- read_images_bin: [{image_id, q, t, camera_id, name, xy, point_ids}]
- read_points_bin: [{point_id, xyz, rgb, error, track}]
- read_model_bin: dictionary like colmap_engine.read_model
"""

import os
import struct

import numpy as np

# Camera model identifiers in COLMAP (sensor/models/base.h) and the number of their
# parameters. The order and values are fixed for the 3.x/4.x format.
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
    11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
    12: ("SIMPLE_DIVISION", 4),
    13: ("DIVISION", 5),
    14: ("SIMPLE_FISHEYE", 3),
    15: ("FISHEYE", 4),
    16: ("EUCM", 6),
    17: ("EQUIRECTANGULAR", 2),
    18: ("SKEWED_PINHOLE", 5),
}
CAMERA_MODEL_IDS = {name: model_id for model_id, (name, _n) in CAMERA_MODELS.items()}

_P2D_DTYPE = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])


def _read_file(path):
    with open(path, "rb") as fh:
        return fh.read()


def _check_cancelled(cancelled):
    if cancelled is None:
        return
    if cancelled() if callable(cancelled) else cancelled:
        raise RuntimeError("COLMAP model read aborted")


def _truncated(path, where=""):
    suffix = " (%s)" % where if where else ""
    return ValueError("truncated COLMAP model file: %s%s" % (path, suffix))


def _count(data, path, min_record, where):
    if len(data) < 8:
        raise _truncated(path, where)
    count = struct.unpack_from("<Q", data, 0)[0]
    if count > (len(data) - 8) // min_record:
        raise _truncated(path, where)
    return int(count)


def read_cameras_bin(path):
    """cameras.bin -> {camera_id: (model, width, height, params)}."""
    data = _read_file(path)
    count = _count(data, path, 24, "cameras.bin")
    pos = 8
    end = len(data)
    cameras = {}
    for _ in range(count):
        if pos + 24 > end:
            raise _truncated(path, "cameras.bin")
        camera_id, model_id, width, height = struct.unpack_from("<IIQQ", data, pos)
        pos += 24
        info = CAMERA_MODELS.get(int(model_id))
        if info is None:
            raise ValueError("unknown camera model in file %s: %d" % (path, model_id))
        name, num_params = info
        if pos + 8 * num_params > end:
            raise _truncated(path, "cameras.bin")
        params = list(struct.unpack_from("<" + "d" * num_params, data, pos))
        pos += 8 * num_params
        cameras[int(camera_id)] = (name, int(width), int(height), params)
    return cameras


def read_images_bin(path):
    """images.bin -> list of dictionaries like observation_filter._parse_images."""
    data = _read_file(path)
    count = _count(data, path, 73, "images.bin")
    pos = 8
    end = len(data)
    images = []
    for _ in range(count):
        if pos + 64 > end:
            raise _truncated(path, "images.bin")
        (image_id, qw, qx, qy, qz, tx, ty, tz, camera_id) = struct.unpack_from("<I7dI", data, pos)
        pos += 64
        name_end = data.find(b"\0", pos)
        if name_end < 0:
            raise _truncated(path, "images.bin")
        try:
            name = data[pos:name_end].decode("utf-8")
        except UnicodeDecodeError as ex:
            raise ValueError("invalid image name in file %s" % path) from ex
        pos = name_end + 1
        if pos + 8 > end:
            raise _truncated(path, "images.bin")
        num_points = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        num_points = int(num_points)
        if num_points > (end - pos) // 24:
            raise _truncated(path, "images.bin")
        if num_points:
            raw = np.frombuffer(data, dtype=_P2D_DTYPE, count=num_points, offset=pos)
            xy = np.empty((num_points, 2), dtype=np.float64)
            xy[:, 0] = raw["x"]
            xy[:, 1] = raw["y"]
            point_ids = raw["pid"].astype(np.int64, copy=True)
            pos += num_points * 24
        else:
            xy = np.zeros((0, 2), dtype=np.float64)
            point_ids = np.zeros(0, dtype=np.int64)
        images.append({
            "image_id": int(image_id),
            "q": [float(qw), float(qx), float(qy), float(qz)],
            "t": [float(tx), float(ty), float(tz)],
            "camera_id": int(camera_id),
            "name": name,
            "xy": xy,
            "point_ids": point_ids,
        })
    return images


def read_points_bin(path):
    """points3D.bin -> list of dictionaries like observation_filter._parse_points."""
    data = _read_file(path)
    count = _count(data, path, 51, "points3D.bin")
    pos = 8
    end = len(data)
    points = []
    for _ in range(count):
        if pos + 51 > end:
            raise _truncated(path, "points3D.bin")
        (point_id, x, y, z, r, g, b, error, track_len) = struct.unpack_from(
            "<Q3d3BdQ", data, pos)
        pos += 51
        track_len = int(track_len)
        if track_len > (end - pos) // 8:
            raise _truncated(path, "points3D.bin")
        if track_len:
            pair = np.frombuffer(data, dtype="<u4", count=track_len * 2, offset=pos)
            track = pair.reshape(-1, 2).astype(np.int64)
            pos += track_len * 8
        else:
            track = np.zeros((0, 2), dtype=np.int64)
        points.append({
            "point_id": int(point_id),
            "xyz": [float(x), float(y), float(z)],
            "rgb": [int(r), int(g), int(b)],
            "error": float(error),
            "track": track,
        })
    return points


def _qvec_to_matrix(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def read_model_bin(folder, cancelled=None):
    """Binary model folder -> the same dict as colmap_engine.read_model."""
    _check_cancelled(cancelled)
    cameras = read_cameras_bin(os.path.join(folder, "cameras.bin"))
    _check_cancelled(cancelled)
    if not cameras:
        raise ValueError("COLMAP model has no camera: %s" % folder)
    camera = next(iter(cameras.values()))
    images = read_images_bin(os.path.join(folder, "images.bin"))
    _check_cancelled(cancelled)
    points_list = read_points_bin(os.path.join(folder, "points3D.bin"))
    _check_cancelled(cancelled)

    poses = {}
    names = {}
    views = {}
    for img in images:
        name = img["name"]
        q = img["q"]
        poses[name] = (_qvec_to_matrix(q[0], q[1], q[2], q[3]), np.array(img["t"], dtype=np.float64))
        names[img["image_id"]] = name
        pids = img["point_ids"]
        xy = img["xy"]
        valid = pids >= 0
        views[name] = (pids[valid].astype(np.int64), xy[valid])

    xyz = np.array([p["xyz"] for p in points_list], dtype=np.float64).reshape(-1, 3)
    rgb = np.array([p["rgb"] for p in points_list], dtype=np.float32).reshape(-1, 3) / 255.0
    err = np.array([p["error"] for p in points_list], dtype=np.float32)
    tracks = [p["track"][:, 0].astype(np.int64) for p in points_list]
    length = np.array([len(t) for t in tracks], dtype=np.int32)
    points = (xyz, rgb, err, length)
    point_ids = np.array([p["point_id"] for p in points_list], dtype=np.int64)

    # Te same mapowania co w read_model dla modelu tekstowego.
    by_id = np.argsort(point_ids)
    for name, (ids, pixels) in views.items():
        if len(point_ids) == 0:
            views[name] = (np.zeros(0, dtype=np.int64), np.zeros((0, 2)))
            continue
        index = by_id[np.minimum(np.searchsorted(point_ids, ids, sorter=by_id), len(by_id) - 1)]
        known = point_ids[index] == ids
        views[name] = (index[known], pixels[known])
    seen = {}
    if tracks:
        flat = np.concatenate(tracks)
        per_point = np.repeat(points[2].astype(np.float64), [len(tr) for tr in tracks])
        ids, inverse = np.unique(flat, return_inverse=True)
        counts = np.bincount(inverse)
        sums = np.bincount(inverse, weights=per_point)
        seen = {int(i): (int(c), float(s_) / max(1, int(c))) for i, c, s_ in zip(ids, counts, sums)}
    return {"camera": camera, "poses": poses, "points": points, "names": names, "tracks": tracks,
            "seen": seen, "views": views}


def write_cameras_bin(path, cameras):
    """Zapis kamer z read_cameras_bin ({camera_id: (model, width, height, params)})."""
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(cameras)))
        for camera_id, (model, width, height, params) in cameras.items():
            model_id = CAMERA_MODEL_IDS[model]
            fh.write(struct.pack("<IIQQ", int(camera_id), model_id, int(width), int(height)))
            fh.write(struct.pack("<" + "d" * len(params), *[float(x) for x in params]))


def write_images_bin(path, images):
    """Writing images from read_images_bin (list of dictionaries)."""
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(images)))
        for img in images:
            fh.write(struct.pack("<I7dI", int(img["image_id"]),
                                 float(img["q"][0]), float(img["q"][1]),
                                 float(img["q"][2]), float(img["q"][3]),
                                 float(img["t"][0]), float(img["t"][1]),
                                 float(img["t"][2]), int(img["camera_id"])))
            fh.write(img["name"].encode("utf-8") + b"\0")
            xy = np.asarray(img["xy"], dtype=np.float64).reshape(-1, 2)
            pids = np.asarray(img["point_ids"], dtype=np.int64).reshape(-1)
            fh.write(struct.pack("<Q", len(pids)))
            if len(pids):
                arr = np.empty(len(pids), dtype=_P2D_DTYPE)
                arr["x"] = xy[:, 0]
                arr["y"] = xy[:, 1]
                arr["pid"] = pids
                fh.write(arr.tobytes())


def write_points_bin(path, points):
    """Writing points from read_points_bin (list of dictionaries)."""
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(points)))
        for p in points:
            track = np.asarray(p["track"], dtype=np.int64).reshape(-1, 2)
            fh.write(struct.pack("<Q3d3BdQ", int(p["point_id"]),
                                 float(p["xyz"][0]), float(p["xyz"][1]), float(p["xyz"][2]),
                                 int(p["rgb"][0]), int(p["rgb"][1]), int(p["rgb"][2]),
                                 float(p["error"]), int(len(track))))
            if len(track):
                fh.write(track.astype("<u4").tobytes())
