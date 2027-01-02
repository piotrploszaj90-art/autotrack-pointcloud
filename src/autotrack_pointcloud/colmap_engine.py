# SPDX-License-Identifier: GPL-3.0-or-later
"""COLMAP as a second tracking and solving engine.

With this engine Track & Solve runs the command line programs of COLMAP
(https://colmap.github.io) in the background: SIFT (or learned ALIKED) features on every frame,
matching of neighbouring frames, reconstruction of the cameras and points,
removal of observations with a large reprojection error and a final bundle
adjustment. The result is read back as a keyframed camera and a point cloud in
the usual AutoTrack collection.

COLMAP is not part of the add-on. Its folder is set in the add-on preferences
(or in the AUTOTRACK_COLMAP environment variable).
"""

import os
import re
import math
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

import bpy
import numpy as np
from mathutils import Matrix

from .i18n import tr
from . import camera_smooth
from .colmap_export import frame_ranges
from . import depth
from . import duplicate_frames
from . import feature_check
from . import lens
from . import metadata
from . import model_binary
from . import observation_filter
from . import pair_check
from .pipeline import too_few_frames_message
from . import pose_filter
from . import scene_setup
from .utils import PipelineError, child_command, log, make_job_folder, stop_program, work_base, missing_file
from .workspace_cleanup import keep_workspace, mark_temporary_workspace, remove_old_job_folders

EXPORT_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "colmap_export.py")
ENV_COLMAP = "AUTOTRACK_COLMAP"
ENV_WORKSPACE = "AUTOTRACK_COLMAP_WORKSPACE"
# The command line options used here are those of COLMAP 4.
MIN_COLMAP_MAJOR = 4
# A known phone lens is kept fixed; when COLMAP needs more radial distortion than
# this to fit the footage, the clip comes from another camera of the phone (e.g.
# the 0.5x ultra-wide) and the focal length is searched instead. Main cameras of
# phones (video, corrected) need about 0.01-0.1.
KNOWN_LENS_MAX_K1 = 0.25
# The phones with a known lens correct the distortion themselves: their longer
# clips need |k1| of about 0.02. On a short clip with little camera travel k1 is
# hardly measurable and trades against depth: a 3 s clip of a room went to
# k1 = 0.06-0.08 and came out flattened. Above this the distortion is not
# believed: the model is adjusted once more with k1 = 0.
KNOWN_LENS_TRUSTED_K1 = 0.04
# Longer shots are reconstructed on keyframes first. The frames in between are
# then placed one by one against the keyframe points, which is much faster
# than reconstructing hundreds of frames together.
KEYFRAME_SHOT = 150
# A reconstruction places "enough" frames when it has this share of the frames
# that can be placed at all (those connected by verified matches); otherwise
# the next mapper tries. A later model replaces an earlier one only when it has
# at least REPLACE_MARGIN of those frames more.
GLOBAL_MIN_SHARE = 0.9
REPLACE_MARGIN = 0.02
# Frame pairs with fewer verified matches do not connect (COLMAP's mapper default).
MIN_PAIR_MATCHES = 15
# Auto solves long shots with keyframes + registration; the global mapper takes
# over only when that misses frames. Mapping all 300 frames of a test shot at
# once was 2.3 times slower and slightly less accurate (RTX 3060).
GLOBAL_FOR_LONG_SHOTS = False
# A keyframe is followed by the farthest frame that still shares this many
# verified matches with it (at least KEY_MIN_INLIERS, at least KEY_RATIO of
# what the next frame shares). Blurred or fast turning parts get dense
# keyframes, calm parts sparse ones.
KEY_MIN_INLIERS = 250
KEY_RATIO = 0.35
# Each keyframe is also matched with this many following keyframes.
KEY_PAIRS = 8
# Iterations of the final bundle adjustment of a long shot.
FINAL_ITERATIONS = 50
# The final bundle adjustments stop when the cost changes by less than this share (COLMAP's own default
# runs to its gradient tolerance, which on hundreds of frames takes long for no visible gain).
FINAL_TOLERANCE = 1e-6
# Aim for the solve error (px) before smoothing. Smoothing adds about 0.04 px, so the end result
# (after smoothing) lands below ~0.35 when the pre-smoothing error is below 0.308. With smoothing
# disabled, 0.335 is the target. While the error is larger, observations are removed with a stricter
# limit and the model is adjusted again, as long as the model stays strong: this share of the
# observations, all frames, and these points in every frame.
TARGET_ERROR_SMOOTH = 0.308
TARGET_ERROR_NO_SMOOTH = 0.335
TIGHTER_STEPS = (0.8, 0.7, 0.6, 0.6, 0.55)
# Real camera models from hand held at threshold 0.6 keep 72-75% observations (at 0.7: 83-85%).
# Weak frames are protected by the filter threshold (min_points) and a separate point count guard,
# so the global share may be lower than before: 0.68 with a margin for further rounds.
TIGHTER_MIN_SHARE = 0.68
TIGHTER_MIN_POINTS = 100
WEAK_FRAME_POINTS = 15  # frames with so few points at start do not block error reduction
# SIFT settings of COLMAP (its defaults).
SIFT_OPTIONS = []
# More Features: about twice as many SIFT points (lower contrast threshold, more per frame) and matching
# guided by the two-view geometry. On a handheld phone clip (951 frames) the frames blurred by fast moves
# kept more points: per-frame slip p90 1.85 -> 1.55 px, 2.3 times the solve time.
DENSE_SIFT_OPTIONS = [("SiftExtraction.peak_threshold", 0.004), ("SiftExtraction.max_num_features", 16384)]
DENSE_MATCH_OPTIONS = [("FeatureMatching.guided_matching", 1)]
# Extra options of COLMAP's feature matching (sequential and keyframe pairs).
MATCH_OPTIONS = []
# Learned features: ALIKED (rotation-robust model), matched by nearest neighbours
# on the graphics card (else the processor), or optionally by the LightGlue
# network. Measured on 780 pairs of 4096 points (RTX 3060): nearest neighbours
# 10 s on the card and 56 s on the processor, LightGlue 292 s (about 50% more
# matches; on the processor seconds per pair, so only on the card). COLMAP's
# default score threshold (0.2) leaves few points on blurred frames.
ALIKED_MIN_SCORE = 0.05
ALIKED_MAX_FEATURES = 4096
ALIKED_URL = "https://github.com/colmap/colmap/releases/download/3.13.0/"
ALIKED_MODELS = (
    # COLMAP option, file, bytes, SHA-256 (the defaults of COLMAP 4.2), only for LightGlue
    ("AlikedExtraction.n16rot_model_path", "aliked-n16rot.onnx", 2997054,
     "39c423d0a6f03d39ec89d3d1d61853765c2fb6a8b8381376c703e5758778a547", False),
    ("AlikedMatching.bruteforce_model_path", "bruteforce-matcher.onnx", 5014,
     "3c1282f96d83f5ffc861a873298d08bbe5219f59af59223f5ceab5c41a182a47", False),
    ("AlikedMatching.lightglue_model_path", "aliked-lightglue.onnx", 45804950,
     "b9a5de7204648b18a8cf5dcac819f9d30de1a5961ef03756803c8b86c2dceb8d", True),
)
# Stages of COLMAP's global mapper ("=== Running ... ===" in its log): where
# each starts in the run time (measured on the processor) and its short name.
GLOBAL_STAGES = ((b"rotation averaging", 0.0, "rotations"), (b"track establishment", 0.01, "tracks"),
                 (b"global positioning", 0.03, "positions"), (b"iterative bundle adjustment", 0.6, "adjustment"),
                 (b"iterative retriangulation", 0.8, "retriangulation"))
_STAGE = re.compile(rb"=== (?:Running ([^=\n]+?)|Reconstructing component (\d+) / (\d+)[^=\n]*?) ===")
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
_PROGRESS = re.compile(rb"\[(\d+)/(\d+)\]")
_REGISTERED = re.compile(rb"num_reg_frames=(\d+)")
# COLMAP stores an image pair as id1 * _MAX_IMAGE_ID + id2.
_MAX_IMAGE_ID = 2147483647
# Initial pair: COLMAP two-view geometry labels that mean real depth (calibrated,
# uncalibrated), the frame gap that counts as full parallax, and the smallest
# triangulation angle (degrees) the chosen pair must reach.
DEPTH_GEOMETRIES = (2, 3)
INIT_FULL_GAP = 24
INIT_MIN_TRI_ANGLE = 4
# Smoothing of the solved camera path: 1 puts the cameras on the smooth path.
SMOOTH_STRENGTH = 1.0
SMOOTH_MIN_POINTS = 20    # fewer points do not fix the rotation of a frame
SMOOTH_WEAK_HOLD_POINTS = 8  # weak frames with this many points can still use hold_view
UNCERTAIN_PASSES = 4      # how often the path is checked again after uncertain frames are dropped
SMOOTH_MAX_ERROR = 0.5    # px a frame may get worse before it moves back towards its solved place
# A zigzag (camera_smooth.zigzag_frames) is no real motion, even if the few points left in such
# a frame agree with it: they were kept because they fit that camera. Its frames may get worse by:
SMOOTH_ZIGZAG_ERROR = 3.0  # px
# The final error may reach the larger of these two; above it SMOOTH_MAX_ERROR is lowered.
SMOOTH_FINAL_ERROR = 0.345  # px
SMOOTH_FINAL_EXTRA = 0.015  # px over the error of the solve
INIT_TRIALS = 10           # tries of the chosen pair before COLMAP picks one itself
INIT_MAX_FORWARD = 0.9     # skip pairs whose travel is this close to the line of sight (COLMAP's limit: 0.95)
INIT_MIN_GAP = 10          # frames between the two frames of a chosen pair
# The start pair is only chosen for shots where most matched pairs are planar
# or pure rotations (classroom: 83%); elsewhere COLMAP's own choice works
# (corridor walking forward: 15%, and a forced pair there gave no points).
INIT_PLANAR_SHARE = 0.5
# Last try when no start pair is found at all: looser start conditions.
RELAXED_START = [("Mapper.init_min_tri_angle", 1), ("Mapper.init_max_forward_motion", 0.99)]


# ---------------------------------------------------------------------------
# Finding COLMAP
# ---------------------------------------------------------------------------

def _preferences():
    try:
        return bpy.context.preferences.addons[__package__].preferences
    except (KeyError, AttributeError):
        return None


def _resolve(hint):
    """Path of the COLMAP program for a file or folder given by the user, or None."""
    if not hint:
        return None
    path = os.path.abspath(os.path.expanduser(bpy.path.abspath(hint)))
    if os.path.isdir(path):
        folder = path
        candidates = []
    else:
        folder = os.path.dirname(path)
        candidates = [path]
    # The Windows release ships COLMAP.bat next to bin/colmap.exe. The program
    # finds its libraries in its own folder, so it can be started directly.
    candidates = [os.path.join(folder, "bin", "colmap.exe"), os.path.join(folder, "colmap.exe"),
                  os.path.join(folder, "bin", "colmap"), os.path.join(folder, "colmap")] + candidates
    for candidate in candidates:
        if os.path.isfile(candidate) and not candidate.lower().endswith(".bat") and \
                (sys.platform == "win32" or os.access(candidate, os.X_OK)):
            return candidate
    return None


def find_colmap():
    """Path of the COLMAP program, or None when it is not installed."""
    prefs = _preferences()
    for hint in (getattr(prefs, "colmap_path", ""), os.environ.get(ENV_COLMAP, "")):
        found = _resolve(hint)
        if found:
            return found
    for name in ("colmap", "colmap.exe"):
        found = shutil.which(name)
        if found and colmap_version(found)[0] >= MIN_COLMAP_MAJOR:
            return found
    return None


_INFO = {}
_ALIKED = {}


def _colmap_info(path):
    """((major, minor), built with CUDA) of a COLMAP program from the first line of 'colmap help'.

    Cached per program and modification time: panels call find_colmap() on every redraw.
    """
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        return ((0, 0), False)
    if key not in _INFO:
        version, cuda = (0, 0), False
        try:
            out = subprocess.run([path, "help"], capture_output=True, timeout=10, creationflags=_NO_WINDOW)
            text = out.stdout + out.stderr
            match = re.search(rb"COLMAP\s+(\d+)\.(\d+)", text)
            if match:
                version = (int(match.group(1)), int(match.group(2)))
            cuda = re.search(rb"\bwith CUDA\b", text) is not None
        except (OSError, subprocess.SubprocessError):
            pass
        _INFO[key] = (version, cuda)
    return _INFO[key]


def colmap_version(path):
    """(major, minor) of a COLMAP program, (0, 0) when unknown."""
    return _colmap_info(path)[0]


def colmap_has_cuda(path):
    """True when the COLMAP program was built with CUDA (it says so in 'colmap help')."""
    return _colmap_info(path)[1]


def colmap_supports_aliked(path):
    """True when the COLMAP program has the learned ALIKED features (COLMAP 3.13 and later)."""
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        return False
    if key not in _ALIKED:
        try:
            out = subprocess.run([path, "feature_extractor", "-h"], capture_output=True, timeout=20,
                                 creationflags=_NO_WINDOW)
            _ALIKED[key] = b"AlikedExtraction.n16rot_model_path" in out.stdout + out.stderr
        except (OSError, subprocess.SubprocessError):
            _ALIKED[key] = False
    return _ALIKED[key]


def aliked_folder(create=False):
    """Folder of the ALIKED and LightGlue models, next to the depth models."""
    folder = os.path.join(depth.depth_folder(create=create), "models", "colmap")
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def _has_file(path, size):
    try:
        return os.path.getsize(path) == size
    except OSError:
        return False


def aliked_models(lightglue=False):
    """The models needed: (COLMAP option, file, bytes, SHA-256)."""
    return [m[:4] for m in ALIKED_MODELS if lightglue or not m[4]]


def aliked_missing(lightglue=False):
    """The needed models that are not downloaded yet."""
    folder = aliked_folder()
    return [m for m in aliked_models(lightglue) if not _has_file(os.path.join(folder, m[1]), m[2])]


def _fetch_reason(problem):
    """Short reason for the result message from what ColmapPipeline._fetch_aliked returned."""
    if problem.startswith("online"):
        return tr("internet access is disabled")
    if problem.startswith("cannot write"):
        return tr("cannot write to depth folder")
    return tr("download failed")


def wants_colmap(settings):
    """True when Track & Solve should run with COLMAP."""
    if settings.engine == 'COLMAP':
        return True
    if settings.engine == 'AUTO':
        return find_colmap() is not None
    return False


# ---------------------------------------------------------------------------
# Reading a COLMAP text model
# ---------------------------------------------------------------------------

def _camera_k1(text_folder):
    """First radial coefficient of the camera in a text model (0 when it has none)."""
    try:
        with open(os.path.join(text_folder, "cameras.txt")) as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                return float(parts[7]) if parts[1] in ("SIMPLE_RADIAL", "RADIAL") and len(parts) > 7 else 0.0
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def _clear_distortion(text_folder):
    """Set the radial coefficient of the cameras of a text model to zero."""
    path = os.path.join(text_folder, "cameras.txt")
    lines = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if not line.startswith("#") and len(parts) > 7 and parts[1] in ("SIMPLE_RADIAL", "RADIAL"):
                line = " ".join(parts[:7] + ["0"] * (len(parts) - 7)) + "\n"
            lines.append(line)
    with open(path, "w") as fh:
        fh.writelines(lines)


def _model_strength(text_folder, cancelled=None):
    """(mean error in px over all observations, points seen by each image name) of a model."""
    data = read_model(text_folder, cancelled=cancelled)
    _xyz, _rgb, err, length = data["points"]
    if len(err) == 0:
        raise ValueError("the model has no points")
    return (float(np.sum(err.astype(np.float64) * length) / np.sum(length)),
            {name: len(data["views"].get(name, ((),))[0]) for name in data["poses"]})


def _text_model_images(text_folder):
    """Number of registered images of a text model (0 when it cannot be read)."""
    count = 0
    try:
        with open(os.path.join(text_folder, "images.txt")) as fh:
            for line in fh:
                if line.strip() and not line.startswith("#"):
                    count += 1
    except OSError:
        return 0
    return count // 2  # every image takes two lines


def _forget_camera_prior(database):
    """Give the cameras in the database COLMAP's own start (as for an unknown camera): focal length
    1.2 x the long side, no distortion, no trusted prior."""
    con = sqlite3.connect(database)
    try:
        for camera_id, width, height, blob in con.execute("SELECT camera_id, width, height, params FROM cameras").fetchall():
            params = np.frombuffer(blob, dtype=np.float64).copy()
            params[0] = 1.2 * max(width, height)
            params[3:] = 0.0
            con.execute("UPDATE cameras SET params = ?, prior_focal_length = 0 WHERE camera_id = ?",
                        (params.tobytes(), camera_id))
        con.commit()
    finally:
        con.close()


def _linear_keys(ob):
    """Linear interpolation between all keyframes of an object."""
    for curve in scene_setup._fcurves_of(ob.animation_data.action):
        for key in curve.keyframe_points:
            key.interpolation = 'LINEAR'


def _qvec_to_matrix(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def read_model(folder, cancelled=None):
    """Camera, poses and points of a COLMAP model (text, or binary when there is no text).

    Returns dict(camera=(model, width, height, params), poses={name: (R, t)},
    points=(xyz (n, 3), rgb (n, 3) 0..1, error (n,), track_length (n,)),
    names={image_id: name}, tracks=[image ids seeing each point],
    views={name: (indices into xyz (m,), pixels (m, 2))}).
    """
    broken = tr("COLMAP result is incomplete: check if there is free disk space")
    if not os.path.exists(os.path.join(folder, "cameras.txt")):
        try:
            return model_binary.read_model_bin(folder, cancelled=cancelled)
        except (OSError, ValueError, IndexError, OverflowError) as ex:
            raise PipelineError(broken) from ex
    camera = None
    try:
        with open(os.path.join(folder, "cameras.txt")) as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                if len(parts) < 7:
                    raise PipelineError(broken)
                camera = (parts[1], int(parts[2]), int(parts[3]), [float(p) for p in parts[4:]])
                break
    except (OSError, ValueError, IndexError) as ex:
        raise PipelineError(broken) from ex
    if camera is None:
        raise PipelineError(broken)

    poses = {}
    names = {}
    views = {}
    name = None
    try:
        with open(os.path.join(folder, "images.txt")) as fh:
            expect_pose = True
            for line in fh:
                if line.startswith("#"):
                    continue
                if expect_pose:
                    parts = line.split()
                    name = None
                    if len(parts) >= 10:
                        qw, qx, qy, qz, tx, ty, tz = (float(p) for p in parts[1:8])
                        name = " ".join(parts[9:])
                        poses[name] = (_qvec_to_matrix(qw, qx, qy, qz), np.array([tx, ty, tz]))
                        names[int(parts[0])] = name
                    elif parts:
                        raise PipelineError(broken)
                elif name is not None:
                    seen_points = np.array(line.split(), dtype=np.float64)
                    seen_points = seen_points[:len(seen_points) // 3 * 3].reshape(-1, 3)
                    seen_points = seen_points[seen_points[:, 2] >= 0.0]
                    views[name] = (seen_points[:, 2].astype(np.int64), seen_points[:, :2])
                # Every image takes two lines: the pose and its 2D points.
                expect_pose = not expect_pose
    except (OSError, ValueError) as ex:
        if isinstance(ex, PipelineError):
            raise
        raise PipelineError(broken) from ex
    if not expect_pose:
        raise PipelineError(broken)

    xyz, rgb, err, length, tracks, point_ids = [], [], [], [], [], []
    try:
        with open(os.path.join(folder, "points3D.txt")) as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                point_ids.append(int(parts[0]))
                xyz.append((float(parts[1]), float(parts[2]), float(parts[3])))
                rgb.append((int(parts[4]), int(parts[5]), int(parts[6])))
                err.append(float(parts[7]))
                length.append((len(parts) - 8) // 2)
                tracks.append(np.array(parts[8::2], dtype=np.int64))
    except (OSError, ValueError, IndexError) as ex:
        raise PipelineError(broken) from ex
    points = (np.array(xyz, dtype=np.float64).reshape(-1, 3),
              np.array(rgb, dtype=np.float32).reshape(-1, 3) / 255.0,
              np.array(err, dtype=np.float32),
              np.array(length, dtype=np.int32))
    # The 2D points of the images, from COLMAP's point ids to indices into xyz.
    point_ids = np.array(point_ids, dtype=np.int64)
    by_id = np.argsort(point_ids)
    for name, (ids, pixels) in views.items():
        if len(point_ids) == 0:
            views[name] = (np.zeros(0, dtype=np.int64), np.zeros((0, 2)))
            continue
        index = by_id[np.minimum(np.searchsorted(point_ids, ids, sorter=by_id), len(by_id) - 1)]
        known = point_ids[index] == ids
        views[name] = (index[known], pixels[known])
    # Per image: how many points it sees and their mean error (each point's error is its mean over its views).
    seen = {}
    if tracks:
        flat = np.concatenate(tracks)
        per_point = np.repeat(points[2].astype(np.float64), [len(tr) for tr in tracks])
        ids, inverse = np.unique(flat, return_inverse=True)
        counts = np.bincount(inverse)
        sums = np.bincount(inverse, weights=per_point)
        seen = {int(i): (int(c), float(s_) / max(1, int(c))) for i, c, s_ in zip(ids, counts, sums)}
    return {"camera": camera, "poses": poses, "points": points, "names": names, "tracks": tracks, "seen": seen,
            "views": views}


def point_ranges(tracks, names, frame_of):
    """(n, 2) first and last clip frame on which each point is seen (0 when unknown)."""
    ranges = np.zeros((len(tracks), 2), dtype=np.int32)
    if not tracks or not names:
        return ranges
    id_frame = np.zeros(max(names) + 1, dtype=np.int64)
    for image_id, name in names.items():
        id_frame[image_id] = frame_of.get(name, 0)
    lengths = np.array([len(t) for t in tracks])
    ok = lengths > 0
    if not ok.any():
        return ranges
    flat = np.concatenate([t for t in tracks if len(t)])
    flat = np.where(flat < len(id_frame), flat, 0)
    frames = id_frame[flat]
    starts = np.r_[0, np.cumsum(lengths[ok])[:-1]]
    first = np.minimum.reduceat(np.where(frames > 0, frames, 1 << 40), starts)
    last = np.maximum.reduceat(frames, starts)
    first = np.where(first == 1 << 40, 0, first)
    ranges[ok, 0] = first
    ranges[ok, 1] = last
    return ranges


def _intrinsics(camera):
    """(focal px, cx, cy, k1, k2) from a COLMAP camera."""
    model, _width, _height, p = camera
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        f, cx, cy = p[0], p[1], p[2]
        k1 = p[3] if len(p) > 3 else 0.0
        k2 = p[4] if model.startswith("RADIAL") and len(p) > 4 else 0.0
    else:  # PINHOLE, OPENCV and the like: fx, fy, cx, cy, ...
        f, cx, cy = 0.5 * (p[0] + p[1]), p[2], p[3]
        k1 = p[4] if len(p) > 4 else 0.0
        k2 = p[5] if len(p) > 5 else 0.0
    return f, cx, cy, k1, k2


def max_keyframe_gap(fps, overlap):
    """Largest gap between keyframes: about a quarter of a second, within the matched neighbours."""
    quarter = max(2, int(round(fps / 4.0))) if fps > 0.0 else 6
    return max(2, min(overlap, quarter))


def read_verified_matches(database):
    """Image ids by name and the number of verified matches by image id pair (smaller id first)."""
    con = sqlite3.connect(database)
    try:
        ids = {name: image_id for image_id, name in con.execute("SELECT image_id, name FROM images")}
        inliers = {}
        for pair_id, rows in con.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0"):
            second = pair_id % _MAX_IMAGE_ID
            inliers[((pair_id - second) // _MAX_IMAGE_ID, second)] = rows
    finally:
        con.close()
    return ids, inliers


def connected_frames(database, names, min_matches=MIN_PAIR_MATCHES):
    """Number of frames in the largest group of `names` linked by verified matches: the most one model can place."""
    ids, inliers = read_verified_matches(database)
    parent = {ids[name]: ids[name] for name in names if name in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (a, b), rows in inliers.items():
        if rows >= min_matches and a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    sizes = {}
    for i in parent:
        root = find(i)
        sizes[root] = sizes.get(root, 0) + 1
    return max(sizes.values(), default=0)


def choose_initial_pair(database, names, frame_of):
    """Image ids of the pair of frames the reconstruction should start from, or None.

    COLMAP labels every matched pair with its two-view geometry. A planar scene
    or a pure rotation (labels 4, 5, 6) can be explained in two ways, and a
    reconstruction started from such a pair sometimes takes the wrong one: the
    whole scene then comes out tilted (classroom test: a wall at 67 degrees to
    the floor instead of 86). Only for shots where most pairs are like that:
    among the pairs that see real depth (labels 2 and 3), at least
    INIT_MIN_GAP frames apart, the one with most verified matches is taken,
    discounted when the two frames are close in time (little parallax) and
    when the camera moved along its line of sight.
    """
    con = sqlite3.connect(database)
    try:
        ids = {name: image_id for image_id, name in con.execute("SELECT image_id, name FROM images")}
        frame = {ids[n]: frame_of.get(n, 0) for n in names if n in ids}
        best = None
        rows_all = con.execute("SELECT pair_id, rows, config, E FROM two_view_geometries WHERE rows > 0").fetchall()
        flat = sum(1 for r in rows_all if r[2] not in DEPTH_GEOMETRIES)
        if not rows_all or flat < INIT_PLANAR_SHARE * len(rows_all):
            return None
        for pair_id, rows, config, essential in rows_all:
            second = pair_id % _MAX_IMAGE_ID
            first = (pair_id - second) // _MAX_IMAGE_ID
            if config not in DEPTH_GEOMETRIES or first not in frame or second not in frame:
                continue
            if abs(frame[second] - frame[first]) < INIT_MIN_GAP:
                continue
            sideways = 1.0
            if config == 2 and essential and len(essential) == 72:
                # The direction of travel is the left null vector of E = [t]x R.
                e = np.frombuffer(essential, np.float64).reshape(3, 3)
                forward = abs(np.linalg.svd(e)[0][2, 2])
                if forward > INIT_MAX_FORWARD:
                    continue
                sideways = math.sqrt(max(0.0, 1.0 - forward * forward))
            score = rows * min(1.0, abs(frame[second] - frame[first]) / INIT_FULL_GAP) * sideways
            if best is None or score > best[0]:
                best = (score, first, second)
    finally:
        con.close()
    return (best[1], best[2]) if best else None


def choose_keyframes(names, ids, inliers, max_gap, min_inliers=KEY_MIN_INLIERS, ratio=KEY_RATIO):
    """Indices of the keyframes among `names` (frame order), always with the first and the last frame.

    From each keyframe the next one is the farthest frame, at most `max_gap`
    away, that still shares enough verified matches with it.
    """
    def shared(i, j):
        a, b = ids.get(names[i]), ids.get(names[j])
        if a is None or b is None:
            return 0
        return inliers.get((min(a, b), max(a, b)), 0)

    keys = [0]
    last = len(names) - 1
    while keys[-1] < last:
        k = keys[-1]
        needed = max(min_inliers, ratio * shared(k, k + 1))
        best = k + 1
        for j in range(k + 2, min(last, k + max_gap) + 1):
            if shared(k, j) >= needed:
                best = j
        keys.append(best)
    return keys


def keyframe_pairs(names, keys, overlap, count=KEY_PAIRS):
    """Pairs of keyframes further apart than the sequential matching reaches."""
    pairs = []
    for a in range(len(keys)):
        for b in range(a + 1, min(len(keys), a + 1 + count)):
            if keys[b] - keys[a] > overlap:
                pairs.append((names[keys[a]], names[keys[b]]))
    return pairs


def _model_size(folder):
    """Number of registered images of a binary COLMAP model (0 when unreadable)."""
    try:
        with open(os.path.join(folder, "images.bin"), "rb") as fh:
            return int.from_bytes(fh.read(8), "little")
    except OSError:
        return 0


class _TextFilter(threading.Thread):
    """COLMAP text model filter computed in background so 7-14 s of work does not freeze
    Blender window. Thread uses only files and numpy, never bpy."""

    def __init__(self, source, target, max_error, min_points, min_track):
        super().__init__(daemon=True)
        self.source = source
        self.target = target
        self.max_error = max_error
        self.min_points = min_points
        self.min_track = min_track
        self.stats = None
        self.error = None
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def run(self):
        try:
            self.stats = observation_filter.filter_text_model(
                self.source, self.target, max_error=self.max_error,
                min_points=self.min_points, min_track=self.min_track,
                cancelled=self._cancel.is_set, binary=True)
        except Exception as ex:  # exception passed to generator via same path as before
            self.error = ex


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------

class ColmapPipeline:
    """Track & Solve with COLMAP. Same interface as pipeline.Pipeline."""

    def __init__(self, scene, clip, settings, clip_ctx=None, mode='FULL'):
        self.scene = scene
        self.clip = clip
        self.s = settings
        self.ctx = clip_ctx
        self.mode = mode
        self.width, self.height = clip.size
        self.progress = 0.0
        self.message = ""
        self.summary = ""
        self.missing = None  # file whose absence ends the footage
        self.last_error = ""
        self.t0 = time.time()
        self.known_lens = None
        self.colmap = None
        self.workspace = None
        self.images_dir = None
        self.image_list = None
        self.frame_of = {}
        self.repeat_of = {}  # skipped frame: the earlier frame it repeats
        self.proc = None
        self.procs = []
        self.log_handle = None
        self.succeeded = False
        self.solved = False  # the new camera is in the scene
        self.fixed_focal = []
        self.fixed_distortion = []
        # Matcher options per pass: on the graphics card (None: no such pass) and on the processor.
        self.match_gpu = []
        self.match_cpu = []
        self.global_tried = False
        self.notes = []
        self._stage = (0.0, "")
        self._component = (1, 1)

    # -- helpers -----------------------------------------------------------

    def _status(self, progress, message):
        self.progress = progress
        self.message = message

    def _log(self, text):
        log("%6.1fs  %s" % (time.time() - self.t0, text))

    def _tail(self, path, lines=6):
        try:
            with open(path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - 4000))
                text = fh.read().decode("utf-8", "replace")
            return " | ".join(ln.strip() for ln in text.splitlines()[-lines:] if ln.strip())
        except OSError:
            return ""

    def _stop_process(self):
        procs = list(getattr(self, "procs", []) or [])
        if self.proc is not None:
            procs.append(self.proc)
        for proc in procs:
            stop_program(proc)
        self.proc = None
        self.procs = []
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None

    def _run(self, label, title, args, p0, p1, total=0, env=None, count_dir=None, stages=None, time_limit=None):
        """Run a program and wait for it, keeping the interface alive.

        Generator returning the exit code. Progress comes from the "[i/n]"
        counters COLMAP prints, from the number of registered frames, or from
        the number of files written to `count_dir`.
        """
        self.last_error = ""
        log_path = os.path.join(self.workspace, label + ".log")
        self.log_handle = open(log_path, "wb")
        self._log("%s started" % label)
        self._timed_out = False
        try:
            self.proc = subprocess.Popen(child_command(args), stdout=self.log_handle, stderr=subprocess.STDOUT,
                                         cwd=self.workspace, env=env, creationflags=_NO_WINDOW)
        except OSError as ex:
            self.log_handle.close()
            self.log_handle = None
            raise PipelineError(tr("Could not start %s: %s") % (label, ex))
        started = time.time()
        checked = 0.0
        self._stage = (0.0, "")
        self._component = (1, 1)
        while self.proc.poll() is None:
            now = time.time()
            if time_limit is not None and (now - started) > time_limit:
                self._log("%s stopped after %d s" % (label, int(now - started)))
                self._timed_out = True
                self._stop_process()
                self.last_error = self._tail(log_path)
                return -1
            if now - checked > 0.5:
                checked = now
                fraction = self._progress_of(log_path, total, count_dir, stages)
                stage = self._stage[1]
                if stage and self._component[1] > 1:
                    stage = "part %d of %d: %s" % (self._component[0], self._component[1], stage)
                self._status(p0 + (p1 - p0) * fraction, "%s (%s%d s)" % (title, stage + ", " if stage else "",
                                                                         now - started))
            if bpy.app.background:
                time.sleep(0.05)
            yield True
        code = self.proc.returncode
        self.proc = None
        self.log_handle.close()
        self.log_handle = None
        self._log("%s finished with code %d in %.0f s" % (label, code, time.time() - started))
        if code != 0:
            self.last_error = self._tail(log_path)
        return code

    def _run_export(self, label, title, commands, p0, p1, total, env, count_dir):
        """Run the movie frame export as several Blender processes at once."""
        self.last_error = ""
        log_path = os.path.join(self.workspace, label + ".log")
        parts = [os.path.join(self.workspace, "%s_%d.log" % (label, i + 1)) for i in range(len(commands))]
        handles, codes = [], None
        self.procs = []
        self._log("%s started (%d processes)" % (label, len(commands)))
        started, checked = time.time(), 0.0
        try:
            try:
                for args, part in zip(commands, parts):
                    handles.append(open(part, "wb"))
                    self.procs.append(subprocess.Popen(
                        child_command(args), stdout=handles[-1], stderr=subprocess.STDOUT,
                        cwd=self.workspace, env=env, creationflags=_NO_WINDOW))
            except OSError as ex:
                raise PipelineError(tr("Could not start %s: %s") % (label, ex))
            while codes is None:
                seen = [proc.poll() for proc in self.procs]
                if all(c is not None for c in seen):
                    codes = seen
                elif any(c not in (None, 0) for c in seen):
                    self._stop_process()
                    codes = [c if c is not None else -1 for c in seen]
                else:
                    now = time.time()
                    if now - checked > 0.5:
                        checked = now
                        fraction = self._progress_of(log_path, total, count_dir)
                        self._status(p0 + (p1 - p0) * fraction, "%s (%d s)" % (title, now - started))
                    if bpy.app.background:
                        time.sleep(0.05)
                    yield True
        finally:
            if codes is None:
                self._stop_process()
            for handle in handles:
                handle.close()
            self.procs = []
        code = next((c for c in codes if c != 0), 0)
        self._log("%s finished with code %d in %.0f s" % (label, code, time.time() - started))
        with open(log_path, "wb") as merged:
            for part in parts:
                try:
                    with open(part, "rb") as fh:
                        merged.write(fh.read() + b"\n")
                except OSError:
                    pass
        if code != 0:
            self.last_error = self._tail(log_path)
        return code

    def _progress_of(self, log_path, total, count_dir, stages=None):
        if count_dir is not None and total > 0:
            try:
                done = sum(1 for name in os.listdir(count_dir) if name.lower().endswith(".png"))
            except OSError:
                done = 0
            return min(1.0, done / total)
        try:
            with open(log_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - 2000))
                tail = fh.read()
        except OSError:
            return 0.0
        if stages:
            # The global mapper runs its stages once per part (connected component)
            # of the match graph. The state stays when its lines leave the end of the log.
            for stage, part, parts in _STAGE.findall(tail):
                if part:
                    self._component = (int(part), max(1, int(parts)))
                    self._stage = (0.0, "")
                    continue
                for key, fraction, name in stages:
                    if stage.startswith(key):
                        self._stage = (fraction, name)
            part, parts = self._component
            return min(1.0, (part - 1 + self._stage[0]) / parts)
        found = _PROGRESS.findall(tail)
        if found:
            done, count = found[-1]
            return min(1.0, int(done) / max(1, int(count)))
        found = _REGISTERED.findall(tail)
        if found and total > 0:
            return min(1.0, int(found[-1]) / total)
        return 0.0

    def _colmap(self, label, title, command, options, p0, p1, total=0, stages=None, time_limit=None):
        """Run one COLMAP command. Generator returning the exit code."""
        args = [self.colmap, command]
        for key, value in options:
            args += ["--" + key, str(value)]
        code = yield from self._run(label, title, args, p0, p1, total=total, stages=stages, time_limit=time_limit)
        return code

    def _colmap_gpu(self, label, title, command, options, p0, p1, total=0):
        """A matching command on the graphics card, repeated on the processor if that fails."""
        code = 1
        database = None
        for key, value in options:
            if key == "database_path":
                database = value
                break
        if self.match_gpu is not None:
            before = feature_check.matched_pairs(database) if database else None
            code = yield from self._colmap(label, title, command,
                                           options + self.match_gpu + [("FeatureMatching.use_gpu", 1)],
                                           p0, p1, total)
            if code == 0 and database:
                dropped = feature_check.drop_empty_new_pairs(database, before)
                if dropped > 0:
                    code = 1
                    self.last_error = (
                        "the graphics card matched no new frame pairs (%d empty pairs): processor used"
                        % dropped
                    )
                    self._log(self.last_error)
                    self.match_gpu = None
                    note = tr("Graphics card failed (is memory full?): used CPU")
                    if note not in self.notes:
                        self.notes.append(note)
        if code != 0:
            code = yield from self._colmap(label + "_cpu", title + " (CPU)", command,
                                           options + self.match_cpu + [("FeatureMatching.use_gpu", 0)],
                                           p0, p1, total)
        return code

    def _fetch_aliked(self, lightglue=False):
        """Download the missing ALIKED (and LightGlue) models.

        Generator returning "" when all are there, else why they are not.
        """
        try:
            folder = aliked_folder(create=True)
        except OSError as ex:
            return "cannot write to the depth folder: %s" % ex
        missing = aliked_missing(lightglue)
        if missing and not bpy.app.online_access:
            return "online access is off (Preferences > System > Network)"
        total = sum(m[2] for m in missing)
        what = "ALIKED models" if aliked_missing(False) else "LightGlue model"
        done = 0
        for _option, name, size, sha in missing:
            path = os.path.join(folder, name)
            depth._remove_stale_parts(path)
            job = depth._Download(ALIKED_URL + name, path, size, sha)
            self._log("downloading %s" % name)
            try:
                job.start()
            except RuntimeError as ex:
                return str(ex)
            try:
                while job.is_alive():
                    self._status(0.15, tr("Downloading %s: %d of %d MB") % (
                        what, (done + job.done) // 1048576, max(1, total // 1048576)))
                    if bpy.app.background:
                        time.sleep(0.1)
                    yield True
            finally:
                if job.is_alive():  # cancelled: the download removes its own file
                    job.cancel = True
            if job.error or not _has_file(path, size):
                return "downloading %s failed: %s" % (name, job.error or "file missing")
            done += size
        return ""

    def _match_pairs(self, label, title, database, pairs, p0, p1):
        """Match the given image pairs. Generator returning the exit code."""
        path = os.path.join(self.workspace, label + "_pairs.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("".join("%s %s\n" % pair for pair in pairs))
        options = [("database_path", database), ("match_list_path", path), ("match_type", "pairs")] + \
            MATCH_OPTIONS + getattr(self, "match_extra", [])
        code = yield from self._colmap_gpu(label, title, "matches_importer", options, p0, p1)
        return code

    def _map(self, database, p0, p1, total, image_list=None):
        """Reconstruction of the matched frames (or of those in `image_list`) by the incremental mapper,
        with the global mapper and looser starts as fallbacks.

        Generator returning the folder of the chosen model.
        """
        sparse = os.path.join(self.workspace, "sparse")
        os.makedirs(sparse, exist_ok=True)
        options = [("database_path", database), ("image_path", self.images_dir), ("output_path", sparse)]
        if image_list:
            options.append(("Mapper.image_list_path", image_list))
            with open(image_list, encoding="utf-8") as fh:
                names = [line.strip() for line in fh if line.strip()]
        else:
            names = list(self.frame_of)
        # Start from frames that see real depth, not from a flat wall.
        start = []
        pair = None if os.environ.get("AT_COLMAP_DEFAULT_INIT") == "1" else \
            choose_initial_pair(database, names, self.frame_of)
        if pair is not None:
            start = [("Mapper.init_image_id1", pair[0]), ("Mapper.init_image_id2", pair[1]),
                     ("Mapper.init_min_tri_angle", INIT_MIN_TRI_ANGLE), ("Mapper.init_num_trials", INIT_TRIALS)]
            self._log("mapping: starting from frames %d and %d" % tuple(
                self.frame_of.get(n, 0) for n in self._names_of(database, pair)))
        # The first try starts from the chosen pair (or COLMAP's own choice).
        # When it places too few of the frames that can be placed at all, the
        # global mapper (it needs no start pair) tries as well and replaces it
        # only with clearly more frames. COLMAP's own start and looser start
        # conditions follow while no incremental try has worked and the global
        # model (if any) is too small, as in 1.3; the global model is replaced
        # by theirs unless it holds clearly more frames.
        # Incremental only: no global try.
        incremental = self.s.colmap_mapper == 'INCREMENTAL'
        placeable = connected_frames(database, names)
        enough = GLOBAL_MIN_SHARE * placeable
        tries = [("mapping", start, None, "first")] if start else [("mapping_default", [], None, "first")]
        has_global_fallback = (not incremental and not self.global_tried)
        if has_global_fallback:
            tries.append(("global", None, "mapping: trying the global mapper", "partial"))
        if start:
            tries.append(("mapping_default", [], "mapping: COLMAP picks the start pair", "none"))
        tries.append(("mapping_relaxed", RELAXED_START, "mapping: trying looser start conditions", "none"))
        best, incremental_done = None, False
        first_timed_out = False
        for label, extra, note, when in tries:
            if when == "none" and (incremental_done or (best is not None and _model_size(best) >= enough)):
                continue
            if when == "none" and best is not None:
                self._log("the global model has %d of %d frames (%d connected by matches)" % (
                    _model_size(best), len(names), placeable))
            if when == "partial":
                if best is not None and _model_size(best) >= enough:
                    continue
                if best is not None:
                    self._log("mapping placed %d of %d frames (%d connected by matches)" % (
                        _model_size(best), len(names), placeable))
            if note:
                self._log(note)
            if label == "global":
                self.global_tried = True
                try:
                    model = yield from self._map_global(database, p0, p1, total, image_list)
                except PipelineError as ex:
                    self._log("global mapping failed: %s" % ex)
                    continue
                if best is not None and _model_size(model) < _model_size(best) + max(1, REPLACE_MARGIN * placeable):
                    self._log("global mapping placed %d frames: keeping the first model" % _model_size(model))
                    continue
                self._log("mapping: global model used (%d of %d frames)" % (_model_size(model), len(names)))
            else:
                # Only runs while no incremental try has worked: the sparse folder holds no kept
                # model (a global one lives in sparse_global).
                shutil.rmtree(sparse, ignore_errors=True)
                os.makedirs(sparse, exist_ok=True)
                time_limit = None
                if when == "first" and any(t[0] == "global" for t in tries):
                    time_limit = max(150.0, 2.0 * len(names))  # good first tries took up to 1.2 s per frame
                code = yield from self._colmap(label, tr("COLMAP: reconstructing the camera"), "mapper",
                                               options + extra + self.fixed_focal + self.fixed_distortion,
                                               p0, p1, total, time_limit=time_limit)
                timed_out = bool(getattr(self, "_timed_out", False))
                if when == "first" and timed_out:
                    first_timed_out = True
                models = [os.path.join(sparse, d) for d in os.listdir(sparse)
                          if os.path.isdir(os.path.join(sparse, d))]
                models = [m for m in models if _model_size(m) >= 2]
                if (code != 0 and not timed_out) or not models:
                    continue
                model = max(models, key=_model_size)
                incremental_done = True
                if best is not None:  # the global model of an earlier try
                    if _model_size(best) >= _model_size(model) + max(1, REPLACE_MARGIN * placeable):
                        self._log("mapping placed %d frames: keeping the global model" % _model_size(model))
                        continue
                    self._log("mapping placed %d frames: used instead of the global model" % _model_size(model))
                if timed_out:
                    # Limit aborted mapping: remember best saved model and try global one.
                    best = model
                    continue
            best = model
        if first_timed_out and (best is None or _model_size(best) < enough):
            # Global failed / gave too few; try mapping again without limit and take larger model.
            self._log("mapping: retrying without time limit")
            partial = None
            if best is not None:
                partial = os.path.join(self.workspace, "sparse_partial")
                shutil.rmtree(partial, ignore_errors=True)
                os.replace(best, partial)
                best = partial
            shutil.rmtree(sparse, ignore_errors=True)
            os.makedirs(sparse, exist_ok=True)
            code = yield from self._colmap("mapping_retry", tr("COLMAP: reconstructing the camera"), "mapper",
                                           options + start + self.fixed_focal + self.fixed_distortion,
                                           p0, p1, total)
            models = [os.path.join(sparse, d) for d in os.listdir(sparse)
                      if os.path.isdir(os.path.join(sparse, d))]
            models = [m for m in models if _model_size(m) >= 2]
            if models:
                retry_model = max(models, key=_model_size)
                if best is None or _model_size(retry_model) >= _model_size(best):
                    best = retry_model
        if best is None:
            raise PipelineError(tr("COLMAP could not reconstruct camera: %s") % (self.last_error or tr("no model")))
        return best

    def _map_global(self, database, p0, p1, total, image_list=None):
        """Global reconstruction (rotation averaging, global positioning, bundle adjustment) of all matched
        frames at once (or of those in `image_list`). Generator returning the folder of the largest model."""
        sparse = os.path.join(self.workspace, "sparse_global")
        shutil.rmtree(sparse, ignore_errors=True)
        os.makedirs(sparse, exist_ok=True)
        options = [("database_path", database), ("image_path", self.images_dir), ("output_path", sparse)]
        if image_list:
            options.append(("GlobalMapper.image_list_path", image_list))
        # The lens options of the incremental mapper, under the global mapper's names.
        options += [("GlobalMapper." + key.split(".", 1)[1], value) for key, value in self.fixed_focal + self.fixed_distortion]
        self._log("mapping: global (%s at once)" % ("the listed frames" if image_list else "all %d frames" % total))
        code = yield from self._colmap("global_mapping", tr("COLMAP: reconstructing the camera (global)"), "global_mapper",
                                       options, p0, p1, total, stages=GLOBAL_STAGES)
        if code not in (0, 1) and colmap_has_cuda(self.colmap):
            # A crash, not COLMAP's usual "no model" exit (1), e.g. the graphics
            # card ran out of memory: the same on the processor. Without a card
            # the global mapper uses the processor by itself.
            shutil.rmtree(sparse, ignore_errors=True)
            os.makedirs(sparse, exist_ok=True)
            code = yield from self._colmap("global_mapping_cpu", tr("COLMAP: reconstructing the camera (global, CPU)"),
                                           "global_mapper", options + [("GlobalMapper.gp_use_gpu", 0),
                                                                       ("GlobalMapper.ba_ceres_use_gpu", 0)],
                                           p0, p1, total, stages=GLOBAL_STAGES)
        models = [os.path.join(sparse, d) for d in os.listdir(sparse) if os.path.isdir(os.path.join(sparse, d))]
        models = [m for m in models if _model_size(m) >= 2]
        if code != 0 or not models:
            raise PipelineError(self.last_error or tr("no model"))
        return max(models, key=_model_size)

    @staticmethod
    def _names_of(database, pair):
        con = sqlite3.connect(database)
        try:
            return [con.execute("SELECT name FROM images WHERE image_id = ?", (i,)).fetchone()[0] for i in pair]
        finally:
            con.close()

    # -- stages ------------------------------------------------------------

    def run(self):
        try:
            yield from self._prepare()
            yield from self._frames()
            yield from self._exclude_duplicate_frames()
            model = yield from self._reconstruct()
            yield from self._import(model)
            self.succeeded = True
        except GeneratorExit:  # cancelled: its files are not needed
            self.cancelled = True
            raise
        except PipelineError as ex:
            if self.workspace:
                raise PipelineError("%s (logs: %s)" % (ex, self.workspace)) from None
            raise
        finally:
            self._stop_process()
            self._cleanup()

    def _prepare(self):
        s = self.s
        clip = self.clip
        if self.width <= 0 or self.height <= 0:
            raise PipelineError(tr("The clip has no readable frames"))
        self.colmap = find_colmap()
        if self.colmap is None:
            raise PipelineError(tr("COLMAP program not found. Set its folder in Edit > Preferences > Add-ons > AutoTrack "
                                   "Point Cloud or switch engine to Built-in"))
        duration = max(1, clip.frame_duration)
        if s.use_scene_range:
            self.sfra = max(1, self.scene.frame_start - clip.frame_start + 1)
            self.efra = min(duration, self.scene.frame_end - clip.frame_start + 1)
        else:
            self.sfra, self.efra = 1, duration
        self.missing = missing_file(clip, self.efra)
        if self.efra - self.sfra + 1 < 3:
            raise PipelineError(too_few_frames_message(
                self.scene, clip, s.use_scene_range, 3, tr("At least 3 frames are needed")))
        if s.match_scene:
            scene_setup.match_scene_to_clip(self.scene, clip, self.sfra, self.efra)

        prefs = _preferences()
        base = work_base(getattr(prefs, "workspace_dir", ""), ENV_WORKSPACE)
        job_root = os.path.join(base, "autotrack_colmap")
        if not s.colmap_keep_files:
            removed = remove_old_job_folders(job_root)
            if removed:
                self._log("deleted old working folders (%d): %s" % (len(removed), ", ".join(removed)))
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(clip.name)[0])[:40] or "clip"
        workspace = os.path.join(job_root, "%s_%s" % (name, time.strftime("%Y%m%d_%H%M%S")))
        self.workspace = make_job_folder(base, workspace)
        if not s.colmap_keep_files:
            mark_temporary_workspace(self.workspace)
        self._log("COLMAP %s, workspace %s, frames %d-%d" % (self.colmap, self.workspace, self.sfra, self.efra))
        self._status(0.01, tr("Preparing COLMAP"))
        yield True

    def _frames(self):
        """Image files for COLMAP: exported from a movie, or listed for a sequence."""
        clip = self.clip
        offset = clip.frame_offset
        path = bpy.path.abspath(clip.filepath, library=clip.library)
        if clip.source == 'SEQUENCE':
            folder, file_name = os.path.split(path)
            stem, ext = os.path.splitext(file_name)
            match = re.match(r"^(.*?)(\d+)(\D*)$", stem)
            if not match:
                raise PipelineError(tr("Cannot read image sequence frame numbers"))
            head, first, digits, tail = match.group(1), int(match.group(2)), len(match.group(2)), match.group(3) + ext
            names = []
            for frame in range(self.sfra, self.efra + 1):
                image = "%s%0*d%s" % (head, digits, first + (frame - 1) + offset, tail)
                if os.path.exists(os.path.join(folder, image)):
                    names.append(image)
                    self.frame_of[image] = frame
            self.images_dir = folder
            if names != sorted(names) or any(any(ch.isspace() for ch in n) for n in names):
                # COLMAP orders frames by name (unpadded numbers: 1, 10, 11, ..., 2)
                # and reads pair lists split at spaces: give it safe names.
                names = self._safe_names(folder, names, ext.lower())
            self.image_list = os.path.join(self.workspace, "images.txt")
            with open(self.image_list, "w", encoding="utf-8") as fh:
                fh.write("\n".join(names) + "\n")
            self._log("image sequence: %d frames listed" % len(names))
            yield True
            return

        # A movie is written to PNG files by a second, headless Blender. It gets
        # its own user folders so that it never waits for this session.
        self.images_dir = os.path.join(self.workspace, "images")
        os.makedirs(self.images_dir, exist_ok=True)
        env = dict(os.environ)
        for key in ("CONFIG", "EXTENSIONS", "SCRIPTS", "DATAFILES"):
            folder = os.path.join(self.workspace, "blender_user", key.lower())
            os.makedirs(folder, exist_ok=True)
            env["BLENDER_USER_" + key] = folder
        first, last = self.sfra + offset, self.efra + offset
        total = last - first + 1
        workers = max(1, min(4, (os.cpu_count() or 1) // 2, total // 100))
        head = [bpy.app.binary_path, "-b", "--factory-startup", "--python", EXPORT_SCRIPT, "--",
                path, self.images_dir]
        title = tr("Saving frames for COLMAP")
        if workers == 1:
            code = yield from self._run("export", title, head + [str(first), str(last)], 0.01, 0.15,
                                        total=total, env=env, count_dir=self.images_dir)
        else:
            commands = [head + [str(a), str(b)] for a, b in frame_ranges(first, last, workers)]
            code = yield from self._run_export("export", title, commands, 0.01, 0.15, total, env, self.images_dir)
        for name in os.listdir(self.images_dir):
            match = re.match(r"^f_(\d+)\.png$", name)
            if match:
                self.frame_of[name] = int(match.group(1)) - offset
        if code != 0 or len(self.frame_of) < 3:
            reason = self.last_error or tr("no images")
            try:
                with open(os.path.join(self.workspace, "export.log"), encoding="utf-8", errors="replace") as fh:
                    reason = next((ln.split(" ", 1)[1].strip() for ln in fh
                                   if ln.startswith("AUTOTRACK_EXPORT_ERROR ")), reason)
            except OSError:
                pass
            raise PipelineError(tr("Failed to save frames for COLMAP: %s") % reason)
        self._log("movie: %d frames written" % len(self.frame_of))

    def _safe_names(self, folder, names, ext):
        """Link the frames into the workspace as f_<clip frame>.<ext>; returns the new names.

        Hard links cost nothing on the same drive; otherwise symbolic links, and
        copies where neither works (e.g. Windows without the link privilege).
        """
        self.images_dir = os.path.join(self.workspace, "images")
        os.makedirs(self.images_dir, exist_ok=True)
        methods = [os.link, os.symlink, shutil.copy2]
        safe = []
        for name in names:
            frame = self.frame_of.pop(name)
            alias = "f_%06d%s" % (frame, ext)
            source, target = os.path.join(folder, name), os.path.join(self.images_dir, alias)
            while True:
                try:
                    methods[0](source, target)
                    break
                except OSError:
                    if len(methods) == 1:
                        raise PipelineError(tr("Failed to prepare frames for COLMAP in %s") % self.images_dir)
                    methods.pop(0)
            self.frame_of[alias] = frame
            safe.append(alias)
        self._log("image sequence renamed for COLMAP (%s): %s ... -> %s ..." % (
            methods[0].__name__, names[0], safe[0]))
        return safe

    def _thumbnail(self, name):
        """A frame as a small grey image, at most 64 pixels wide."""
        img = bpy.data.images.load(os.path.join(self.images_dir, name))
        try:
            w, h = img.size
            if w == 0 or h == 0:
                raise ValueError(tr("%s cannot be read") % name)
            if w > 64:
                img.scale(64, max(1, int(round(h * 64 / w))))
                w, h = img.size
            pixels = np.empty(w * h * img.channels, dtype=np.float32)
            img.pixels.foreach_get(pixels)
            pixels = pixels.reshape(h, w, img.channels)
            return pixels[:, :, :3] @ np.array((0.299, 0.587, 0.114)) if img.channels >= 3 else pixels[:, :, 0]
        finally:
            bpy.data.images.remove(img)

    def _exclude_duplicate_frames(self):
        """Leave out frames that repeat the previous one (phones with a variable frame rate): they add no
        view, only time. Generator returning the names left out; COLMAP then reads the image list."""
        names = sorted(self.frame_of, key=self.frame_of.get)
        thumbs = []
        try:
            for i, name in enumerate(names):
                thumbs.append(self._thumbnail(name))
                if i % 10 == 0:
                    self._status(0.15, tr("Searching for repeated frames: %d of %d") % (i + 1, len(names)))
                    yield True
            repeated = set(duplicate_frames.find_duplicates(np.stack(thumbs)))
        except Exception as ex:
            self._log("repeated frames not checked, all kept: %s" % ex)
            return []
        if not repeated:
            return []
        if len(names) - len(repeated) < 3:
            self._log("repeated frames: only %d would be left, all kept" % (len(names) - len(repeated)))
            return []
        kept, skipped = [], []
        for i, name in enumerate(names):
            if i in repeated:
                skipped.append(name)
                self.repeat_of[self.frame_of.pop(name)] = self.frame_of[kept[-1]]
            else:
                kept.append(name)
        self.image_list = os.path.join(self.workspace, "images.txt")
        with open(self.image_list, "w", encoding="utf-8") as fh:
            fh.write("\n".join(kept) + "\n")
        self._log("repeated frames skipped: %d of %d" % (len(skipped), len(names)))
        return skipped

    def _with_repeats(self, frames, matrices):
        """(frame, matrix) of every camera key: a skipped frame shows the same picture as the one it
        repeats, so it gets the same camera instead of one on the way to the next frame."""
        poses = dict(zip(frames, matrices))
        for frame, source in self.repeat_of.items():
            if source in poses:
                poses[frame] = poses[source]
        return sorted(poses.items(), key=lambda pose: pose[0])

    def _reconstruct(self):
        s = self.s
        ws = self.workspace
        total = len(self.frame_of)
        database = os.path.join(ws, "database.db")

        options = [("database_path", database), ("image_path", self.images_dir),
                   ("ImageReader.single_camera", 1), ("ImageReader.camera_model", "SIMPLE_RADIAL")] + SIFT_OPTIONS
        if self.image_list:
            options.append(("image_list_path", self.image_list))
        # Lens Info: Approximate starts from the focal length of the clip's
        # camera, Exact keeps it. Auto keeps the measured focal length of a
        # known phone (from the file's metadata) and otherwise lets COLMAP find it.
        tcam = self.clip.tracking.camera
        self.fixed_focal = []
        self.known_lens = None
        # AT_NO_KNOWN_LENS=1 (development): find the focal length as for an unknown camera.
        if s.focal_mode == 'SEARCH' and self.clip.source == 'MOVIE' and os.environ.get("AT_NO_KNOWN_LENS") != "1":
            device = metadata.read_device(bpy.path.abspath(self.clip.filepath, library=self.clip.library))
            equivalent = lens.known_video_focal(device)
            if equivalent:
                self.known_lens = (device, equivalent)
        if self.known_lens:
            device, equivalent = self.known_lens
            focal_px = lens.px_from_equivalent(equivalent, self.width, self.height)
            options.append(("ImageReader.camera_params", "%.4f,%.4f,%.4f,0" % (
                focal_px, 0.5 * self.width, 0.5 * self.height)))
            self.fixed_focal = [("Mapper.ba_refine_focal_length", 0)]
            self._log("lens: %s, its known focal length %.1f mm equivalent (%.1f px) is kept" % (
                device, equivalent, focal_px))
        elif s.focal_mode in ('FIXED', 'REFINE') and tcam.sensor_width > 0.0 and tcam.focal_length > 0.0:
            focal_px = tcam.focal_length / tcam.sensor_width * self.width
            options.append(("ImageReader.camera_params", "%.4f,%.4f,%.4f,0" % (
                focal_px, 0.5 * self.width, 0.5 * self.height)))
            self._log("lens: starting from %.1f px (%s)" % (focal_px, "fixed" if s.focal_mode == 'FIXED' else "refined"))
            if s.focal_mode == 'FIXED':
                self.fixed_focal = [("Mapper.ba_refine_focal_length", 0)]
        # Without Refine Distortion the radial coefficient stays at zero.
        self.fixed_distortion = [] if s.refine_distortion else [("Mapper.ba_refine_extra_params", 0)]
        kinds = ['SIFT']
        lightglue = False
        if s.colmap_features == 'ALIKED':
            if not colmap_supports_aliked(self.colmap):
                self._log("features: this COLMAP has no ALIKED features (COLMAP 3.13 or later needed): using SIFT")
                self.notes.append(tr("this COLMAP does not have ALIKED: used SIFT"))
            else:
                problem = yield from self._fetch_aliked()
                if problem:
                    self._log("features: no ALIKED models (%s): using SIFT" % problem)
                    self.notes.append(tr("ALIKED models missing (%s): used SIFT") % _fetch_reason(problem))
                else:
                    kinds = ['ALIKED', 'SIFT']
                    # LightGlue is optional and runs only on the graphics card of a CUDA
                    # build: its model is fetched only there, and ALIKED works without it.
                    if s.colmap_lightglue and colmap_has_cuda(self.colmap):
                        problem = yield from self._fetch_aliked(lightglue=True)
                        if problem:
                            self._log("features: no LightGlue model (%s): plain matching" % problem)
                            self.notes.append(tr("LightGlue model missing (%s): used standard solve") %
                                              _fetch_reason(problem))
                        else:
                            lightglue = True
        models = {m[0]: os.path.join(aliked_folder(), m[1]) for m in ALIKED_MODELS}
        dense = bool(getattr(s, "colmap_dense_features", False))
        self.match_extra = DENSE_MATCH_OPTIONS if dense else []
        if dense:
            self._log("features: More Features on (more SIFT points, guided matching)")
        card_failed = False
        for kind in kinds:
            extra = DENSE_SIFT_OPTIONS if dense and kind == 'SIFT' else []
            if kind == 'ALIKED':
                extra = [("FeatureExtraction.type", "ALIKED_N16ROT"),
                         ("AlikedExtraction.n16rot_model_path", models["AlikedExtraction.n16rot_model_path"]),
                         ("AlikedExtraction.min_score", ALIKED_MIN_SCORE),
                         ("AlikedExtraction.max_num_features", ALIKED_MAX_FEATURES)]
            name = tr("COLMAP: finding %s features") % kind
            for gpu in (1, 0):
                # No usable CUDA device: the same on the processor, in a new database.
                if os.path.exists(database):
                    os.remove(database)
                label = "features" + ("_aliked" if kind == 'ALIKED' else "") + ("" if gpu else "_cpu")
                code = yield from self._colmap(label, name + ("" if gpu else " (CPU)"), "feature_extractor",
                                               options + extra + [("FeatureExtraction.use_gpu", gpu)],
                                               0.15, 0.30, total)
                if code == 0 and gpu:
                    found, text = feature_check.features_ok(database, total)
                    if not found:
                        code = 1
                        card_failed = True
                        self.last_error = tr("Graphics card found too few features: ") + text
                        self._log(self.last_error)
                if code == 0:
                    break
            if code == 0:
                break
            if kind == 'ALIKED':
                self._log("ALIKED features failed (%s): using SIFT" % self.last_error)
                self.notes.append(tr("ALIKED did not work: used SIFT"))
        if code != 0:
            raise PipelineError(tr("COLMAP feature extraction failed: %s") % self.last_error)
        self.match_gpu, self.match_cpu = [], []
        if card_failed and not gpu:
            self.match_gpu = None
            self.notes.append(tr("Graphics card failed (is memory full?): used CPU"))
        if kind == 'ALIKED':
            nearest = [("FeatureMatching.type", "ALIKED_BRUTEFORCE"),
                       ("AlikedMatching.bruteforce_model_path", models["AlikedMatching.bruteforce_model_path"])]
            self.match_cpu = nearest
            # The graphics card matches only where it found the features (a CUDA
            # build: elsewhere use_gpu could mean the processor), LightGlue only there.
            card = gpu and colmap_has_cuda(self.colmap)
            self.match_gpu = None
            how = "nearest neighbours on the processor"
            if card and lightglue:
                self.match_gpu = [("FeatureMatching.type", "ALIKED_LIGHTGLUE"),
                                  ("AlikedMatching.lightglue_model_path",
                                   models["AlikedMatching.lightglue_model_path"])]
                how = "LightGlue on the graphics card"
            elif card:
                self.match_gpu = nearest
                how = "nearest neighbours on the graphics card"
            if s.colmap_lightglue and not colmap_has_cuda(self.colmap):
                self.notes.append(tr("LightGlue requires COLMAP with CUDA (NVIDIA card): used standard solve"))
            elif lightglue and not card:
                self.notes.append(tr("ALIKED used CPU, and LightGlue requires a graphics card: used standard solve"))
            self._log("features: ALIKED (score %.2f, up to %d per frame), matched by %s" % (
                ALIKED_MIN_SCORE, ALIKED_MAX_FEATURES, how))

        names = sorted(self.frame_of, key=self.frame_of.get)
        long_shot = total > KEYFRAME_SHOT
        # Every one of the next frames, not only the 2nd, 4th, 8th... (COLMAP's
        # default), so that frames with few features stay connected.
        options = [("database_path", database), ("SequentialMatching.overlap", s.colmap_overlap),
                   ("SequentialMatching.quadratic_overlap", 0)] + MATCH_OPTIONS + self.match_extra
        code = yield from self._colmap_gpu("matching", tr("COLMAP: matching frames"), "sequential_matcher",
                                           options, 0.30, 0.38 if long_shot else 0.40, total)
        if code != 0:
            raise PipelineError(tr("COLMAP matching failed: %s") % self.last_error)

        solve_notes = len(self.notes)  # the notes from here on belong to one solve
        final = yield from self._solve_matched(database, names, long_shot, total)
        text = yield from self._convert(final)
        if self.known_lens and not self.fixed_distortion:
            k1 = _camera_k1(text)
            if abs(k1) > KNOWN_LENS_MAX_K1:
                device, equivalent = self.known_lens
                self._log("the footage does not fit the known lens of %s (%.1f mm needed k1 = %.2f): another camera "
                          "of the phone? Solving again with the focal length searched" % (device, equivalent, k1))
                known, fixed = self.known_lens, self.fixed_focal
                first = os.path.join(ws, "text_known_lens")
                shutil.rmtree(first, ignore_errors=True)
                os.replace(text, first)
                for folder in ("sparse", "sparse_global", "filtering", "bundle_adjustment", "filtering_2",
                               "bundle_adjustment_2", "filter_keyframes", "adjust_keyframes", "registered"):
                    shutil.rmtree(os.path.join(ws, folder), ignore_errors=True)
                self.known_lens = None
                self.fixed_focal = []
                _forget_camera_prior(database)
                first_notes = self.notes[solve_notes:]
                del self.notes[solve_notes:]
                second = None
                try:
                    final = yield from self._solve_matched(database, names, long_shot, total)
                    second = yield from self._convert(final)
                except PipelineError as ex:
                    self._log("the solve with the focal length searched failed (%s)" % ex)
                n1, n2 = _text_model_images(first), _text_model_images(second) if second else 0
                if second and abs(_camera_k1(second)) < abs(k1) and n2 >= 0.9 * n1:
                    text = second
                else:
                    # The first solve stays: the known lens with its distortion.
                    self._log("keeping the solve with the known lens (%d frames; searched focal length: %d frames)"
                              % (n1, n2))
                    self.known_lens, self.fixed_focal = known, fixed
                    self.notes[solve_notes:] = first_notes
                    if second:
                        shutil.rmtree(second, ignore_errors=True)
                    text = os.path.join(ws, "text")
                    shutil.rmtree(text, ignore_errors=True)
                    os.replace(first, text)
            elif abs(k1) > KNOWN_LENS_TRUSTED_K1:
                text = yield from self._without_distortion(text, k1, long_shot)
        return (yield from self._lower_error(text, long_shot))

    def _filter_text(self, source, target, max_error):
        """Text filter (observation_filter) in a separate thread. Generator:
        yield True approx every 0.1 s so Blender UI stays alive; returns filter
        statistics. Exception from thread is raised after it ends and handled
        as in direct call. On generator close (Esc, GeneratorExit) aborts filter
        and waits for thread end: it writes to workspace folder which _cleanup
        will delete immediately, so it cannot keep running in background."""
        job = _TextFilter(source, target, max_error, TIGHTER_MIN_POINTS, 3)
        job.start()
        try:
            while job.is_alive():
                if bpy.app.background:
                    time.sleep(0.1)
                yield True
        finally:
            job.cancel()
            job.join()
        if job.error is not None:
            raise job.error
        return job.stats

    def _lower_error(self, text, long_shot):
        """Stricter outlier limits, one after the other, until the mean error is at the target. Generator
        returning the text model folder: the last model that is still strong enough."""
        limit = {"iterations": FINAL_ITERATIONS, "tolerance": FINAL_TOLERANCE} if long_shot else {}
        smooth_on = bool(getattr(self.s, "colmap_smooth_path", True))
        target_error = TARGET_ERROR_SMOOTH if smooth_on else TARGET_ERROR_NO_SMOOTH
        steps = [px for px in TIGHTER_STEPS if px < self.s.colmap_max_error]
        best, stopped = None, ""
        cancelled = lambda: bool(getattr(self, "cancelled", False))
        try:
            error, start = _model_strength(text, cancelled=cancelled)
            if error <= target_error:
                return text
            total = sum(start.values())
            best, best_error = text, error
            settled = None  # the limit whose next round would change nothing
            seen_count = {}
            for px in steps:
                if px == settled:
                    continue
                seen_count[px] = seen_count.get(px, 0) + 1
                label = "%03d_%d" % (round(100 * px), seen_count[px])
                self._status(0.92, tr("COLMAP: reducing solve error (%.2f px)") % best_error)
                yield True  # pokaz status przed trwajacym 13-28 s filtrem tekstowym
                filtered = os.path.join(self.workspace, "tighter_filter_" + label)
                try:
                    stats = yield from self._filter_text(best, filtered, px)
                    self._log("limit %.1f: filtering: %.0f%% observations kept, min %d pts in frame, %d frames saved" % (
                                  px, 100.0 * stats["share_kept"],
                                  stats["min_points_per_frame"], stats["saved_frames"]))
                except Exception as ex:
                    # Filtr tekstowy jest dodatkowa optymalizacja: przy klopotach z modelem
                    # zostaje sprawdzony point_filtering COLMAP-a (jak przed ta zmiana).
                    self._log("filtering unavailable (%s): COLMAP point_filtering" % ex)
                    filtered = yield from self._filter(
                        best, "tighter_filter_" + label, 0.92, 0.92, max_error=px)
                model = yield from self._adjust(filtered, "tighter_adjust_" + label, tr("COLMAP: reducing solve error"),
                                                0.92, 0.93, **limit)
                new_error, counts = _model_strength(model, cancelled=cancelled)
                share = sum(counts.values()) / max(1, total)
                self._log("limit %.1f px: solve error %.3f -> %.3f px, %.0f%% of the observations, at least %d points "
                          "in a frame" % (px, best_error, new_error, 100.0 * share, min(counts.values(), default=0)))
                if share < TIGHTER_MIN_SHARE:
                    stopped = tr("too few observations would be left")
                elif any(name not in counts for name in start):
                    stopped = "frames would be lost"
                elif any(
                    n >= WEAK_FRAME_POINTS and counts[name] < (
                        0.8 * TIGHTER_MIN_POINTS if n >= TIGHTER_MIN_POINTS else 0.4 * n)
                    for name, n in start.items()
                ):
                    stopped = "a frame would have too few points"
                if stopped:
                    break
                if new_error > best_error - 0.003:
                    settled = px
                if new_error >= best_error:
                    continue
                best, best_error = model, new_error
                if best_error <= target_error:
                    break
        except (PipelineError, OSError, ValueError, IndexError) as ex:
            stopped = str(ex)
            if best is None:
                self._log("solve error not checked (%s)" % ex)
                return text
        if best != text:
            loose = os.path.join(self.workspace, "text_before_tighter")
            try:
                converted = yield from self._convert(best, "text_tighter_final")
            except (PipelineError, OSError) as ex:
                self._log("converting best model failed (%s): keeping previous model" % ex)
                if error > 0.335:
                    self.notes.append(tr("Error %.2f px: further point removal would weaken the result") % error)
                return text
            shutil.rmtree(loose, ignore_errors=True)
            os.replace(text, loose)
            os.replace(converted, text)
        if best_error > 0.335:
            self._log("solve error stays at %.3f px: %s" % (best_error, stopped or "no stricter limit left"))
            self.notes.append(tr("Error %.2f px: further point removal would weaken the result") % best_error)
        return text

    def _without_distortion(self, text, k1, long_shot):
        """Adjust a solve of a known lens again with k1 = 0. Generator returning the text model folder:
        the first solve when this fails or loses frames."""
        self._log("the distortion k1 = %.3f is too large for this known lens, the clip is too short to measure it: "
                  "adjusting again without distortion" % k1)
        first = os.path.join(self.workspace, "text_distorted")
        start = os.path.join(self.workspace, "text_no_distortion")
        for folder in (first, start):
            shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(text, start)
        _clear_distortion(start)
        os.replace(text, first)
        self.fixed_distortion = [("Mapper.ba_refine_extra_params", 0)]
        limit = {"iterations": FINAL_ITERATIONS, "tolerance": FINAL_TOLERANCE} if long_shot else {}
        second = None
        try:
            # Adjusted before the filter: with k1 just set to 0 good points have large errors too.
            model = yield from self._adjust(start, "adjust_no_distortion",
                                            tr("COLMAP: bundle adjustment without distortion"), 0.88, 0.90, **limit)
            model = yield from self._filter(model, "filtering_no_distortion", 0.90, 0.91)
            model = yield from self._adjust(model, "adjust_no_distortion_2",
                                            tr("COLMAP: bundle adjustment without distortion (2)"), 0.91, 0.92, **limit)
            second = yield from self._convert(model)
        except PipelineError as ex:
            self._log("adjusting without distortion failed (%s)" % ex)
        n1, n2 = _text_model_images(first), _text_model_images(second) if second else 0
        if second and n2 >= 0.9 * n1:
            return second
        self._log("keeping the solve with distortion (%d frames; without: %d frames)" % (n1, n2))
        self.fixed_distortion = []
        shutil.rmtree(text, ignore_errors=True)
        os.replace(first, text)
        return text

    def _use_global(self, long_shot):
        mode = self.s.colmap_mapper
        return mode == 'GLOBAL' or (mode == 'AUTO' and long_shot and GLOBAL_FOR_LONG_SHOTS)

    def _finish(self, model, long_shot):
        """Outlier removal and the final bundle adjustment of a model, twice: COLMAP's bundle adjuster has no
        robust loss, so observations that only show up as outliers after the first adjustment would bend
        the camera path. Generator returning the new model folder."""
        limit = {"iterations": FINAL_ITERATIONS, "tolerance": FINAL_TOLERANCE} if long_shot else {}
        filtered = yield from self._filter(model, "filtering", 0.80, 0.82)
        adjusted = yield from self._adjust(filtered, "bundle_adjustment", tr("COLMAP: final bundle adjustment"),
                                           0.82, 0.87, **limit)
        filtered = yield from self._filter(adjusted, "filtering_2", 0.87, 0.88)
        return (yield from self._adjust(filtered, "bundle_adjustment_2", tr("COLMAP: final bundle adjustment (2)"),
                                        0.88, 0.92, **limit))

    def _solve_matched(self, database, names, long_shot, total):
        """Mapping, outlier removal and bundle adjustment of the matched frames. Generator returning the model folder."""
        self.global_tried = False
        candidate = None
        fallback = ""
        if self._use_global(long_shot):
            # All frames at once; the incremental mapper takes over when this misses frames.
            self.global_tried = True
            model = None
            try:
                model = yield from self._map_global(database, 0.40, 0.80, total)
            except PipelineError as ex:
                self._log("global mapping failed (%s): using the incremental mapper" % ex)
                fallback = tr("Global mapper failed")
            if model is not None:
                placeable = connected_frames(database, names)
                if _model_size(model) >= GLOBAL_MIN_SHARE * placeable:
                    self._log("mapping: global model used (%d of %d frames)" % (_model_size(model), total))
                    return (yield from self._finish(model, long_shot))
                self._log("global mapping placed %d of %d frames (%d connected by matches): trying the "
                          "incremental mapper" % (_model_size(model), total, placeable))
                candidate = model
                fallback = tr("Global mapper placed %d frames") % _model_size(model)
        try:
            final = yield from self._solve_incremental(database, names, long_shot, total)
        except PipelineError as ex:
            if candidate is None:
                raise
            self._log("the incremental mapper failed too (%s)" % ex)
            final = None
        if candidate is not None and (final is None or _model_size(candidate) > _model_size(final)):
            # The partial global model has more frames than what the incremental mapper made.
            self._log("mapping: global model used (%d of %d frames)" % (_model_size(candidate), total))
            final = yield from self._finish(candidate, long_shot)
            fallback = ""
        if fallback and self.s.colmap_mapper == 'GLOBAL':
            self.notes.append(fallback + tr(": used incremental"))
        return final

    def _solve_incremental(self, database, names, long_shot, total):
        """The incremental path: all frames, or keyframes first on long shots. Generator returning the model folder."""
        s = self.s
        ws = self.workspace
        if not long_shot:
            model = yield from self._map(database, 0.40, 0.80, total)
            final = yield from self._finish(model, False)
        else:
            # Long shot: the keyframes are reconstructed and adjusted first, then
            # every other frame is placed against their points.
            ids, inliers = read_verified_matches(database)
            # Without the repeated frames there are fewer frames in a second.
            fps = self.clip.fps * len(names) / (len(names) + len(self.repeat_of))
            keys = choose_keyframes(names, ids, inliers, max_keyframe_gap(fps, s.colmap_overlap))
            gaps = np.diff(keys)
            self._log("long shot: %d keyframes (%d-%d frames apart), %d frames placed afterwards" % (
                len(keys), gaps.min(), gaps.max(), total - len(keys)))
            pairs = keyframe_pairs(names, keys, s.colmap_overlap)
            if pairs:
                code = yield from self._match_pairs("match_keyframes", tr("COLMAP: matching keyframes"), database,
                                                    pairs, 0.38, 0.40)
                if code != 0:
                    raise PipelineError(tr("COLMAP matching failed: %s") % self.last_error)
            key_list = os.path.join(ws, "keyframes.txt")
            with open(key_list, "w", encoding="utf-8") as fh:
                fh.writelines(names[k] + "\n" for k in keys)
            model = yield from self._map(database, 0.40, 0.72, len(keys), image_list=key_list)
            if _model_size(model) < len(keys):
                self._log("largest piece: %d of %d keyframes; frames outside it get no camera" % (
                    _model_size(model), len(keys)))
            filtered = yield from self._filter(model, "filter_keyframes", 0.72, 0.73)
            adjusted = yield from self._adjust(filtered, "adjust_keyframes", tr("COLMAP: adjusting the keyframes"),
                                               0.73, 0.76)
            registered = os.path.join(ws, "registered")
            os.makedirs(registered, exist_ok=True)
            code = yield from self._colmap("register", tr("COLMAP: placing the other frames"), "image_registrator", [
                ("database_path", database), ("input_path", adjusted), ("output_path", registered),
                ("Mapper.fix_existing_frames", 1)] + self.fixed_focal + self.fixed_distortion, 0.76, 0.79, total)
            if code != 0 or _model_size(registered) < 2:
                raise PipelineError(tr("COLMAP could not place frames between keyframes: %s") % (self.last_error or tr("no model")))
            final = yield from self._finish(registered, True)
        return final

    def _convert(self, final, name="text"):
        """The model as text files. Generator returning their folder."""
        text = os.path.join(self.workspace, name)
        os.makedirs(text, exist_ok=True)
        code = yield from self._colmap("convert", tr("COLMAP: reading the result"), "model_converter", [
            ("input_path", final), ("output_path", text), ("output_type", "TXT")], 0.92, 0.94)
        if code != 0:
            raise PipelineError(tr("COLMAP could not export result: %s") % self.last_error)
        return text

    def _filter(self, model, label, p0, p1, max_error=None):
        """Remove observations with a large reprojection error. Generator returning the new model folder."""
        out = os.path.join(self.workspace, label)
        os.makedirs(out, exist_ok=True)
        code = yield from self._colmap(label, tr("COLMAP: removing outliers"), "point_filtering", [
            ("input_path", model), ("output_path", out),
            ("max_reproj_error", max_error or self.s.colmap_max_error), ("min_track_len", 3)], p0, p1)
        if code != 0:
            raise PipelineError(tr("COLMAP point filtering failed: %s") % self.last_error)
        return out

    def _adjust(self, model, label, title, p0, p1, iterations=None, tolerance=None):
        """Bundle adjustment. Generator returning the new model folder."""
        out = os.path.join(self.workspace, label)
        os.makedirs(out, exist_ok=True)
        fixed = [("BundleAdjustment.refine_focal_length", 0)] if self.fixed_focal else []
        if self.fixed_distortion:
            fixed.append(("BundleAdjustment.refine_extra_params", 0))
        if iterations:
            fixed.append(("BundleAdjustmentCeres.max_num_iterations", iterations))
        if tolerance:
            fixed.append(("BundleAdjustmentCeres.function_tolerance", tolerance))
        code = yield from self._colmap(label, title, "bundle_adjuster", [
            ("input_path", model), ("output_path", out)] + fixed, p0, p1)
        if code != 0:
            raise PipelineError(tr("COLMAP bundle adjustment failed: %s") % self.last_error)
        return out

    def _smooth_camera(self, data, frames, matrices, counts):
        """The camera matrices without the jitter from frame to frame.

        Moving a camera alone would let the points slide over the footage, so each moved
        camera is turned until its points are back in their places (camera_smooth.hold_view).
        `self.path_offsets` is what is left between each camera and the smooth path, in typical steps.
        """
        self.path_offsets = None
        try:
            lens_px = _intrinsics(data["camera"])
            flip = np.diag([1.0, -1.0, -1.0])
            xyz = data["points"][0]
            name_at = {frame: name for name, frame in self.frame_of.items()}
            raw = np.array([m[:3, 3] for m in matrices])
            turns = [Matrix((m[:3, :3] @ flip).T.tolist()) for m in matrices]  # world to camera, COLMAP's axes
            # The same time on both sides at any frame rate: about an eighth of a second.
            fps = self.clip.fps * len(self.frame_of) / max(1, len(self.frame_of) + len(self.repeat_of))
            half = min(8, max(3, int(round(fps / 8.0)))) if fps > 0.0 else 4
            smooth, quats = camera_smooth.smooth_path(frames, raw, [tuple(r.to_quaternion()) for r in turns],
                                                      counts, SMOOTH_STRENGTH, half)
            views = [data["views"].get(name_at.get(frame), ((), ())) for frame in frames]
            sizes = np.array([len(index) for index, _ in views])

            def _nlerp_qvec(a, b, t):
                a = np.array(a, dtype=np.float64)
                b = np.array(b, dtype=np.float64)
                if np.dot(a, b) < 0.0:
                    b = -b
                q = a + t * (b - a)
                n = np.linalg.norm(q)
                if n < 1e-12:
                    return tuple(a)
                q /= n
                return tuple(q)

            def place(i, share):
                """(error, rotation, position) of a camera moved by `share` of the way to the smooth path."""
                index, xy = views[i]
                rotation, position = np.array(turns[i]), raw[i] + share * (smooth[i] - raw[i])
                weak = 0 < len(index) < SMOOTH_MIN_POINTS
                try:
                    if share and len(index) < SMOOTH_MIN_POINTS:
                        if weak and share < 1.0 and len(index) >= SMOOTH_WEAK_HOLD_POINTS:
                            rotation = camera_smooth.hold_view(lens_px, rotation, position, xyz[index], xy)
                        elif weak and share < 1.0:
                            rotation = _qvec_to_matrix(*_nlerp_qvec(tuple(turns[i].to_quaternion()), quats[i], share))
                        else:
                            rotation = _qvec_to_matrix(*quats[i])  # too few points to turn it by
                    elif share:
                        rotation = camera_smooth.hold_view(lens_px, rotation, position, xyz[index], xy)
                except np.linalg.LinAlgError:
                    if not weak:
                        raise
                    # broken geometry for this one frame: keep the solved camera
                    rotation, position = np.array(turns[i]), raw[i]
                error = camera_smooth.view_error(lens_px, rotation, position, xyz[index], xy) if len(index) else 0.0
                if not np.isfinite(error):
                    if not weak:
                        raise ValueError("frame %d has no valid camera error" % frames[i])
                    # broken geometry for this one frame: keep the solved camera
                    rotation, position = np.array(turns[i]), raw[i]
                    error = camera_smooth.view_error(lens_px, rotation, position, xyz[index], xy) if len(index) else 0.0
                return error, rotation, position

            solved = [place(i, 0.0) for i in range(len(frames))]
            before = np.array([camera[0] for camera in solved])
            # Real motion that the smooth path misses shows as a larger error: go back towards it.
            shares = (1.0, 0.75, 0.5, 0.25, 0.0)
            step = [0] * len(frames)
            chosen = [place(i, 1.0) for i in range(len(frames))]
            # The same observations as in _final_error, so the sum below is the error the user sees.
            total = int(sizes.sum())
            solve_error = self._final_error(data, frames, matrices)
            budget = np.inf
            if solve_error is not None:
                budget = max(SMOOTH_FINAL_ERROR - solve_error, SMOOTH_FINAL_EXTRA)

            def _weak_extra():
                return float(sum(sizes[i] * (chosen[i][0] - before[i])
                                 for i, size in enumerate(sizes) if 0 < size < SMOOTH_MIN_POINTS)) / max(1, total)

            def _back_off_weak():
                i = max((i for i, size in enumerate(sizes)
                         if 0 < size < SMOOTH_MIN_POINTS and shares[step[i]]
                         and sizes[i] * (chosen[i][0] - before[i]) > 0),
                        key=lambda i: sizes[i] * (chosen[i][0] - before[i]), default=None)
                if i is None:
                    return False
                step[i] += 1
                chosen[i] = place(i, shares[step[i]]) if shares[step[i]] else solved[i]
                return True

            # Weak frames stay on the smooth path unless they alone eat too much of the budget.
            while _weak_extra() > 0.5 * budget:
                if not _back_off_weak():
                    break

            # The largest limit per frame that fits. A lower limit only moves cameras further back,
            # so a camera is turned at most once for each share.
            # The frames of a zigzag have a limit of their own, lowered in the same steps.
            zigzag = camera_smooth.zigzag_frames(raw - smooth)
            for limit in [SMOOTH_MAX_ERROR * 0.8 ** k for k in range(20)] + [0.0]:
                allowed = before + limit * np.where(zigzag, SMOOTH_ZIGZAG_ERROR / SMOOTH_MAX_ERROR, 1.0)
                for i, size in enumerate(sizes):
                    while size >= SMOOTH_MIN_POINTS and shares[step[i]] and chosen[i][0] > allowed[i]:
                        step[i] += 1
                        chosen[i] = place(i, shares[step[i]]) if shares[step[i]] else solved[i]
                after = np.array([camera[0] for camera in chosen])
                extra = float(np.sum(sizes * (after - before))) / max(1, total)
                if extra <= budget:
                    break
            else:
                # Last resort: back off the worst weak frames until the whole model fits.
                after = np.array([camera[0] for camera in chosen])
                extra = float(np.sum(sizes * (after - before))) / max(1, total)
                while extra > budget:
                    if not _back_off_weak():
                        raise ValueError("the error would grow by %.3f px" % extra)
                    after = np.array([camera[0] for camera in chosen])
                    extra = float(np.sum(sizes * (after - before))) / max(1, total)
            out = []
            for frame, (_, turned, position) in zip(frames, chosen):
                matrix = np.eye(4)
                matrix[:3, :3] = turned.T @ flip
                matrix[:3, 3] = position
                if not np.all(np.isfinite(matrix)):
                    raise ValueError("frame %d has no valid camera" % frame)
                out.append(matrix)
            steps = np.linalg.norm(np.diff(raw, axis=0), axis=1)
            typical = float(np.median(steps)) if len(steps) else 0.0
            if typical > 0.0:
                self.path_offsets = (np.array([camera[2] for camera in chosen]) - smooth) / typical
            weak_backed = sum(1 for i, size in enumerate(sizes) if 0 < size < SMOOTH_MIN_POINTS and step[i] > 0)
            weak_note = (", %d weak frames backed off" % weak_backed) if weak_backed else ""
            if zigzag.any():
                weak_note += ", up to %.3f px in %d zigzag frames" % (
                    limit * SMOOTH_ZIGZAG_ERROR / SMOOTH_MAX_ERROR, int(zigzag.sum()))
            self._log("camera path smoothed over %d frames on each side: mean point error %.3f -> %.3f px, "
                      "at most %.3f px more in a frame%s" % (
                half, np.average(before, weights=sizes) if sizes.any() else 0.0,
                np.average(after, weights=sizes) if sizes.any() else 0.0, limit, weak_note))
            return out
        except Exception as ex:
            self._log("camera path not smoothed: %s" % ex)
            return matrices

    def _smooth_reliable(self, data, frames, matrices, counts, already=0):
        """(frames, matrices, dropped frames) of the smoothed path without the uncertain cameras.

        Without them the smooth path changes, so it is made again and checked again. A frame
        whose solved camera clearly fits the verified matches better than the filled one comes back.
        """
        solved = dict(zip(frames, matrices))
        count_of = dict(zip(frames, counts))
        gone, trusted = set(), set()
        drops = UNCERTAIN_PASSES
        pairs = None
        try:
            while True:
                kept = [frame for frame in frames if frame not in gone]
                smoothed = self._smooth_camera(data, kept, [solved[f] for f in kept], [count_of[f] for f in kept])
                if gone:
                    better = self._solved_fits_better(data, pairs, sorted(gone), solved, count_of, kept, smoothed)
                    if better:
                        trusted |= better
                        gone -= better
                        continue
                if self.path_offsets is None or drops <= 0:
                    break
                drops -= 1
                keep = pose_filter.uncertain_frames(
                    kept, [np.inf if f in trusted else count_of[f] for f in kept],
                    self.path_offsets.tolist(), already + len(gone))
                if all(keep):
                    break
                if pairs is None:
                    pairs = pair_check.PairMatches(os.path.join(self.workspace, "database.db"))
                gone |= {frame for frame, good in zip(kept, keep) if not good}
        except Exception as ex:
            # Nothing to check the filled cameras with: every frame keeps its own one.
            self._log("uncertain frames not checked: %s" % ex)
            return frames, self._smooth_camera(data, frames, matrices, counts), []
        finally:
            if pairs is not None:
                pairs.close()
        if trusted:
            self._log("uncertain frames kept, their matches fit the solved camera better: %s" % (
                ", ".join(str(frame) for frame in sorted(trusted))))
        return kept, smoothed, sorted(gone)

    def _solved_fits_better(self, data, pairs, gone, solved, count_of, kept, smoothed):
        """The frames of `gone` whose filled camera fits the verified matches clearly worse than
        the solved one, or that have no matches to tell."""
        lens_px = _intrinsics(data["camera"])
        flip = np.diag([1.0, -1.0, -1.0])

        def camera(matrix):
            return (matrix[:3, :3] @ flip).T, matrix[:3, 3]

        name_at = {frame: name for name, frame in self.frame_of.items()}
        final = dict(zip(kept, smoothed))
        filled = self._filled_cameras(kept, smoothed, gone)
        better = set()
        for frame in gone:
            partners = pairs.partners(name_at[frame])
            others = sorted((f for f in kept if name_at[f] in partners), key=lambda f: abs(f - frame))
            others = [f for f in others if count_of[f] >= 50] or others  # frames with a sure camera first
            first, second, _count = pair_check.compare(
                pairs, lens_px, name_at[frame], camera(solved[frame]), camera(filled[frame]),
                [(name_at[f], camera(final[f])) for f in others[:pair_check.MAX_PAIRS]])
            if first is None or second > pair_check.CLEARLY * first:
                better.add(frame)
        return better

    def _filled_cameras(self, frames, matrices, wanted):
        """{frame: matrix} the scene shows in the `wanted` frames: between the camera keys, as Blender does it."""
        keys = self._with_repeats(frames, matrices)
        at = np.array([frame for frame, _ in keys], dtype=np.float64)
        quats = []
        for _, matrix in keys:
            quat = np.array(tuple(Matrix(matrix[:3, :3].tolist()).to_quaternion()))
            quats.append(-quat if quats and quats[-1] @ quat < 0.0 else quat)
        quats = np.array(quats)
        places = np.array([matrix[:3, 3] for _, matrix in keys])
        out = {}
        for frame in wanted:
            quat = np.array([np.interp(frame, at, quats[:, k]) for k in range(4)])
            matrix = np.eye(4)
            matrix[:3, :3] = _qvec_to_matrix(*(quat / np.linalg.norm(quat)))
            matrix[:3, 3] = [np.interp(frame, at, places[:, k]) for k in range(3)]
            out[frame] = matrix
        return out

    def _final_error(self, data, frames, matrices, filled=False):
        """Mean error (px) of the observations in the frames with a camera of their own, or None.
        With `filled` also of the solved frames that were left out, with the camera filled in there."""
        if data["camera"][0] not in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            return None
        try:
            lens_px = _intrinsics(data["camera"])
            flip = np.diag([1.0, -1.0, -1.0])
            final = dict(zip(frames, matrices))
            if filled:
                solved = {self.frame_of[name] for name in data["poses"] if name in self.frame_of}
                final.update(self._filled_cameras(frames, matrices, sorted(solved - set(final))))
            total, count = 0.0, 0
            for name in data["poses"]:
                index, xy = data["views"].get(name, ((), ()))
                matrix = final.get(self.frame_of.get(name))
                if len(index) == 0 or matrix is None:
                    continue
                total += len(index) * camera_smooth.view_error(
                    lens_px, (matrix[:3, :3] @ flip).T, matrix[:3, 3], data["points"][0][index], xy)
                count += len(index)
            return total / count if count and np.isfinite(total) else None
        except Exception as ex:
            self._log("final solve error not measured: %s" % ex)
            return None

    def _filled_median(self, data, frames, matrices):
        """Median error (px) of the observations in the solved frames that were left out, with the camera
        filled in there, or None. One point next to the camera can spoil their mean, not this."""
        try:
            lens_px = _intrinsics(data["camera"])
            flip = np.diag([1.0, -1.0, -1.0])
            name_at = {self.frame_of[name]: name for name in data["poses"] if name in self.frame_of}
            errors = [np.zeros(0)]
            for frame, matrix in self._filled_cameras(frames, matrices, sorted(set(name_at) - set(frames))).items():
                index, xy = data["views"].get(name_at[frame], ((), ()))
                if len(index):
                    shown = camera_smooth._project(lens_px, (matrix[:3, :3] @ flip).T, matrix[:3, 3],
                                                   data["points"][0][index])[1]
                    errors.append(np.linalg.norm(shown - xy, axis=1))
            errors = np.concatenate(errors)
            return float(np.median(errors)) if len(errors) else None
        except Exception as ex:
            self._log("error of the filled frames not measured: %s" % ex)
            return None

    def _import(self, folder):
        s = self.s
        scene = self.scene
        clip = self.clip
        self._status(0.95, tr("Building the scene and the point cloud"))
        yield True
        data = read_model(folder)
        f, cx, cy, k1, k2 = _intrinsics(data["camera"])

        # COLMAP cameras look along +Z with +Y down; Blender cameras along -Z with +Y up.
        flip = np.diag([1.0, -1.0, -1.0])
        frames, matrices = [], []
        for name, (rot, trans) in data["poses"].items():
            frame = self.frame_of.get(name)
            if frame is None:
                continue
            world = np.eye(4)
            world[:3, :3] = rot.T @ flip
            world[:3, 3] = -rot.T @ trans
            frames.append(frame)
            matrices.append(world)
        if len(frames) < 2:
            raise PipelineError(tr("COLMAP placed camera on less than 2 frames"))
        order = np.argsort(frames)
        frames = [frames[i] for i in order]
        matrices = [matrices[i] for i in order]
        count_by_frame = {}
        for image_id, (count, _error) in data["seen"].items():
            frame = self.frame_of.get(data["names"].get(image_id))
            if frame is not None:
                count_by_frame[frame] = count
        counts = [count_by_frame.get(frame, 0) for frame in frames]
        keep = pose_filter.reliable_frames(frames, counts)
        dropped = [frame for frame, kept in zip(frames, keep) if not kept]
        if dropped:
            self._log("dropping blurred frames: %s" % ", ".join(str(frame) for frame in dropped))
            self.notes.append(tr("blurred frames filled in: %d") % len(dropped))
        frames = [frame for frame, kept in zip(frames, keep) if kept]
        matrices = [matrix for matrix, kept in zip(matrices, keep) if kept]
        # After the blurred frames are gone, before anything uses the path. The skipped
        # repeated frames copy these cameras when the keys are written (_with_repeats).
        uncertain = []
        if getattr(s, "colmap_smooth_path", True):
            frames, matrices, uncertain = self._smooth_reliable(
                data, frames, matrices, [count for count, kept in zip(counts, keep) if kept], len(dropped))
            if uncertain:
                self._log("dropping uncertain frames: %s" % ", ".join(str(frame) for frame in uncertain))
                self.notes.append(tr("uncertain frames filled in: %d") % len(uncertain))
        final_error = self._final_error(data, frames, matrices)
        filled_error = self._final_error(data, frames, matrices, filled=True)
        cam_pos = np.array([m[:3, 3] for m in matrices])
        cam_up = np.array([m[:3, 1] for m in matrices])
        cam_fwd = np.array([-m[:3, 2] for m in matrices])

        xyz, rgb, err, length = data["points"]
        if len(xyz) == 0:
            raise PipelineError(tr("COLMAP returned no points"))
        try:
            from . import parallax
            frame_to_cam = {frame: index for index, frame in enumerate(frames)}
            image_to_cam = {}
            for image_id, name in data["names"].items():
                frame = self.frame_of.get(name)
                if frame in frame_to_cam:
                    image_to_cam[image_id] = frame_to_cam[frame]
            tracks_frames = []
            for track in data["tracks"]:
                tracks_frames.append([
                    image_to_cam[int(image_id)]
                    for image_id in track
                    if int(image_id) in image_to_cam
                ])
            enough, median_angle = parallax.enough_parallax(xyz, cam_pos, tracks_frames)
            self._log("camera motion check: median ray angle %.2f degrees (%s)" % (
                median_angle, "enough" if enough else "too little"))
            if not enough:
                self.notes.append(
                    tr("Camera barely moved: walls and depth may be incorrect, record video walking a few steps")
                )
        except Exception as ex:
            self._log("camera motion check skipped: %s" % ex)
        observations = max(1, int(length.sum()))
        mean_error = float((err * length).sum() / observations)
        if final_error is not None:
            self._log("solve error %.3f px, with the final camera path %.3f px" % (mean_error, final_error))
            mean_error = final_error
        filled_count = len(self.frame_of) - len(frames)  # without a camera of their own, also those COLMAP left out
        if filled_error is not None:
            median = self._filled_median(data, frames, matrices)
            self._log("error with the filled frames too: %.3f px (%d filled frames%s)" % (
                filled_error, filled_count, "" if median is None else ", their median error %.2f px" % median))

        # Lens: the clip's camera follows COLMAP, so the footage in the camera
        # background is undistorted the same way.
        tcam = clip.tracking.camera
        sensor = tcam.sensor_width if tcam.sensor_width > 0.0 else 36.0
        tcam.focal_length = f * sensor / self.width
        tcam.distortion_model = 'POLYNOMIAL'
        tcam.k1, tcam.k2, tcam.k3 = k1, k2, 0.0
        tcam.principal_point_pixels = (cx, self.height - cy)

        root, cam_ob = scene_setup.ensure_rig(scene, clip, s, solver=False)
        cam = cam_ob.data
        cam.type = 'PERSP'
        cam.sensor_fit = 'HORIZONTAL'
        cam.sensor_width = sensor
        cam.lens = f * sensor / self.width
        # Same convention as Blender's own solver: shift in units of the width,
        # principal point measured from the bottom left corner.
        cam.shift_x = (0.5 * self.width - cx) / self.width
        cam.shift_y = (0.5 * self.height - (self.height - cy)) / self.width
        scene_setup.setup_background(cam, clip)

        if cam_ob.animation_data is not None:
            cam_ob.animation_data_clear()
        cam_ob.matrix_parent_inverse = Matrix.Identity(4)
        cam_ob.scale = (1.0, 1.0, 1.0)
        cam_ob.rotation_mode = 'QUATERNION'
        previous = None
        for frame, matrix in self._with_repeats(frames, matrices):
            basis = Matrix(matrix.tolist())
            quat = basis.to_quaternion()
            if previous is not None and previous.dot(quat) < 0.0:
                quat.negate()
            previous = quat
            cam_ob.location = basis.translation
            cam_ob.rotation_quaternion = quat
            scene_frame = frame + clip.frame_start - 1
            cam_ob.keyframe_insert("location", frame=scene_frame)
            cam_ob.keyframe_insert("rotation_quaternion", frame=scene_frame)
        # Straight between the keys: Blender's curves would bulge where frames have no camera.
        _linear_keys(cam_ob)

        orientation = "Orientation unchanged"
        if s.auto_orient:
            orientation = scene_setup.orient_root(root, s, cam_pos, cam_up, cam_fwd, xyz, tripod=False)
        keep = err <= s.cloud_max_error if s.cloud_max_error > 0.0 else np.ones(len(err), dtype=bool)
        colors = rgb[keep] if s.use_footage_colors else None
        ranges = point_ranges(data["tracks"], data["names"], self.frame_of)
        scene_setup.set_cloud(scene, clip, s, xyz[keep].astype(np.float32), err[keep], colors, solver=False,
                              ranges=ranges[keep])
        scene_setup.set_path(scene, clip, s, cam_pos, solver=False, up=cam_up, forward=cam_fwd, frames=frames)
        scene_setup.fit_clipping(cam, root, xyz, cam_pos)

        equivalent = lens.equivalent_from_px(f, self.width, self.height)
        s.result_valid = True
        scene_setup.mark_new_solve(s)
        self.solved = True
        s.result_engine = 'COLMAP'
        s.solved_clip = self.clip
        s.result_error = mean_error
        s.result_filled = filled_count
        s.result_frames = len(self.frame_of)
        s.result_tracks = len(xyz)
        s.result_points = int(keep.sum())
        s.result_message = orientation
        repeats = tr(" (skipped duplicate frames: %d)") % len(self.repeat_of) if self.repeat_of else ""
        if len(frames) < len(self.frame_of):
            # Frames without a camera are interpolated between their neighbours' keys.
            s.result_message = tr("Camera on %d of %d frames%s. %s") % (
                len(frames), len(self.frame_of), repeats, orientation)
        # Per-frame quality (error graph) and the stretches that hold less well.
        id_of = {name: image_id for image_id, name in data["names"].items()}
        name_at = {fr: n for n, fr in self.frame_of.items() if n in id_of}
        q_frames, q_err, q_count = [], [], []
        for frame in frames:
            count, error = data["seen"].get(id_of.get(name_at.get(frame), -1), (0, 0.0))
            q_frames.append(frame + clip.frame_start - 1)
            q_err.append(error)
            q_count.append(count)
        scene_setup.store_frame_quality(cam_ob, q_frames, q_err, q_count)
        # The uncertain frames have no camera of their own: always a weaker place.
        filled = [frame + clip.frame_start - 1 for frame in uncertain]
        rows = sorted(list(zip(q_frames, q_err, q_count)) + [(frame, np.inf, 0) for frame in filled])
        weak = scene_setup.weak_frames(*zip(*rows))
        if weak:
            self._log("weaker frames (few points or higher error): %s" % weak)
            self.notes.append(tr("Weaker frames: %s") % weak)
        if self.notes:
            s.result_message = "%s. %s" % ("; ".join(self.notes), s.result_message)
        s.result_focal_eq = equivalent
        s.result_lens = lens.describe(equivalent)
        if self.known_lens:
            s.result_lens = tr("Known phone lens (preserved)")
        s.result_distortion = lens.describe_distortion(k1, k2)
        s.result_device = ""
        if clip.source == 'MOVIE':
            s.result_device = metadata.read_device(bpy.path.abspath(clip.filepath, library=clip.library))
        scene.frame_set(self.sfra + clip.frame_start - 1)
        self.summary = tr("COLMAP: solve error %.2f px, camera on %d of %d frames%s, filled-in: %d, %d points, "
                          "lens equivalent %.1f mm") % (
            mean_error, len(frames), len(self.frame_of), repeats, filled_count, int(keep.sum()), equivalent)
        self._log("done: %s (%s)" % (self.summary, orientation))
        self._status(1.0, tr("Done"))
        yield False

    def _cleanup(self):
        if self.workspace is None:
            return
        if self.s.colmap_keep_files:
            keep_workspace(self.workspace)  # also when switched on during the run
        if (self.succeeded or getattr(self, "cancelled", False)) and not self.s.colmap_keep_files:
            shutil.rmtree(self.workspace, ignore_errors=True)
            parent = os.path.dirname(self.workspace)
            try:
                os.rmdir(parent)  # only when empty
            except OSError:
                pass
        elif not self.succeeded:
            if not self.s.colmap_keep_files:
                images = os.path.join(self.workspace, "images")
                if os.path.abspath(getattr(self, "images_dir", "") or "") == os.path.abspath(images):
                    shutil.rmtree(images, ignore_errors=True)  # frames exported from a movie
                shutil.rmtree(os.path.join(self.workspace, "blender_user"), ignore_errors=True)
                for name in ("database.db", "database.db-wal", "database.db-shm"):
                    try:
                        os.remove(os.path.join(self.workspace, name))
                    except OSError:
                        pass
            self._log("COLMAP logs kept for inspection: %s" % self.workspace)
