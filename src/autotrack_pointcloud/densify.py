# SPDX-License-Identifier: GPL-3.0-or-later
"""Densify: add many more points to the point cloud of a solved shot.

Around a number of key frames a dense set of extra features is detected and
tracked for a short while in both directions. The camera is already known, so
these tracks are triangulated directly (no new solve) and only the points that
are seen under a large enough angle and reproject precisely are kept. The
helper tracks are removed from the clip again.
"""

import math
import time

import bpy
import numpy as np

from .i18n import tr
from . import geometry
from . import scene_setup
from .utils import PipelineError, gather_positions

_SETTINGS = (
    "default_motion_model", "default_pattern_match", "default_pattern_size", "default_search_size",
    "default_correlation_min", "use_default_brute", "use_default_normalization", "use_default_mask",
    "default_frames_limit", "default_margin",
)
MAX_AUTO_RANGE = 60
MIN_OBSERVATIONS = 6
# Per-point statistics of the last run (used by the tests).
LAST_DEBUG = {}


class DensifyMixin:
    """Densify methods of pipeline.Pipeline."""

    def _dense_range(self, key, frames, cam_pos, cam_rot, sparse, model):
        """Frames to track in each direction so that most points are seen under
        the wanted angle from the two ends of the range.

        Measured on the solved points that are visible on the key frame, so a
        camera that moves towards the scene (little parallax near the centre of
        the image) gets a longer range than one that moves sideways.
        """
        s = self.s
        if s.densify_range > 0:
            return max(s.densify_range, (MIN_OBSERVATIONS + 1) // 2)
        i = int(np.argmin(np.abs(frames - key)))
        points = sparse
        if len(points):
            proj, depth = geometry.reproject(points, cam_rot[i:i + 1], cam_pos[i:i + 1], model)
            proj, depth = proj[:, 0], depth[:, 0]
            visible = ((depth > 0.0) & (proj[:, 0] >= 0.0) & (proj[:, 0] < self.width)
                       & (proj[:, 1] >= 0.0) & (proj[:, 1] < self.height))
            if visible.sum() >= 8:
                points = points[visible]
        if len(points) == 0:
            return 20
        wanted = math.radians(s.densify_parallax)
        for radius in range(4, MAX_AUTO_RANGE + 1):
            a = cam_pos[int(np.argmin(np.abs(frames - (key - radius))))] - points
            b = cam_pos[int(np.argmin(np.abs(frames - (key + radius))))] - points
            cos = (a * b).sum(axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-20)
            if float(np.median(np.arccos(np.clip(cos, -1.0, 1.0)))) >= wanted:
                return radius
        return MAX_AUTO_RANGE

    def _dense_detect(self, key, covered, reader):
        """Create helper tracks for new features on frame `key`.

        Uses our own corner detector: the detect operator of Blender becomes
        extremely slow with thousands of features. Returns (tracks, colors).
        """
        s = self.s
        width, height = self.width, self.height
        image = reader.read(key)
        if image is None:
            # The footage cannot be read directly: fall back to the operator.
            tracks = self._detect(key, covered, s.densify_features, target=s.densify_features, spacing_first=True)
            return tracks, None
        h, w = image.shape[:2]
        gray = image[..., 0] * 0.299 + image[..., 1] * 0.587 + image[..., 2] * 0.114
        step = 2 if max(w, h) > 2600 else 1
        if step > 1:
            gray = gray[:h - h % step, :w - w % step]
            gray = gray.reshape(gray.shape[0] // step, step, gray.shape[1] // step, step).mean(axis=(1, 3))
        sx = width / gray.shape[1]
        sy = height / gray.shape[0]
        target = max(1, s.densify_features)
        spacing = 0.92 * math.sqrt(width * height / target)
        min_spacing = max(6.0, 8.0 * max(width, height) / 1920.0)
        cov = np.asarray(covered, dtype=np.float32) / np.array([sx, sy], dtype=np.float32)
        pts = geometry.detect_corners(gray, spacing / sx, self.detect_margin / sx, cov)
        # Flat areas and places that already have points leave cells empty:
        # tighten the grid until the wanted number of features is reached.
        for _ in range(3):
            if len(pts) >= 0.8 * target or spacing <= min_spacing:
                break
            spacing = max(min_spacing, spacing * max(0.6, math.sqrt(max(len(pts), 1) / target)))
            pts = geometry.detect_corners(gray, spacing / sx, self.detect_margin / sx, cov)
        if len(pts) > 1.1 * target:
            # Too many after tightening: thin out evenly.
            pick = np.random.default_rng(key).choice(len(pts), size=target, replace=False)
            pts = pts[np.sort(pick)]
        pts = pts * np.array([sx, sy], dtype=np.float32)

        # Colours at the features (the frame buffer is reused by the reader).
        px = np.clip((pts[:, 0] / width * w).astype(np.int32), 1, w - 2)
        py = np.clip((pts[:, 1] / height * h).astype(np.int32), 1, h - 2)
        colors = np.zeros((len(pts), 3), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                colors += image[py + dy, px + dx, :3]
        colors /= 9.0
        if reader.is_linear:
            colors = geometry.linear_to_srgb(colors)

        tracks = []
        new_track = self.tobj.tracks.new
        for x, y in pts:
            self.dense_counter += 1
            track = new_track(name="atd.%06d" % self.dense_counter, frame=key)
            marker = track.markers.find_frame(key, exact=True)
            marker.co = (float(x) / width, float(y) / height)
            tracks.append(track)
        return tracks, colors

    def _densify(self):
        s = self.s
        clip = self.clip
        tobj = self.tobj
        ts = self.tracking.settings
        rec = tobj.reconstruction
        if not rec.is_valid or len(rec.cameras) < 3:
            raise PipelineError(tr("There is no camera solve yet: run Track & Solve first"))
        if ts.use_tripod_solver:
            raise PipelineError(tr("A tripod shot has no depth, there is nothing to densify"))
        model = scene_setup.camera_model(clip)
        if model is None:
            raise PipelineError(tr("Densify supports the Polynomial lens distortion model only. Set the lens distortion of the clip to Polynomial and run Track & Solve again"))

        width, height = self.width, self.height
        frames, cam_rot, cam_pos = scene_setup.camera_matrices(clip)
        index = {int(f): i for i, f in enumerate(frames)}
        lo_frame, hi_frame = int(frames.min()), int(frames.max())

        base = list(tobj.tracks)
        sparse = np.array([t.bundle[:] for t in base if t.has_bundle], dtype=np.float64).reshape(-1, 3)

        # What the cloud holds now. Points added by an earlier Densify count as
        # covered, so running it twice does not duplicate them.
        cloud = s.cloud_object
        if cloud is None or cloud.type != 'MESH' or len(cloud.data.vertices) == 0:
            scene_setup.build_cloud(self.scene, clip, s)
            cloud = s.cloud_object
        old_pos, old_err, old_col, old_dense = scene_setup.read_cloud(cloud.data)
        dense_pos = [old_pos[old_dense].astype(np.float64)]
        new_pos, new_err, new_col = [], [], []
        debug_angle, debug_count = [], []

        picks = np.linspace(0, len(frames) - 1, s.densify_keyframes + 2)[1:-1]
        keys = sorted({int(frames[int(round(p))]) for p in picks})

        saved = {name: getattr(ts, name) for name in _SETTINGS}
        # Affine tracking costs about the same as translation only here, and
        # puts the points twice as close to the real surfaces.
        ts.default_motion_model = 'Affine'
        ts.default_pattern_match = 'KEYFRAME'
        ts.default_pattern_size = self.pattern
        ts.default_search_size = self.search
        ts.default_correlation_min = max(0.8, s.correlation_min)
        ts.use_default_brute = True
        ts.use_default_normalization = False
        ts.use_default_mask = False
        ts.default_frames_limit = 0
        ts.default_margin = self.track_margin
        self.det_distance = None
        self.det_threshold = None
        self.dense_counter = 0

        reader = scene_setup.FrameReader(clip)
        batch = []
        added = 0
        self._log("densify: %d key frames %s, %d features each" % (len(keys), keys, s.densify_features))
        try:
            for ki, key in enumerate(keys):
                radius = self._dense_range(key, frames, cam_pos, cam_rot, sparse, model)
                lo = max(lo_frame, key - radius)
                hi = min(hi_frame, key + radius)
                base_progress = ki / len(keys)
                self._set_frame(key)
                self._status(base_progress, tr("Densify %d / %d: detecting features") % (ki + 1, len(keys)))
                yield True

                # Image positions that already have a point.
                covered = [self._marker_px(base, key)]
                known = np.vstack(dense_pos)
                if len(known):
                    i = index[key]
                    proj, depth = geometry.reproject(known, cam_rot[i:i + 1], cam_pos[i:i + 1], model)
                    proj = proj[:, 0]
                    inside = ((depth[:, 0] > 0.0) & (proj[:, 0] >= 0.0) & (proj[:, 0] < width)
                              & (proj[:, 1] >= 0.0) & (proj[:, 1] < height))
                    covered.append(proj[inside].astype(np.float32))
                t_start = time.perf_counter()
                batch, batch_colors = self._dense_detect(key, np.vstack(covered), reader)
                if not batch:
                    continue
                t_detect = time.perf_counter()

                span = max(1, hi - lo)
                done = 0
                for direction in (1, -1):
                    limit = hi if direction > 0 else lo
                    self._set_frame(key)
                    alive = list(batch)
                    self._select_only(alive)
                    frame = key
                    while alive and frame != limit:
                        self._call(bpy.ops.clip.track_markers, backwards=direction < 0, sequence=False)
                        frame += direction
                        done += 1
                        self._set_frame(frame)
                        survivors = []
                        for track in alive:
                            marker = track.markers.find_frame(frame, exact=True)
                            if marker is not None and not marker.mute:
                                survivors.append(track)
                            else:
                                track.select = False
                        alive = survivors
                        self._status(base_progress + (done / span) / len(keys),
                                     tr("Densify %d / %d: tracking %d points, frame %d") % (
                                         ki + 1, len(keys), len(alive), frame))
                        yield False

                t_track = time.perf_counter()
                positions = gather_positions(batch, lo, hi, width, height)
                solved = [f for f in range(lo, hi + 1) if f in index]
                cols = [f - lo for f in solved]
                cams = [index[f] for f in solved]
                result = geometry.triangulate_tracks(positions[:, cols], cam_rot[cams], cam_pos[cams], model)
                keep = (result["ok"] & (result["count"] >= MIN_OBSERVATIONS)
                        & (result["error"] <= s.densify_max_error) & (result["angle"] >= s.densify_min_angle))
                points = result["points"][keep]
                if len(points):
                    if batch_colors is not None:
                        colors = batch_colors[keep]
                    else:
                        colors = np.full((len(points), 3), 0.5, dtype=np.float32)
                    new_pos.append(points)
                    new_err.append(result["error"][keep])
                    new_col.append(colors)
                    debug_angle.append(result["angle"][keep])
                    debug_count.append(result["count"][keep])
                    dense_pos.append(points)
                    added += len(points)
                t_points = time.perf_counter()
                tracked = len(batch)
                finished, batch = batch, []
                self._delete(finished)
                del finished
                t_end = time.perf_counter()
                short = int((result["count"] < MIN_OBSERVATIONS).sum())
                flat = int(((result["count"] >= MIN_OBSERVATIONS) & (result["angle"] < s.densify_min_angle)).sum())
                self._log("densify key frame %d (+/- %d frames): %d tracked, %d points kept "
                          "(%d lost early, %d with too little parallax, %d imprecise) "
                          "[detect %.1fs, track %.1fs, clean up %.1fs]" % (
                              key, radius, tracked, len(points), short, flat,
                              tracked - len(points) - short - flat, t_detect - t_start, t_track - t_detect,
                              t_end - t_points))
        finally:
            if batch:
                self._delete(batch)
            self._select_exactly([])
            for name, value in saved.items():
                setattr(ts, name, value)
            reader.close()

        if added:
            LAST_DEBUG["angle"] = np.concatenate(debug_angle)
            LAST_DEBUG["count"] = np.concatenate(debug_count)
            pos = np.vstack([old_pos] + new_pos).astype(np.float32)
            err = np.concatenate([old_err] + new_err).astype(np.float32)
            dense = np.concatenate([old_dense, np.ones(added, dtype=bool)])
            colors = None
            if s.use_footage_colors:
                if old_col is None:
                    old_col = np.full((len(old_pos), 3), 0.5, dtype=np.float32)
                colors = np.clip(np.vstack([old_col] + new_col), 0.0, 1.0)
            ranges = None
            if s.cloud_object is not None and s.cloud_object.type == 'MESH':
                old_ranges = scene_setup.read_ranges(s.cloud_object.data)
                if len(old_ranges) == len(old_pos):
                    ranges = np.vstack([old_ranges, np.zeros((added, 2), dtype=np.int32)])
            scene_setup.set_cloud(self.scene, clip, s, pos, err, colors, dense, ranges=ranges)
            s.result_points = len(pos)
        total = len(old_pos) + added
        self._set_frame(self.sfra)
        self.summary = tr("Densify added %d points (%d in total)") % (added, total)
        if not added:
            self.summary += tr(". Nothing was added: try more Points / Frame or Key Frames, or a lower Min Angle")
        self._log(self.summary)
        self._status(1.0, tr("Done"))
        yield False
