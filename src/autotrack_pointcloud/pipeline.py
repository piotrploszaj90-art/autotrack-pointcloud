# SPDX-License-Identifier: GPL-3.0-or-later
"""The Track & Solve pipeline.

The pipeline is a generator: every `yield` hands control back to the caller
(the modal operator), so the interface stays alive and the job can be
cancelled. All bpy.ops.clip operators are expected to run inside a Movie Clip
Editor context override provided by the caller.
"""

import math
import time

import bpy
import numpy as np

from .i18n import tr
from . import geometry
from . import lens
from . import metadata
from . import scene_setup
from .densify import DensifyMixin
from .solver import SolveMixin, MIN_SOLVE_TRACKS, LONG_SHOT_FRAMES
from .utils import PipelineError, log, camera_tracking_object, marker_arrays, gather_positions, missing_file

MIN_DETECT_THRESHOLD = 0.0002
MIN_ALIVE_TRACKS = 12
# The cost of the solve grows with tracks x frames. Long shots with many short
# tracks are therefore thinned to this many tracks before the solve.
MAX_SOLVE_TRACKS = 800
GRID_CELLS = 8


def _odd(value):
    value = int(round(value))
    return value if value % 2 else value + 1


MIN_LONG_SHOT_TRACKS = 250


def solve_track_budget(frames):
    """Tracks kept for the solve: MAX_SOLVE_TRACKS up to LONG_SHOT_FRAMES, fewer for longer shots."""
    if frames <= LONG_SHOT_FRAMES:
        return MAX_SOLVE_TRACKS
    return max(MIN_LONG_SHOT_TRACKS, int(MAX_SOLVE_TRACKS * LONG_SHOT_FRAMES / frames))


def too_few_frames_message(scene, clip, use_scene_range, minimum, film_too_short):
    """The error text: blames the scene range only when the film itself is long enough."""
    duration = max(1, clip.frame_duration)
    if not use_scene_range or duration < minimum:
        return film_too_short
    return tr("Scene range %d-%d covers too few frames of the film, which is on scene frames %d-%d. "
              "Change the scene range or turn off \"Scene Range\"") % (
        scene.frame_start, scene.frame_end, clip.frame_start, clip.frame_start + duration - 1)


class Pipeline(SolveMixin, DensifyMixin):
    def __init__(self, scene, clip, settings, clip_ctx, mode='FULL'):
        self.scene = scene
        self.clip = clip
        self.s = settings
        self.ctx = clip_ctx
        self.mode = mode
        self.tracking = clip.tracking
        self.width, self.height = clip.size
        # Sizes and thresholds were tuned on 1920-wide landscape footage. They
        # follow the long side, so a portrait phone clip (1080 x 1920) gets the
        # same pattern and search sizes as the same clip in landscape.
        self.long_side = max(self.width, self.height)
        self.rng = np.random.default_rng(20240229)
        self.progress = 0.0
        self.message = ""
        self.last_error = ""
        self.det_distance = None
        self.solved = False  # the new camera is in the scene
        self.det_threshold = None
        self.final_error = 0.0
        self.summary = ""
        self.missing = None  # file whose absence ends the footage
        self.passes_left = 0
        self.pass_index = 0
        self.initial_bundles = 0
        self.tripod_used = False
        self.t0 = time.time()

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    def _status(self, progress, message):
        self.progress = progress
        self.message = message

    def _log(self, text):
        log("%6.1fs  %s" % (time.time() - self.t0, text))

    def _call(self, op, **kwargs):
        try:
            return 'FINISHED' in op(**kwargs)
        except RuntimeError as ex:
            self.last_error = str(ex).strip().replace("Error: ", "")
            return False

    def _set_frame(self, clip_frame):
        scene_frame = clip_frame + self.clip.frame_start - 1
        if self.scene.frame_current != scene_frame:
            self.scene.frame_current = scene_frame
        space = self.ctx.space()
        if space is not None:
            space.clip_user.frame_current = scene_frame

    def _delete(self, tracks):
        if not tracks:
            return
        self._select_exactly(tracks)
        self._delete_selected()

    def _delete_selected(self):
        try:
            bpy.ops.clip.delete_track(confirm=False)
        except TypeError:
            bpy.ops.clip.delete_track()
        except RuntimeError as ex:
            self.last_error = str(ex)

    def _select_exactly(self, tracks):
        """Select exactly these tracks.

        select_all only reaches the tracks the clip editor shows. With the
        disabled markers hidden, a track kept its old selection and was then
        tracked or deleted by mistake, so every track is set explicitly.
        """
        wanted = {track.as_pointer() for track in tracks}
        for track in self.tobj.tracks:
            track.select = track.as_pointer() in wanted

    def _select_only(self, tracks):
        self._select_exactly(tracks)

    def _marker_px(self, tracks, frame):
        pts = np.full((len(tracks), 2), np.nan, dtype=np.float32)
        for i, track in enumerate(tracks):
            marker = track.markers.find_frame(frame, exact=True)
            if marker is not None:
                pts[i] = marker.co
        pts[:, 0] *= self.width
        pts[:, 1] *= self.height
        return pts

    def _bundle_tracks(self):
        return [t for t in self.tobj.tracks if t.has_bundle]

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    def run(self):
        yield from self._prepare()
        if self.mode == 'DENSIFY':
            yield from self._densify()
            return
        if self.mode == 'FULL':
            yield from self._track_forward()
            if self.s.track_backwards:
                yield from self._track_backward()
            yield from self._prefilter()
            yield from self._thin_for_solve()
        ts = self.tracking.settings
        before = ts.use_tripod_solver, ts.use_keyframe_selection
        done = False
        try:
            yield from self._solve()
            yield from self._finish()
            done = True
        finally:
            # Esc or an error during the tripod attempt must not leave the clip on the tripod solver.
            if not done:
                ts.use_tripod_solver, ts.use_keyframe_selection = before

    def _prepare(self):
        s = self.s
        clip = self.clip
        tracking = self.tracking
        if self.width <= 0 or self.height <= 0:
            raise PipelineError(tr("The clip has no readable frames"))

        index, self.tobj = camera_tracking_object(clip)
        tracking.active_object_index = index

        duration = max(1, clip.frame_duration)
        if s.use_scene_range:
            self.sfra = max(1, self.scene.frame_start - clip.frame_start + 1)
            self.efra = min(duration, self.scene.frame_end - clip.frame_start + 1)
        else:
            self.sfra, self.efra = 1, duration
        self.missing = missing_file(clip, self.efra)
        if self.efra - self.sfra + 1 < 5:
            raise PipelineError(too_few_frames_message(
                self.scene, clip, s.use_scene_range, 5,
                tr("At least 5 frames are needed (found %d)") % max(0, self.efra - self.sfra + 1)))

        # Tracking time grows with the fourth power of this factor, so it is
        # capped: 4K footage is tracked with the sizes of 2.7K footage.
        scale = min(self.long_side / 1920.0, 1.4) if s.scale_with_resolution else 1.0
        self.pattern = _odd(max(9, s.pattern_size * scale))
        self.search = _odd(max(self.pattern + 16, s.search_size * scale))
        self.track_margin = self.pattern // 2 + 2
        self.detect_margin = max(12, self.pattern)

        ts = tracking.settings
        ts.speed = 'FASTEST'
        if self.mode == 'FULL':
            ts.default_motion_model = s.motion_model
            ts.default_pattern_match = s.pattern_match
            ts.default_pattern_size = self.pattern
            ts.default_search_size = self.search
            ts.default_correlation_min = s.correlation_min
            ts.use_default_brute = True
            ts.use_default_normalization = s.use_normalization
            ts.use_default_mask = False
            ts.use_default_red_channel = True
            ts.use_default_green_channel = True
            ts.use_default_blue_channel = True
            ts.default_frames_limit = 0
            ts.default_margin = self.track_margin
            ts.default_weight = 1.0
            if s.clear_existing:
                if len(self.tobj.tracks):
                    self._select_exactly(list(self.tobj.tracks))
                    self._delete_selected()
                if self.tobj.reconstruction.is_valid:
                    self._call(bpy.ops.clip.clear_solution)

        if self.mode == 'DENSIFY':
            return
        if s.match_scene:
            scene_setup.match_scene_to_clip(self.scene, clip, self.sfra, self.efra)
        # Create the camera rig first: the solver of Blender writes lens settings
        # to the scene camera, which must be ours and not a camera of the user.
        scene_setup.ensure_rig(self.scene, clip, s)

        self._log("clip '%s' %dx%d, frames %d-%d, pattern %d, search %d" % (
            clip.name, self.width, self.height, self.sfra, self.efra, self.pattern, self.search))
        self._status(0.0, tr("Detecting features"))
        yield True

    # -- detection -----------------------------------------------------

    def _run_detect(self):
        self._call(bpy.ops.clip.detect_features, placement='FRAME', margin=self.detect_margin,
                   threshold=self.det_threshold, min_distance=max(1, int(round(self.det_distance))))
        return [t for t in self.tobj.tracks if t.select]

    def _detect(self, frame, existing_px, want, target=None, spacing_first=False):
        """Detect new features at the frame.

        existing_px: (n, 2) pixel positions that are already covered (or
        None); features too close to them are dropped again. `target` is the
        number of features a whole frame should give, used to calibrate the
        detector on its first call. With `spacing_first` the calibration
        packs strong features closer together before it accepts weaker ones
        (very low thresholds make the detector of Blender slow).
        """
        if want <= 0:
            return []
        s = self.s
        target = target or s.target_features
        calibrate = self.det_distance is None
        min_distance = max(6.0, 8.0 * self.long_side / 1920.0) if spacing_first else 8.0
        if calibrate:
            self.det_distance = max(min_distance, 0.78 * math.sqrt(self.width * self.height / max(1, target)))
            self.det_threshold = max(MIN_DETECT_THRESHOLD, s.detect_threshold)
        new = self._run_detect()
        if calibrate:
            # Tune threshold and spacing once so that the first frame gives
            # roughly the requested number of features. A lower threshold only
            # helps while it still produces more features; after that the
            # spacing is what limits the count.
            threshold_helps = True
            for _ in range(12):
                count = len(new)
                lowered_threshold = False
                can_lower = threshold_helps and self.det_threshold > MIN_DETECT_THRESHOLD * 1.01
                can_pack = self.det_distance > min_distance * 1.01
                if count > 1.3 * target:
                    self.det_distance *= math.sqrt(count / target)
                elif count < 0.8 * target:
                    if can_pack and (spacing_first or not can_lower):
                        factor = math.sqrt(max(count, 1) / target)
                        self.det_distance = max(min_distance, self.det_distance * min(0.95, max(0.6, factor)))
                    elif can_lower:
                        self.det_threshold = max(MIN_DETECT_THRESHOLD, self.det_threshold * 0.25)
                        lowered_threshold = True
                    else:
                        break
                else:
                    break
                self._delete(new)
                new = self._run_detect()
                if lowered_threshold and len(new) < 1.1 * count:
                    threshold_helps = False
            self._log("detection: %d features (min distance %.0f px, threshold %.4f)" % (
                len(new), self.det_distance, self.det_threshold))
        if existing_px is not None and len(existing_px) and new:
            old_px = np.asarray(existing_px, dtype=np.float32)
            old_px = old_px[~np.isnan(old_px[:, 0])]
            new_px = self._marker_px(new, frame)
            close = np.zeros(len(new), dtype=bool)
            limit = (0.75 * self.det_distance) ** 2
            # In chunks: both sets can hold thousands of points.
            for start in range(0, len(new), 512):
                part = new_px[start:start + 512]
                d2 = ((part[:, None, :] - old_px[None, :, :]) ** 2).sum(axis=-1)
                close[start:start + 512] = d2.min(axis=1) < limit if len(old_px) else False
            duplicates = [t for t, c in zip(new, close) if c]
            new = [t for t, c in zip(new, close) if not c]
            self._delete(duplicates)
        return new

    # -- tracking ------------------------------------------------------

    def _track_forward(self):
        s = self.s
        sfra, efra = self.sfra, self.efra
        target = s.target_features
        self._set_frame(sfra)
        alive = self._detect(sfra, None, target)
        if len(alive) < MIN_SOLVE_TRACKS:
            raise PipelineError(tr("Could not find enough trackable features in the footage"))
        self._select_only(alive)
        last_detect = sfra
        total = len(alive)
        span = max(1, efra - sfra)
        frame = sfra
        while frame < efra:
            if alive:
                self._call(bpy.ops.clip.track_markers, backwards=False, sequence=False)
            frame += 1
            self._set_frame(frame)
            survivors = []
            for track in alive:
                marker = track.markers.find_frame(frame, exact=True)
                if marker is not None and not marker.mute:
                    survivors.append(track)
                else:
                    track.select = False
            alive = survivors
            low = len(alive) < target * s.redetect_ratio and frame - last_detect >= s.redetect_interval
            if (low or len(alive) < MIN_ALIVE_TRACKS) and (frame < efra or s.track_backwards):
                new = self._detect(frame, self._marker_px(alive, frame), target - len(alive))
                total += len(new)
                alive.extend(new)
                self._select_only(alive)
                last_detect = frame
            self._status(0.02 + 0.50 * (frame - sfra) / span,
                         tr("Tracking frame %d / %d  (%d active tracks)") % (frame, efra, len(alive)))
            yield False
        self._log("forward tracking done: %d tracks created" % total)

    def _track_backward(self):
        sfra, efra = self.sfra, self.efra
        buckets = {}
        for track in self.tobj.tracks:
            frames, _, enabled = marker_arrays(track)
            if not enabled.any():
                continue
            first = int(frames[enabled][0])
            if sfra < first <= efra:
                buckets.setdefault(first, []).append(track)
        if not buckets:
            return
        span = max(1, efra - sfra)
        extended = 0
        for frame in range(efra, sfra, -1):
            candidates = buckets.pop(frame, None)
            if not candidates:
                continue
            self._set_frame(frame)
            self._select_only(candidates)
            self._call(bpy.ops.clip.track_markers, backwards=True, sequence=False)
            keep = []
            for track in candidates:
                marker = track.markers.find_frame(frame - 1, exact=True)
                if marker is not None and not marker.mute:
                    keep.append(track)
            if keep:
                extended += len(keep)
                buckets.setdefault(frame - 1, []).extend(keep)
            self._status(0.52 + 0.13 * (efra - frame) / span,
                         tr("Tracking backwards, frame %d  (%d tracks)") % (frame, len(candidates)))
            yield False
        self._select_exactly([])
        self._log("backward tracking done: %d markers added" % extended)

    # -- cleaning ------------------------------------------------------

    def _prefilter(self):
        s = self.s
        n_frames = self.efra - self.sfra + 1
        self._status(0.66, tr("Cleaning tracks"))
        yield True
        before = len(self.tobj.tracks)
        min_len = max(3, min(s.min_track_length, n_frames // 2))
        self._call(bpy.ops.clip.clean_tracks, frames=min_len, error=0.0, action='DELETE_TRACK')
        after_short = len(self.tobj.tracks)
        removed_epi = 0
        if s.use_epipolar_filter and not s.tripod and after_short >= 16:
            tracks = list(self.tobj.tracks)
            positions = gather_positions(tracks, self.sfra, self.efra, self.width, self.height)
            thresh = max(1.0, s.epipolar_threshold * self.long_side / 1920.0)
            outliers = geometry.epipolar_outliers(positions, self.long_side, thresh, rng=self.rng)
            # Never let the filter eat the solve: keep a healthy majority.
            if outliers.sum() <= 0.4 * len(tracks):
                bad = [t for t, o in zip(tracks, outliers) if o]
                removed_epi = len(bad)
                del tracks
                self._delete(bad)
            else:
                self._log("epipolar filter skipped: it flagged %d of %d tracks" % (outliers.sum(), len(outliers)))
        self._log("cleaning: %d tracks, %d too short, %d moving/inconsistent -> %d left" % (
            before, before - after_short, removed_epi, len(self.tobj.tracks)))
        yield False

    def _thin_for_solve(self):
        """Keep the solve affordable on long shots.

        The longest tracks are kept, spread over the frame, so that they do not
        all sit on one wall. The others are deleted before the solve. The point
        cloud comes from the kept tracks; Densify adds points afterwards.
        """
        tracks = list(self.tobj.tracks)
        budget = solve_track_budget(self.efra - self.sfra + 1)
        if len(tracks) <= budget:
            return
        self._status(0.67, tr("Keeping the longest tracks for the solve"))
        yield True
        lengths = np.zeros(len(tracks), dtype=np.int32)
        centres = np.zeros((len(tracks), 2), dtype=np.float32)
        for i, track in enumerate(tracks):
            _, coords, enabled = marker_arrays(track)
            lengths[i] = int(enabled.sum())
            if lengths[i]:
                centres[i] = coords[enabled].mean(axis=0)
        cells = np.clip((centres * GRID_CELLS).astype(np.int32), 0, GRID_CELLS - 1)
        cell_of = cells[:, 1] * GRID_CELLS + cells[:, 0]
        order = np.argsort(-lengths, kind="stable")
        per_cell = max(2, 2 * budget // (GRID_CELLS * GRID_CELLS))
        used = np.zeros(GRID_CELLS * GRID_CELLS, dtype=np.int32)
        keep = np.zeros(len(tracks), dtype=bool)
        count = 0
        for i in order:
            if count >= budget:
                break
            if used[cell_of[i]] < per_cell:
                keep[i] = True
                used[cell_of[i]] += 1
                count += 1
        for i in order:  # fill up with the longest of the rest
            if count >= budget:
                break
            if not keep[i]:
                keep[i] = True
                count += 1
        drop = [track for track, kept in zip(tracks, keep) if not kept]
        self._log("solve budget: keeping %d of %d tracks (longest first, spread over the frame)" % (
            count, len(tracks)))
        self._delete(drop)
        yield False

    def _finish(self):
        self._status(0.96, tr("Building the scene and the point cloud"))
        yield True
        info = scene_setup.finish(self.scene, self.clip, self.s)
        s = self.s
        s.result_valid = True
        scene_setup.mark_new_solve(s)
        self.solved = True
        s.result_engine = 'BLENDER'
        s.solved_clip = self.clip
        s.result_error = self.final_error
        # The solver may leave some frames of the computed range without a camera.
        solved = {c.frame for c in self.tobj.reconstruction.cameras if self.sfra <= c.frame <= self.efra}
        s.result_frames = self.efra - self.sfra + 1
        s.result_filled = s.result_frames - len(solved)
        s.result_tracks = len(self.tobj.tracks)
        s.result_points = info["points"]
        s.result_message = info["orientation"]
        if s.result_filled:
            s.result_message = tr("Camera on %d of %d frames%s. %s") % (
                len(solved), s.result_frames, "", s.result_message)
        cam_ob = s.camera_object
        if cam_ob is not None:
            cams = self.tobj.reconstruction.cameras
            q_frames = [c.frame + self.clip.frame_start - 1 for c in cams]
            q_err = [c.average_error for c in cams]
            seen = np.zeros(max([c.frame for c in cams] + [0]) + 2, np.int64)
            for track in self.tobj.tracks:
                if track.has_bundle:
                    fr, _, enabled = marker_arrays(track)
                    fr = fr[enabled]
                    fr = fr[(fr >= 0) & (fr < len(seen))]
                    np.add.at(seen, fr, 1)
            q_count = [int(seen[c.frame]) for c in cams]
            scene_setup.store_frame_quality(cam_ob, q_frames, q_err, q_count)
            weak = scene_setup.weak_frames(q_frames, q_err, q_count)
            if weak:
                self._log("weaker frames (few tracks or higher error): %s" % weak)
                s.result_message = tr("Weaker frames: %s. %s") % (weak, s.result_message)
        tcam = self.tracking.camera
        equivalent = lens.equivalent_from_px(tcam.focal_length_pixels, self.width, self.height)
        s.result_focal_eq = equivalent
        s.result_lens = lens.describe(equivalent)
        if getattr(self, "known_kept", False):
            s.result_lens = tr("Known phone lens (preserved)")
        s.result_distortion = lens.describe_distortion(tcam.k1, tcam.k2)
        s.result_device = ""
        if self.clip.source == 'MOVIE':
            s.result_device = metadata.read_device(bpy.path.abspath(self.clip.filepath, library=self.clip.library))
        self._set_frame(self.sfra)
        self.summary = tr("Solve error %.2f px, tracks: %d, points: %d, equivalent lens %.1f mm") % (
            self.final_error, s.result_tracks, s.result_points, equivalent)
        if self.tripod_used and not s.tripod:
            self.summary += tr(" (tripod shot detected)")
        self._log("done: %s (%s)" % (self.summary, info["orientation"]))
        self._status(1.0, tr("Done"))
        yield False
