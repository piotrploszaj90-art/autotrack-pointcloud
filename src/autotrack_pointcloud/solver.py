# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera solve strategy of the Track & Solve pipeline.

Blender's solver has no outlier rejection of its own, and letting it refine
the lens on tracks that still contain outliers makes the focal length drift.
The solve is therefore staged:

  0. (Auto lens) search the focal length and the first radial distortion
     coefficient on a small grid, with the lens held fixed, so that lenses
     from ultra-wide to tele and strong barrel distortion can be told apart,
  A. solve with the lens as given and remove tracks that do not fit, judged
     against tracks at a similar distance from the image centre (so that an
     imperfect lens model is not mistaken for bad tracking),
  B. estimate lens distortion and focal length on the cleaned tracks,
  C. remove the remaining worst tracks until the target error is reached.
"""

import math
import os

import bpy
import numpy as np

from .i18n import tr
from . import geometry
from . import lens
from . import metadata
from . import scene_setup
from .utils import PipelineError, marker_arrays, gather_positions

MIN_SOLVE_TRACKS = 8
# Shots longer than this get fewer tracks and fewer refinement passes: each
# solve costs about tracks x frames, and the solver runs many of them.
LONG_SHOT_FRAMES = 250
# Sanity limit for the focal length refinement, relative to its start value.
MAX_FOCAL_CHANGE = 1.6
# Radial distortion beyond this is a runaway fit, not a lens.
MAX_DISTORTION = 0.6
# Auto lens grid: focal lengths (35 mm equivalents) tried with the lens held fixed
# and no distortion. Neighbours are 1.6 times apart, the refinement recovers the
# rest. Strong barrel distortion does not fit this grid: a fixed distortion that
# is slightly wrong diverges, so such lenses need an approximate focal length.
LENS_GRID_EQ = (8.0, 12.5, 20.0, 31.0, 50.0, 80.0, 125.0, 200.0)
# Focal length (35 mm equivalent) at which the keyframe pair is chosen, before the grid.
LENS_START_EQ = 31.0
# The known lens of a phone is kept unless another focal length of the grid fits the
# footage clearly better (median track error this many times lower): then the clip
# comes from another camera of the phone (e.g. the 0.5x ultra-wide).
KNOWN_LENS_TOLERANCE = 2.0


def _lens_sane(cam):
    """True when the radial distortion is in the range real lenses have."""
    return max(abs(cam.k1), abs(cam.k2), abs(cam.k3)) <= MAX_DISTORTION


class SolveMixin:
    """Solve methods of pipeline.Pipeline."""

    # -- basics ----------------------------------------------------------

    def _solve_once(self):
        self.last_error = ""
        ok = self._call(bpy.ops.clip.solve_camera)
        rec = self.tobj.reconstruction
        if ok and not rec.is_valid and not self.last_error:
            self.last_error = tr("could not reconstruct the scene")
        return ok and rec.is_valid

    def _solve_quality(self):
        """Median error of the solved tracks: tells whether the geometry is right,
        no matter how many outlier tracks still inflate the average error."""
        errors = [t.average_error for t in self._bundle_tracks()]
        return float(np.median(errors)) if errors else float("inf")

    def _save_intrinsics(self):
        cam = self.tracking.camera
        self.intrinsics0 = (cam.focal_length, cam.k1, cam.k2, cam.k3, tuple(cam.principal_point))

    def _restore_intrinsics(self, focal=None):
        """Put the lens back to where the solve started. Every solve refines the
        lens in place, so a failed attempt must not be the start of the next one."""
        cam = self.tracking.camera
        start_focal, k1, k2, k3, center = self.intrinsics0
        cam.focal_length = start_focal if focal is None else focal
        cam.k1, cam.k2, cam.k3 = k1, k2, k3
        cam.principal_point = center

    def _set_start(self, equivalent, k1=0.0):
        """Starting lens of the next attempts: a 35 mm equivalent focal length and k1."""
        cam = self.tracking.camera
        focal = lens.px_from_equivalent(equivalent, self.width, self.height) * cam.sensor_width / self.width
        self.intrinsics0 = (focal, k1, 0.0, 0.0, self.intrinsics0[4])

    def _configure_solver(self, tripod):
        """Solver flags for the first phase: the lens stays as given. Only the
        tripod solver may refine the focal length right away, it is stable."""
        s = self.s
        ts = self.tracking.settings
        ts.use_tripod_solver = tripod
        ts.use_keyframe_selection = False
        ts.refine_intrinsics_focal_length = tripod and s.focal_mode != 'FIXED'
        ts.refine_intrinsics_principal_point = False
        ts.refine_intrinsics_radial_distortion = False
        ts.refine_intrinsics_tangential_distortion = False

    def _resolve(self):
        """Solve again with the current keyframes, falling back to automatic ones."""
        if self._solve_once():
            return
        ts = self.tracking.settings
        ts.use_keyframe_selection = not ts.use_tripod_solver
        ok = self._solve_once()
        ts.use_keyframe_selection = False
        if not ok:
            raise PipelineError(tr("Camera solve failed: %s") % (self.last_error or tr("unknown reason")))

    # -- first solve -------------------------------------------------------

    def _attempt(self, label, progress, focal=None, k1=None, reuse=False):
        """Solve once from the starting lens and rate the result. `focal` and `k1`
        override the starting lens for this attempt only. Generator returning
        (incomplete, median error, average error, keyframe a, keyframe b, focal
        length, k1, k2, k3) or None."""
        self._restore_intrinsics(focal)
        cam = self.tracking.camera
        if k1 is not None:
            cam.k1 = k1
        ts = self.tracking.settings
        key = (cam.focal_length, cam.k1, cam.k2, cam.k3, tuple(cam.principal_point),
               self.tobj.keyframe_a, self.tobj.keyframe_b, ts.use_keyframe_selection, ts.use_tripod_solver,
               ts.refine_intrinsics_focal_length, ts.refine_intrinsics_principal_point,
               ts.refine_intrinsics_radial_distortion, ts.refine_intrinsics_tangential_distortion)
        # Only the pair search and the lens grid may reuse a result: they do not
        # rely on the reconstruction an attempt leaves behind (the pair search
        # solves its best attempt again when needed).
        cache = getattr(self, "_attempt_cache", None) if reuse else None
        if cache is not None and key in cache:
            # The same tracks, lens and keyframes were solved before (the lens grid
            # and the second pair search repeat the start lens): same result.
            return cache[key]
        self._status(progress, tr("Solving camera motion, %s") % label)
        yield True
        result = None
        if not self._solve_once():
            self._log("solve with %s failed: %s" % (label, self.last_error))
        else:
            rec = self.tobj.reconstruction
            n_frames = self.efra - self.sfra + 1
            coverage = min(1.0, len(rec.cameras) / n_frames)
            quality = self._solve_quality()
            self._log("solve with %s: error %.3f px (median track %.3f px), %d%% of the frames" % (
                label, rec.average_error, quality, round(100 * coverage)))
            result = (coverage < 0.9, quality, rec.average_error, self.tobj.keyframe_a, self.tobj.keyframe_b,
                      cam.focal_length, cam.k1, cam.k2, cam.k3)
        self._last_attempt = result
        if cache is not None:
            cache[key] = result
        return result

    @staticmethod
    def _fits(result, good):
        """A solve fits when it covers the footage and its error is small."""
        return result is not None and not result[0] and result[1] <= good

    def _parallax_angle(self):
        """Median angle (degrees) under which the solved points see the camera path.

        Close to zero for a camera that only rotates: such a shot has no depth
        information and a perspective solve of it is meaningless.
        """
        _, cam_pos, _, _ = scene_setup.camera_arrays(self.clip)
        tracks = self._bundle_tracks()
        if len(cam_pos) < 2 or len(tracks) < MIN_SOLVE_TRACKS:
            return 0.0
        points = np.array([t.bundle[:] for t in tracks])
        a = cam_pos[int(np.argmax(np.linalg.norm(cam_pos - cam_pos[0], axis=1)))]
        b = cam_pos[int(np.argmax(np.linalg.norm(cam_pos - a, axis=1)))]
        va = a - points
        vb = b - points
        norm = np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1)
        cos = (va * vb).sum(axis=1) / np.maximum(norm, 1e-20)
        return float(np.degrees(np.median(np.arccos(np.clip(cos, -1.0, 1.0)))))

    def _pair_search(self, pairs, good):
        """Solve with every keyframe pair at the current lens and keep the best one.
        Generator returning the best attempt or None. The reconstruction is left
        solved with that attempt."""
        ts = self.tracking.settings
        tobj = self.tobj
        best = None
        self._last_attempt = None
        for i, (a, b) in enumerate(pairs):
            tobj.keyframe_a, tobj.keyframe_b = a, b
            ts.use_keyframe_selection = False
            current = yield from self._attempt("keyframes %d / %d" % (a, b), 0.74 + 0.01 * i, reuse=True)
            if current is not None and (best is None or current[:2] < best[:2]):
                best = current
            if self._fits(current, good):
                break
        if best is None:
            # Last resort: the keyframe selection of Blender (can be very slow).
            ts.use_keyframe_selection = True
            best = yield from self._attempt("automatic keyframes (slow)", 0.78)
            ts.use_keyframe_selection = False
        if best is None:
            return None
        if self._last_attempt is not best:  # the reconstruction holds another attempt (or a reused one)
            tobj.keyframe_a, tobj.keyframe_b = best[3], best[4]
            ts.use_keyframe_selection = False
            yield True
            self._restore_intrinsics()
            if not self._solve_once():
                return None
        return best

    def _lens_grid(self, pairs, tripod):
        """Search the focal length and the first radial distortion coefficient on a
        grid, with the lens held fixed and the first keyframe pair. Generator.

        With zero distortion every focal length of a strongly distorted lens fits
        about equally badly, so k1 is part of the grid. The best cell becomes the
        starting lens of the solve.
        """
        ts = self.tracking.settings
        cam = self.tracking.camera
        tobj = self.tobj
        sensor = cam.sensor_width
        if pairs:
            tobj.keyframe_a, tobj.keyframe_b = pairs[0]
        ts.use_keyframe_selection = not pairs and not tripod
        refine = ts.refine_intrinsics_focal_length
        ts.refine_intrinsics_focal_length = False
        known = self.known_lens[1] if getattr(self, "known_lens", None) else None
        grid = LENS_GRID_EQ + ((known,) if known else ())
        best = None
        known_result = None
        for i, equivalent in enumerate(grid):
            focal = lens.px_from_equivalent(equivalent, self.width, self.height) * sensor / self.width
            label = "lens %d / %d (%.1f mm equivalent%s)" % (i + 1, len(grid), equivalent,
                                                             ", known lens" if equivalent == known else "")
            result = yield from self._attempt(label, 0.70 + 0.04 * i / len(grid), focal=focal, k1=0.0, reuse=True)
            if equivalent == known:
                known_result = result
            if result is not None and (best is None or result[:2] < best[:2]):
                best = result
        ts.use_keyframe_selection = False
        ts.refine_intrinsics_focal_length = refine
        if known_result is not None and best is not None and best is not known_result:
            if not known_result[0] and known_result[1] <= KNOWN_LENS_TOLERANCE * best[1] + 0.05:
                best = known_result
            else:
                best_eq = lens.equivalent_from_px(best[5] * self.width / sensor, self.width, self.height)
                self._log("the footage does not fit the known lens (median track %.3f px at %.1f mm, %.3f px at "
                          "%.1f mm): another camera of the phone? The focal length is searched"
                          % (known_result[1], known, best[1], best_eq))
        if known_result is not None and best is known_result:
            self.known_kept = True
            self._log("lens: the known focal length %.1f mm equivalent fits the footage and is kept" % known)
        if best is not None:
            # Continue from the best focal length that was found.
            self.intrinsics0 = (best[5], 0.0, 0.0, 0.0, self.intrinsics0[4])
            best_eq = lens.equivalent_from_px(best[5] * self.width / sensor, self.width, self.height)
            self._log("lens grid: best fit at %.1f mm equivalent, error %.3f px" % (best_eq, best[2]))

    def _initial_solve(self, tripod, sweep=True):
        """First solve, with fallbacks. Generator returning True on success."""
        self._attempt_cache = {}
        try:
            return (yield from self._initial_solve_impl(tripod, sweep))
        finally:
            self._attempt_cache = None

    def _initial_solve_impl(self, tripod, sweep):
        s = self.s

        good = max(1.0, 3.0 * s.target_error) * max(1.0, self.long_side / 1920.0)
        pairs = []
        if not tripod:
            tracks = list(self.tobj.tracks)
            positions = gather_positions(tracks, self.sfra, self.efra, self.width, self.height)
            del tracks
            pairs = [(a + self.sfra, b + self.sfra) for a, b in geometry.suggest_keyframes(positions, self.long_side)]
            del positions

        if s.focal_mode == 'SEARCH' and sweep:
            if pairs:
                # The keyframe pair is chosen at a middling lens first (the known lens of
                # the phone when there is one): the grid is only as good as the two-view
                # geometry it is fitted with.
                self._set_start(self.known_lens[1] if self.known_lens else LENS_START_EQ)
                first = yield from self._pair_search(pairs, good)
                if first is not None:
                    key = (first[3], first[4])
                    pairs = [key] + [p for p in pairs if p != key]
            yield from self._lens_grid(pairs, tripod)

        if tripod:
            # A rotation-only shot is solved without the distortion estimated by
            # the perspective path. The saved lens stays for a perspective fallback.
            start = self.intrinsics0
            self.intrinsics0 = (start[0], 0.0, 0.0, 0.0, start[4])
            result = yield from self._attempt("the tripod solver", 0.76)
            self.intrinsics0 = start
            return result is not None

        best = yield from self._pair_search(pairs, good)
        return best is not None

    # -- cleaning ------------------------------------------------------------

    def _track_radius(self, tracks):
        """Mean distance (pixels) of every track from the image centre."""
        radius = np.zeros(len(tracks))
        for i, track in enumerate(tracks):
            _, coords, enabled = marker_arrays(track)
            if enabled.any():
                cx, cy = coords[enabled].mean(axis=0)
                radius[i] = math.hypot((cx - 0.5) * self.width, (cy - 0.5) * self.height)
        return radius

    def _remove_worst(self, by_radius):
        """Choose the tracks with the largest reprojection error (they are not deleted here).

        With `by_radius` a track is compared with the tracks at a similar
        distance from the image centre. Errors caused by an imperfect lens
        model (unknown distortion, approximate focal length) grow towards the
        frame edges, and good edge tracks must not be removed because of that.
        """
        s = self.s
        tracks = self._bundle_tracks()
        count = len(tracks)
        min_keep = max(3 * MIN_SOLVE_TRACKS, int(self.initial_bundles * s.min_keep_ratio))
        if count <= min_keep:
            return []
        errors = np.array([t.average_error for t in tracks])
        if by_radius and count >= 50:
            order = np.argsort(self._track_radius(tracks))
            local = np.empty(count)
            for chunk in np.array_split(order, max(2, min(8, count // 25))):
                local[chunk] = np.median(errors[chunk])
            rank = errors / np.maximum(local, 1e-6)
            bad = (rank > 3.0) & (errors > s.target_error)
        else:
            rank = errors
            bad = errors > max(3.0 * float(np.median(errors)), s.target_error)
        order = np.argsort(-rank)
        max_remove = min(int(math.ceil(0.2 * count)), count - min_keep)
        return [tracks[i] for i in order[:max_remove] if bad[i]]

    @staticmethod
    def _mute(tracks):
        """Take tracks out of the solve without deleting them; returns what undoes it."""
        saved = []
        for track in tracks:
            n = len(track.markers)
            flags = np.zeros(n, dtype=bool)
            track.markers.foreach_get("mute", flags)
            saved.append((track, flags))
            track.markers.foreach_set("mute", np.ones(n, dtype=bool))
        return saved

    @staticmethod
    def _unmute(saved):
        for track, flags in saved:
            track.markers.foreach_set("mute", flags)

    def _clean_loop(self, error, max_passes, by_radius):
        """Remove the worst tracks and solve again, several times.

        Without `by_radius` the loop also stops as soon as the target error is
        reached. Generator returning the new solve error.
        """
        s = self.s
        rec = self.tobj.reconstruction
        passes = 0
        while self.passes_left > 0 and passes < max_passes:
            if not by_radius and error <= s.target_error:
                break
            chosen = self._remove_worst(by_radius)
            removed = len(chosen)
            if removed == 0:
                break
            passes += 1
            self.passes_left -= 1
            self.pass_index += 1
            self._status(min(0.94, 0.78 + 0.015 * self.pass_index),
                         tr("Refining solve, pass %d  (error %.2f px)") % (self.pass_index, error))
            yield True
            cam = self.tracking.camera
            lens_before = (cam.focal_length, cam.k1, cam.k2, cam.k3, tuple(cam.principal_point))
            keys_before = (self.tobj.keyframe_a, self.tobj.keyframe_b)
            saved = self._mute(chosen)
            del chosen
            try:
                self._resolve()
                new_error = rec.average_error
            except PipelineError:
                new_error = None
            if new_error is None or new_error > error:
                # Without these tracks the solve got worse (or failed): it found
                # another, poorer minimum. Undo the pass and stop refining here.
                self._unmute(saved)
                cam.focal_length, cam.k1, cam.k2, cam.k3 = lens_before[:4]
                cam.principal_point = lens_before[4]
                self.tobj.keyframe_a, self.tobj.keyframe_b = keys_before
                yield True
                self._resolve()
                self._log("refine pass %d: removing %d tracks made the solve worse (%.3f -> %s px), undone" % (
                    self.pass_index, removed, error, "failed" if new_error is None else "%.3f" % new_error))
                error = rec.average_error
                break
            self._delete([track for track, _ in saved])
            self._log("refine pass %d: removed %d tracks, error %.3f -> %.3f px" % (
                self.pass_index, removed, error, new_error))
            improved = new_error < error * 0.99
            error = new_error
            if not improved and passes >= 2:
                break
        return error

    # -- lens ------------------------------------------------------------------

    def _refine_lens(self, error):
        """Estimate lens distortion and focal length on the cleaned tracks.
        Generator returning the new solve error."""
        s = self.s
        ts = self.tracking.settings
        cam = self.tracking.camera
        rec = self.tobj.reconstruction
        stale = False

        if s.refine_distortion:
            saved = (cam.focal_length, cam.k1, cam.k2, cam.k3)
            ts.refine_intrinsics_radial_distortion = True
            self._status(0.86, tr("Estimating lens distortion"))
            yield True
            if self._solve_once() and rec.average_error <= error * 0.97 and _lens_sane(cam):
                self._log("lens distortion: k1 %.4f, k2 %.4f, error %.3f -> %.3f px" % (
                    cam.k1, cam.k2, error, rec.average_error))
                error = rec.average_error
            else:
                self._log("lens distortion is negligible, keeping the simple lens model")
                cam.focal_length, cam.k1, cam.k2, cam.k3 = saved
                ts.refine_intrinsics_radial_distortion = False
                stale = True

        if getattr(self, "known_kept", False):
            self._log("focal length: the known lens of this phone is kept (%.2f mm)" % cam.focal_length)
        elif s.focal_mode != 'FIXED':
            saved = (cam.focal_length, cam.k1, cam.k2, cam.k3, tuple(cam.principal_point))
            ts.refine_intrinsics_focal_length = True
            ts.refine_intrinsics_principal_point = s.refine_principal
            self._status(0.88, tr("Refining the focal length"))
            yield True
            ok = self._solve_once()
            ratio = cam.focal_length / max(saved[0], 1e-9)
            if ok and rec.average_error <= error * 0.999 and 1.0 / MAX_FOCAL_CHANGE < ratio < MAX_FOCAL_CHANGE:
                self._log("focal length: %.2f -> %.2f mm, error %.3f -> %.3f px" % (
                    saved[0], cam.focal_length, error, rec.average_error))
                error = rec.average_error
                stale = False
            else:
                self._log("focal length refinement rejected (%.2f mm), keeping %.2f mm" % (
                    cam.focal_length, saved[0]))
                cam.focal_length, cam.k1, cam.k2, cam.k3 = saved[:4]
                cam.principal_point = saved[4]
                ts.refine_intrinsics_focal_length = False
                ts.refine_intrinsics_principal_point = False
                stale = True

        if stale:
            # The last solve was rejected: bring the reconstruction back in
            # line with the lens that is kept.
            yield True
            self._resolve()
            error = rec.average_error
        return error

    # -- the whole solve ---------------------------------------------------------

    def _solve(self):
        s = self.s
        cam = self.tracking.camera
        rec = self.tobj.reconstruction
        tripod = s.tripod
        frames = self.efra - self.sfra + 1
        passes = s.max_refine_iterations if frames <= LONG_SHOT_FRAMES else \
            min(s.max_refine_iterations, max(2, s.max_refine_iterations // 2))

        if len(self.tobj.tracks) < MIN_SOLVE_TRACKS:
            raise PipelineError(tr("Only %d usable tracks are left, at least %d are needed") % (
                len(self.tobj.tracks), MIN_SOLVE_TRACKS))

        self._configure_solver(tripod)
        if s.refine_distortion and not tripod:
            cam.distortion_model = 'POLYNOMIAL'
        self.known_lens = None
        self.known_kept = False
        # AT_NO_KNOWN_LENS=1 (development): find the focal length as for an unknown camera.
        if s.focal_mode == 'SEARCH' and self.clip.source == 'MOVIE' and os.environ.get("AT_NO_KNOWN_LENS") != "1":
            device = metadata.read_device(bpy.path.abspath(self.clip.filepath, library=self.clip.library))
            equivalent = lens.known_video_focal(device)
            if equivalent:
                self.known_lens = (device, equivalent)
                self._log("lens: %s, its known focal length is %.1f mm equivalent" % (device, equivalent))
        if s.focal_mode == 'SEARCH':
            # The lens is found from this footage: distortion left over from an
            # earlier solve must not be the starting point.
            cam.k1 = cam.k2 = cam.k3 = 0.0
        self._save_intrinsics()

        self._status(0.70, tr("Solving camera motion (%d tracks)") % len(self.tobj.tracks))
        yield True
        ok = yield from self._initial_solve(tripod)
        if not tripod and s.auto_tripod:
            angle = self._parallax_angle() if ok else 0.0
            self._log("parallax angle %.1f deg" % angle)
            # Always compared, the angle alone cannot be trusted: a wrong start
            # focal length makes a rotation look like a translation. A camera
            # that only rotates is fitted by the tripod solver about as well as
            # by the perspective solver; a translating camera is not.
            perspective = self._solve_quality() if ok else None
            self._configure_solver(True)
            tripod_ok = yield from self._initial_solve(True, sweep=not ok)
            tripod_quality = self._solve_quality() if tripod_ok else float("inf")
            if tripod_ok and (perspective is None or tripod_quality <= 1.5 * perspective + 0.05):
                self._log("the camera only rotates: using the tripod solver (median track error %.3f px)"
                          % tripod_quality)
                tripod = True
                ok = True
            else:
                self._log("the camera moves: keeping the perspective solve (median %.3f px, tripod %.3f px)"
                          % (perspective or float("inf"), tripod_quality))
                self._configure_solver(False)
                if perspective is not None:
                    yield True
                    self._restore_intrinsics()
                    ok = self._solve_once()
        if not ok:
            raise PipelineError(tr("Camera solve failed: %s") % (self.last_error or tr("not enough parallax or tracks")))
        self.tripod_used = tripod
        if tripod:
            self.known_kept = False  # the tripod solver refines the focal length
        error = rec.average_error
        self.initial_bundles = len(self._bundle_tracks())
        self.passes_left = passes
        self.pass_index = 0
        self._log("solve: error %.3f px, %d points, focal %.2f mm, keyframes %d/%d" % (
            error, self.initial_bundles, cam.focal_length, self.tobj.keyframe_a, self.tobj.keyframe_b))

        if not tripod:
            # A: clean with the lens as given.
            error = yield from self._clean_loop(error, min(3, max(1, passes // 2)), True)
            # B: refine the lens on the cleaned tracks.
            error = yield from self._refine_lens(error)
        # C: remove what still does not fit.
        error = yield from self._clean_loop(error, passes, False)
        self._log("lens: focal %.2f mm, k1 %.4f, k2 %.4f" % (cam.focal_length, cam.k1, cam.k2))
        self.final_error = error
