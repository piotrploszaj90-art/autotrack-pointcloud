# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds the depth mesh of a solved shot. Runs outside Blender:

    python -I depth_worker.py JOB.json

It is started by depth.py with Blender's own Python (numpy) and imports ONNX
Runtime from the add-on's depth folder. For every key frame an AI model
(Depth Anything) estimates relative depth. A first scale for each frame comes
from the solved points it sees. Then all key frames are scaled together: every
frame's depth gets a correction (scale, shift and tilt of the inverse depth,
which keeps flat surfaces flat) so that it agrees with the solved points and
with the depth the other frames see at the same places. Without this step
every frame would place the same wall at its own distance, and the mesh would
show the wall several times. Depth that other frames contradict is dropped,
the rest is fused into one truncated signed distance volume, and the surface
of the volume becomes a quad mesh coloured from the footage.

Progress goes to stdout as "AT_PROGRESS <0..1> <text>" lines.
"""

import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# The Depth Anything 3 export accepts these square sizes only.
DA3_SIZES = (1036, 728, 518, 364, 252)
# CUDA (Linux, NVIDIA): grow the memory arena only as much as needed, because
# other programs share the card, and choose convolution algorithms quickly.
CUDA_OPTIONS = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}
# Longest side of the depth maps used for the fusion.
WORK_SIDE = 720
# First scale of every frame from its solved points.
RANSAC_ITERATIONS = 400
INLIER_LOG = 0.10          # |log(depth / point depth)| below this is an inlier
MIN_FIRST_FIT = 0.2        # frames whose first scale fits fewer of their points are left out
CHAIN_REACH = 4            # the scale of a frame is compared with this many following key frames
CHAIN_SAMPLES = 150        # places two frames must share for that
EDGE_JUMP = 0.06           # relative depth step between neighbours that marks an edge
SMOOTH_RADIUS = 3          # depth maps are smoothed over (2 r + 1)^2 pixels before the fusion
SMOOTH_SIGMA = 0.03        # only with neighbours within this (relative) inverse depth
FLAT_RADIUS = 12           # then bumps smaller than FLAT_REL of the depth are flattened over (2 r + 1)^2
FLAT_REL = 0.015           # pixels, edges stay (edge-preserving guided filter; 0: off)
PLANE_TOL = 0.02           # the big flat surfaces of the scene (walls, floor, table tops, screens) are
                           # found in all frames together and every frame's pixels within this share of
                           # their depth from such a plane are put exactly on it, fading out up to twice
                           # that, so all frames agree on one plane (0: off)
PLANE_ANGLE = 15.0         # largest angle between a pixel's surface and the plane (fading out to twice it)
PLANE_SHARE = 0.02         # a plane must hold this share of the scene's depth samples
PLANE_MAX = 12             # planes per scene
PLANE_GROW = 60            # from the pixels near a plane, the plane's area of a depth map grows this many
                           # pixels into neighbours without a depth step, facing like the plane within
PLANE_GROW_ANGLE = 30.0    # this angle and within PLANE_REACH of their depth from it: a bent picture of a
PLANE_REACH = 0.10         # flat surface is taken whole, a thing standing on it (behind its own edge) is not
PLANE_STEP = 0.008         # relative depth step between neighbours that stops the growth
PLANE_FADE = 6             # pixels over which the snap fades in from the border of a plane's area
PLANE_DETAIL = 20          # only the part of a surface's distance from its plane that is smoother than
                           # (2 r + 1)^2 pixels is removed: the bend goes, fine relief (keys) stays (0: all)
# Joint scaling of all key frames: the inverse depth of every frame gets
# (1 + scale) * first scale + an affine function of the image position, which keeps planes flat.
JOINT_SIGMAS = (0.10, 0.07, 0.05, 0.04, 0.04, 0.04)  # Huber limits of the agreement terms, per iteration
POINT_SIGMA = 0.05         # Huber limit of the solved point terms
POINT_CAP = 1000           # solved points per frame at full weight (more points share that weight)
CROSS_WEIGHT = 0.5         # weight of the agreement between frames, relative to the solved points
CROSS_SAMPLES = 800        # pixel samples per frame pair at full weight
SAMPLE_STEP = 7            # spacing of those samples in depth map pixels
TO_ZERO = 5.0              # pull of the corrections towards none (keeps frames without data in place)
SPREAD_LIMIT = 0.15        # the corrections may change the near/far proportions inside a picture by this much
                           # (median of the frames, log depth): sound shots stay at 0.06-0.09, shots whose
                           # frames agree on a common but wrong shape reach 0.27-0.30
TO_ZERO_STRONG = 300.0     # above it the frames are matched again with this pull instead of TO_ZERO
PARTNERS_NEAR = 4          # partner frames with the biggest overlap
PARTNERS_FAR = 2           # and with the longest baseline among the rest
MIN_OVERLAP = 0.3          # share of a frame another frame must see to be a partner
# Agreement filter: depth confirmed by another frame within this (log) tolerance is kept.
AGREE_MIN, AGREE_MAX = 0.02, 0.06
UNSEEN_WEIGHT = 0.5        # weight of depth no partner frame could check
# Fusion.
FREE_WEIGHT = 0.2          # weight of "empty space in front of the surface" observations
TRUNC_ERRORS = 5.0         # truncation band in units of the agreement error between frames (wide enough that
                           # frames which disagree by more than their average still make one surface)
TRUNC_MIN, TRUNC_MAX = 0.015, 0.08  # limits of that band, relative to the depth
TRUNC_VOXELS = 6.0         # and at least this many voxels (narrower bands leave dimples on flat surfaces)
BAND_COS_FLOOR = 0.3       # along a slanted line of sight the band grows by 1 / cosine (down to this cosine)
MIN_WEIGHT = 0.3           # surfaces need this much summed confidence (one frontal view = 1)
MIN_PART = 0.0003          # loose pieces smaller than this share of the biggest piece are dropped
CROP_MIN_FACES = 150       # after a detail level is cut to its part of space, pieces with fewer vertices go
TRIM_PASSES = 2            # faces hanging on by one or two edges (strands, ragged borders) are removed
                           # this many times (0: off)
CONF_FLOOR = 0.2           # smallest cosine of the viewing angle used for the confidence
COS_SMOOTH = 4             # that cosine is averaged over (2 r + 1)^2 pixels
CONF_POWER = 1.0           # confidence = cosine ** CONF_POWER
FEATHER = 24               # the weight of a depth map fades in over this many pixels (work size) from the
                           # picture's border (0: off)
FEATHER_HOLES = 0          # and over this many pixels from pixels without depth (0: off)
FEATHER_DROPS = 32         # and over this many pixels from depth the agreement filter dropped (0: off): the
                           # frames seeing a place change there, which leaves a step (object outlines stay)
# Fusion detail: voxel size as a fraction of the median scene depth, and the
# largest number of voxels kept near the surfaces (8 bytes each). Big scenes
# get larger voxels so that they stay within the budget.
LEVEL_RATIO = 2.0          # detail levels: the voxel size doubles from one level to the next,
MAX_LEVELS = 4             # near surfaces get the small voxels and far surfaces the big ones
LEVEL_RING = 1             # neighbouring levels overlap by one cell (0: they only touch)
LEVEL_GROW = 3             # a finer level spreads over this many cells of surface around it, so that
                           # the borders between levels are short and smooth (0: off)
DETAIL = {
    'LOW': (90.0, 4_000_000),
    'MEDIUM': (140.0, 10_000_000),
    'HIGH': (200.0, 20_000_000),
    'ULTRA': (300.0, 50_000_000),
}
_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                     [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
_CELL_EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


_PARENT = os.getppid()


def progress(fraction, text):
    # POSIX has no link from parent to child: when Blender is gone (crash, kill),
    # this process is adopted by another one and stops instead of running on.
    if os.name == "posix" and os.getppid() != _PARENT:
        os._exit(3)
    print("AT_PROGRESS %.4f %s" % (fraction, text), flush=True)


def first_line(ex):
    """First line of an exception's message (its type when the message is empty), at most 200 characters."""
    lines = str(ex).strip().splitlines()
    return (lines[0] if lines else type(ex).__name__)[:200]


def info(text):
    print("AT_INFO " + text, flush=True)


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def _resize_axis(a, n_out, axis):
    """Resample one axis: area average when shrinking, linear when enlarging.

    Works with cumulative sums and gathers only: Blender's numpy has no fast
    matrix multiplication.
    """
    n_in = a.shape[axis]
    if n_out == n_in:
        return a
    a = np.moveaxis(a, axis, 0)
    shape = (-1,) + (1,) * (a.ndim - 1)
    scale = n_in / n_out
    if n_out < n_in:
        c = np.zeros((n_in + 1,) + a.shape[1:], np.float64)
        np.cumsum(a, axis=0, dtype=np.float64, out=c[1:])
        edges = np.arange(n_out + 1) * scale
        i0 = np.minimum(np.floor(edges).astype(np.int64), n_in)
        i1 = np.minimum(i0 + 1, n_in)
        t = (edges - i0).reshape(shape)
        ce = c[i0] + (c[i1] - c[i0]) * t
        out = (ce[1:] - ce[:-1]) / scale
    else:
        x = np.clip((np.arange(n_out) + 0.5) * scale - 0.5, 0.0, n_in - 1)
        i0 = np.floor(x).astype(np.int64)
        i1 = np.minimum(i0 + 1, n_in - 1)
        t = (x - i0).reshape(shape)
        out = a[i0] * (1.0 - t) + a[i1] * t
    return np.moveaxis(out.astype(np.float32), 0, axis)


def resize(img, width, height):
    """Resize an (h, w) or (h, w, c) float array."""
    img = np.asarray(img, np.float32)
    return _resize_axis(_resize_axis(img, height, 0), width, 1)


def transform(points, rot, trans):
    """points (n, 3) @ rot.T + trans, without matrix multiplication."""
    p = np.asarray(points, np.float64)
    out = np.empty(p.shape, np.float64)
    for r in range(3):
        out[:, r] = p[:, 0] * rot[r, 0] + p[:, 1] * rot[r, 1] + p[:, 2] * rot[r, 2] + trans[r]
    return out


def sample(img, u, v):
    """Bilinear samples of an (h, w) or (h, w, c) array at pixel coordinates (pixel centres at +0.5)."""
    h, w = img.shape[:2]
    x = np.clip(u - 0.5, 0.0, w - 1.001)
    y = np.clip(v - 0.5, 0.0, h - 1.001)
    x0 = x.astype(np.int64)
    y0 = y.astype(np.int64)
    tx = (x - x0).astype(np.float32)
    ty = (y - y0).astype(np.float32)
    if img.ndim == 3:
        tx = tx[:, None]
        ty = ty[:, None]
    a = img[y0, x0] * (1 - tx) + img[y0, x0 + 1] * tx
    b = img[y0 + 1, x0] * (1 - tx) + img[y0 + 1, x0 + 1] * tx
    return a * (1 - ty) + b * ty


# ---------------------------------------------------------------------------
# Depth model
# ---------------------------------------------------------------------------

class DepthModel:
    def __init__(self, job):
        import onnxruntime as ort

        self._ort = ort
        model = job["model"]
        self.path = model["path"]
        self.kind = model["kind"]
        options = ort.SessionOptions()
        options.log_severity_level = 3
        # DirectML runs without memory patterns and in sequence.
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.options = options
        providers = [p for p in job.get("providers", ["CPUExecutionProvider"]) if p in ort.get_available_providers()]
        if not providers:
            providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in providers and hasattr(ort, "preload_dlls"):
            # CUDA and cuDNN come from NVIDIA's pip packages next to ONNX Runtime.
            try:
                ort.preload_dlls()
            except Exception as ex:
                info("loading the CUDA libraries failed (%s)" % first_line(ex))
        sess_providers = [(p, CUDA_OPTIONS) if p == "CUDAExecutionProvider" else p for p in providers]
        try:
            self.session = ort.InferenceSession(self.path, options, providers=sess_providers)
        except Exception as ex:  # a graphics card that cannot run the model
            if providers == ["CPUExecutionProvider"]:
                raise
            info("GPU failed (%s), using the processor" % first_line(ex))
            self.session = ort.InferenceSession(self.path, options, providers=["CPUExecutionProvider"])
        self.gpu = self.session.get_providers()[0] != "CPUExecutionProvider"
        if not self.gpu and providers[0] != "CPUExecutionProvider":
            # ONNX Runtime drops a provider it cannot load without an error.
            info("the graphics card (%s) could not be used, running on the processor: check the driver "
                 "and, on Linux, that ONNX Runtime for NVIDIA cards is installed" % providers[0])
        self.input = self.session.get_inputs()[0]
        self.dtype = np.float16 if "float16" in self.input.type else np.float32
        size = int(model.get("size", 0))
        self.auto_size = False
        if self.kind == "da3":
            if size not in DA3_SIZES:
                size = 1036 if self.gpu else 518
                self.auto_size = True
        elif size <= 0:
            size = 518
        self.size = size
        info("depth model %s on %s, input %d" % (os.path.basename(self.path), self.session.get_providers()[0],
                                                  self.size))

    def _fall_back_to_cpu(self, ex):
        """The graphics card failed while running (out of memory, driver): continue on the processor."""
        info("GPU failed while running (%s), using the processor" % first_line(ex))
        self.session = self._ort.InferenceSession(self.path, self.options, providers=["CPUExecutionProvider"])
        self.gpu = False
        if self.auto_size:
            self.size = 518

    def _run(self, tensor):
        """Model output, or None when the input size or the device changed and the frame must be prepared again."""
        try:
            return self.session.run(None, {self.input.name: tensor})[0]
        except Exception as ex:
            if not self.gpu:
                raise
            text = str(ex).lower()
            smaller = [d for d in DA3_SIZES if 518 <= d < self.size]
            if self.auto_size and smaller and any(w in text for w in ("memory", "alloc", "oom")):
                # Out of graphics memory (another program uses the card): a smaller
                # input on the card is still much faster than the processor.
                info("GPU out of memory at input %d, trying %d on the graphics card" % (self.size, smaller[0]))
                self.size = smaller[0]
                return None
            self._fall_back_to_cpu(ex)
            return None

    def predict(self, rgb):
        """Disparity-like map (larger = nearer, 0 = sky) at the model's resolution for an (h, w, 3) 0..1 image.

        Returns (map, (h_map, w_map)) where the map covers the whole image.
        """
        h, w = rgb.shape[:2]
        out = None
        while out is None:  # a second pass only after the graphics card failed (input size may change)
            if self.kind == "da3":
                side = self.size
                scale = side / max(h, w)
                nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                x = np.zeros((side, side, 3), np.float32)  # zero after normalising = mean colour
                y0, x0 = (side - nh) // 2, (side - nw) // 2
                x[y0:y0 + nh, x0:x0 + nw] = (resize(rgb, nw, nh) - MEAN) / STD
            else:
                scale = self.size / min(h, w)
                nh = max(14, int(round(h * scale / 14.0)) * 14)
                nw = max(14, int(round(w * scale / 14.0)) * 14)
                x = (resize(rgb, nw, nh) - MEAN) / STD
                y0 = x0 = 0
            tensor = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=self.dtype)
            out = self._run(tensor)
        out = np.asarray(out, np.float32).reshape(out.shape[-2], out.shape[-1])
        out = out[y0:y0 + nh, x0:x0 + nw]
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return np.maximum(out, 0.0)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

class Camera:
    """Pinhole camera with polynomial radial distortion. Pixels have their origin top left, y down."""

    def __init__(self, cam, width, height):
        self.fx, self.fy = float(cam["fx"]), float(cam["fy"])
        self.cx, self.cy = float(cam["cx"]), float(cam["cy"])
        k = list(cam.get("k", [])) + [0.0, 0.0, 0.0]
        self.k1, self.k2, self.k3 = (float(v) for v in k[:3])
        self.width, self.height = width, height
        # Points beyond this radius (normalised, undistorted) are outside the
        # picture; the distortion polynomial must not fold them back in.
        a, b = self.rays(np.array([0.0, width, 0.0, width]), np.array([0.0, 0.0, height, height]))
        self.r2_max = float(np.max(a * a + b * b)) * 1.3

    def _factor(self, r2):
        return 1.0 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))

    def project(self, x, y, z):
        """Camera space (x right, y down, z forward) to pixels; NaN behind the camera or far outside."""
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(z > 1e-9, x / z, np.nan)
            b = np.where(z > 1e-9, y / z, np.nan)
            r2 = a * a + b * b
            f = np.where(r2 < self.r2_max, self._factor(r2), np.nan)
        return self.fx * a * f + self.cx, self.fy * b * f + self.cy

    def inside(self, u, v):
        with np.errstate(invalid="ignore"):
            return np.isfinite(u) & np.isfinite(v) & (u >= 0) & (v >= 0) & (u < self.width) & (v < self.height)

    def rays(self, u, v):
        """Undistorted normalised coordinates (x/z, y/z) of pixels."""
        a0 = (np.asarray(u, np.float64) - self.cx) / self.fx
        b0 = (np.asarray(v, np.float64) - self.cy) / self.fy
        a, b = a0.copy(), b0.copy()
        if self.k1 or self.k2 or self.k3:
            for _ in range(20):
                f = self._factor(a * a + b * b)
                a, b = a0 / f, b0 / f
        return a, b


class PixelRays:
    """Undistorted rays (x/z, y/z) of the pixel centres of a depth map size, computed once."""

    def __init__(self, camera):
        self.camera = camera
        self.cache = {}

    def get(self, hm, wm):
        if (hm, wm) not in self.cache:
            cam = self.camera
            uu, vv = np.meshgrid((np.arange(wm) + 0.5) * cam.width / wm, (np.arange(hm) + 0.5) * cam.height / hm)
            self.cache[(hm, wm)] = cam.rays(uu, vv)
        return self.cache[(hm, wm)]


def world_points(view, rays, rows, cols, depth):
    """World positions of depth map pixels of a view."""
    a, b = rays
    z = np.asarray(depth, np.float64)
    pc = np.stack([a[rows, cols] * z, b[rows, cols] * z, z], axis=1)
    return transform(pc - view["trans"], view["rot"].T, np.zeros(3))


# ---------------------------------------------------------------------------
# First scale of every frame from its solved points
# ---------------------------------------------------------------------------

def _visible_points(points, ranges, frame, rot, trans, camera):
    """Pixels and depths of the solved points that this frame sees."""
    pc = transform(points, rot, trans)
    keep = pc[:, 2] > 1e-6
    if ranges is not None:
        known = ranges[:, 1] > 0
        keep &= ~known | ((ranges[:, 0] <= frame) & (frame <= ranges[:, 1]))
    pc = pc[keep]
    u, v = camera.project(pc[:, 0], pc[:, 1], pc[:, 2])
    inside = camera.inside(u, v)
    u, v, z = u[inside], v[inside], pc[inside, 2]
    if len(z) == 0:
        return u, v, z
    # Points hidden behind nearer points: keep only those close to the
    # nearest point in their part of the image.
    cell = max(8.0, max(camera.width, camera.height) / 60.0)
    cols = int(math.ceil(camera.width / cell))
    key = (v // cell).astype(np.int64) * cols + (u // cell).astype(np.int64)
    order = np.argsort(key, kind="stable")
    k_sorted = key[order]
    starts = np.r_[0, np.nonzero(np.diff(k_sorted))[0] + 1]
    nearest = np.minimum.reduceat(z[order], starts)
    near_of = np.empty_like(z)
    near_of[order] = np.repeat(nearest, np.diff(np.r_[starts, len(z)]))
    front = z <= near_of * 1.25
    return u[front], v[front], z[front]


def _fit(pred, z, space, rng):
    """Robust fit of the model output to point depths.

    space 'disp': 1/z = s * pred + t; space 'depth': z = a / pred + b.
    Returns (params, residual log errors, inlier mask) or None.
    """
    n = len(z)
    if n < 8:
        return None
    if space == 'disp':
        x, y = pred, 1.0 / z
    else:
        x, y = 1.0 / np.maximum(pred, 1e-6), z
    i = rng.integers(0, n, RANSAC_ITERATIONS)
    j = rng.integers(0, n, RANSAC_ITERATIONS)
    dx = x[i] - x[j]
    ok = np.abs(dx) > 1e-9
    i, j, dx = i[ok], j[ok], dx[ok]
    if len(i) == 0:
        return None
    slope = (y[i] - y[j]) / dx
    icpt = y[i] - slope * x[i]
    good = slope > 0
    slope, icpt = slope[good], icpt[good]
    if len(slope) == 0:
        return None
    est = slope[:, None] * x[None, :] + icpt[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = 1.0 / est if space == 'disp' else est
        res = np.abs(np.log(np.where(depth > 0, depth, np.nan) / z[None, :]))
    score = np.nansum(np.where(res < INLIER_LOG, 1.0 - (res / INLIER_LOG) ** 2, 0.0), axis=1)
    best = int(np.argmax(score))
    params = np.array([slope[best], icpt[best]])
    inl = None
    for _ in range(4):
        depth = _apply(params, x, space)
        with np.errstate(divide="ignore", invalid="ignore"):
            res = np.log(np.where(depth > 0, depth, np.nan) / z)
        inl = np.abs(np.nan_to_num(res, nan=9.0)) < INLIER_LOG
        if inl.sum() < 6:
            return None
        # Least squares on the inliers, weighted to relative depth errors.
        if space == 'disp':
            a = np.stack([z[inl] * x[inl], z[inl]], axis=1)
        else:
            a = np.stack([x[inl] / z[inl], 1.0 / z[inl]], axis=1)
        sol = np.linalg.lstsq(a, np.ones(int(inl.sum())), rcond=None)[0]
        if sol[0] <= 0:
            break
        params = sol
    depth = _apply(params, x, space)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.nan_to_num(np.log(np.where(depth > 0, depth, np.nan) / z), nan=9.0)
    return params, res, np.abs(res) < INLIER_LOG


def _apply(params, x, space):
    est = params[0] * x + params[1]
    if space == 'disp':
        with np.errstate(divide="ignore"):
            return np.where(est > 1e-9, 1.0 / np.maximum(est, 1e-9), -1.0)
    return est


def first_scales(preds, frames, points, ranges, camera, rng):
    """Model output of every key frame scaled to the solved points it sees.

    The fit is 1 / depth = s * output + t: the model output behaves like
    inverse depth, and a relation that is affine in inverse depth keeps flat
    surfaces flat. Returns (views, skipped).
    """
    hm, wm = preds[0].shape
    su, sv = wm / camera.width, hm / camera.height
    views, skipped = [], []
    for n, item in enumerate(frames):
        rot = np.asarray(item["rot"], np.float64)
        trans = np.asarray(item["trans"], np.float64)
        u, v, z = _visible_points(points, ranges, item["frame"], rot, trans, camera)
        p = sample(preds[n], u * su, v * sv) if len(z) else np.zeros(0)
        ok = p > 1e-4
        u, v, z, p = u[ok], v[ok], z[ok], p[ok]
        if len(z) < 12:
            skipped.append((item["frame"], "too few solved points in view (%d)" % len(z)))
            continue
        fit = _fit(p, z, 'disp', rng)
        share = float(fit[2].mean()) if fit is not None else 0.0
        if share < MIN_FIRST_FIT:
            skipped.append((item["frame"], "only %d%% of the solved points fit the depth" % round(100 * share)))
            continue
        pred = preds[n]
        inv = fit[0][0] * pred + fit[0][1]
        valid = (pred > 1e-4) & (inv > 1e-9)
        if valid.sum() < 100:
            skipped.append((item["frame"], "no usable depth"))
            continue
        views.append({"index": n, "frame": item["frame"], "rot": rot, "trans": trans, "center": -rot.T @ trans,
                      "inv": np.where(valid, inv, 0.0).astype(np.float32), "valid": valid,
                      "m": float(np.median(inv[valid])), "u": u, "v": v, "z": z, "first_fit": share})
    return views, skipped


def _scale_offset(va, vb, camera, rays):
    """Log depth of frame b minus that of frame a at the places both see: (values, share of a's samples).
    Places hidden in one of the frames are not sorted out here: the median of both directions is used."""
    step = SAMPLE_STEP
    hm, wm = va["inv"].shape
    rows, cols = np.mgrid[step // 2:hm:step, step // 2:wm:step]
    rows, cols = rows.ravel(), cols.ravel()
    ok = va["valid"][rows, cols]
    rows, cols = rows[ok], cols[ok]
    if len(rows) == 0:
        return np.zeros(0), 0.0
    z = 1.0 / va["inv"][rows, cols].astype(np.float64)
    a, b = rays[0][rows, cols], rays[1][rows, cols]
    world = transform(np.stack([a * z, b * z, z], 1) - va["trans"], va["rot"].T, np.zeros(3))
    pb = transform(world, vb["rot"], vb["trans"])
    u, v = camera.project(pb[:, 0], pb[:, 1], pb[:, 2])
    inside = camera.inside(u, v) & (pb[:, 2] > 1e-9)
    r = np.clip((v[inside] * hm / camera.height).astype(np.int64), 0, hm - 1)
    c = np.clip((u[inside] * wm / camera.width).astype(np.int64), 0, wm - 1)
    seen = vb["valid"][r, c]
    diff = -np.log(vb["inv"][r[seen], c[seen]].astype(np.float64)) - np.log(pb[inside, 2][seen])
    return diff, len(diff) / len(rows)


def chain_scales(views, camera, rays):
    """Log scale of every frame's depth relative to the frames next to it, from the places they share.

    Returns (scales, linked): linked[k] says whether frame k shares enough with any other frame.
    """
    n = len(views)
    pairs, values, weights = [], [], []
    for a in range(n):
        for b in range(a + 1, min(n, a + 1 + CHAIN_REACH)):
            ab, share_ab = _scale_offset(views[a], views[b], camera, rays)
            ba, share_ba = _scale_offset(views[b], views[a], camera, rays)
            if min(len(ab), len(ba)) < CHAIN_SAMPLES:
                continue
            spread = sum(float(np.subtract(*np.percentile(d, (75, 25)))) for d in (ab, ba)) / 2.0
            pairs.append((a, b))
            values.append(float(np.median(ab) - np.median(ba)) / 2.0)
            weights.append(min(share_ab, share_ba) / (0.02 + spread))
    linked = np.zeros(n, bool)
    if not pairs:
        return np.zeros(n), linked
    lhs = np.zeros((len(pairs), n))
    for i, (a, b) in enumerate(pairs):
        lhs[i, a], lhs[i, b] = -1.0, 1.0
        linked[[a, b]] = True
    values, weights = np.array(values), np.array(weights)
    w = weights
    for _ in range(20):
        root = np.sqrt(w)
        x = np.linalg.lstsq(lhs * root[:, None], values * root, rcond=None)[0]
        w = weights * _huber(lhs @ x - values, 0.03)
    return x - np.median(x), linked


def _track_scale():
    """The module track_scale next to this file (the worker runs without the package)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "track_scale.py")
    spec = importlib.util.spec_from_file_location("autotrack_track_scale", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def steady_scale(views, preds, frames, points, ranges, camera, rays, track):
    """Take a lasting change of the scale out of the camera solve.

    `track` holds the whole solved path (frames, rot world to camera, centers) and the solve
    error. Returns None when the solve stays as it is, else (corrected solve, key frames,
    views, skipped) with the corrected solve as track_scale.rescale gives it.
    """
    ts = _track_scale()
    if len(views) < 2 * ts.MIN_SIDE:
        return None
    scales, linked = chain_scales(views, camera, rays)
    if not linked.all():
        info("the scale of the camera solve is not checked: some key frames share too little with the others")
        return None
    counts = [len(vw["z"]) for vw in views]
    numbers = [vw["frame"] for vw in views]
    found, unsure = ts.find_jumps(scales, counts)
    jumps = []
    for jump in found:
        if ts.loosely_tied(ranges, numbers[jump["first"]], numbers[jump["last"]]):
            jumps.append(jump)
        else:
            unsure.append(dict(jump, why="many points connect both sides"))

    def told(jump):
        return "the scale of the camera solve changes by %+.0f%% between frames %d and %d" % (
            100.0 * (math.exp(jump["jump"]) - 1.0), numbers[jump["first"]], numbers[jump["last"]])

    for jump in unsure:
        info("%s: left as it is (%s)" % (told(jump), jump["why"]))
    if not jumps:
        return None
    at = {int(frame): k for k, frame in enumerate(track["frames"])}
    if (ranges <= 0).any() or any(item["frame"] not in at for item in frames):
        info("%s: left as it is (the frames of the points are not known)" % told(jumps[0]))
        return None
    factor = np.interp(track["frames"], numbers, ts.correction(scales, counts, jumps))
    try:
        solve = ts.rescale(track["frames"], track["rot"], track["centers"], points, ranges, factor, camera.fx,
                           float(track["error"]))
    except np.linalg.LinAlgError:
        solve = None
    why = "the corrected path does not fit the footage"
    if solve is not None:
        keep, items = solve["keep"], []
        for item in frames:
            k = at[item["frame"]]
            items.append(dict(item, rot=solve["rot"][k].tolist(),
                              trans=(-solve["rot"][k] @ solve["centers"][k]).tolist()))
        again, skipped = first_scales(preds, items, solve["points"][keep], ranges[keep], camera,
                                      np.random.default_rng(1234))
        # Checked with the depth once more: no key frame lost and no such change left.
        if len(again) >= len(views):
            after, linked = chain_scales(again, camera, rays)
            left = sum(len(group) for group in ts.find_jumps(after, [len(vw["z"]) for vw in again]))
            if linked.all() and left <= len(unsure):
                for jump in jumps:
                    info("%s: corrected, %d of %d points dropped, solve error %.3f -> about %.3f px" % (
                        told(jump), (~keep).sum(), len(keep), float(track["error"]), solve["error"]))
                return solve, items, again, skipped
        why = "the depth does not confirm the correction"
    for jump in jumps:
        info("%s: left as it is (%s)" % (told(jump), why))
    return None


# ---------------------------------------------------------------------------
# Joint scaling of all key frames
# ---------------------------------------------------------------------------

def _huber(r, limit):
    a = np.abs(r)
    return np.where(a < limit, 1.0, limit / np.maximum(a, 1e-12))


class JointScale:
    """Depth corrections of all key frames, fitted together.

    For frame k the inverse depth becomes

        1 / depth = (1 + s_k) * w_k + m_k * (t_k + p_k * x + q_k * y)

    where w_k is the first scale from the frame's own solved points, (x, y)
    the line of sight (x/z, y/z) and m_k the frame's median inverse depth. The
    inverse depth of a plane is affine in (x, y), so this correction keeps
    every plane a plane: walls, floors and table tops stay flat. It can move,
    tilt and scale what the frame sees, but never bend it.

    The fit uses the solved points (their depth error) and the agreement
    between partner frames: a pixel of one frame, moved into the other frame
    with its depth, must land on the depth the other frame sees there. Pixels
    that land behind something nearer in the other frame are hidden there and
    say nothing. Gauss-Newton with Huber weights.
    """

    PARAMS = 4

    def __init__(self, views, camera, rays):
        self.views = views
        self.camera = camera
        self.rays = rays
        hm, wm = views[0]["inv"].shape
        self.hm, self.wm = hm, wm
        self.su, self.sv = wm / camera.width, hm / camera.height
        self.unknowns = len(views) * self.PARAMS
        self.theta = np.zeros(self.unknowns)
        self.to_zero = TO_ZERO
        self.point_error = 0.0
        self.agreement_error = 0.0
        self._prepare()
        self.pairs = self._partners()

    # -- helpers ------------------------------------------------------------

    def _pixel(self, u, v):
        rows = np.clip((v * self.sv).astype(np.int64), 0, self.hm - 1)
        cols = np.clip((u * self.su).astype(np.int64), 0, self.wm - 1)
        return rows, cols

    def _logdepth(self, k, a, b, w0):
        """Current log depth of frame k along lines of sight (a, b) whose first inverse depth
        is w0, and its derivatives: (values, usable, unknown indices (n, 4), derivatives (n, 4))."""
        o = k * self.PARAMS
        s, t, p, q = self.theta[o:o + self.PARAMS]
        m = self.views[k]["m"]
        w = w0 * (1.0 + s) + m * (t + p * a + q * b)
        ok = w > 1e-6 * m
        w = np.where(ok, w, 1.0)
        jidx = np.broadcast_to(o + np.arange(self.PARAMS), (len(w0), self.PARAMS))
        jval = -np.stack([w0, np.full(len(w0), m), m * a, m * b], 1) / w[:, None]
        return -np.log(w), ok, jidx, jval

    def _prepare(self):
        """Pixel samples (away from depth edges) and usable solved points of every frame."""
        step = SAMPLE_STEP
        rows, cols = np.mgrid[step // 2:self.hm:step, step // 2:self.wm:step]
        rows, cols = rows.ravel(), cols.ravel()
        ra, rb = self.rays
        for vw in self.views:
            d = np.where(vw["valid"], 1.0 / np.maximum(vw["inv"], 1e-12), 0.0).astype(np.float32)
            clean = clean_depth(d, 0.0, np.inf) > 0
            vw["clean"] = clean
            ok = clean[rows, cols]
            r, c = rows[ok], cols[ok]
            vw["s_w"] = vw["inv"][r, c].astype(np.float64)
            vw["s_a"], vw["s_b"] = ra[r, c], rb[r, c]
            pr, pc = self._pixel(vw["u"], vw["v"])
            pok = clean[pr, pc]
            vw["p_w"] = vw["inv"][pr[pok], pc[pok]].astype(np.float64)
            vw["p_a"], vw["p_b"] = self.camera.rays(vw["u"][pok], vw["v"][pok])
            vw["p_logz"] = np.log(vw["z"][pok])

    def _partners(self):
        """Pairs of frames that see much of the same: per frame the biggest overlaps
        and, among the rest, the longest baselines (they pin the depth best)."""
        cam = self.camera
        pairs = set()
        for i, vi in enumerate(self.views):
            sub = slice(None, None, 9)
            z = 1.0 / np.maximum(vi["s_w"][sub], 1e-12)
            if len(z) == 0:
                continue
            world = transform(np.stack([vi["s_a"][sub] * z, vi["s_b"][sub] * z, z], 1) - vi["trans"],
                              vi["rot"].T, np.zeros(3))
            found = []
            for j, vj in enumerate(self.views):
                if j == i:
                    continue
                pj = transform(world, vj["rot"], vj["trans"])
                u, v = cam.project(pj[:, 0], pj[:, 1], pj[:, 2])
                share = float(cam.inside(u, v).mean())
                if share >= MIN_OVERLAP:
                    found.append((share, float(np.linalg.norm(vi["center"] - vj["center"])), j))
            near = sorted(found, key=lambda f: -f[0])[:PARTNERS_NEAR]
            far = sorted([f for f in found if f not in near], key=lambda f: -f[1])[:PARTNERS_FAR]
            for f in near + far:
                pairs.add((min(i, f[2]), max(i, f[2])))
        return sorted(pairs)

    # -- terms ----------------------------------------------------------------

    def _agreement(self, a, b, limit):
        """Terms 'frame a's samples, moved into frame b, land on b's depth' (or None)."""
        va, vb = self.views[a], self.views[b]
        la, oka, ja_idx, ja_val = self._logdepth(a, va["s_a"], va["s_b"], va["s_w"])
        z = np.exp(la)
        world = transform(np.stack([va["s_a"] * z, va["s_b"] * z, z], 1) - va["trans"], va["rot"].T, np.zeros(3))
        pb = transform(world, vb["rot"], vb["trans"])
        u, v = self.camera.project(pb[:, 0], pb[:, 1], pb[:, 2])
        idx = np.nonzero(self.camera.inside(u, v) & oka)[0]
        if len(idx) < 50:
            return None
        rows, cols = self._pixel(u[idx], v[idx])
        good = vb["clean"][rows, cols]
        idx, rows, cols = idx[good], rows[good], cols[good]
        if len(idx) < 50:
            return None
        ra, rb = self.rays
        lb, okb, jb_idx, jb_val = self._logdepth(b, ra[rows, cols], rb[rows, cols],
                                                 vb["inv"][rows, cols].astype(np.float64))
        zb = pb[idx, 2]
        r = lb - np.log(zb)
        # b sees something nearer there: the sample is hidden in b and says nothing.
        keep = okb & (r > -max(2.5 * limit, 0.06))
        if keep.sum() < 50:
            return None
        idx, r, zb = idx[keep], r[keep], zb[keep]
        jb_idx, jb_val = jb_idx[keep], jb_val[keep]
        # How the depth in b follows the depth in a (less the part along the baseline).
        cb = transform(va["center"][None, :], vb["rot"], vb["trans"])[0]
        follow = (zb - cb[2]) / zb
        jidx = np.concatenate([jb_idx, ja_idx[idx]], 1)
        jval = np.concatenate([jb_val, -follow[:, None] * ja_val[idx]], 1)
        w = CROSS_WEIGHT * min(1.0, CROSS_SAMPLES / len(r)) * _huber(r, limit)
        return jidx, jval, r, w

    def _terms(self, limit):
        parts, point_err, cross_err = [], [], []
        for k, vw in enumerate(self.views):
            if len(vw["p_w"]) == 0:
                continue
            val, ok, jidx, jval = self._logdepth(k, vw["p_a"], vw["p_b"], vw["p_w"])
            r = (val - vw["p_logz"])[ok]
            if len(r) == 0:
                continue
            parts.append((jidx[ok], jval[ok], r, min(1.0, POINT_CAP / len(r)) * _huber(r, POINT_SIGMA)))
            point_err.append(np.abs(r))
        for i, j in self.pairs:
            for a, b in ((i, j), (j, i)):
                term = self._agreement(a, b, limit)
                if term is not None:
                    parts.append(term)
                    cross_err.append(np.abs(term[2]))
        return parts, point_err, cross_err

    def _normal_equations(self, parts):
        n = self.unknowns
        k = max(p[0].shape[1] for p in parts)

        def pad(a, fill):
            return np.concatenate([a, np.full((len(a), k - a.shape[1]), fill, a.dtype)], 1)

        jidx = np.concatenate([pad(np.asarray(p[0]), 0) for p in parts])
        jval = np.concatenate([pad(p[1], 0.0) for p in parts])
        r = np.concatenate([p[2] for p in parts])
        w = np.concatenate([p[3] for p in parts])
        lhs = np.zeros((n, n))
        rhs = np.zeros(n)
        for a in range(k):
            wa = w * jval[:, a]
            rhs -= np.bincount(jidx[:, a], wa * r, n)
            for b in range(a, k):
                m = np.bincount(jidx[:, a] * n + jidx[:, b], wa * jval[:, b], n * n).reshape(n, n)
                lhs += m
                if b != a:
                    lhs += m.T
        # A weak pull towards no correction keeps frames without data where they are.
        lhs[np.arange(n), np.arange(n)] += self.to_zero
        rhs -= self.to_zero * self.theta
        return lhs, rhs

    def spread(self):
        """How much the corrections change the proportions inside a picture: the 10-90 % range of
        the log depth change in a frame, median of the frames (0: every frame is only scaled)."""
        spans = []
        for k, vw in enumerate(self.views):
            if len(vw["s_w"]) == 0:
                continue
            val, ok, _, _ = self._logdepth(k, vw["s_a"], vw["s_b"], vw["s_w"])
            if not ok.any():
                return float("inf")
            lo, hi = np.percentile((val + np.log(vw["s_w"]))[ok], (10, 90))
            spans.append(hi - lo)
        return float(np.median(spans)) if spans else 0.0

    def _solve(self, report):
        for it, limit in enumerate(JOINT_SIGMAS):
            parts, point_err, cross_err = self._terms(limit)
            if not parts:
                break
            lhs, rhs = self._normal_equations(parts)
            try:
                step = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
            self.theta += step
            report(it + 1, len(JOINT_SIGMAS))

    def run(self, report):
        _, point0, _ = self._terms(JOINT_SIGMAS[-1])
        before = float(np.median(np.concatenate(point0))) if point0 else 0.0
        self._solve(report)
        spread = self.spread()
        if spread > SPREAD_LIMIT:
            # Frames that see few points can agree with each other on a common but
            # wrong (flattened, tilted) shape. Matched again with a stronger pull.
            self.theta[:] = 0.0
            self.to_zero = TO_ZERO_STRONG
            self._solve(report)
            held = self.spread()
            info("the joint correction bent the depth too much (%.0f%%): matched again with a limit (%.0f%%)" % (
                100.0 * spread, 100.0 * held))
            if held > SPREAD_LIMIT:
                info("still too much: the key frames keep their own scales")
                self.theta[:] = 0.0
        parts, point_err, cross_err = self._terms(JOINT_SIGMAS[-1])
        self.point_error = float(np.median(np.concatenate(point_err))) if point_err else 0.0
        self.agreement_error = float(np.median(np.concatenate(cross_err))) if cross_err else 0.0
        if point_err and self.point_error > max(3.0 * before, 0.05):
            # A few key frames with a grossly wrong first scale can drag every
            # frame away from the solve (the agreement terms outweigh the points).
            # Such a result is worse than no joint correction at all.
            info("the joint correction drifted away from the solved points (%.1f%% -> %.1f%%): "
                 "the key frames keep their own scales" % (100.0 * before, 100.0 * self.point_error))
            self.theta[:] = 0.0
            parts, point_err, cross_err = self._terms(JOINT_SIGMAS[-1])
            self.point_error = float(np.median(np.concatenate(point_err))) if point_err else 0.0
            self.agreement_error = float(np.median(np.concatenate(cross_err))) if cross_err else 0.0
        return self

    def depth(self, k):
        """Corrected depth map of frame k (0 where there is no depth)."""
        vw = self.views[k]
        o = k * self.PARAMS
        s, t, p, q = self.theta[o:o + self.PARAMS]
        ra, rb = self.rays
        w = vw["inv"].astype(np.float64) * (1.0 + s) + vw["m"] * (t + p * ra + q * rb)
        ok = vw["valid"] & (w > 1e-6 * vw["m"])
        return np.where(ok, 1.0 / np.where(ok, w, 1.0), 0.0).astype(np.float32)

    def correction(self, k):
        """(scale, shift, tilt) of frame k's correction, relative to its median inverse depth."""
        o = k * self.PARAMS
        s, t, p, q = self.theta[o:o + self.PARAMS]
        return float(s), float(t), float(math.hypot(p, q))


# ---------------------------------------------------------------------------
# Depth maps
# ---------------------------------------------------------------------------

def clean_depth(depth, near, far):
    """Invalidate sky, too near/far pixels and depth edges (pixels between foreground and background)."""
    d = depth.copy()
    bad = (d <= 0) | (d < near) | (d > far)
    d[bad] = np.nan
    edge = np.zeros(d.shape, bool)
    with np.errstate(invalid="ignore"):
        jx = np.abs(np.diff(d, axis=1)) / np.fmin(d[:, 1:], d[:, :-1])
        jy = np.abs(np.diff(d, axis=0)) / np.fmin(d[1:, :], d[:-1, :])
        ex = np.nan_to_num(jx, nan=0.0) > EDGE_JUMP
        ey = np.nan_to_num(jy, nan=0.0) > EDGE_JUMP
    edge[:, 1:] |= ex
    edge[:, :-1] |= ex
    edge[1:, :] |= ey
    edge[:-1, :] |= ey
    grown = edge.copy()
    grown[1:, :] |= edge[:-1, :]
    grown[:-1, :] |= edge[1:, :]
    grown[:, 1:] |= edge[:, :-1]
    grown[:, :-1] |= edge[:, 1:]
    d[grown] = np.nan
    return np.nan_to_num(d, nan=0.0).astype(np.float32)


def smooth_depth(depth, radius=None, sigma=None):
    """Remove fine noise of a depth map without bending planes or blurring edges.

    Averages inverse depth over a (2 radius + 1)^2 window. Inverse depth is
    affine across a plane, so the average leaves planes exactly flat. Only
    neighbours whose inverse depth is within `sigma` (relative) of the pixel
    take part, so separate surfaces do not mix.
    """
    radius = SMOOTH_RADIUS if radius is None else radius
    sigma = SMOOTH_SIGMA if sigma is None else sigma
    if radius <= 0:
        return depth
    h, w = depth.shape
    inv = np.where(depth > 0, 1.0 / np.maximum(depth, 1e-12), 0.0).astype(np.float32)
    pad = np.pad(inv, radius)
    acc = np.zeros((h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    limit = np.float32(sigma) * inv
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nb = pad[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            ok = (nb > 0) & (np.abs(nb - inv) <= limit)
            acc += np.where(ok, nb, 0.0)
            wsum += ok
    out = np.where((inv > 0) & (wsum > 0), wsum / np.maximum(acc, 1e-12), 0.0)
    return out.astype(np.float32)


def _box(img, r):
    """Sum over (2 r + 1)^2 windows (zero outside the picture)."""
    c = np.cumsum(np.cumsum(np.pad(img, ((r + 1, r), (r + 1, r))), axis=0), axis=1)
    return c[2 * r + 1:, 2 * r + 1:] - c[:-2 * r - 1, 2 * r + 1:] - c[2 * r + 1:, :-2 * r - 1] + c[:-2 * r - 1, :-2 * r - 1]


def flatten_depth(depth, radius=None, rel=None):
    """Flatten the fine relief the depth model draws on flat, textured surfaces (screens, posters, carpets).

    An edge-preserving (self-guided) filter on inverse depth: in a window whose inverse depth varies by
    less than `rel` of its value the depth becomes the local average, which is exact for planes (inverse
    depth is affine across a plane); where it varies more (edges, real shapes) it stays. Each frame's relief
    is different, and fused together it leaves creases on surfaces that should be flat.
    """
    radius = FLAT_RADIUS if radius is None else radius
    rel = FLAT_REL if rel is None else rel
    if radius <= 0:
        return depth
    valid = depth > 0
    inv = np.where(valid, 1.0 / np.maximum(depth, 1e-12), 0.0).astype(np.float64)
    m = valid.astype(np.float64)
    n = np.maximum(_box(m, radius), 1.0)
    mean = _box(inv, radius) / n
    var = np.maximum(_box(inv * inv, radius) / n - mean * mean, 0.0)
    a = var / (var + (rel * mean) ** 2 + 1e-30)
    b = mean - a * mean
    # Average the linear coefficients over the window too (valid pixels only).
    a = _box(a * m, radius) / n
    b = _box(b * m, radius) / n
    out = a * inv + b
    return np.where(valid & (out > 0), 1.0 / np.maximum(out, 1e-12), 0.0).astype(np.float32)


def pixel_normals(depth, rays, step=3):
    """Surface normals (camera space, unit) of a depth map's pixels and where they are valid."""
    a, b = rays
    z = depth.astype(np.float64)
    valid = z > 0
    pts = np.stack([a * z, b * z, z], axis=-1)
    s = step
    dx = np.zeros_like(pts)
    dy = np.zeros_like(pts)
    dx[:, s:-s] = pts[:, 2 * s:] - pts[:, :-2 * s]
    dy[s:-s, :] = pts[2 * s:, :] - pts[:-2 * s, :]
    good = valid.copy()
    good[:, s:-s] &= valid[:, 2 * s:] & valid[:, :-2 * s]
    good[s:-s, :] &= valid[2 * s:, :] & valid[:-2 * s, :]
    good[:, :s] = good[:, -s:] = False
    good[:s, :] = good[-s:, :] = False
    nrm = np.cross(dx, dy)
    nl = np.linalg.norm(nrm, axis=-1)
    good &= nl > 0
    return nrm / np.maximum(nl, 1e-30)[..., None], good


def scene_planes(views, rays, rng, step=6):
    """The big planes of the scene (world space, (normal, offset)) from the depth maps of all frames.

    RANSAC on depth samples of every frame with their normals; the tolerance is PLANE_TOL of each sample's
    depth, so near and far surfaces are judged alike. A plane is refit to all its samples, which average
    the frames that disagree a little.
    """
    if PLANE_TOL <= 0:
        return [], None
    pts, nrms, zs = [], [], []
    for vw in views:
        nrm, good = vw["normals"]
        rows, cols = np.nonzero(good[::step, ::step])
        rows, cols = rows * step, cols * step
        z = vw["depth"][rows, cols].astype(np.float64)
        pts.append(world_points(vw, rays, rows, cols, z))
        nrms.append(nrm[rows, cols] @ vw["rot"])  # camera to world: rot.T @ n, row-wise n @ rot
        zs.append(z)
    if not pts:
        return [], None
    pts, nrms, zs = np.concatenate(pts), np.concatenate(nrms), np.concatenate(zs)
    n_all = len(pts)
    cos1 = math.cos(math.radians(PLANE_ANGLE))
    free = np.ones(n_all, bool)
    planes = []
    for _ in range(PLANE_MAX):
        ids = np.nonzero(free)[0]
        if len(ids) < PLANE_SHARE * n_all:
            break
        sub = ids if len(ids) <= 30000 else rng.choice(ids, 30000, replace=False)
        best = (0, None, None)
        for _it in range(300):
            i = sub[rng.integers(len(sub))]
            n0 = nrms[i]
            d0 = -n0 @ pts[i]
            ok = (np.abs(pts[sub] @ n0 + d0) < PLANE_TOL * zs[sub]) & (np.abs(nrms[sub] @ n0) > cos1)
            count = int(ok.sum())
            if count > best[0]:
                best = (count, n0, d0)
        if best[0] < PLANE_SHARE * len(sub) * n_all / max(1, len(ids)):
            break
        n0, d0 = best[1], best[2]
        inl = ids[:0]
        for _r in range(3):
            ok = (np.abs(pts[ids] @ n0 + d0) < PLANE_TOL * zs[ids]) & (np.abs(nrms[ids] @ n0) > cos1)
            inl = ids[ok]
            if len(inl) < 3:
                break
            mu = pts[inl].mean(axis=0)
            x = pts[inl] - mu
            n1 = np.linalg.eigh(x.T @ x)[1][:, 0]
            n0 = n1 if n1 @ n0 >= 0 else -n1
            d0 = -n0 @ mu
        free[inl] = False
        if len(inl) >= PLANE_SHARE * n_all:
            planes.append({"normal": n0, "d": d0, "share": len(inl) / n_all, "samples": inl})
    return planes, pts


def plane_regions(view, rays, planes):
    """The area of every scene plane in this view: (mask, plane depth, relative distance) per plane.

    It starts at pixels within PLANE_TOL of their depth from the plane (facing like it) and grows over
    neighbours without a depth step that face like it, so a surface the depth model bent is taken whole
    while things standing on it (behind their own edges) stay out.
    """
    a, b = rays
    z = view["depth"].astype(np.float64)
    nrm, good = view["normals"]
    with np.errstate(invalid="ignore", divide="ignore"):
        step_x = np.abs(np.diff(z, axis=1)) <= PLANE_STEP * np.minimum(z[:, 1:], z[:, :-1])
        step_y = np.abs(np.diff(z, axis=0)) <= PLANE_STEP * np.minimum(z[1:, :], z[:-1, :])
    cos1 = math.cos(math.radians(PLANE_ANGLE))
    cos_grow = math.cos(math.radians(PLANE_GROW_ANGLE))
    out = []
    for plane in planes:
        n_w, d_w = plane["normal"], plane["d"]
        n_c = view["rot"] @ n_w
        d_c = d_w - n_c @ view["trans"]
        denom = n_c[0] * a + n_c[1] * b + n_c[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            zp = np.where(np.abs(denom) > 1e-9, -d_c / denom, 0.0)
            rel = np.abs(z - zp) / np.maximum(z, 1e-12)
        facing = np.abs(np.einsum("ijk,k->ij", nrm, n_c))
        ok = good & (zp > 0)
        region = ok & (rel < PLANE_TOL) & (facing > cos1)
        if region.any():
            passable = ok & (facing > cos_grow) & (rel < PLANE_REACH)
            gx, gy = step_x, step_y
            for _ in range(PLANE_GROW):
                grown = region.copy()
                grown[:, 1:] |= region[:, :-1] & gx
                grown[:, :-1] |= region[:, 1:] & gx
                grown[1:, :] |= region[:-1, :] & gy
                grown[:-1, :] |= region[1:, :] & gy
                grown &= passable
                if np.array_equal(grown, region):
                    break
                region = grown
        out.append(region)
    return out


def merge_planes(planes, samples, regions):
    """Planes whose areas overlap in the frames are one surface (the depth model bent it, so RANSAC
    split it into slightly tilted planes): they become one plane, fitted to all their samples.
    Returns the merged planes, each with the list of the original planes it covers."""
    k = len(planes)
    parent = list(range(k))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    size = np.zeros(k)
    both = np.zeros((k, k))
    for regs in regions:
        for i in range(k):
            size[i] += regs[i].sum()
        for i in range(k):
            for j in range(i + 1, k):
                both[i, j] += np.count_nonzero(regs[i] & regs[j])
    cos_merge = math.cos(math.radians(PLANE_GROW_ANGLE))
    for i in range(k):
        for j in range(i + 1, k):
            similar = abs(float(planes[i]["normal"] @ planes[j]["normal"])) > cos_merge
            if similar and both[i, j] > 0.5 * max(1.0, min(size[i], size[j])):
                parent[root(i)] = root(j)
    merged = []
    for r in sorted(set(root(i) for i in range(k))):
        members = [i for i in range(k) if root(i) == r]
        idx = np.concatenate([planes[i]["samples"] for i in members])
        mu = samples[idx].mean(axis=0)
        x = samples[idx] - mu
        n0 = np.linalg.eigh(x.T @ x)[1][:, 0]
        merged.append({"normal": n0, "d": -n0 @ mu, "members": members})
    return merged


def snap_to_planes(view, rays, merged, regions):
    """Put the view's pixels in the area of a scene plane exactly on it (fading in over PLANE_FADE pixels
    from the area's border); a pixel in several areas takes the nearest plane."""
    if not merged:
        return view["depth"]
    a, b = rays
    z = view["depth"].astype(np.float64)
    best_rel = np.full(z.shape, np.inf)
    best_z = np.zeros(z.shape)
    best_k = np.full(z.shape, -1)
    for k, plane in enumerate(merged):
        region = np.zeros(z.shape, bool)
        for i in plane["members"]:
            region |= regions[i]
        if not region.any():
            continue
        n_c = view["rot"] @ plane["normal"]
        d_c = plane["d"] - n_c @ view["trans"]
        denom = n_c[0] * a + n_c[1] * b + n_c[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            zp = np.where(np.abs(denom) > 1e-9, -d_c / denom, 0.0)
            rel = np.abs(z - zp) / np.maximum(z, 1e-12)
        take = region & (zp > 0) & (rel < best_rel)
        best_rel = np.where(take, rel, best_rel)
        best_z = np.where(take, zp, best_z)
        best_k = np.where(take, k, best_k)
    snapped = np.isfinite(best_rel)
    if not snapped.any():
        return view["depth"]
    w = _ramp(_distance_to(~snapped, PLANE_FADE), PLANE_FADE) if PLANE_FADE > 0 else snapped.astype(np.float64)
    shift = np.where(snapped, best_z - z, 0.0)
    if PLANE_DETAIL > 0:
        # Remove only the smooth part of the distance from the plane (averaged over each plane's own area).
        smooth = np.zeros(z.shape)
        for k in range(len(merged)):
            m = (best_k == k).astype(np.float64)
            if m.any():
                smooth += np.where(best_k == k, _box(shift * m, PLANE_DETAIL) / np.maximum(_box(m, PLANE_DETAIL), 1.0), 0.0)
        shift = smooth
    out = np.where(snapped, z + w * shift, z)
    return np.where(z > 0, out, 0.0).astype(np.float32)


def confidence(depth, rays, step=2):
    """Cosine of the angle between line of sight and surface, per pixel (at least CONF_FLOOR;
    0 without depth). Surfaces seen straight on count fully, surfaces seen at a grazing
    angle (where depth is least reliable) count little."""
    a, b = rays
    z = depth.astype(np.float64)
    valid = z > 0
    pts = np.stack([a * z, b * z, z], axis=-1)
    dx = np.zeros_like(pts)
    dy = np.zeros_like(pts)
    dx[:, step:-step] = pts[:, 2 * step:] - pts[:, :-2 * step]
    dy[step:-step, :] = pts[2 * step:, :] - pts[:-2 * step, :]
    okx = np.zeros(valid.shape, bool)
    oky = np.zeros(valid.shape, bool)
    okx[:, step:-step] = valid[:, 2 * step:] & valid[:, :-2 * step]
    oky[step:-step, :] = valid[2 * step:, :] & valid[:-2 * step, :]
    n = np.cross(dx, dy)
    nn = np.linalg.norm(n, axis=-1)
    pn = np.linalg.norm(pts, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.abs((n * pts).sum(axis=-1)) / (nn * pn)
    good = okx & oky & (nn > 0)
    cos = np.where(good, np.nan_to_num(cos, nan=0.5), 0.0)
    # The cosine from neighbouring pixels is noisy, most of all on slanted surfaces, and it sets
    # the fusion band there: average it over a few pixels so the band does not jitter.
    r = COS_SMOOTH
    if r > 0:
        def box(img):
            c = np.cumsum(np.cumsum(np.pad(img, ((r + 1, r), (r + 1, r))), axis=0), axis=1)
            return c[2 * r + 1:, 2 * r + 1:] - c[:-2 * r - 1, 2 * r + 1:] - c[2 * r + 1:, :-2 * r - 1] + \
                c[:-2 * r - 1, :-2 * r - 1]
        count = box(good.astype(np.float64))
        cos = np.where(count > 0, box(cos) / np.maximum(count, 1.0), 0.5)
    else:
        cos = np.where(good, cos, 0.5)
    return np.where(valid, np.clip(cos, CONF_FLOOR, 1.0), 0.0).astype(np.float32)


def _ramp(dist, pixels):
    x = np.clip(dist / float(pixels), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _distance_to(mask, pixels):
    """Distance in pixels (up to `pixels`) from the True pixels of `mask`, by erosion of its complement."""
    inside = ~mask
    dist = np.zeros(mask.shape, np.float32)
    for _ in range(int(pixels)):
        dist += inside
        grown = inside.copy()
        grown[1:, :] &= inside[:-1, :]
        grown[:-1, :] &= inside[1:, :]
        grown[:, 1:] &= inside[:, :-1]
        grown[:, :-1] &= inside[:, 1:]
        inside = grown
        if not inside.any():
            break
    return dist


def feather(depth):
    """0..1 per pixel: rises smoothly from the picture's border over FEATHER pixels (and from pixels
    without depth over FEATHER_HOLES pixels). Where frames overlap, a frame's surface then fades in
    instead of starting with a step (frames disagree by a voxel or two), which leaves creases along the
    borders of other frames' pictures."""
    h, w = depth.shape
    out = (depth > 0).astype(np.float32)
    if FEATHER > 0:
        rows = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float32)
        cols = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float32)
        out *= _ramp(np.minimum(rows[:, None], cols[None, :]) + 0.5, FEATHER).astype(np.float32)
    if FEATHER_HOLES > 0:
        inside = depth > 0
        dist = np.zeros(depth.shape, np.float32)
        for _ in range(int(FEATHER_HOLES)):
            dist += inside
            grown = inside.copy()
            grown[1:, :] &= inside[:-1, :]
            grown[:-1, :] &= inside[1:, :]
            grown[:, 1:] &= inside[:, :-1]
            grown[:, :-1] &= inside[:, 1:]
            inside = grown
            if not inside.any():
                break
        out *= _ramp(dist, FEATHER_HOLES).astype(np.float32)
    return out


def agreement_filter(views, camera, rays, pairs, tol, step=2):
    """Drop depth that partner frames contradict.

    A pixel's surface point is moved into each partner frame. The partner
    confirms it when it sees depth there within `tol` (more for surfaces seen
    at a slant), and contradicts it when it sees clearly farther: the point
    would float in space the partner looks through. Depth with more
    contradictions than confirmations is dropped; depth no partner confirms
    keeps a lower weight. Returns the share of dropped depth per view.
    """
    hm, wm = views[0]["depth"].shape
    su, sv = wm / camera.width, hm / camera.height
    partners = {i: [] for i in range(len(views))}
    for i, j in pairs:
        partners[i].append(j)
        partners[j].append(i)
    results = []
    for i, vi in enumerate(views):
        d = vi["depth"][::step, ::step]
        rows, cols = np.nonzero(d > 0)
        z = d[rows, cols].astype(np.float64)
        world = world_points(vi, rays, rows * step, cols * step, z)
        slant = np.maximum(confidence(vi["depth"], rays)[::step, ::step][rows, cols], BAND_COS_FLOOR)
        tol_px = tol / slant
        agree = np.zeros(len(z), np.int16)
        contra = np.zeros(len(z), np.int16)
        for j in partners[i]:
            vj = views[j]
            pj = transform(world, vj["rot"], vj["trans"])
            u, v = camera.project(pj[:, 0], pj[:, 1], pj[:, 2])
            idx = np.nonzero(camera.inside(u, v))[0]
            dj = vj["depth"][np.clip((v[idx] * sv).astype(np.int64), 0, hm - 1),
                             np.clip((u[idx] * su).astype(np.int64), 0, wm - 1)]
            ok = dj > 0
            idx, dj = idx[ok], dj[ok]
            r = np.log(dj / pj[idx, 2])
            agree[idx] += (np.abs(r) < tol_px[idx]).astype(np.int16)
            contra[idx] += (r > 2.0 * tol_px[idx]).astype(np.int16)
        keep = contra <= agree
        weight = np.where(agree >= 1, 1.0, UNSEEN_WEIGHT)
        small = np.zeros(d.shape, np.float32)
        small[rows, cols] = np.where(keep, weight, 0.0)
        results.append(small)
    dropped = []
    for vi, small in zip(views, results):
        full = np.repeat(np.repeat(small, step, axis=0), step, axis=1)[:hm, :wm]
        before = int((vi["depth"] > 0).sum())
        vi["depth"] = np.where(full > 0, vi["depth"], 0.0).astype(np.float32)
        vi["support"] = full.astype(np.float32)
        dropped.append(1.0 - int((vi["depth"] > 0).sum()) / max(1, before))
    return dropped


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

BLOCK = 8                  # the volume is stored in blocks of BLOCK^3 voxels, only near surfaces
B3 = BLOCK ** 3
_LOCAL = np.stack(np.meshgrid(np.arange(BLOCK), np.arange(BLOCK), np.arange(BLOCK), indexing="ij"),
                  axis=-1).reshape(-1, 3).astype(np.int64)
# For every corner offset of a cell (index x + 2y + 4z, as in _CORNERS) and every voxel of a
# block: the neighbouring block that holds the corner (same index scheme) and its place there.
_NEIGH = np.empty((8, B3), np.int64)
_NLOCAL = np.empty((8, B3), np.int64)
for _c, _off in enumerate(_CORNERS):
    _p = _LOCAL + _off
    _NEIGH[_c] = (_p[:, 0] // BLOCK) + 2 * (_p[:, 1] // BLOCK) + 4 * (_p[:, 2] // BLOCK)
    _q = _p % BLOCK
    _NLOCAL[_c] = (_q[:, 0] * BLOCK + _q[:, 1]) * BLOCK + _q[:, 2]


_NEIGHBOURS = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), axis=-1).reshape(-1, 3)


class CellLevels:
    """Detail level of every part of space.

    Space is cut into small cells (half a block of the finest level). A cell
    takes the level of the nearest depth any key frame sees in it, so a surface
    gets small voxels when some frame saw it from near. A level also covers a
    ring of one cell around its own cells: neighbouring levels overlap in that
    narrow band instead of leaving a crack between them.
    """

    MISSING = 1 << 20

    def __init__(self, points, depths, origin, size, level_of):
        self.origin, self.size = np.asarray(origin, np.float64), float(size)
        idx = np.floor((np.asarray(points, np.float64) - self.origin) / self.size).astype(np.int64)
        self.low = idx.min(axis=0) - 2
        self.dims = idx.max(axis=0) - self.low + 3
        keys = self._key(idx - self.low)
        order = np.argsort(keys, kind="stable")
        k = keys[order]
        starts = np.r_[0, np.nonzero(np.diff(k))[0] + 1]
        occupied = k[starts]
        own = level_of(np.minimum.reduceat(np.asarray(depths, np.float64)[order], starts))
        if LEVEL_GROW > 0 and len(occupied):
            # A surface near the depth where the level changes would get a patchwork of both levels
            # (the nearest depth seen in a cell is noisy): let the finer level spread over the surface.
            d1, d2 = self.dims[1], self.dims[2]
            ox, oy, oz = occupied // (d1 * d2), (occupied // d2) % d1, occupied % d2
            for _ in range(int(LEVEL_GROW)):
                best = own.copy()
                for dx, dy, dz in _NEIGHBOURS:
                    nk = ((ox + dx) * d1 + (oy + dy)) * d2 + (oz + dz)
                    pos = np.minimum(np.searchsorted(occupied, nk), len(occupied) - 1)
                    hit = occupied[pos] == nk
                    best = np.where(hit, np.minimum(best, own[pos]), best)
                own = best
        # The occupied cells and their neighbours: own level and finest level within one cell.
        d1, d2 = self.dims[1], self.dims[2]
        ox, oy, oz = occupied // (d1 * d2), (occupied // d2) % d1, occupied % d2
        near = np.concatenate([((ox + dx) * d1 + (oy + dy)) * d2 + (oz + dz) for dx, dy, dz in _NEIGHBOURS])
        lev = np.tile(own, len(_NEIGHBOURS))
        order = np.argsort(near, kind="stable")
        near, lev = near[order], lev[order]
        starts = np.r_[0, np.nonzero(np.diff(near))[0] + 1]
        self.keys = near[starts]
        self.finest = np.minimum.reduceat(lev, starts)
        pos = np.minimum(np.searchsorted(occupied, self.keys), len(occupied) - 1)
        # Cells without depth of their own take the finest level around them.
        self.own = np.where(occupied[pos] == self.keys, own[pos], self.finest)

    def _key(self, idx):
        return (idx[:, 0] * self.dims[1] + idx[:, 1]) * self.dims[2] + idx[:, 2]

    def keep(self, level, positions):
        """Which positions the given level covers."""
        idx = np.floor((np.asarray(positions, np.float64) - self.origin) / self.size).astype(np.int64) - self.low
        inside = ((idx >= 0) & (idx < self.dims)).all(axis=1)
        key = self._key(np.clip(idx, 0, self.dims - 1))
        pos = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        found = inside & (self.keys[pos] == key)
        own = np.where(found, self.own[pos], self.MISSING)
        finest = np.where(found, self.finest[pos], self.MISSING)
        if not LEVEL_RING:
            return own == level
        return (own == level) | ((own > level) & (finest <= level))


def surface_blocks(views, camera, origin, voxel, dims, kappa, keep=None):
    """Linear indices of the blocks the observed surfaces (with their truncation band) pass through.

    keep(positions) -> mask limits them to a part of space (a detail level):
    only depth samples in that part allocate blocks.
    """
    nb = np.array([-(-d // BLOCK) for d in dims], np.int64)
    keys = []
    for view in views:
        depth = view["depth"]
        hm, wm = depth.shape
        rows, cols = np.nonzero(depth[::2, ::2] > 0)
        rows, cols = rows * 2, cols * 2
        z = depth[rows, cols].astype(np.float64)
        band = np.maximum(TRUNC_VOXELS * voxel, kappa * z) / np.maximum(view["cos"][rows, cols], BAND_COS_FLOOR)
        a, b = camera.rays((cols + 0.5) * camera.width / wm, (rows + 0.5) * camera.height / hm)
        for off in (-1.0, -0.5, 0.0, 0.5, 1.0):
            zz = np.maximum(z + off * band, 1e-6)
            pc = np.stack([a * zz, b * zz, zz], axis=1)
            world = transform(pc - view["trans"], view["rot"].T, np.zeros(3))
            if keep is not None:
                world = world[keep(world)]
            vox = np.rint((world - origin) / voxel).astype(np.int64)
            ok = (vox >= 0).all(axis=1) & (vox < np.array(dims)).all(axis=1)
            blk = vox[ok] // BLOCK
            keys.append(np.unique((blk[:, 0] * nb[1] + blk[:, 1]) * nb[2] + blk[:, 2]))
    keys = np.unique(np.concatenate(keys))
    # Cells reach one voxel into the next block: add the neighbours on the + sides.
    bx, by, bz = keys // (nb[1] * nb[2]), (keys // nb[2]) % nb[1], keys % nb[2]
    grown = [keys]
    for dx, dy, dz in _CORNERS[1:]:
        x, y, zz = bx + dx, by + dy, bz + dz
        ok = (x < nb[0]) & (y < nb[1]) & (zz < nb[2])
        grown.append((x[ok] * nb[1] + y[ok]) * nb[2] + zz[ok])
    return np.unique(np.concatenate(grown)), nb


def _block_coords(blocks, nb):
    return blocks // (nb[1] * nb[2]), (blocks // nb[2]) % nb[1], blocks % nb[2]


def neighbour_slots(blocks, nb):
    """(n, 8) storage rows of each block and of its neighbours on the + sides (-1: not stored)."""
    bx, by, bz = _block_coords(blocks, nb)
    out = np.full((len(blocks), 8), -1, np.int64)
    for c, (dx, dy, dz) in enumerate(_CORNERS):
        x, y, z = bx + dx, by + dy, bz + dz
        key = (x * nb[1] + y) * nb[2] + z
        pos = np.minimum(np.searchsorted(blocks, key), len(blocks) - 1)
        found = (x < nb[0]) & (y < nb[1]) & (z < nb[2]) & (blocks[pos] == key)
        out[:, c] = np.where(found, pos, -1)
    return out


def integrate(views, camera, origin, voxel, kappa, blocks, nb, report):
    """Truncated signed distance of the stored blocks from all depth maps.

    The truncation band of an observation grows with its depth (kappa * depth,
    at least TRUNC_VOXELS voxels): far depth is less certain than near depth.
    Along a line of sight that meets the surface at a slant the band grows by
    1 / cosine, so that it is equally thick measured across the surface.
    Returns (tsdf, cover): the distance and the summed full weight of every voxel, each (blocks, BLOCK^3).
    """
    count = len(blocks)
    tsdf = np.ones((count, B3), np.float32)
    weight = np.zeros((count, B3), np.float32)
    # Feathered weights (view["conf"]) average the surfaces smoothly; whether a voxel was seen enough
    # to be meshed counts the full weights (view["cover"]), so feathering takes no surface away.
    cover = np.zeros((count, B3), np.float32)
    bx, by, bz = _block_coords(blocks, nb)
    half = (BLOCK - 1) / 2.0
    centers = origin + (np.stack([bx, by, bz], axis=1) * BLOCK + half) * voxel
    radius = math.sqrt(3.0) * BLOCK / 2.0 * voxel
    min_band = np.float32(TRUNC_VOXELS * voxel)
    kappa32 = np.float32(kappa)
    li, lj, lk = (_LOCAL[:, k].astype(np.float32)[None, :] for k in range(3))
    batch = max(1, 2_000_000 // B3)
    for n, view in enumerate(views):
        rot, trans, depth, w_view = view["rot"], view["trans"], view["depth"], np.float32(view["weight"])
        conf = view["conf"]
        full = view.get("cover", conf)
        stretch = (1.0 / np.maximum(view["cos"], BAND_COS_FLOOR)).astype(np.float32)
        inv = np.where(depth > 0, 1.0 / np.maximum(depth, 1e-12), 0.0).astype(np.float32)
        hm, wm = depth.shape
        su, sv = wm / camera.width, hm / camera.height
        # Blocks in front of the camera whose centre projects near the picture.
        pc = transform(centers, rot, trans)
        z = pc[:, 2]
        zs = np.maximum(z, 1e-9)
        margin = radius / zs
        a, b = pc[:, 0] / zs, pc[:, 1] / zs
        ca, cb = (camera.width / 2.0 - camera.cx) / camera.fx, (camera.height / 2.0 - camera.cy) / camera.fy
        lim_a = (camera.width / camera.fx) * 0.75 + margin
        lim_b = (camera.height / camera.fy) * 0.75 + margin
        keep = np.nonzero((z > -radius) & (np.abs(a - ca) < lim_a) & (np.abs(b - cb) < lim_b))[0]
        base = (rot @ origin + trans).astype(np.float32)
        ax, ay, az = (np.float32(voxel) * rot[:, k].astype(np.float32) for k in range(3))
        for s0 in range(0, len(keep), batch):
            sel = keep[s0:s0 + batch]
            fi = (bx[sel] * BLOCK).astype(np.float32)[:, None] + li
            fj = (by[sel] * BLOCK).astype(np.float32)[:, None] + lj
            fk = (bz[sel] * BLOCK).astype(np.float32)[:, None] + lk
            pz = base[2] + fi * ax[2] + fj * ay[2] + fk * az[2]
            px = base[0] + fi * ax[0] + fj * ay[0] + fk * az[0]
            py = base[1] + fi * ax[1] + fj * ay[1] + fk * az[1]
            u, v = camera.project(px, py, pz)
            ok = camera.inside(u, v)
            if not ok.any():
                continue
            d = np.zeros(pz.shape, np.float32)
            cf = np.zeros(pz.shape, np.float32)
            cv = np.zeros(pz.shape, np.float32)
            st = np.ones(pz.shape, np.float32)
            rows = np.minimum((v[ok] * sv).astype(np.int32), hm - 1)
            cols = np.minimum((u[ok] * su).astype(np.int32), wm - 1)
            near_d = depth[rows, cols]
            cf[ok] = conf[rows, cols]
            cv[ok] = full[rows, cols]
            st[ok] = stretch[rows, cols]
            # Near the surface, depth between pixel centres: bilinear in inverse depth (planes
            # stay planes) when all four neighbours have depth. Without this, slanted surfaces
            # get a stair pattern from the pixel grid. Far from it the nearest pixel is enough.
            pz_ok = pz[ok]
            close = np.nonzero((near_d > 0) & (np.abs(near_d - pz_ok) <
                                               2.0 * np.maximum(min_band, kappa32 * near_d) * st[ok]))[0]
            if len(close):
                x = np.clip(u[ok][close] * su - 0.5, 0.0, wm - 1.001)
                y = np.clip(v[ok][close] * sv - 0.5, 0.0, hm - 1.001)
                x0, y0 = x.astype(np.int32), y.astype(np.int32)
                tx, ty = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
                i00, i01 = inv[y0, x0], inv[y0, x0 + 1]
                i10, i11 = inv[y0 + 1, x0], inv[y0 + 1, x0 + 1]
                four = (i00 > 0) & (i01 > 0) & (i10 > 0) & (i11 > 0)
                lin = (i00 * (1 - tx) + i01 * tx) * (1 - ty) + (i10 * (1 - tx) + i11 * tx) * ty
                near_d[close] = np.where(four, 1.0 / np.maximum(lin, np.float32(1e-12)), near_d[close])
            d[ok] = near_d
            band = np.maximum(min_band, kappa32 * d) * st
            sdf = d - pz
            upd = ok & (d > 0) & (sdf > -band)
            if not upd.any():
                continue
            t_old = tsdf[sel]
            w_old = weight[sel]
            free_space = np.where(sdf > band, np.float32(FREE_WEIGHT), np.float32(1.0))
            w_obs = w_view * cf * free_space
            w_add = np.where(upd, w_obs, np.float32(0.0))
            cover[sel] += np.where(upd, w_view * cv * free_space, np.float32(0.0))
            w_sum = w_old + w_add
            t_new = np.clip(sdf / band, -1.0, 1.0)
            merged = (t_old * w_old + t_new * w_add) / np.maximum(w_sum, np.float32(1e-12))
            tsdf[sel] = np.where(upd, merged, t_old)
            weight[sel] = w_sum
        report(n + 1, len(views))
    return tsdf, cover


def surface_nets(tsdf, weight, blocks, nb, min_weight):
    """Quad mesh of the zero level of the stored blocks (naive surface nets).

    Only cells whose eight corners were all seen are meshed. Returns vertex
    positions in voxel units and quads whose normals point to free space.
    """
    count = len(blocks)
    if count == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.int32)
    neigh = neighbour_slots(blocks, nb)
    bx, by, bz = _block_coords(blocks, nb)
    gy, gz = int(nb[1]) * BLOCK, int(nb[2]) * BLOCK  # voxel counts behind the global voxel ids
    seen = weight >= min_weight

    def corner(rows, code):
        """Values and 'seen' of the voxel at corner `code` of every cell of the given blocks."""
        slot = neigh[rows][:, _NEIGH[code]]
        loc = np.broadcast_to(_NLOCAL[code], slot.shape)
        valid = slot >= 0
        safe = np.where(valid, slot, 0)
        return np.where(valid, tsdf[safe, loc], np.float32(1.0)), valid & seen[safe, loc]

    def global_ids(rows, ll):
        gi = bx[rows] * BLOCK + _LOCAL[ll, 0]
        gj = by[rows] * BLOCK + _LOCAL[ll, 1]
        gk = bz[rows] * BLOCK + _LOCAL[ll, 2]
        return gi, gj, gk

    chunk = max(1, 600_000 // B3)
    ids, verts = [], []
    for r0 in range(0, count, chunk):
        rows = np.arange(r0, min(count, r0 + chunk))
        vals = np.empty((len(rows), B3, 8), np.float32)
        all_seen = np.ones((len(rows), B3), bool)
        for c in range(8):
            t, sn = corner(rows, c)
            vals[:, :, c] = t
            all_seen &= sn
        inside = (vals < 0).sum(axis=2)
        rr, ll = np.nonzero((inside > 0) & (inside < 8) & all_seen)
        if len(rr) == 0:
            continue
        v8 = vals[rr, ll]
        acc = np.zeros((len(rr), 3), np.float32)
        num = np.zeros(len(rr), np.float32)
        for a, b in _CELL_EDGES:
            va, vb = v8[:, a], v8[:, b]
            cross = (va < 0) != (vb < 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                t = np.where(cross, va / (va - vb), 0.0)
            pnt = _CORNERS[a] + t[:, None] * (_CORNERS[b] - _CORNERS[a])
            acc += np.where(cross[:, None], pnt, 0.0)
            num += cross
        gi, gj, gk = global_ids(rows[rr], ll)
        ids.append((gi * gy + gj) * gz + gk)
        verts.append(np.stack([gi, gj, gk], axis=1).astype(np.float32) + acc / np.maximum(num, 1)[:, None])
    if not ids:
        return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.int32)
    ids = np.concatenate(ids)
    verts = np.concatenate(verts)
    order = np.argsort(ids, kind="stable")
    ids, verts = ids[order], verts[order]
    m = len(ids)

    def lookup(key):
        pos = np.minimum(np.searchsorted(ids, key), m - 1)
        return np.where(ids[pos] == key, pos, -1)

    strides = (gy * gz, gz, 1)
    quads = []
    for axis, code in ((0, 1), (1, 2), (2, 4)):
        b_ax, c_ax = (axis + 1) % 3, (axis + 2) % 3
        for r0 in range(0, count, chunk):
            rows = np.arange(r0, min(count, r0 + chunk))
            tp = tsdf[rows]
            tq, sq = corner(rows, code)
            cross = ((tp < 0) != (tq < 0)) & seen[rows] & sq
            rr, ll = np.nonzero(cross)
            if len(rr) == 0:
                continue
            flip = tp[rr, ll] < 0
            g = global_ids(rows[rr], ll)
            ok = (g[b_ax] >= 1) & (g[c_ax] >= 1)
            g = [x[ok] for x in g]
            flip = flip[ok]
            pid = (g[0] * gy + g[1]) * gz + g[2]
            qd = np.stack([lookup(pid + db * strides[b_ax] + dc * strides[c_ax])
                           for db, dc in ((-1, -1), (0, -1), (0, 0), (-1, 0))], axis=1)
            good = (qd >= 0).all(axis=1)
            qd, flip = qd[good], flip[good]
            # Inside at the low end: the surface faces +axis, counter-clockwise seen from there.
            quads.append(np.where(flip[:, None], qd, qd[:, ::-1]))
    if not quads:
        return verts, np.zeros((0, 4), np.int32)
    return verts, np.concatenate(quads).astype(np.int32)


def _edges_of(quads):
    """Both directions of every quad edge."""
    a = quads.ravel()
    b = quads[:, [1, 2, 3, 0]].ravel()
    return np.concatenate([a, b]), np.concatenate([b, a])


def trim_fringe(verts, quads, passes=None):
    """Remove the faces of the mesh's border that have two or more open edges (strands and ragged bits
    that hang on by one edge or a corner), `passes` times."""
    passes = TRIM_PASSES if passes is None else passes
    nv = len(verts)
    for _ in range(int(passes)):
        if len(quads) == 0:
            break
        a = quads.ravel().astype(np.int64)
        b = quads[:, [1, 2, 3, 0]].ravel().astype(np.int64)
        key = np.minimum(a, b) * (nv + 1) + np.maximum(a, b)
        _uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
        open_edges = (counts[inv] == 1).reshape(-1, 4).sum(axis=1)
        keep = open_edges < 2
        if keep.all():
            break
        quads = quads[keep]
    used = np.zeros(nv, bool)
    used[quads.ravel()] = True
    remap = np.cumsum(used) - 1
    return verts[used], remap[quads].astype(np.int32)


def drop_small_parts(verts, quads, min_fraction, min_size=30):
    """Remove pieces of the mesh smaller than min_fraction of the largest one (and than min_size vertices)."""
    nv = len(verts)
    if len(quads) == 0:
        return verts, quads
    e0, e1 = _edges_of(quads)
    order = np.argsort(e0, kind="stable")
    e0s, e1s = e0[order], e1[order]
    starts = np.r_[0, np.nonzero(np.diff(e0s))[0] + 1]
    owners = e0s[starts]
    label = np.arange(nv)
    for _ in range(500):
        neigh = np.minimum.reduceat(label[e1s], starts)
        new = label.copy()
        new[owners] = np.minimum(new[owners], neigh)
        new = new[new]
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    used = np.zeros(nv, bool)
    used[quads.ravel()] = True
    sizes = np.bincount(label[used], minlength=nv)
    big = sizes >= max(min_size, min_fraction * sizes.max())
    keep_v = used & big[label]
    keep_q = keep_v[quads].all(axis=1)
    quads = quads[keep_q]
    remap = -np.ones(nv, np.int64)
    kept = np.nonzero(keep_v)[0]
    remap[kept] = np.arange(len(kept))
    return verts[kept], remap[quads].astype(np.int32)


def smooth(verts, quads, iterations=2):
    """Taubin smoothing (shrink-free) with uniform weights."""
    if len(quads) == 0:
        return verts
    e0, e1 = _edges_of(quads)
    nv = len(verts)
    deg = np.bincount(e0, minlength=nv) + np.bincount(e1, minlength=nv)
    deg = np.maximum(deg, 1).astype(np.float32)
    v = verts.astype(np.float32)
    for _ in range(iterations):
        for factor in (0.5, -0.53):
            mean = np.empty_like(v)
            for c in range(3):
                mean[:, c] = (np.bincount(e0, v[e1, c], nv) + np.bincount(e1, v[e0, c], nv)) / deg
            v = v + factor * (mean - v)
    return v


def vertex_normals(verts, quads):
    n = np.cross(verts[quads[:, 2]] - verts[quads[:, 0]], verts[quads[:, 3]] - verts[quads[:, 1]])
    out = np.zeros_like(verts)
    for c in range(3):
        acc = np.zeros(len(verts), np.float64)
        for k in range(4):
            acc += np.bincount(quads[:, k], n[:, c], len(verts))
        out[:, c] = acc
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(length, 1e-12)


def colour(verts, normals, quads, views, camera, min_band, kappa):
    """Vertex colours (0..1) blended from the frames that see each vertex best."""
    nv = len(verts)
    acc = np.zeros((nv, 3), np.float64)
    wsum = np.zeros(nv, np.float64)
    for view in views:
        rot, trans, depth, rgb = view["rot"], view["trans"], view["depth"], view["rgb"]
        pc = transform(verts, rot, trans)
        z = pc[:, 2]
        u, v = camera.project(pc[:, 0], pc[:, 1], z)
        ok = (z > 1e-4) & camera.inside(u, v)
        idx = np.nonzero(ok)[0]
        hm, wm = depth.shape
        su, sv = wm / camera.width, hm / camera.height
        d = depth[np.minimum((v[idx] * sv).astype(int), hm - 1), np.minimum((u[idx] * su).astype(int), wm - 1)]
        tol = np.maximum(1.5 * min_band, np.maximum(1.5 * kappa, 0.03) * z[idx])
        vis = (d > 0) & (np.abs(d - z[idx]) < tol)
        idx = idx[vis]
        if len(idx) == 0:
            continue
        cam_pos = -rot.T @ trans
        to_cam = cam_pos[None, :] - verts[idx]
        dist = np.linalg.norm(to_cam, axis=1)
        cos = np.einsum("ij,ij->i", normals[idx], to_cam) / np.maximum(dist, 1e-9)
        w = np.clip(cos, 0.0, 1.0) ** 4 / np.maximum(dist, 1e-6) ** 2
        hr, wr = rgb.shape[:2]
        c = sample(rgb, u[idx] * wr / camera.width, v[idx] * hr / camera.height) / 255.0
        acc[idx] += c * w[:, None]
        wsum[idx] += w
    have = wsum > 0
    col = np.full((nv, 3), 0.5)
    col[have] = acc[have] / wsum[have, None]
    # Vertices no frame sees well take the colour of their neighbours.
    if (~have).any() and len(quads):
        e0, e1 = _edges_of(quads)
        for _ in range(20):
            missing = ~have
            if not missing.any():
                break
            s = np.zeros((nv, 3))
            src_ok = have[e1] & missing[e0]
            for c in range(3):
                s[:, c] = np.bincount(e0[src_ok], col[e1[src_ok], c], nv)
            cnt = np.bincount(e0[src_ok], minlength=nv)
            src_ok = have[e0] & missing[e1]
            for c in range(3):
                s[:, c] += np.bincount(e1[src_ok], col[e0[src_ok], c], nv)
            cnt = cnt + np.bincount(e1[src_ok], minlength=nv)
            fill = missing & (cnt > 0)
            col[fill] = s[fill] / cnt[fill, None]
            have = have | fill
    return np.clip(col, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Job
# ---------------------------------------------------------------------------

def predict_all(model, frames, folder, work_w, work_h):
    """Model output (at the work size) and footage of every key frame.

    AT_DEPTH_CACHE (development): an .npz that keeps the model output of a job between runs.
    """
    cache = os.environ.get("AT_DEPTH_CACHE")
    names = [item["image"] for item in frames]
    preds = None
    if cache and os.path.exists(cache):
        data = np.load(cache)
        if list(data["names"]) == names and data["preds"].shape[1:] == (work_h, work_w):
            preds = list(data["preds"])
            info("model output read from %s" % cache)
    images = []
    out = []
    for n, item in enumerate(frames):
        rgb8 = np.load(os.path.join(folder, item["image"]))
        rgb = rgb8.astype(np.float32) / 255.0
        if preds is None:
            out.append(resize(model.predict(rgb), work_w, work_h))
        images.append(resize(rgb8.astype(np.float32), work_w, work_h).astype(np.uint8))
        progress(0.05 + 0.35 * (n + 1) / len(frames), "Depth of key frame %d of %d" % (n + 1, len(frames)))
    if preds is None:
        preds = out
        if cache:
            np.savez(cache, preds=np.stack(preds), names=np.array(names))
    return preds, images


def main():
    t0 = time.time()
    with open(sys.argv[1], encoding="utf-8") as fh:
        job = json.load(fh)
    tune = os.environ.get("AT_DEPTH_TUNE")  # experiments: JSON with constant names in lower case
    if tune:
        for key, value in json.loads(tune).items():
            value = tuple(value) if isinstance(value, list) else value
            globals()[key.upper()] = value
            info("tuning %s = %s" % (key.upper(), value))
    site = job.get("site_packages")
    if site and site not in sys.path:
        sys.path.append(site)
    folder = os.path.dirname(os.path.abspath(sys.argv[1]))
    width, height = int(job["width"]), int(job["height"])
    camera = Camera(job["camera"], width, height)
    points = np.load(os.path.join(folder, job["points"])).astype(np.float64)
    ranges = None
    if job.get("ranges"):
        ranges = np.load(os.path.join(folder, job["ranges"])).astype(np.int64)
    frames = job["frames"]
    rng = np.random.default_rng(1234)
    fusion = job.get("fusion", {})

    progress(0.02, "Loading the depth model")
    model = DepthModel(job)
    scale = WORK_SIDE / max(width, height)
    work_w, work_h = max(8, int(round(width * scale))), max(8, int(round(height * scale)))
    rays = PixelRays(camera).get(work_h, work_w)

    # 1. Depth of every key frame, scaled to its own solved points.
    preds, images = predict_all(model, frames, folder, work_w, work_h)
    views, skipped = first_scales(preds, frames, points, ranges, camera, rng)
    solve = None
    if job.get("track") and ranges is not None:
        fixed = steady_scale(views, preds, frames, points, ranges, camera, rays,
                             np.load(os.path.join(folder, job["track"])))
        if fixed is not None:
            solve, frames, views, skipped = fixed
            np.savez(os.path.join(folder, "steady_track.npz"), rot=solve["rot"], centers=solve["centers"],
                     points=solve["points"], keep=solve["keep"])
    for frame, reason in skipped:
        info("frame %d skipped: %s" % (frame, reason))
    if len(views) < 2:
        raise SystemExit("AT_ERROR the depth fits the solve on %d key frames only" % len(views))
    info("depth of %d key frames in %.1f s" % (len(frames), time.time() - t0))

    # 2. All frames scaled together.
    t1 = time.time()
    progress(0.41, "Matching the key frames to each other")

    def report_joint(done, total):
        progress(0.41 + 0.14 * done / total, "Matching the key frames to each other (%d of %d)" % (done, total))

    joint = JointScale(views, camera, rays).run(report_joint)
    info("%d frames matched in %.1f s: %d frame pairs, solved points %.1f%%, between frames %.1f%%" % (
        len(views), time.time() - t1, len(joint.pairs), 100 * joint.point_error, 100 * joint.agreement_error))
    for k, vw in enumerate(views):
        depth = joint.depth(k)
        z = vw["z"]
        far = float(np.percentile(z, 95)) * float(fusion.get("range", 3.0))
        near = float(np.percentile(z, 5)) * 0.25
        vw["depth"] = clean_depth(depth, near, far)
        vw["rgb"] = images[vw["index"]]
        vw["weight"] = 1.0
        scale_k, shift_k, tilt_k = joint.correction(k)
        info("frame %d: %d points, first fit %d%%, correction: scale %+.1f%%, shift %+.1f%%, tilt %.1f%%" % (
            vw["frame"], len(z), round(100 * vw["first_fit"]), 100 * scale_k, 100 * shift_k, 100 * tilt_k))
        for key in ("inv", "valid", "clean", "s_w", "s_a", "s_b", "p_w", "p_a", "p_b", "p_logz"):
            vw.pop(key, None)
    del preds

    # 3. Depth that the other frames contradict is dropped.
    progress(0.56, "Checking the depth against the other frames")
    debug = os.environ.get("AT_DEPTH_DEBUG")  # development: folder for the depth maps
    before = [vw["depth"].copy() for vw in views] if debug else None
    tol = float(np.clip(2.5 * joint.agreement_error, AGREE_MIN, AGREE_MAX))
    t1 = time.time()
    had_depth = [vw["depth"] > 0 for vw in views]
    dropped = agreement_filter(views, camera, rays, joint.pairs, tol)
    info("agreement filter (tolerance %.1f%%): %.0f%% of the depth dropped in %.1f s" % (
        100 * tol, 100 * np.mean(dropped), time.time() - t1))
    t1 = time.time()
    for vw in views:
        vw["depth"] = flatten_depth(smooth_depth(vw["depth"]))
        vw["normals"] = pixel_normals(vw["depth"], rays)
    planes, plane_samples = scene_planes(views, rays, rng)
    merged, regions = [], [None] * len(views)
    if planes:
        regions = [plane_regions(vw, rays, planes) for vw in views]
        merged = merge_planes(planes, plane_samples, regions)
        info("%d planes of the scene (%s of the depth), %d after joining the parts of one surface" % (
            len(planes), ", ".join("%.0f%%" % (100 * p["share"]) for p in planes), len(merged)))
    for vw, had, regs in zip(views, had_depth, regions):
        vw["depth"] = snap_to_planes(vw, rays, merged, regs)
        del vw["normals"]
        vw["cos"] = confidence(vw["depth"], rays)
        vw["cover"] = vw["cos"] ** CONF_POWER * vw.pop("support")
        vw["conf"] = vw["cover"] * feather(vw["depth"])
        if FEATHER_DROPS > 0:
            gone = had & ~(vw["depth"] > 0)
            if gone.any():
                vw["conf"] = vw["conf"] * _ramp(_distance_to(gone, FEATHER_DROPS), FEATHER_DROPS).astype(np.float32)
    info("depth maps smoothed in %.1f s" % (time.time() - t1))
    if debug:
        os.makedirs(debug, exist_ok=True)
        np.savez(os.path.join(debug, "maps.npz"), joint=np.stack(before), depth=np.stack([v["depth"] for v in views]),
                 conf=np.stack([v["conf"] for v in views]), frames=np.array([v["frame"] for v in views]))

    # 4. Fusion, in detail levels: surfaces seen from near get small voxels, far ones big voxels.
    samples, depths = [], []
    for view in views:
        d = view["depth"][::2, ::2]
        rows, cols = np.nonzero(d > 0)
        samples.append(world_points(view, rays, rows * 2, cols * 2, d[rows, cols]))
        depths.append(d[rows, cols].astype(np.float64))
    samples = np.concatenate(samples)
    depths = np.concatenate(depths)
    lo = np.percentile(samples, 0.5, axis=0)
    hi = np.percentile(samples, 99.5, axis=0)
    kappa = float(np.clip(TRUNC_ERRORS * joint.agreement_error, TRUNC_MIN, TRUNC_MAX))
    fineness, max_voxels = DETAIL.get(fusion.get("detail", "HIGH"), DETAIL["HIGH"])
    z_near, z_far = float(np.percentile(depths, 2)), float(np.percentile(depths, 98))
    n_levels = 1
    while n_levels < MAX_LEVELS and z_near * LEVEL_RATIO ** n_levels < z_far:
        n_levels += 1
    log_ratio = math.log(LEVEL_RATIO)

    def level_of(z):
        return np.clip(np.floor(np.log(np.maximum(z, 1e-12) / z_near) / log_ratio), 0, n_levels - 1).astype(np.int64)

    t1 = time.time()
    grow = 1.0
    for _ in range(10):
        voxels = [grow * z_near * LEVEL_RATIO ** (lev + 0.5) / fineness for lev in range(n_levels)]
        pad = 2.0 * max(TRUNC_VOXELS * voxels[-1], kappa * z_far)
        origin = lo - pad
        cells = CellLevels(samples, depths, origin, BLOCK * voxels[0] / 2.0, level_of)
        plan, used = [], 0
        for lev, voxel in enumerate(voxels):
            dims = tuple(int(x) for x in np.ceil((hi + pad - origin) / voxel) + 1)
            blocks, nb = surface_blocks(views, camera, origin, voxel, dims, kappa,
                                        keep=lambda p, lev=lev: cells.keep(lev, p))
            plan.append((voxel, blocks, nb))
            used += len(blocks) * B3
        if used <= max_voxels:
            break
        # The stored voxels lie on surfaces: their number falls with the square of the size.
        grow *= max(1.05, math.sqrt(used / max_voxels) * 1.02)
    info("volume: %d detail levels, voxels %s, %.1f million voxels near surfaces, truncation %.1f%% of the depth, "
         "%d views" % (len(plan), ", ".join("%.4f (%d blocks)" % (p[0], len(p[1])) for p in plan), used / 1e6,
                       100 * kappa, len(views)))
    del samples, depths
    total = len(views) * len(plan)
    parts = []
    t_fuse = t_surf = 0.0
    for lev, (voxel, blocks, nb) in enumerate(plan):
        if len(blocks) == 0:
            continue
        t2 = time.time()

        def report(done, count, lev=lev):
            progress(0.6 + 0.3 * (lev * len(views) + done) / total,
                     "Fusing depth %d of %d (detail level %d of %d)" % (done, count, lev + 1, len(plan)))

        tsdf, weight = integrate(views, camera, origin, voxel, kappa, blocks, nb, report)
        t_fuse += time.time() - t2
        t2 = time.time()
        verts, quads = surface_nets(tsdf, weight, blocks, nb, float(fusion.get("min_weight", MIN_WEIGHT)))
        del tsdf, weight
        verts, quads = trim_fringe(verts, quads)
        verts, quads = drop_small_parts(verts, quads, float(fusion.get("min_part", MIN_PART)))
        verts = smooth(verts, quads, int(fusion.get("smooth", 2)))
        verts = origin[None, :] + verts.astype(np.float64) * voxel
        # Only the faces in this level's part of space (with the overlap ring).
        if len(plan) > 1 and len(quads):
            quads = quads[cells.keep(lev, verts[quads].mean(axis=1))]
            used_v = np.zeros(len(verts), bool)
            used_v[quads.ravel()] = True
            remap = np.cumsum(used_v) - 1
            verts, quads = verts[used_v], remap[quads].astype(np.int32)
            if CROP_MIN_FACES > 0:
                # Cutting a level to its part of space leaves slivers and crumbs at the cut.
                verts, quads = trim_fringe(verts, quads)
                verts, quads = drop_small_parts(verts, quads, 0.0, min_size=CROP_MIN_FACES)
        t_surf += time.time() - t2
        info("detail level %d: voxel %.4f, %d faces" % (lev + 1, voxel, len(quads)))
        parts.append((verts, quads))
    offset = np.cumsum([0] + [len(p[0]) for p in parts])
    verts = np.concatenate([p[0] for p in parts]) if parts else np.zeros((0, 3))
    quads = np.concatenate([p[1] + offset[i] for i, p in enumerate(parts)]) if parts else np.zeros((0, 4), np.int32)
    info("fusion in %.1f s, surface in %.1f s: %d vertices, %d quads" % (t_fuse, t_surf, len(verts), len(quads)))
    voxel = plan[0][0]
    t1 = time.time()
    progress(0.92, "Colouring the mesh from the footage")
    normals = vertex_normals(verts, quads)
    colors = colour(verts, normals, quads, views, camera, TRUNC_VOXELS * voxel, kappa)
    info("colours in %.1f s" % (time.time() - t1))
    out = os.path.join(folder, job["output"])
    np.savez(out, verts=verts.astype(np.float32), quads=quads.astype(np.int32),
             colors=(colors * 255.0 + 0.5).astype(np.uint8),
             frames=np.array([v["frame"] for v in views], np.int32))
    summary = {
        "views": len(views), "skipped": len(skipped), "vertices": int(len(verts)), "faces": int(len(quads)),
        "voxel": voxel, "truncation": kappa, "error": joint.point_error, "agreement": joint.agreement_error,
        "track_error": solve["error"] if solve else None,
        "gpu": model.gpu, "seconds": time.time() - t0,
    }
    print("AT_DONE " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as ex:
        if ex.code and str(ex.code).startswith("AT_ERROR"):
            print(ex.code, flush=True)
            sys.exit(2)
        raise
    except Exception as ex:  # reported to the add-on through the log
        import traceback
        traceback.print_exc()
        print("AT_ERROR %s: %s" % (type(ex).__name__, ex), flush=True)
        sys.exit(1)
