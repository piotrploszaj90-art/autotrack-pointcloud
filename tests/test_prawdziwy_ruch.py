"""Camera smoothing must not erase real hand motion (NumPy only).

The motions are taken from build/proby12/ruch/ruch_prawdziwy.py: a smooth step,
an impact step and short hand deviations, all with 1.5 mm of noise on top.
After smoothing the camera path must stay within the limits below of the
noise-free motion, counting only the frames away from the 5-frame edges.
"""

import importlib.util
import os
import unittest
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"
_CAMERA_SMOOTH = os.environ.get("CAMERA_SMOOTH", str(PKG / "camera_smooth.py"))
_spec = importlib.util.spec_from_file_location("autotrack_camera_smooth", _CAMERA_SMOOTH)
camera_smooth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(camera_smooth)

FPS = (24, 30)
SEEDS = (3000, 3001, 3002, 3003)   # first four seeds of ruch_prawdziwy.py
NOISE = 0.0015                     # 1.5 mm
# (kind, max allowed path error in mm)
KINDS = (
    ("krok gladki 2cm", 12.0),
    ("krok z uderzeniem 2cm", 12.0),
    ("wychylenie 10cm/0.5s", 10.0),
    ("wychylenie 10cm/0.3s", 20.0),
)


def _generate(seed, kind, fps):
    """One noisy motion: (true path, noisy path, quaternions, counts)."""
    r = np.random.default_rng(seed)
    n = int(4 * fps)
    t = np.arange(n) / fps
    ph = r.uniform(0, 6, 4)
    c = int(r.uniform(.35, .65) * n)
    p = np.stack([r.uniform(.3, .8) * t, .03 * np.sin(1.3 * t + ph[1]), .3 * np.sin(.5 * t + ph[2])], 1)
    u = r.normal(size=3)
    u /= np.linalg.norm(u)
    f = r.uniform(1.6, 2.2)
    if kind == "krok gladki 2cm":
        p[:, 1] += .01 * np.sin(2 * np.pi * f * t + ph[0])
        p[:, 0] += .006 * np.sin(np.pi * f * t + ph[3])
    if kind == "krok z uderzeniem 2cm":
        p[:, 1] += .02 * np.abs(np.sin(np.pi * f * t + ph[0]))
    if kind == "wychylenie 10cm/0.5s":
        p += .10 * np.exp(-((t - t[c]) / .2) ** 2)[:, None] * u
    if kind == "wychylenie 10cm/0.3s":
        p += .10 * np.exp(-((t - t[c]) / .12) ** 2)[:, None] * u
    pn = p + r.normal(0, NOISE, p.shape)
    q = np.tile([1., 0, 0, 0], (n, 1))
    k = np.full(n, 500)
    return p, pn, q, k


class RealMotionTests(unittest.TestCase):
    """Real hand motion stays within the limits after smoothing."""

    def test_real_motion_is_kept(self):
        for kind, limit_mm in KINDS:
            for fps in FPS:
                for seed in SEEDS:
                    p, pn, q, k = _generate(seed, kind, fps)
                    smoothed = camera_smooth.smooth_path(np.arange(1, len(pn) + 1), pn, q, k)[0]
                    error_mm = np.linalg.norm(smoothed - p, axis=1)[5:-5].max() * 1e3
                    with self.subTest(kind=kind, fps=fps, seed=seed):
                        self.assertLessEqual(error_mm, limit_mm,
                                             "%s @ %d fps (seed %d): max path error %.1f mm > %.0f mm"
                                             % (kind, fps, seed, error_mm, limit_mm))


if __name__ == "__main__":
    unittest.main()
