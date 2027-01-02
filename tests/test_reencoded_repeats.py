"""Repeated frames of a re-encoded movie (24/25/30 fps turned into 30/60 fps).

After compression a repeated frame is not identical to the one before it: the
difference is small but above zero. Films here are synthetic grey thumbnails of
a smooth texture moved by fractions of a pixel, each frame with its own noise.
"""

import importlib.util
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud" / "duplicate_frames.py"
SPEC = importlib.util.spec_from_file_location("duplicate_frames", PATH)
duplicate_frames = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(duplicate_frames)

H, W = 54, 96
N = 300
RHYTHMS = ((24, 60), (30, 60), (24, 30), (25, 30))
# Mean absolute difference of two Gaussian noises of standard deviation 1.
NOISE_DIFF = 2.0 / np.sqrt(np.pi)
# Mean absolute value of one such noise.
MEAN_ABS = np.sqrt(2.0 / np.pi)


def _diff(a, b):
    return float(np.mean(np.abs(a - b)))


def _flags(src, out, offset, count=N):
    """True where output frame k shows the same source frame as frame k-1."""
    flags = np.zeros(count, dtype=bool)
    for k in range(1, count):
        flags[k] = (k + offset) * src // out == (k + offset - 1) * src // out
    return flags


def _texture(rng):
    """Spectrum of a smooth random periodic texture with standard deviation 24."""
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    spectrum = np.fft.rfft2(rng.standard_normal((H, W))) * np.exp(-(fy ** 2 + fx ** 2) / (2 * 0.08 ** 2))
    spectrum[0, 0] = 0
    return spectrum * (24.0 / np.fft.irfft2(spectrum, s=(H, W)).std()), fy, fx


def _render(texture, pos):
    spectrum, fy, fx = texture
    ramp = np.exp(-2j * np.pi * (fy * pos[0] + fx * pos[1]))
    return 128.0 + np.fft.irfft2(spectrum * ramp, s=(H, W))


def make_film(seed, repeats, speed=0.6, shake=(), still=(), exact=False):
    """Return the frames of a hand-held film.

    ``repeats[k]`` makes frame k a repeat of frame k-1. Frames in ``shake`` move
    only 0.15-0.3 of the usual step. In ``still`` the camera rests.
    """
    rng = np.random.default_rng(seed)
    texture = _texture(rng)
    count = len(repeats)
    # Hand motion: speed and direction change slowly.
    t = np.arange(count)
    phase = rng.uniform(0, 2 * np.pi, 3)
    size = speed * (1.0 + 0.25 * np.sin(t / 11.0 + phase[0]) + 0.15 * np.sin(t / 4.3 + phase[1]))
    angle = phase[2] + np.sin(t / 23.0 + phase[0])
    steps = size[:, None] * np.stack([np.sin(angle), np.cos(angle)], axis=1)

    # The typical difference of neighbouring source frames sets the noise level.
    frames_ahead = [_render(texture, p) for p in np.cumsum(np.resize(steps, (61, 2)), axis=0)]
    median = float(np.median([_diff(a, b) for a, b in zip(frames_ahead[1:], frames_ahead)]))
    base = 0.03 * median / NOISE_DIFF

    pos = np.zeros(2)
    clean = _render(texture, pos)
    frames = [clean + rng.normal(0.0, base, (H, W))]
    for k in range(1, count):
        if repeats[k]:
            if exact:
                frames.append(frames[-1].copy())
                continue
            ratio = rng.uniform(0.025, 0.1) if rng.random() < 0.8 else rng.uniform(0.1, 0.16)
            frames.append(frames[-1] + rng.normal(0.0, ratio * median / MEAN_ABS, (H, W)))
            continue
        if k not in still:
            step = steps[k]
            if k in shake:
                target = rng.uniform(0.18, 0.24) * median
                for _ in range(3):
                    step = step * target / _diff(_render(texture, pos + step), clean)
            pos = pos + step
            clean = _render(texture, pos)
        frames.append(clean + rng.normal(0.0, base, (H, W)))
    return np.stack(frames)


def _shake_frames(seed):
    """Isolated frames at irregular places."""
    rng = np.random.default_rng(1000 + seed)
    return {int(k) for k in np.cumsum(rng.integers(4, 23, N // 4)) if k < N}


@lru_cache(maxsize=None)
def films():
    """All noisy films by requirement: (name, frames, repeats, shaken, resting)."""
    none = np.zeros(N, dtype=bool)
    groups = {"rhythm": [], "plain": [], "still": [], "changing": []}
    for r, (src, out) in enumerate(RHYTHMS):
        for offset in range(3):
            for s in range(3):
                seed = 100 * r + 10 * offset + s
                flags = _flags(src, out, offset)
                name = f"{src}->{out} offset {offset} seed {seed}"
                groups["rhythm"].append((name, make_film(seed, flags), flags, (), ()))
    for seed in range(500, 505):
        for name, speed, shake in (("fast", 1.5, ()), ("very slow", 0.05, ()), ("shaky", 0.6, _shake_frames(seed))):
            frames = make_film(seed, none, speed, shake)
            groups["plain"].append((f"{name} seed {seed}", frames, none, shake, ()))
    for seed in range(600, 605):
        resting = range(120, 180)
        groups["still"].append((f"still seed {seed}", make_film(seed, none, still=resting), none, (), resting))
    for s in range(3):
        jump = _flags(25, 30, s)
        jump[N // 2:] = _flags(25, 30, s + 3)[N // 2:]
        late = _flags(25, 30, s)
        late[:N // 2] = False
        for name, flags, seed in (("phase jump", jump, 700 + s), ("second half", late, 800 + s)):
            groups["changing"].append((f"{name} seed {seed}", make_film(seed, flags), flags, (), ()))
    return groups


class TestReencodedRepeats(unittest.TestCase):
    def setUp(self):
        """Check that the synthetic data has the proportions measured on real films."""
        if getattr(type(self), "_checked", False):
            return
        for items in films().values():
            for name, frames, repeats, shaken, resting in items:
                diffs = np.mean(np.abs(np.diff(frames, axis=0)), axis=(1, 2))
                index = np.arange(1, len(frames))
                rep = repeats[1:]
                shook = np.isin(index, list(shaken))
                rest = np.isin(index, list(resting))
                usual = ~(rep | shook | rest)
                ratios = diffs / np.median(diffs[~(rep | rest)])
                self.assertGreater(frames.min(), 0.0, name)
                self.assertLess(frames.max(), 255.0, name)
                self.assertGreater(ratios[usual].min(), 0.3, name)
                for mask, low, high in ((rep, 0.02, 0.2), (shook, 0.15, 0.3), (rest, 0.02, 0.1)):
                    if mask.any():
                        self.assertGreaterEqual(ratios[mask].min(), low, name)
                        self.assertLessEqual(ratios[mask].max(), high, name)
        type(self)._checked = True

    def _check_repeats(self, group, needed):
        failed = []
        for name, frames, repeats, _, _ in films()[group]:
            found = set(duplicate_frames.find_duplicates(frames))
            true = set(np.flatnonzero(repeats).tolist())
            new = N - len(true)
            hit, wrong = len(found & true), len(found - true)
            if hit < needed * len(true) or wrong > 0.01 * new:
                failed.append(f"{name}: found {hit}/{len(true)}, wrong {wrong}/{new}")
        total = len(films()[group])
        self.assertEqual(len(failed), 0, f"{len(failed)}/{total} films fail, first: {failed[:3]}")

    def test_a_rhythms(self):
        self._check_repeats("rhythm", 0.9)

    def test_b_plain_films(self):
        for name, frames, *_ in films()["plain"]:
            with self.subTest(name):
                self.assertLessEqual(len(duplicate_frames.find_duplicates(frames)), 1)

    def test_c_camera_rests(self):
        for name, frames, *_ in films()["still"]:
            with self.subTest(name):
                self.assertLessEqual(len(duplicate_frames.find_duplicates(frames)), 2)

    def test_d_changing_rhythm(self):
        self._check_repeats("changing", 0.8)

    def test_e_identical_repeats(self):
        for src, out in RHYTHMS:
            with self.subTest(f"{src}->{out}"):
                flags = _flags(src, out, 1)
                frames = make_film(900, flags, exact=True)
                self.assertEqual(duplicate_frames.find_duplicates(frames), np.flatnonzero(flags).tolist())

    def test_e_short_and_identical_films(self):
        frames = make_film(901, np.zeros(5, dtype=bool))
        for film in (np.zeros((0, H, W)), frames[:1], frames[:2], frames, np.repeat(frames[:1], 20, axis=0)):
            with self.subTest(len(film)):
                self.assertIsInstance(duplicate_frames.find_duplicates(film), list)


if __name__ == "__main__":
    unittest.main()
