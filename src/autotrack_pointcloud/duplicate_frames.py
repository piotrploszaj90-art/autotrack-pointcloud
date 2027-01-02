"""Duplicate frame detection for small grey images."""

import numpy as np


def _rhythmic_repeats(diffs):
    """Indices into ``diffs`` of small differences that return in a steady rhythm."""
    # Small: under a quarter of the larger neighbours on the weaker side. Repeats
    # are mostly below 0.1 of real motion; new frames rarely drop under 0.25.
    low = np.zeros(len(diffs), dtype=bool)
    for j, diff in enumerate(diffs):
        sides = [s for s in (diffs[max(j - 2, 0):j], diffs[j + 1:j + 3]) if s]
        low[j] = diff < 0.25 * min(map(max, sides), default=0.0)
    # Rhythm: 4 gaps in a row (5 marks, unlikely by chance) differing by at most 1,
    # between repeats, or between new frames where repeats are at least half.
    steady = np.zeros(len(diffs), dtype=bool)
    for marks, of_repeats in ((np.flatnonzero(low), True), (np.flatnonzero(~low), False)):
        gaps = np.diff(marks)
        for a in range(len(gaps) - 3):
            start, end = marks[a], marks[a + 4] + 1
            if np.ptp(gaps[a:a + 4]) <= 1 and (of_repeats or low[start:end].mean() >= 0.5):
                steady[start:end] = True
    return np.flatnonzero(low & steady).tolist()


def find_duplicates(thumbs, tolerance=0.01):
    """Return indices i>0 where frame i duplicates frame i-1.

    ``thumbs`` has shape (N, H, W). Frames are duplicates when the mean
    absolute difference between adjacent frames is at most
    ``tolerance`` times the typical (median) positive difference, or when
    it is small next to its neighbours and recurs rhythmically (re-encoded
    repeats, which compression leaves slightly different).
    """
    thumbs = np.asarray(thumbs, dtype=np.float64)
    if thumbs.ndim != 3:
        raise ValueError("thumbs must have shape (N, H, W)")
    n = thumbs.shape[0]
    if n < 2:
        return []
    diffs = []
    for i in range(1, n):
        diff = float(np.mean(np.abs(thumbs[i] - thumbs[i - 1])))
        diffs.append(diff)
    positive = [d for d in diffs if d > 0.0]
    if not positive:
        return []
    typical = float(np.median(positive))
    dup = [i for i in range(1, n) if diffs[i - 1] <= tolerance * typical]
    dup = sorted(set(dup) | {j + 1 for j in _rhythmic_repeats(diffs)})
    if len(dup) == n - 1:
        return []
    return dup
