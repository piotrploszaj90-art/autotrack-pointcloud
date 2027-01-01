"""Duplicate frame detection for small grey images."""

import numpy as np


def find_duplicates(thumbs, tolerance=0.01):
    """Return indices i>0 where frame i duplicates frame i-1.

    ``thumbs`` has shape (N, H, W). Frames are duplicates when the mean
    absolute difference between adjacent frames is at most
    ``tolerance`` times the typical (median) positive difference.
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
    if len(dup) == n - 1:
        return []
    return dup
