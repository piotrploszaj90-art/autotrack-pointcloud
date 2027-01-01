# SPDX-License-Identifier: GPL-3.0-or-later
"""Plain-word rating of a solve result (no bpy)."""

import math

GOOD_ERROR = 0.5  # px
OK_ERROR = 1.0
MAX_FILLED = 0.2  # share of frames without a camera of their own


def rate(error, filled, frames):
    """Returns (level, advice): level is "GOOD", "OK" or "BAD", advice is English or ""."""
    if frames <= 0 or not (math.isfinite(error) and 0.0 <= error <= OK_ERROR):
        return "BAD", "Film again: move slowly, keep the picture sharp and do not zoom."
    if filled / frames > MAX_FILLED:
        return "OK", "Many frames were guessed: film with more light and move slowly."
    if error > GOOD_ERROR:
        return "OK", "For a better result, move the camera more slowly."
    return "GOOD", ""
