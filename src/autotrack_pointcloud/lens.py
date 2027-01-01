# SPDX-License-Identifier: GPL-3.0-or-later
"""Lens helpers: focal lengths as 35 mm equivalents and rough camera classes.

Footage only shows the field of view of a lens. A short lens on a small sensor
and a long lens on a large sensor give the same field of view, so the physical
size of the sensor cannot be read from pixels. What can be read is the focal
length relative to the frame diagonal, which is the "35 mm equivalent" that
phone and camera specifications use. Its typical values give a rough guess of
the kind of camera that shot the footage.

This module does not import bpy, so it can be tested on its own.
"""

import math

# Diagonal of a full-frame (36 x 24 mm) sensor: the reference of the 35 mm equivalent.
DIAG_35MM = math.hypot(36.0, 24.0)

# Range and spacing of the focal length search, in 35 mm equivalents.
SEARCH_MIN_EQ = 8.0
SEARCH_MAX_EQ = 200.0
SEARCH_RATIO = 1.2

# Measured 35 mm equivalents of phone main cameras when filming (1x zoom,
# standard stabilisation), by the device name metadata.read_device gives.
# Self-calibration can miss the focal length by a few percent on shots that
# start on a flat wall, and a few percent there tilt and bend the whole scene
# (classroom test: 25.6 mm found, wall at 64 degrees to the floor; 26.3 mm
# kept, 86 degrees).
KNOWN_VIDEO_FOCALS = {
    "google pixel 10a": 26.3,   # COLMAP self-calibration on a well-conditioned shot: 26.0-26.7 mm
}

# (upper limit of the 35 mm equivalent, description), checked in this order.
CLASSES = (
    (10.0, "Skrajnie szerokokątny (kamera sportowa, fisheye)"),
    (18.0, "Ultraszerokokątny (telefon UW, kamera sportowa)"),
    (33.0, "Szerokokątny (telefon główny, kompakt)"),
    (60.0, "Standardowy (pełnoekran 35-50 mm)"),
    (110.0, "Teleobiektyw (telefon 3x, 70-100 mm)"),
    (math.inf, "Długi teleobiektyw (100 mm i więcej)"),
)


def equivalent_from_px(focal_px, width, height):
    """35 mm equivalent (diagonal convention) of a focal length given in pixels."""
    diag = math.hypot(width, height)
    if diag == 0.0 or not math.isfinite(diag):
        return 0.0
    return focal_px * DIAG_35MM / diag


def px_from_equivalent(equivalent, width, height):
    """Focal length in pixels of a 35 mm equivalent for a frame of this size."""
    return equivalent * math.hypot(width, height) / DIAG_35MM


def known_video_focal(device):
    """35 mm equivalent of the main camera of a known phone when filming, or None."""
    return KNOWN_VIDEO_FOCALS.get(device.strip().lower()) if device else None


def search_equivalents():
    """35 mm equivalents tried by the focal length search, from wide to long."""
    values = []
    value = SEARCH_MIN_EQ
    while value <= SEARCH_MAX_EQ * 1.0001:
        values.append(value)
        value *= SEARCH_RATIO
    return values


def describe(equivalent):
    """Typical camera for a 35 mm equivalent focal length."""
    if not math.isfinite(equivalent):
        return "Nieznany"
    for limit, text in CLASSES:
        if equivalent < limit:
            return text
    return CLASSES[-1][1]


def describe_distortion(k1, k2=0.0):
    """Short text about the radial distortion of a polynomial lens model.

    Negative k1 is barrel distortion (straight lines bow outwards), the usual
    case for wide lenses and action cameras.
    """
    if not math.isfinite(k1):
        return "Nieznany"
    if k1 < -0.1:
        return "Mocne zniekształcenie beczkowate (kamera sportowa)"
    if k1 < -0.03:
        return "Średnie zniekształcenie beczkowate"
    if k1 > 0.03:
        return "Zniekształcenie poduszkowate"
    return "Małe zniekształcenie (obiektyw skorygowany)"
