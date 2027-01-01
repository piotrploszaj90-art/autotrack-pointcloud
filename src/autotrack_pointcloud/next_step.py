# SPDX-License-Identifier: GPL-3.0-or-later
"""Which single step a beginner should take next (no bpy)."""


def next_step(has_clip, model_ready, running, has_result, has_walls):
    if running:
        return "WAIT"
    if not has_clip:
        return "OPEN_CLIP"
    if has_result and has_walls:
        return "DONE"
    if not model_ready:
        return "INSTALL_MODEL"
    return "DETECT_WALLS" if has_result else "RUN"
