# SPDX-License-Identifier: GPL-3.0-or-later
"""Writes frames of a movie as PNG images for COLMAP.

Runs in a separate, headless Blender process started by colmap_engine.py:

    blender -b --factory-startup --python colmap_export.py -- MOVIE OUT_DIR FIRST LAST

FIRST and LAST are frame numbers of the movie (1 = first frame). The images are
named f_<frame>.png after the movie frame they show.
"""
import os
import sys

import bpy


def frame_ranges(first, last, workers):
    """Contiguous, equal frame ranges covering first..last (absolute frame numbers keep VFR mapping)."""
    total = last - first + 1
    workers = max(1, min(workers, total))
    base, extra = divmod(total, workers)
    ranges, start = [], first
    for i in range(workers):
        end = start + base + (1 if i < extra else 0) - 1
        ranges.append((start, end))
        start = end + 1
    return ranges


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    movie, out_dir, first, last = argv[0], argv[1], int(argv[2]), int(argv[3])
    os.makedirs(out_dir, exist_ok=True)

    scene = bpy.context.scene
    clip = bpy.data.movieclips.load(movie)
    width, height = clip.size
    render = scene.render
    render.resolution_x = width
    render.resolution_y = height
    render.resolution_percentage = 100
    # The same frame rate as the movie, so that scene frame N shows movie frame N.
    render.fps = max(1, int(round(clip.fps)))
    render.fps_base = 1.0

    editor = scene.sequence_editor_create()
    strips = getattr(editor, "strips", None)
    if strips is None:
        strips = editor.sequences
    strips.new_movie("footage", movie, channel=1, frame_start=1)

    scene.frame_start = first
    scene.frame_end = last
    render.use_sequencer = True
    settings = render.image_settings
    settings.file_format = 'PNG'
    settings.color_mode = 'RGB'
    settings.color_depth = '8'
    settings.compression = 15
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    render.filepath = os.path.join(out_dir, "f_######")
    bpy.ops.render.render(animation=True)
    print("AUTOTRACK_EXPORT_DONE %d %d" % (first, last), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:  # one clear line for the add-on's message, and a failing exit code
        print("AUTOTRACK_EXPORT_ERROR %s" % str(ex).strip().replace("Error: ", "").splitlines()[-1], flush=True)
        sys.exit(1)
