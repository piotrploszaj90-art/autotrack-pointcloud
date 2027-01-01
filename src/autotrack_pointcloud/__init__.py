# SPDX-License-Identifier: GPL-3.0-or-later
"""AutoTrack Point Cloud

One-click camera tracking for Blender: detects and tracks features through a
clip, rejects moving objects and bad tracks, solves the camera, orients the
scene and shows the reconstructed points as a point cloud in the 3D viewport.
"""

bl_info = {
    "name": "AutoTrack Point Cloud",
    "author": "AutoTrack Point Cloud contributors",
    "version": (1, 7, 1),
    "blender": (5, 2, 0),
    "location": "Movie Clip Editor > Sidebar > AutoTrack, 3D Viewport > Sidebar > AutoTrack",
    "description": "One-click camera tracking with a point cloud and an AI depth mesh in the 3D viewport",
    "category": "Tracking",
}

if "bpy" in locals():
    # Reloaded (e.g. after an update): a module that the older version did not have is imported.
    import importlib
    for _name in ("translations_pl", "i18n", "utils", "geometry", "lens", "metadata", "properties", "scene_setup", "overlay", "solver",
                  "densify", "pipeline", "colmap_engine", "depth", "operators", "export", "ui"):
        _old = globals().get(_name)
        globals()[_name] = importlib.reload(_old) if _old is not None else \
            importlib.import_module("." + _name, __name__)
else:
    from . import i18n, utils, geometry, lens, metadata, properties, scene_setup, overlay, solver, densify, pipeline, \
        colmap_engine, depth, operators, export, ui

import bpy  # noqa: E402


def register():
    i18n.register()
    properties.register()
    operators.register()
    export.register()
    ui.register()
    overlay.register()


def unregister():
    overlay.unregister()
    ui.unregister()
    export.unregister()
    operators.unregister()
    properties.unregister()
    i18n.unregister()
