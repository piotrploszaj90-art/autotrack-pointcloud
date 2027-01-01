# SPDX-License-Identifier: GPL-3.0-or-later
"""Point cloud overlay: draws the points of the cloud object in the 3D viewports.

Rewritten after the original file was lost; it keeps the interface the rest of
the add-on uses: invalidate(), cloud_colors(), register(), unregister() and the
_state dict (shader_name, error, batch) read by the GUI tests.

Colours are drawn as display (sRGB) values: footage colours are read back from
the cloud mesh as display colours, the colour ramps are defined that way, and
the single colour of the panel (a scene-linear colour property) is converted.
"""

import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from gpu_extras.batch import batch_for_shader

from .i18n import tr
from . import geometry
from . import scene_setup

# Batches of recently drawn clouds, by what they were built from. Two windows
# showing different scenes each keep their batch instead of rebuilding it on
# every redraw.
_CACHE_SIZE = 4
_cache = {}

_state = {
    "handle": None,
    "shader": None,
    "shader_name": None,
    "batch": None,    # the batch drawn last (None when nothing was drawn)
    "key": None,
    "error": None,
}


def invalidate():
    """Forget the cached batches, so the next redraw rebuilds them from the mesh."""
    _cache.clear()
    _state["batch"] = None
    _state["key"] = None


def _shader():
    if _state["shader"] is None:
        for name in ('POINT_FLAT_COLOR', 'FLAT_COLOR'):
            try:
                _state["shader"] = gpu.shader.from_builtin(name)
                _state["shader_name"] = name
                break
            except (ValueError, SystemError):
                continue
    return _state["shader"]


def cloud_colors(ob, s, pos, err, colors):
    """(n, 4) RGBA display colours of the points for the current colour mode."""
    n = len(pos)
    rgba = np.ones((n, 4), dtype=np.float32)
    mode = s.color_mode
    if n == 0:
        return rgba
    if mode == 'FOOTAGE' and colors is not None:
        rgba[:, :3] = colors
    elif mode == 'ERROR' or mode == 'FOOTAGE':  # no footage colours: error colours (the panel says so)
        rgba[:, :3] = geometry.gradient(err / max(0.1, 3.0 * s.target_error), geometry.ERROR_STOPS)
    elif mode == 'HEIGHT':
        mw = np.array(ob.matrix_world, dtype=np.float32)
        z = pos @ mw[2, :3] + mw[2, 3]
        lo, hi = np.percentile(z, 2.0), np.percentile(z, 98.0)
        rgba[:, :3] = geometry.gradient((z - lo) / max(1e-6, hi - lo), geometry.HEIGHT_STOPS)
    elif mode == 'UNIFORM':
        # The colour property is scene-linear (its swatch is colour managed).
        rgba[:, :3] = geometry.linear_to_srgb(np.array(s.uniform_color, dtype=np.float32))
    return rgba


def _batch(ob, s, shader):
    mesh = ob.data
    key = [mesh.as_pointer(), len(mesh.vertices), s.color_mode]
    if s.color_mode in {'ERROR', 'FOOTAGE'}:  # footage mode falls back to error colours
        key.append(round(s.target_error, 4))
    elif s.color_mode == 'UNIFORM':
        key.append(tuple(round(c, 4) for c in s.uniform_color))
    elif s.color_mode == 'HEIGHT':
        key.append(tuple(round(v, 5) for row in ob.matrix_world for v in row))
    key = tuple(key)
    if key in _cache:
        batch = _cache[key]
    else:
        pos, err, colors, _dense = scene_setup.read_cloud(mesh)
        batch = None
        if len(pos):
            rgba = cloud_colors(ob, s, pos, err, colors)
            batch = batch_for_shader(shader, 'POINTS', {"pos": pos.astype(np.float32), "color": rgba})
        while len(_cache) >= _CACHE_SIZE:
            _cache.pop(next(iter(_cache)))
        _cache[key] = batch
    _state["batch"], _state["key"] = batch, key
    return batch


def _draw_impl():
    context = bpy.context
    scene = context.scene
    s = getattr(scene, "autotrack_pc", None)
    if s is None or not s.show_overlay:
        return
    ob = s.cloud_object
    try:
        if ob is None or ob.type != 'MESH' or ob.data is None:
            return
        space = context.space_data
        if space is not None and space.type == 'VIEW_3D':
            # Also respects local view and the viewport's local collections.
            visible = ob.visible_get(view_layer=context.view_layer, viewport=space)
        else:
            visible = ob.visible_get(view_layer=context.view_layer)
        if not visible:
            return
    except ReferenceError:
        return
    shader = _shader()
    if shader is None:
        raise RuntimeError(tr("this graphics card does not support point drawing"))
    batch = _batch(ob, s, shader)
    if batch is None:
        return

    gpu.state.point_size_set(max(1.0, s.point_size))
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('ALWAYS' if s.in_front else 'LESS_EQUAL')
    gpu.state.depth_mask_set(not s.in_front)
    with gpu.matrix.push_pop():
        gpu.matrix.multiply_matrix(ob.matrix_world)
        shader.bind()
        batch.draw(shader)
    gpu.state.depth_mask_set(False)
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('NONE')
    gpu.state.point_size_set(1.0)


def _draw():
    try:
        _draw_impl()
        _state["error"] = None
    except Exception as exc:  # never break the viewport drawing
        if _state["error"] != str(exc):
            print("[AutoTrack] overlay:", exc)
        _state["error"] = str(exc)
        invalidate()


@persistent
def _on_load(_dummy):
    invalidate()


@persistent
def _on_depsgraph_update(scene, depsgraph):
    s = getattr(scene, "autotrack_pc", None)
    ob = getattr(s, "cloud_object", None) if s is not None else None
    if ob is None:
        return
    try:
        targets = (ob, ob.data)
        for update in depsgraph.updates:
            # Moving the object does not change the batch (it is drawn with the
            # object's matrix); the height colours key on the matrix themselves.
            if update.is_updated_geometry and update.id.original in targets:
                invalidate()
                return
    except ReferenceError:
        invalidate()


def register():
    if _state["handle"] is None:
        _state["handle"] = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_VIEW')
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)
    if _on_depsgraph_update not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update)


def unregister():
    if _state["handle"] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_state["handle"], 'WINDOW')
        _state["handle"] = None
    if _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
    if _on_depsgraph_update in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph_update)
    _state["shader"] = None
    _state["shader_name"] = None
    invalidate()
