"""Blender test: "Render na tle wideo" keeps the footage visible behind the detected walls.

  blender -b --factory-startup --python-exit-code 1 --python tests/blender_render_na_filmie.py
"""

import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import wall_objects  # noqa: E402


def _save_red_frame(path, size):
    image = bpy.data.images.new("klatka", *size)
    image.pixels.foreach_set(np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), size[0] * size[1]))
    image.filepath_raw = str(path)
    image.file_format = 'PNG'
    image.save()


def _mean_colour(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path))
    pixels = np.empty(len(image.pixels), dtype=np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(-1, 4).mean(axis=0)


def run(folder):
    scene = bpy.context.scene
    for ob in list(scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    addon.register()
    settings = scene.autotrack_pc

    size = (64, 48)
    _save_red_frame(folder / "film.png", size)
    clip = bpy.data.movieclips.load(str(folder / "film.png"))
    settings.clip = clip
    camera = bpy.data.objects.new("Kamera", bpy.data.cameras.new("Kamera"))
    scene.collection.objects.link(camera)
    settings.camera_object = camera

    # A wall that fills the whole picture, 3 m in front of the camera (which looks along -Z).
    corners = np.array([[-5, -5, -3], [5, -5, -3], [5, 5, -3], [-5, 5, -3]], dtype=np.float64)
    wall_objects.create_objects(scene, [{"kind": "wall", "normal": np.array([0.0, 0.0, 1.0]), "corners": corners}])

    render = scene.render
    render.resolution_x, render.resolution_y, render.resolution_percentage = *size, 100
    render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'Standard'
    if render.engine == 'CYCLES':
        raise AssertionError("the test needs another engine at the start")
    if bpy.ops.autotrack.render_over_footage() != {'FINISHED'}:
        raise AssertionError("operator did not finish")
    if render.engine != 'CYCLES':
        raise AssertionError("Cycles was not switched on")
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 4
    colour = _mean_colour(scene, folder / "wynik.png")
    print("KOLOR", colour.round(3).tolist())
    if colour[0] < 0.8 or colour[1] > 0.1 or colour[2] > 0.1:
        raise AssertionError("the wall hides the footage: mean colour %s" % colour.round(2).tolist())
    addon.unregister()
    print("RENDER_NA_FILMIE PASSED")


if __name__ == "__main__":
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
