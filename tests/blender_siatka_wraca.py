"""Blender test: after rebuilding the depth mesh, it is shown again.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_siatka_wraca.py
"""

import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import depth  # noqa: E402


def _grid_verts(nu, nv):
    xs = np.linspace(0.0, 4.0, nu)
    ys = np.linspace(0.0, 5.0, nv)
    aa, bb = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack([aa.reshape(-1), bb.reshape(-1), np.zeros(aa.size)], axis=1)
    quads = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            k = i * nv + j
            quads.append((k, k + nv, k + nv + 1, k + 1))
    return (
        verts.astype(np.float32),
        np.array(quads, dtype=np.int32),
        np.full((len(verts), 3), 180, dtype=np.uint8),
    )


def run():
    scene = bpy.context.scene
    for ob in list(scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)

    addon.register()
    settings = scene.autotrack_pc

    root = bpy.data.objects.new("Korzen", None)
    scene.collection.objects.link(root)
    settings.root_object = root

    verts, quads, colors = _grid_verts(20, 20)

    # 1) Build: the mesh appears and depth_show is True.
    ob = depth.set_depth_mesh(scene, None, settings, verts, quads, colors)
    if not settings.depth_show:
        raise AssertionError("depth_show should be True after first build")
    if ob.hide_render:
        raise AssertionError("hide_render should be False after first build")

    # 2) Hide the mesh by hand.
    settings.depth_show = False
    if settings.depth_show:
        raise AssertionError("depth_show should be False after hide")
    if not ob.hide_render:
        raise AssertionError("hide_render should be True after hide")

    # 3) Rebuild the mesh.
    ob2 = depth.set_depth_mesh(scene, None, settings, verts, quads, colors)

    # 4) After rebuild the same object is shown again.
    if not settings.depth_show:
        raise AssertionError("depth_show should be True after second build")
    if ob2 != ob:
        raise AssertionError("depth object should be the same after rebuild")
    if ob2.hide_render:
        raise AssertionError("hide_render should be False after second build")

    addon.unregister()
    print("SIATKA_WRACA PASSED")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
