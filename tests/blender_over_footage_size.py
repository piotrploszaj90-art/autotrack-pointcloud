"""Blender test: Render Over Footage keeps the footage aligned with the model at any render size.

A white dot in the footage and a green 3D probe at the same spot are located in rendered images;
the gap between them (render pixels) is checked, so the test does not depend on the node setup.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_over_footage_size.py
"""

import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import scene_setup  # noqa: E402

W, H = 640, 360      # footage
F = 640.0            # focal length in footage px (32 mm on a 32 mm sensor)
DEPTH = 10.0
TMP = Path(tempfile.mkdtemp(prefix="over_footage_"))


def make_clip(name, dot, k1):
    """One-frame clip: grey with a 15x15 white dot at pixel `dot` (origin bottom-left)."""
    img = np.full((H, W, 4), 0.5, np.float32)
    img[..., 3] = 1.0
    x, y = dot
    img[y - 7:y + 8, x - 7:x + 8, :3] = 1.0
    image = bpy.data.images.new(name, W, H, alpha=True)
    image.pixels.foreach_set(img.ravel())
    image.filepath_raw = str(TMP / (name + "_0001.png"))
    image.file_format = 'PNG'
    image.save()
    clip = bpy.data.movieclips.load(image.filepath_raw)
    cam = clip.tracking.camera
    cam.distortion_model = 'POLYNOMIAL'
    cam.sensor_width = 32.0
    cam.focal_length = 32.0
    cam.principal_point_pixels = (W / 2, H / 2)
    cam.k1, cam.k2, cam.k3 = k1, 0.0, 0.0
    return clip


def undistort(point, k1):
    """Invert the polynomial lens model d = u * (1 + k1 * r(u)^2), in footage px."""
    centre = np.array([W / 2, H / 2])
    d = (np.asarray(point) - centre) / F
    u = d.copy()
    for _ in range(50):
        u = d / (1.0 + k1 * float(u @ u))
    return u * F + centre


def add_probe(scene):
    half = 7.5 / F * DEPTH
    mesh = bpy.data.meshes.new("Probe")
    mesh.from_pydata([(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)],
                     [], [(0, 1, 2, 3)])
    mat = bpy.data.materials.new("Probe")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    emission = nodes.new('ShaderNodeEmission')
    emission.inputs["Color"].default_value = (0.0, 1.0, 0.0, 1.0)
    out = next(n for n in nodes if n.type == 'OUTPUT_MATERIAL')
    mat.node_tree.links.new(emission.outputs[0], out.inputs["Surface"])
    mesh.materials.append(mat)
    probe = bpy.data.objects.new("Probe", mesh)
    scene.collection.objects.link(probe)
    return probe


def find(scene, probe, show_probe, mask):
    """Render and return the centroid of the masked pixels, or None."""
    probe.hide_render = not show_probe
    scene.render.filepath = str(TMP / "render.png")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath)
    w, h = image.size
    buf = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(buf)
    bpy.data.images.remove(image)
    ys, xs = np.nonzero(mask(buf.reshape(h, w, 4)))
    return np.array([xs.mean(), ys.mean()]) if len(xs) else None


def white(p):
    return (p[..., 0] > 0.85) & (p[..., 1] > 0.85) & (p[..., 2] > 0.85)


def green(p):
    return (p[..., 1] > 0.5) & (p[..., 0] < 0.35) & (p[..., 2] < 0.35)


def set_size(scene, size, percent):
    r = scene.render
    r.resolution_x, r.resolution_y = size
    r.resolution_percentage = percent


def setup(scene, probe, name, dot, k1, size, percent):
    """New footage, probe at the spot that the lens maps onto the dot, then click the button."""
    clip = make_clip(name, dot, k1)
    set_size(scene, size, percent)
    s = scene.autotrack_pc
    s.clip = s.solved_clip = clip
    scene_setup.sync_camera(scene.camera.data, clip)
    s.camera_object = scene.camera
    u = undistort((dot[0] + 0.5, dot[1] + 0.5), k1)  # centre of the dot's middle pixel
    probe.location = ((u[0] - W / 2) / F * DEPTH, (u[1] - H / 2) / F * DEPTH, -DEPTH)
    result = bpy.ops.autotrack.render_over_footage()
    assert result == {'FINISHED'}, "render_over_footage: %s" % result


def measure(scene, probe, label, limit):
    dot = find(scene, probe, False, white)
    model = find(scene, probe, True, green)
    found = "kropka %s, sonda %s" % tuple("znaleziona" if v is not None else "BRAK" for v in (dot, model))
    if dot is None or model is None:
        print("ZLE %s: %s, odstep nie do zmierzenia" % (label, found), flush=True)
        return False
    gap = float(np.linalg.norm(dot - model))
    ok = gap <= limit
    print("%s %s: %s, odstep %.2f px (limit %.1f)" % ("OK " if ok else "ZLE", label, found, gap, limit),
          flush=True)
    return ok


def main():
    scene = bpy.context.scene
    for ob in list(scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    addon.register()
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = 'Standard'
    scene.render.image_settings.file_format = 'PNG'
    scene.frame_start = scene.frame_end = 1
    scene.frame_set(1)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    probe = add_probe(scene)

    # The dot has to stay inside both the footage and the differently shaped frames.
    dot, corner = (440, 230), (580, 320)
    same = (W, H)
    results = []

    def case(label, limit, prepare):
        try:
            prepare()
            results.append(measure(scene, probe, label, limit))
        except Exception:
            traceback.print_exc()
            print("ZLE %s: wyjatek" % label, flush=True)
            results.append(False)

    case("A 100%", 1.0, lambda: setup(scene, probe, "a", dot, 0.0, same, 100))
    case("B 50% przed kliknieciem", 1.0, lambda: setup(scene, probe, "b", dot, 0.0, same, 50))

    def click_then_resize(name, percent):
        setup(scene, probe, name, dot, 0.0, same, 100)
        set_size(scene, same, percent)

    case("C 50% po kliknieciu", 1.0, lambda: click_then_resize("c50", 50))
    case("C 200% po kliknieciu", 2.0, lambda: click_then_resize("c200", 200))
    case("D pion 360x640", 1.0, lambda: setup(scene, probe, "d1", dot, 0.0, (360, 640), 100))
    case("D szeroki 960x360", 1.0, lambda: setup(scene, probe, "d2", dot, 0.0, (960, 360), 100))
    case("E 50% z dystorsja k1=-0.1", 1.5, lambda: setup(scene, probe, "e", corner, -0.1, same, 50))

    print("over_footage_size: %d/%d OK" % (sum(results), len(results)), flush=True)
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
