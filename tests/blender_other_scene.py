"""Blender test: using a tool in a second scene must not delete or share the first scene's result.

Covers the tracked points (empties), the test cones and the tracked plane.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_other_scene.py
"""

import math
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import geometry, scene_setup, utils  # noqa: E402

WIDTH, HEIGHT = 640, 480
FRAMES = (1, 2, 3)


def show(scene):
    bpy.context.window_manager.windows[0].scene = scene
    assert bpy.context.scene == scene, "test setup: could not switch the scene"
    bpy.context.view_layer.update()


def build(scene, folder, shift):
    """Own camera, clip and solved points; `shift` keeps the scenes' results at different places."""
    show(scene)
    s = scene.autotrack_pc
    path = str(folder / ("footage_%s.png" % scene.name))
    image = bpy.data.images.new("frame", WIDTH, HEIGHT)
    image.filepath_raw = path
    image.file_format = 'PNG'
    image.save()
    bpy.data.images.remove(image)
    clip = bpy.data.movieclips.load(path)
    s.clip = clip
    s.solved_clip = clip
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    scene.frame_start, scene.frame_end = FRAMES[0], FRAMES[-1]

    grid = np.array([(x + shift, 0.3 * ((i + j) % 2), z) for i, x in enumerate((-2.0, 0.0, 2.0))
                     for j, z in enumerate((-1.5, 0.0, 1.5))], dtype=np.float32)
    scene_setup.set_cloud(scene, clip, s, grid, np.full(len(grid), 0.1, np.float32), None,
                          solver=False, ranges=np.tile((1, 40), (len(grid), 1)))

    cam = s.camera_object
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    for frame in FRAMES:
        cam.location = (shift + 0.6 * (frame - 2), -10.0, 0.0)
        cam.keyframe_insert("location", frame=frame)

    # A user's own object that no tool may touch.
    scene.collection.objects.link(bpy.data.objects.new("Bystander %s" % scene.name, None))
    scene.frame_set(FRAMES[0])
    bpy.context.view_layer.update()


def add_tracks(scene, corners):
    """2D tracks of the given 3D points, projected with the clip's own camera model."""
    s = scene.autotrack_pc
    rot, pos = [], []
    for frame in FRAMES:
        scene.frame_set(frame)
        matrix = s.camera_object.matrix_world.normalized()
        rot.append(np.array(matrix.to_3x3()))
        pos.append(np.array(matrix.translation))
    scene.frame_set(FRAMES[0])
    pixels, _depth = geometry.reproject(np.array(corners, dtype=np.float64), np.array(rot), np.array(pos),
                                        scene_setup.camera_model(s.clip))
    tracks = utils.camera_tracking_object(s.clip)[1].tracks
    for k in range(len(corners)):
        track = tracks.new(name="Track %d" % k, frame=FRAMES[0])
        for i, frame in enumerate(FRAMES):
            track.markers.insert_frame(frame, co=(pixels[k, i, 0] / WIDTH, pixels[k, i, 1] / HEIGHT))
        track.select = True


class Tool:
    def __init__(self, name, call, points=()):
        self.name, self.call, self.points = name, call, points

    def make_scene(self, scene, folder, shift):
        build(scene, folder, shift)
        if self.points:
            add_tracks(scene, [(x + shift, y, z) for x, y, z in self.points])

    def use(self, scene):
        show(scene)
        result = self.call()
        assert result == {'FINISHED'}, "test setup: %s returned %s" % (self.name, result)
        bpy.context.view_layer.update()


TOOLS = (
    # Two tracks: empties only, no plane.
    Tool("tracked points", lambda: bpy.ops.autotrack.plane_from_tracks(empties=True, follow=False),
         ((-1.0, 0.0, -0.5), (1.0, 0.0, 0.5))),
    Tool("test cones", lambda: bpy.ops.autotrack.add_test_cones()),
    # Four tracks without empties: the plane only.
    Tool("tracked plane", lambda: bpy.ops.autotrack.plane_from_tracks(empties=False, follow=False),
         ((-1.0, 0.0, -0.5), (1.0, 0.0, -0.5), (1.0, 0.0, 0.5), (-1.0, 0.0, 0.5))),
)


def snapshot(scene):
    """{name: world matrix and vertices} of everything in the scene."""
    show(scene)
    out = {}
    for ob in scene.objects:
        verts = [tuple(v.co) for v in ob.data.vertices] if ob.type == 'MESH' else []
        out[ob.name] = np.array([x for row in ob.matrix_world for x in row] + [c for v in verts for c in v])
    return out


def check_same(before, scene, what):
    after = snapshot(scene)
    assert set(before) == set(after), "%s: objects of %s changed: missing %s, new %s" % (
        what, scene.name, sorted(set(before) - set(after)), sorted(set(after) - set(before)))
    for name, value in before.items():
        assert value.shape == after[name].shape and np.allclose(value, after[name], atol=1e-5), \
            "%s: %s in %s moved" % (what, name, scene.name)


def start(tool, folder, names=("A", "B")):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scenes = [bpy.context.scene] + [bpy.data.scenes.new(n) for n in names[1:]]
    for index, (scene, name) in enumerate(zip(scenes, names)):
        scene.name = name
        tool.make_scene(scene, folder, 20.0 * index)
    return scenes


def first_use(tool, scene):
    """Use the tool once; return the names of the objects it made."""
    before = set(scene.objects.keys())
    tool.use(scene)
    made = set(scene.objects.keys()) - before
    assert made, "%s made nothing in %s" % (tool.name, scene.name)
    return made


def use_again(tool, scene, others):
    """A second use replaces this scene's result (same count, no leftovers) and touches no other scene."""
    kept = [(other, snapshot(other)) for other in others]
    own = snapshot(scene)
    count, total = len(scene.objects), len(bpy.data.objects)
    tool.use(scene)
    for other, before in kept:
        check_same(before, other, "reuse in %s" % scene.name)
    assert len(scene.objects) == count, "reuse in %s: %d objects, was %d" % (scene.name, len(scene.objects), count)
    assert len(bpy.data.objects) == total, "reuse in %s: %d objects in the file, was %d" % (
        scene.name, len(bpy.data.objects), total)
    now = snapshot(scene)
    # Same places as before; names may differ.
    for a, b in zip(sorted(own.values(), key=lambda v: v.tolist()), sorted(now.values(), key=lambda v: v.tolist())):
        assert a.shape == b.shape and np.allclose(a, b, atol=1e-4), "reuse in %s: a different result" % scene.name


def case_one_scene(tool, folder):
    a, = start(tool, folder, ("A",))
    first_use(tool, a)
    use_again(tool, a, [])
    use_again(tool, a, [])


def case_first_scene_keeps(tool, folder):
    a, b = start(tool, folder)
    first_use(tool, a)
    before = snapshot(a)
    tool.use(b)
    check_same(before, a, "use in B")


def case_second_scene_own(tool, folder):
    a, b = start(tool, folder)
    made_a = first_use(tool, a)
    made_b = first_use(tool, b)
    gone = made_a - set(a.objects.keys())
    assert not gone, "objects of A are gone after use in B: %s" % sorted(gone)
    shared = set(a.objects) & set(b.objects)
    assert not shared, "A and B share objects: %s" % sorted(ob.name for ob in shared)
    data = {ob.data for ob in a.objects if ob.data} & {ob.data for ob in b.objects if ob.data}
    assert not data, "A and B share object data: %s" % sorted(d.name for d in data)
    assert len(made_a) == len(made_b), "B got %d objects, A %d" % (len(made_b), len(made_a))


def case_reuse(tool, folder):
    a, b = start(tool, folder)
    first_use(tool, a)
    first_use(tool, b)
    use_again(tool, a, [b])
    # B's names are the ones that got a suffix (.001).
    use_again(tool, b, [a])
    use_again(tool, a, [b])


def case_reopened(tool, folder):
    a, b = start(tool, folder)
    first_use(tool, a)
    first_use(tool, b)
    path = str(folder / "two_scenes.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    a, b = bpy.data.scenes["A"], bpy.data.scenes["B"]
    use_again(tool, a, [b])
    use_again(tool, b, [a])


CASES = (
    ("one scene, used again", case_one_scene),
    ("A keeps its result after use in B", case_first_scene_keeps),
    ("B has its own objects", case_second_scene_own),
    ("use again replaces only that scene's objects", case_reuse),
    ("saved and reopened", case_reopened),
)


def run():
    addon.register()
    failed = []
    for tool in TOOLS:
        for label, case in CASES:
            name = "%s: %s" % (tool.name, label)
            with tempfile.TemporaryDirectory() as folder:
                try:
                    case(tool, Path(folder))
                    print("OK   %s" % name, flush=True)
                except Exception as error:
                    traceback.print_exc()
                    print("FAIL %s: %s" % (name, error), flush=True)
                    failed.append(name)
    if failed:
        print("OTHER_SCENE FAILED: %d case(s)" % len(failed))
        sys.exit(1)
    print("OTHER_SCENE PASSED")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
