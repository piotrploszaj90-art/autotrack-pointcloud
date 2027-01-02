"""Blender test: "Render Over Footage" in one scene must not change another scene's or the user's
compositing, and "Add Test Cones" must keep the colour the user gave the cones.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_two_scenes_compositing.py
"""

import math
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import scene_setup  # noqa: E402

ORANGE = (1.0, 0.25, 0.0, 1.0)
BLUE = (0.0, 0.0, 1.0, 1.0)
# (from node type, from socket, to node type, to socket) of a working "over footage" compositing.
LINKS = {
    ("R_LAYERS", "Image", "MOVIEDISTORTION", "Image"),
    ("MOVIEDISTORTION", "Image", "ALPHAOVER", "Foreground"),
    ("MOVIECLIP", "Image", "SCALE", "Image"),  # the footage follows the render size
    ("SCALE", "Image", "ALPHAOVER", "Background"),
    ("ALPHAOVER", "Image", "GROUP_OUTPUT", "Image"),
    ("ALPHAOVER", "Image", "VIEWER", "Image"),
}


def new_file():
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    return bpy.context.scene


def load_clip(folder, name):
    path = str(folder / (name + ".png"))
    image = bpy.data.images.new(name, 64, 48)
    image.filepath_raw = path
    image.file_format = 'PNG'
    image.save()
    bpy.data.images.remove(image)
    return bpy.data.movieclips.load(path)


def check_shows(scene, clip):
    """What the compositor of `scene` renders: this scene over this clip."""
    tree = scene.compositing_node_group
    assert tree is not None, "%s has no compositing" % scene.name
    seen = {}
    for node in tree.nodes:
        if node.type == 'R_LAYERS':
            seen["render"] = node.scene.name if node.scene else None
        elif node.type == 'MOVIECLIP':
            seen["footage"] = node.clip.name if node.clip else None
        elif node.type == 'MOVIEDISTORTION':
            seen["distortion"] = node.clip.name if node.clip else None
    wanted = {"render": scene.name, "footage": clip.name, "distortion": clip.name}
    assert seen == wanted, "compositing of %s shows %s, expected %s" % (scene.name, seen, wanted)


def case_two_scenes(folder):
    first = new_file()
    second = bpy.data.scenes.new("Second")
    clip_a, clip_b = load_clip(folder, "a"), load_clip(folder, "b")
    scene_setup.setup_compositing(first, clip_a)
    scene_setup.setup_compositing(second, clip_b)
    check_shows(first, clip_a)
    check_shows(second, clip_b)


def case_copied_scene(folder):
    first = new_file()
    clip_a, clip_b = load_clip(folder, "a"), load_clip(folder, "b")
    scene_setup.setup_compositing(first, clip_a)
    second = first.copy()
    assert second.compositing_node_group == first.compositing_node_group, "test setup: the copy does not share"
    scene_setup.setup_compositing(second, clip_b)
    check_shows(first, clip_a)
    check_shows(second, clip_b)


def case_user_grading(folder):
    scene = new_file()
    mine = bpy.data.node_groups.new("My grading", 'CompositorNodeTree')
    mine.nodes.new('CompositorNodeBrightContrast').name = "My node"
    scene.compositing_node_group = mine
    scene_setup.setup_compositing(scene, load_clip(folder, "a"))
    path = str(folder / "saved.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    mine = bpy.data.node_groups.get("My grading")
    assert mine is not None, "the user's compositing is gone from the saved file"
    assert [node.name for node in mine.nodes] == ["My node"], \
        "the user's compositing changed: %s" % [node.name for node in mine.nodes]


def case_repeated_setup(folder):
    scene = new_file()
    clip = load_clip(folder, "a")
    scene.render.use_compositing = False
    scene.render.film_transparent = False
    for _ in range(3):
        scene_setup.setup_compositing(scene, clip)
    groups = [g.name for g in bpy.data.node_groups if g.bl_idname == 'CompositorNodeTree']
    assert len(groups) == 1, "compositing groups: %s" % groups
    check_shows(scene, clip)
    links = {(link.from_node.type, link.from_socket.name, link.to_node.type, link.to_socket.name)
             for link in scene.compositing_node_group.links if link.is_valid}
    assert links == LINKS, "links: missing %s, extra %s" % (LINKS - links, links - LINKS)
    assert scene.render.use_compositing, "use_compositing is off"
    assert scene.render.film_transparent, "film_transparent is off"


def cone_colors(scene):
    """{cone name: colour of its material}."""
    return {ob.name: tuple(round(c, 4) for c in ob.data.materials[0].diffuse_color)
            for ob in scene.objects if ob.name.startswith(scene_setup.TEST_CONES_NAME)}


def case_cone_color(folder):
    scene = new_file()
    s = scene.autotrack_pc
    clip = s.clip = s.solved_clip = load_clip(folder, "a")
    scene.render.resolution_x, scene.render.resolution_y = clip.size
    grid = np.array([(x, 0.0, z) for x in (-2.0, 0.0, 2.0) for z in (-1.5, 0.0, 1.5)], dtype=np.float32)
    scene_setup.set_cloud(scene, clip, s, grid, np.full(len(grid), 0.1, np.float32), None,
                          solver=False, ranges=np.tile((1, 40), (len(grid), 1)))
    s.camera_object.location = (0.0, -10.0, 0.0)
    s.camera_object.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    bpy.context.view_layer.update()

    assert scene_setup.add_test_cones(scene, s), "test setup: no cones"
    colors = cone_colors(scene)
    assert colors and set(colors.values()) == {ORANGE}, "new cones are not orange: %s" % colors
    for ob in scene.objects:
        if ob.name in colors:
            ob.data.materials[0].diffuse_color = BLUE
    assert scene_setup.add_test_cones(scene, s), "test setup: no cones the second time"
    colors = cone_colors(scene)
    assert colors and set(colors.values()) == {BLUE}, "the user's blue was overwritten: %s" % set(colors.values())


CASES = (
    ("A: second scene leaves the first one's compositing", case_two_scenes),
    ("B: copied scene leaves the original's compositing", case_copied_scene),
    ("C: user's own compositing survives save and reopen", case_user_grading),
    ("D: repeated setup keeps one working group", case_repeated_setup),
    ("E: user's cone colour is kept", case_cone_color),
)


def main():
    addon.register()
    results = []
    for label, case in CASES:
        try:
            with tempfile.TemporaryDirectory() as folder:
                case(Path(folder))
            results.append("OK   %s" % label)
        except Exception as error:
            traceback.print_exc()
            results.append("BAD  %s: %s" % (label, error))
    print("\n".join(results), flush=True)
    if any(line.startswith("BAD") for line in results):
        raise SystemExit(1)
    print("TWO SCENES COMPOSITING PASSED")


if __name__ == "__main__":
    main()
