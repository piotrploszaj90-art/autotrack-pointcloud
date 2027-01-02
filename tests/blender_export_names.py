"""Blender test: exported files are named after the clip, and one film's export never replaces another's.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_export_names.py
"""

import sys
import tempfile
import unicodedata
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import autotrack_pointcloud as addon  # noqa: E402

SUFFIX = "_camera.fbx"
FORBIDDEN = '\\/:*?"<>|'
failed = 0
exports = 0


def nfc(text):
    return unicodedata.normalize("NFC", text)


def export(clip_name, folder):
    """Export the camera of a film called `clip_name`. Every export moves the camera, so no two files are alike."""
    global exports
    exports += 1
    clip.name = clip_name
    assert clip.name == clip_name, "Blender changed the clip name to %r" % clip.name
    camera.location.x = exports
    camera.keyframe_insert("location", frame=1)
    result = bpy.ops.autotrack.export(directory=folder, camera_fbx=True, camera_abc=False, camera_usd=False,
                                      cloud_ply=False, mesh_ply=False, mesh_obj=False, walls_fbx=False)
    assert result == {'FINISHED'}, "result %s" % result


def contents(folder):
    return {path.name: path.read_bytes() for path in Path(folder).iterdir()}


def two_films(first, second, parts=("", "")):
    def check(folder):
        export(first, folder)
        before = contents(folder)
        export(second, folder)
        after = contents(folder)
        problems = []
        if len(before) != 1 or len(after) != 2:
            problems.append("two films, files: %s" % sorted(after))
        if any(after.get(name) != data for name, data in before.items()):
            problems.append("the second export replaced the first file: %s" % sorted(before))
        for part in parts:
            if not any(nfc(part) in nfc(name) for name in after):
                problems.append("no file name contains %r: %s" % (part, sorted(after)))
        return problems
    return check


def exact_name(clip_name, expected):
    def check(folder):
        export(clip_name, folder)
        names = [nfc(name) for name in contents(folder)]
        return [] if names == [expected] else ["expected %s, got %s" % (expected, names)]
    return check


def again(clip_name):
    def check(folder):
        export(clip_name, folder)
        before = contents(folder)
        export(clip_name, folder)
        after = contents(folder)
        if len(before) != 1 or sorted(after) != sorted(before):
            return ["the same film twice, files: %s, then %s" % (sorted(before), sorted(after))]
        return ["the file was not replaced"] if after == before else []
    return check


def safe_name(clip_name):
    def check(folder):
        export(clip_name, folder)
        names = sorted(contents(folder))
        if len(names) != 1 or not names[0].endswith(SUFFIX):
            return ["files %s" % names]
        problems = []
        bad = sorted(set(names[0]) & set(FORBIDDEN))
        if bad:
            problems.append("forbidden characters %s in %r" % (bad, names[0]))
        size = len(names[0].encode("utf-8"))
        if size > 200:
            problems.append("the name has %d UTF-8 bytes" % size)
        return problems
    return check


LONG = "a_very_long_film_name_from_the_same_holiday_trip_"  # 49 characters, shared by both
CASES = [
    ("A cyrillic names", two_films("ролик.mp4", "сцена.mp4", ("ролик", "сцена"))),
    ("B chinese names", two_films("客厅.mp4", "厨房.mp4", ("客厅", "厨房"))),
    ("C long latin names", two_films(LONG + "first.mp4", LONG + "second.mp4")),
    ("D phone name with a space", exact_name("IMG 1234.mp4", "IMG_1234" + SUFFIX)),
    ("D long phone name", exact_name("VID_20200102_030405678.mp4", "VID_20200102_030405678" + SUFFIX)),
    ("E short name again", again("IMG 1234.mp4")),
    ("E long name again", again(LONG + "first.mp4")),
    ("F forbidden characters", safe_name('a/b:c*d?"e<f>|g.mp4')),
    ("F 80 chinese characters", safe_name("影" * 80 + ".mp4")),
]

bpy.ops.wm.read_factory_settings(use_empty=True)
addon.register()
scene = bpy.context.scene
scene.frame_end = 2
camera = bpy.data.objects.new("solved", bpy.data.cameras.new("solved"))
scene.collection.objects.link(camera)
scene.autotrack_pc.camera_object = camera

with tempfile.TemporaryDirectory(prefix="export_names_") as root:
    # Any picture makes a clip; each case renames it like a film file.
    picture = bpy.data.images.new("frame", 8, 8)
    picture.filepath_raw = str(Path(root) / "frame.png")
    picture.file_format = 'PNG'
    picture.save()
    clip = bpy.data.movieclips.load(picture.filepath_raw)
    scene.autotrack_pc.clip = clip
    for number, (label, check) in enumerate(CASES):
        folder = Path(root) / str(number)
        folder.mkdir()
        try:
            problems = check(str(folder))
        except Exception as ex:
            problems = ["%s: %s" % (type(ex).__name__, str(ex).strip())]
        failed += bool(problems)
        print("%s %s%s" % ("BAD" if problems else "OK ", label, "".join("\n     " + p for p in problems)), flush=True)

addon.unregister()
if failed:
    print("EXPORT NAMES FAILED: %d of %d cases" % (failed, len(CASES)), flush=True)
    sys.exit(1)
print("EXPORT NAMES PASSED")
