"""Blender test: export into a folder that may not be written to.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_export_no_permission.py

The folder gets mode 0500 for the export. Every export runs in its own Blender process,
so the reports can be read from its output. Only what the user can see is checked:
the reports, the files in the folder and the state of the scene. Do not run as root.
"""

import ctypes
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import scene_setup  # noqa: E402

PROPS = ("camera_fbx", "camera_abc", "camera_usd", "cloud_ply", "mesh_ply", "mesh_obj")
SUFFIX = dict(zip(PROPS, ("_camera.fbx", "_camera.abc", "_camera.usda", "_point_cloud.ply",
                          "_depth_mesh.ply", "_depth_mesh.obj")))
CLOUD_POINTS = 6000
GRID = 70  # depth mesh of GRID x GRID vertices
FRAMES = 120

FAILURES = []


def check(ok, label, detail=""):
    print("%s  %s%s" % ("PASS" if ok else "FAIL", label, "" if ok or not detail else "  -- " + detail), flush=True)
    if not ok:
        FAILURES.append(label)
    return ok


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon.register()
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, FRAMES
    s = scene.autotrack_pc

    camera = bpy.data.objects.new("Kamera", bpy.data.cameras.new("Kamera"))
    scene.collection.objects.link(camera)
    for frame in range(1, FRAMES + 1):
        camera.location = (frame * 0.05, np.sin(frame * 0.1), 1.6)
        camera.rotation_euler = (1.5, 0.0, frame * 0.01)
        camera.keyframe_insert("location", frame=frame)
        camera.keyframe_insert("rotation_euler", frame=frame)
    scene.camera = camera
    s.camera_object = camera

    rng = np.random.default_rng(1)
    cloud_mesh = scene_setup.make_cloud_mesh(
        rng.uniform(-3, 3, (CLOUD_POINTS, 3)).astype(np.float32), rng.uniform(0, 1, CLOUD_POINTS).astype(np.float32),
        rng.uniform(0, 1, (CLOUD_POINTS, 3)).astype(np.float32))
    cloud = bpy.data.objects.new("Chmura", cloud_mesh)
    scene.collection.objects.link(cloud)
    s.cloud_object = cloud

    verts = [(i * 0.05, j * 0.05, float(np.sin(i * 0.2) * np.cos(j * 0.2))) for i in range(GRID) for j in range(GRID)]
    faces = [(i * GRID + j, (i + 1) * GRID + j, (i + 1) * GRID + j + 1, i * GRID + j + 1)
             for i in range(GRID - 1) for j in range(GRID - 1)]
    mesh = bpy.data.meshes.new("Glebia")
    mesh.from_pydata(verts, [], faces)
    colors = mesh.color_attributes.new("Color", 'FLOAT_COLOR', 'POINT')
    colors.data.foreach_set("color", rng.uniform(0, 1, len(verts) * 4).astype(np.float32))
    depth = bpy.data.objects.new("Glebia", mesh)
    scene.collection.objects.link(depth)
    s.depth_object = depth

    # A state the export has to give back: hidden mesh, only the camera selected.
    bpy.context.view_layer.update()
    depth.hide_set(True)
    for ob in bpy.context.view_layer.objects:
        ob.select_set(False)
    camera.select_set(True)
    bpy.context.view_layer.objects.active = camera
    scene.frame_set(7)


def snapshot():
    scene, layer = bpy.context.scene, bpy.context.view_layer
    return {
        "objects": sorted(o.name for o in bpy.data.objects),
        "collections": sorted(c.name for c in bpy.data.collections),
        "meshes": sorted(m.name for m in bpy.data.meshes),
        "cameras": sorted(c.name for c in bpy.data.cameras),
        "actions": sorted(a.name for a in bpy.data.actions),
        "state": sorted((o.name, o.select_get(), o.hide_get(), o.hide_viewport, o.hide_render, o.hide_select,
                         tuple(sorted(c.name for c in o.users_collection))) for o in layer.objects),
        "active": layer.objects.active.name if layer.objects.active else None,
        "scene camera": scene.camera.name if scene.camera else None,
        "frame": scene.frame_current,
    }


def child(args):
    """In the child process: build the scene, run the export once, save what happened."""
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    info = {"result": None, "error": None}
    # An ERROR report makes bpy.ops raise, so the operator's own answer is noted here.
    operator = addon.export.AUTOTRACK_OT_export
    execute = operator.execute

    def noted(self, context):
        result = execute(self, context)
        info["result"] = sorted(result)
        return result

    operator.execute = noted
    build_scene()
    # The base name of the files comes from the scene name when there is no clip.
    bpy.context.scene.name = "shot"
    if args["language"]:
        view = bpy.context.preferences.view
        view.language = args["language"]
        view.use_translate_interface = view.use_translate_tooltips = True
    libc = ctypes.CDLL(None)
    info["before"] = snapshot()
    old_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
    print("@@BEGIN", flush=True)
    libc.fflush(None)
    try:
        if args["limit"] is not None:
            resource.setrlimit(resource.RLIMIT_FSIZE, (args["limit"], old_limit[1]))
        try:
            bpy.ops.autotrack.export(directory=args["folder"] + os.sep, up_axis='Y',
                                     **{p: p in args["enabled"] for p in PROPS})
        except Exception as ex:
            info["error"] = str(ex)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, old_limit)
    sys.stdout.flush()
    libc.fflush(None)
    print("@@END", flush=True)
    info["after"] = snapshot()
    Path(args["info"]).write_text(json.dumps(info))


def export(folder, enabled, limit=None, language=None):
    """Run the operator in a new Blender. Returns what happened and the reports it made."""
    state = folder.parent / (folder.name + ".json")
    args = {"folder": str(folder), "enabled": list(enabled), "limit": limit, "language": language,
            "info": str(state)}
    proc = subprocess.run(
        [bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__,
         "--", json.dumps(args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    output = proc.stdout.decode("utf-8", "replace")
    part = output.split("@@BEGIN", 1)[-1].split("@@END", 1)[0]
    info = json.loads(state.read_text()) if state.is_file() else {}
    # An ERROR may be both printed and raised: count each place alone and keep the fuller one.
    # Blender translates the report type too.
    pattern = r"(?:Warning|Error|Ostrzeżenie|Błąd): (?!Python: Traceback).*"
    printed = re.findall(pattern, part)
    raised = re.findall(pattern, info.get("error") or "")
    info["reports"] = max(printed, raised, key=len)
    info["text"] = "\n".join(info["reports"])
    if "after" not in info:
        info["text"] += "\nBlender died, exit code %s: %s" % (proc.returncode, output[-600:])
    print("--- %s%s\n%s" % (folder.name, " " + language if language else "", info["text"]))
    return info


def ply_complete(data, vertices, face_bytes):
    end = data.find(b"end_header\n")
    if end < 0:
        return "no PLY header"
    sizes = {"float": 4, "uchar": 1, "double": 8, "int": 4, "uint": 4}
    element, count, stride, faces = None, 0, 0, 0
    for line in data[:end].decode("ascii").splitlines():
        part = line.split()
        if part[0] == "element":
            element = part[1]
            if element == "vertex":
                count = int(part[2])
            elif element == "face":
                faces = int(part[2])
        elif part[0] == "property" and element == "vertex":
            stride += sizes[part[1]]
    expected = end + len(b"end_header\n") + count * stride + faces * face_bytes
    if count != vertices:
        return "%d vertices in the header, expected %d" % (count, vertices)
    if len(data) != expected:
        return "%d bytes, the header needs %d" % (len(data), expected)
    return ""


def incomplete(prop, path):
    """Why the file is not a complete export, "" when it is."""
    if not path.is_file():
        return "missing"
    data = path.read_bytes()
    if prop == "cloud_ply":
        return ply_complete(data, CLOUD_POINTS, 0)
    if prop == "mesh_ply":
        return ply_complete(data, GRID * GRID, 1 + 4 * 4)
    if prop == "mesh_obj":
        lines = data.split(b"\n")
        v = sum(ln.startswith(b"v ") for ln in lines)
        f = sum(ln.startswith(b"f ") for ln in lines)
        ok = v == GRID * GRID and f == (GRID - 1) ** 2 and data.endswith(b"\n")
        return "" if ok else "%d vertices, %d faces" % (v, f)
    if prop == "camera_fbx":
        footer = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
        return "" if data.endswith(footer) else "no FBX footer (%d bytes)" % len(data)
    if prop == "camera_abc":
        # Ogawa marks a finished archive with 0xff after the magic.
        return "" if data[:6] == b"Ogawa\xff" else "Ogawa archive not closed (%d bytes)" % len(data)
    text = data.decode("utf-8", "replace").rstrip()
    ok = text.startswith("#usda") and text.endswith("}") and text.count("{") == text.count("}")
    return "" if ok else "USD text cut off (%d bytes)" % len(data)


def export_locked(folder, language=None):
    folder.mkdir()
    folder.chmod(0o500)
    try:
        info = export(folder, PROPS, language=language)
        info["files"] = sorted(os.listdir(folder))
    finally:
        folder.chmod(0o700)
    return info


def run():
    tmp = Path(tempfile.mkdtemp(prefix="at_perm_"))
    try:
        folder = tmp / "locked"
        info = export_locked(folder)
        text, said = info["text"], info["text"].lower()
        detail = repr(text[:400])
        check("cannot write" in said, "1a says it cannot write", detail)
        check("another folder" in said, "1b advises another folder", detail)
        check(text and "disk may be full" not in said, "1c does not blame a full disk", detail)
        check(text and "Errno" not in text, "1d no Errno", detail)
        # The temporary file's path also contains the folder, so that one does not count.
        named = re.search(re.escape(str(folder)) + r"(?!/?\.export_|\w)", text)
        check(named is not None, "1e names the folder", detail)
        check(len(info["reports"]) == 1 and said.count("cannot write") == 1, "2a the message appears once",
              "%d reports: %s" % (len(info["reports"]), detail))
        check(info.get("result") == ["CANCELLED"], "2b operator returns CANCELLED", "result: %s" % info.get("result"))
        check(info["files"] == [], "2c nothing is created", str(info["files"]))
        check("after" in info and info["before"] == info["after"], "3 scene, collections and selection as before",
              "%s -> %s" % (info.get("before"), info.get("after")))

        info = export_locked(tmp / "locked_pl", "pl_PL")
        said = info["text"].lower()
        check(re.search(r"nie (można|da się|udało się)[^\n]*zapis", said) is not None and "inny folder" in said
              and "cannot write" not in said and "another folder" not in said and "errno" not in said
              and "dysk może być pełny" not in said, "4 the message is in Polish", repr(info["text"][:400]))

        control = tmp / "control"
        info = export(control, PROPS)
        for prop in PROPS:
            why = incomplete(prop, control / ("shot" + SUFFIX[prop]))
            check(not why, "5a ordinary folder: %s written and complete" % prop, why)
        check(info.get("result") == ["FINISHED"] and not info["reports"], "5b ordinary folder: no warnings",
              "result: %s, %s" % (info.get("result"), info["text"][:400]))

        cloud = control / ("shot" + SUFFIX["cloud_ply"])
        limit = cloud.stat().st_size // 2 if cloud.is_file() else 50000
        info = export(tmp / "full", ("cloud_ply",), limit=limit)
        check("disk may be full" in info["text"] and "cannot write" not in info["text"].lower(),
              "5c full disk still says the disk may be full", repr(info["text"][:400]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if "--" in sys.argv:
    child(json.loads(sys.argv[sys.argv.index("--") + 1]))
    sys.exit(0)

run()
print("\n%d checks failed" % len(FAILURES))
for name in FAILURES:
    print("  FAIL", name)
if FAILURES:
    sys.exit(1)
