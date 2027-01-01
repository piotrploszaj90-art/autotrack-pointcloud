"""Blender test: export when the disk is full.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_export_full_disk.py

A full disk is imitated with a real file size limit (RLIMIT_FSIZE, SIGXFSZ ignored),
set only while the export operator runs. Every export runs in its own Blender process,
because an exporter that cannot write may take the whole of Blender down. Only what the user can see is checked:
the reports and log lines, the files in the folder and the state of the scene.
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
# How a report may name each format (matched after the folder path is removed).
NAMES = {
    "camera_fbx": r"fbx",
    "camera_abc": r"\babc\b|alembic|\.abc",
    "camera_usd": r"usd",
    "cloud_ply": r"point[ _]cloud",
    "mesh_ply": r"mesh[ _]ply|depth_mesh\.ply",
    "mesh_obj": r"\bobj\b|\.obj",
}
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
    build_scene()
    # The base name of the files comes from the scene name when there is no clip.
    bpy.context.scene.name = "shot"
    libc = ctypes.CDLL(None)
    info = {"before": snapshot(), "result": None, "error": None}
    old_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
    print("@@BEGIN", flush=True)
    libc.fflush(None)
    try:
        if args["limit"] is not None:
            resource.setrlimit(resource.RLIMIT_FSIZE, (args["limit"], old_limit[1]))
        try:
            info["result"] = sorted(bpy.ops.autotrack.export(
                directory=args["folder"] + os.sep, up_axis='Y', **{p: p in args["enabled"] for p in PROPS}))
        except Exception:
            info["error"] = traceback.format_exc()
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, old_limit)
    sys.stdout.flush()
    libc.fflush(None)
    print("@@END", flush=True)
    info["after"] = snapshot()
    Path(args["info"]).write_text(json.dumps(info))


def export(folder, enabled, limit=None):
    """Run the operator in a new Blender. Returns what happened, with everything it printed."""
    state = folder.parent / (folder.name + ".json")
    args = {"folder": str(folder), "enabled": list(enabled), "limit": limit, "info": str(state)}
    # The output goes through a pipe: the size limit would also cut a log file, and a
    # pipe keeps what was printed when Blender crashes.
    proc = subprocess.run(
        [bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__,
         "--", json.dumps(args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    output = proc.stdout.decode("utf-8", "replace")
    output = output.split("@@BEGIN", 1)[-1].split("@@END", 1)[0]
    info = json.loads(state.read_text()) if state.is_file() else {}
    info.update(output=output, code=proc.returncode)
    return info


def reports(output, error, folder):
    """Warning and error reports of the export, without the folder path."""
    text = output + "\n" + (error or "")
    # The C and Python buffers may glue a report to the end of another line.
    found = re.findall(r"(?:Warning|Error): (?!Python: Traceback).*", text)
    return "\n".join(found).replace(str(folder), "<folder>")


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


def check_failed_export(label, folder, prop, run_info, previous=None):
    """Points 1-4 for one format whose write had to fail."""
    path = folder / ("shot" + SUFFIX[prop])
    output, error = run_info["output"], run_info.get("error")
    alive = "after" in run_info
    text = reports(output, error, folder)
    trace = "Python: Traceback" in (error or "")
    check(alive and not trace, "%s 1a no crash and no Python traceback" % label,
          (error or "").strip()[-400:] if alive else
          "Blender died, exit code %s: %s" % (run_info["code"], output.strip()[-300:]))
    check(alive and re.search(NAMES[prop], text, re.I) is not None,
          "%s 1b problem reported with the format name" % label,
          "reports: %r, result: %s" % (text[-400:], run_info.get("result")))
    listed = re.search(r"export: wrote %s\s*$" % re.escape(str(path)), output, re.M) is not None
    check(not listed, "%s 2a not listed as written" % label, "log says 'export: wrote %s'" % path.name)
    if previous is None:
        check(not path.exists(), "%s 2b no cut file under the target name" % label,
              "%s left, %d bytes: %s" % (path.name, path.stat().st_size if path.exists() else 0,
                                         incomplete(prop, path)))
    else:
        now = path.read_bytes() if path.is_file() else None
        check(now == previous, "%s 3 previous good file untouched" % label,
              "gone" if now is None else "%d bytes -> %d bytes" % (len(previous), len(now)))
    allowed = {"shot" + suffix for suffix in SUFFIX.values()}
    extra = sorted(set(os.listdir(folder)) - allowed) if folder.is_dir() else []
    check(not extra, "%s 4a no temporary files" % label, str(extra))
    before, after = run_info.get("before", {}), run_info.get("after", {})
    changed = ["%s: %s -> %s" % (k, before[k], after.get(k)) for k in before if before[k] != after.get(k)]
    check(alive and not changed, "%s 4b scene, selection and visibility as before" % label,
          "; ".join(changed)[:600] if alive else "Blender died")


def run():
    tmp = Path(tempfile.mkdtemp(prefix="at_full_"))
    try:
        control = tmp / "control"
        info = export(control, PROPS)
        print(info["output"])
        sizes, good = {}, True
        for prop in PROPS:
            path = control / ("shot" + SUFFIX[prop])
            why = incomplete(prop, path)
            good &= check(not why, "control %s written and complete" % prop, why)
            sizes[prop] = path.stat().st_size if path.is_file() else 0
        text = reports(info["output"], info.get("error"), control)
        good &= check(info.get("result") == ["FINISHED"] and not info.get("error") and not text,
                      "control export without warnings", info.get("error") or text)
        check("after" in info and info["before"] == info["after"], "control scene as before")
        print("control sizes:", sizes)
        if not good:
            return

        for prop in PROPS:
            limit = sizes[prop] // 2
            for old in (False, True):
                folder = tmp / ("%s_%s" % ("old" if old else "new", PROPS.index(prop)))
                folder.mkdir()
                previous = None
                if old:
                    target = folder / ("shot" + SUFFIX[prop])
                    shutil.copyfile(control / target.name, target)
                    previous = target.read_bytes()
                label = "[%s, %s, limit %d]" % (prop, "over a good file" if old else "empty folder", limit)
                info = export(folder, (prop,), limit)
                print("--- %s\n%s" % (label, info["output"][-1500:]))
                check_failed_export(label, folder, prop, info, previous)

        # Point 5: the limit is between the two largest files, so only the largest one hits it.
        big, second = sorted(PROPS, key=sizes.get, reverse=True)[:2]
        limit = (sizes[big] + sizes[second]) // 2
        label = "[all formats, only %s over limit %d]" % (big, limit)
        folder = tmp / "all"
        folder.mkdir()
        info = export(folder, PROPS, limit)
        print("--- %s\n%s" % (label, info["output"][-2000:]))
        check_failed_export(label, folder, big, info)
        for prop in PROPS:
            if prop != big:
                why = incomplete(prop, folder / ("shot" + SUFFIX[prop]))
                check(not why, "%s 5 %s still written" % (label, prop), why)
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
