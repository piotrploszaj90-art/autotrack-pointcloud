"""Blender test for the "Zrób wszystko" (mode ALL) track_solve button.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_all_in_one.py
"""

import math
import os
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import autotrack_pointcloud as addon  # noqa: E402
from autotrack_pointcloud import colmap_engine, depth, operators, utils, wall_objects  # noqa: E402
from autotrack_pointcloud.utils import RunState  # noqa: E402


def _normalize(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _grid(origin, u, v, size_u, size_v, nu, nv):
    origin = np.asarray(origin, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    a = np.linspace(0.0, size_u, nu)
    b = np.linspace(0.0, size_v, nv)
    aa, bb = np.meshgrid(a, b, indexing="ij")
    pts = (
        origin[None, :]
        + aa.reshape(-1, 1) * u[None, :]
        + bb.reshape(-1, 1) * v[None, :]
    )
    faces = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            k = i * nv + j
            faces.append((k, k + nv, k + nv + 1, k + 1))
    return pts, faces


def _make_room(scene):
    surfaces = [
        ([0, 0, 0], [1, 0, 0], [0, 1, 0], 4.0, 5.0, 71, 71),
        ([0, 0, 0], [0, 1, 0], [0, 0, 1], 5.0, 2.5, 71, 71),
        ([4, 0, 0], [0, 0, 1], [0, 1, 0], 2.5, 5.0, 71, 71),
        ([0, 0, 0], [0, 0, 1], [1, 0, 0], 2.5, 4.0, 71, 71),
        ([0, 5, 0], [1, 0, 0], [0, 0, 1], 4.0, 2.5, 71, 71),
    ]
    all_pts = []
    all_faces = []
    offset = 0
    for origin, u, v, su, sv, nu, nv in surfaces:
        pts, faces = _grid(origin, u, v, su, sv, nu, nv)
        all_pts.append(pts)
        all_faces.extend(tuple(idx + offset for idx in face) for face in faces)
        offset += pts.shape[0]
    verts = np.concatenate(all_pts, axis=0)
    mesh = bpy.data.meshes.new("Pokoj")
    mesh.from_pydata([tuple(float(c) for c in p) for p in verts], [], all_faces)
    mesh.update()
    ob = bpy.data.objects.new("Pokoj", mesh)
    scene.collection.objects.link(ob)
    ob.location = (1.5, -2.0, 0.0)
    ob.rotation_euler = (0.0, 0.0, math.radians(30.0))
    ob.scale = (2.0, 2.0, 2.0)
    bpy.context.view_layer.update()
    return ob


def _is_tracked(ob):
    tag = ob.get("autotrack_surface")
    return isinstance(tag, str) and tag == ob.name


def _tracked(scene):
    return [o for o in scene.objects if _is_tracked(o)]


def run():
    scene = bpy.context.scene
    for ob in list(scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)

    addon.register()
    settings = scene.autotrack_pc

    # A real clip datablock so _begin accepts the clip (file content is never read).
    handle = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    handle.write(b"\x00" * 1024)
    handle.close()
    clip_path = handle.name
    clip = bpy.data.movieclips.load(clip_path)
    settings.clip = clip

    room_ob = _make_room(scene)

    records = {"pipeline": [], "colmap": [], "depth": []}
    summaries = []
    logs = []
    depth_ready = {"value": True}
    original_ready = depth.ready
    original_pipeline = operators.Pipeline
    original_colmap = colmap_engine.ColmapPipeline
    original_depth_pipeline = depth.DepthPipeline
    original_find_surfaces = wall_objects.walls.find_surfaces
    original_log = utils.log
    original_report_result = operators.AUTOTRACK_OT_track_solve._report_result

    class FakePipeline:
        fail = False

        def __init__(self, scene, clip, settings, ctx, mode="FULL"):
            self.scene = scene
            self.settings = settings
            self.mode = mode
            self.summary = ""
            self.succeeded = False
            records["pipeline"].append(mode)

        def run(self):
            if FakePipeline.fail:
                raise operators.PipelineError("testowy błąd śledzenia")
            self.settings.result_valid = True
            self.summary = "Fałszywe śledzenie"
            self.succeeded = True
            yield True

    class FakeColmapPipeline:
        def __init__(self, scene, clip, settings, ctx, mode="FULL"):
            self.scene = scene
            self.settings = settings
            self.mode = mode
            self.summary = ""
            self.succeeded = False
            records["colmap"].append(mode)

        def run(self):
            self.settings.result_valid = True
            self.summary = "Fałszywe śledzenie COLMAP"
            self.succeeded = True
            yield True

    class FakeDepthPipeline:
        fail = False

        def __init__(self, scene, clip, settings):
            self.scene = scene
            self.settings = settings
            self.summary = ""
            self.succeeded = False

        def run(self):
            records["depth"].append(True)
            if FakeDepthPipeline.fail:
                raise operators.PipelineError("testowy błąd głębi")
            self.settings.depth_object = room_ob
            self.summary = "Fałszywa głębia"
            self.succeeded = True
            yield True

    operators.Pipeline = FakePipeline
    colmap_engine.ColmapPipeline = FakeColmapPipeline
    depth.DepthPipeline = FakeDepthPipeline
    depth.ready = lambda _settings: depth_ready["value"]

    def wrapped_report(self, context):
        summaries.append(self._summary)
        return original_report_result(self, context)

    try:
        operators.AUTOTRACK_OT_track_solve._report_result = wrapped_report
    except Exception:
        # The summary check is best effort; behaviour is checked regardless.
        pass

    def capture_log(*args):
        logs.append(" ".join(str(a) for a in args))
        return original_log(*args)

    utils.log = capture_log

    def reset():
        wall_objects.create_objects(scene, [])
        settings.depth_object = None
        settings.result_valid = False
        settings.depth_auto = True
        settings.engine = "BLENDER"
        records["pipeline"].clear()
        records["colmap"].clear()
        records["depth"].clear()
        summaries.clear()
        logs.clear()
        FakePipeline.fail = False
        FakeDepthPipeline.fail = False
        depth_ready["value"] = True
        wall_objects.walls.find_surfaces = original_find_surfaces
        RunState.running = False
        bpy.context.view_layer.update()

    def run_op(mode):
        return bpy.ops.autotrack.track_solve(mode=mode)

    def check_surfaces(label):
        found = _tracked(scene)
        names = sorted(o.name for o in found)
        if len(found) != 5:
            raise AssertionError(f"{label}: expected 5 surface objects, got {names}")
        if not any(o.name == "Podloga" for o in found):
            raise AssertionError(f"{label}: no Podloga in {names}")
        walls = [o for o in found if o.name.startswith("Sciana_")]
        if len(walls) != 4:
            raise AssertionError(f"{label}: expected 4 walls, got {names}")
        if RunState.running:
            raise AssertionError(f"{label}: RunState.running left True")
        if any(mesh.users == 0 for mesh in bpy.data.meshes):
            raise AssertionError(f"{label}: orphan meshes left")

    # 1. ALL with depth_auto=True: floor + 4 walls, pipeline mode FULL, depth built.
    reset()
    result = run_op("ALL")
    if result != {"FINISHED"}:
        raise AssertionError(f"ALL should finish, got {result}")
    if records["pipeline"] != ["FULL"]:
        raise AssertionError(f"ALL should pass mode FULL to Pipeline, got {records['pipeline']}")
    if records["depth"] != [True]:
        raise AssertionError("ALL should build the depth mesh")
    if settings.depth_object is not room_ob:
        raise AssertionError("fake depth did not set depth_object")
    check_surfaces("ALL")
    if summaries and "Znaleziono: podłoga, 4 ściany" not in summaries[-1]:
        raise AssertionError(f"ALL summary missing walls message: {summaries}")

    # 2. ALL with depth_auto=False still builds depth and walls.
    reset()
    settings.depth_auto = False
    result = run_op("ALL")
    if result != {"FINISHED"}:
        raise AssertionError(f"ALL depth_auto=False should finish, got {result}")
    if records["depth"] != [True]:
        raise AssertionError("ALL depth_auto=False should still build the depth mesh")
    check_surfaces("ALL depth_auto=False")

    # 3. FULL does not create walls (even when it builds the depth mesh).
    reset()
    settings.depth_auto = True
    result = run_op("FULL")
    if result != {"FINISHED"}:
        raise AssertionError(f"FULL should finish, got {result}")
    if records["pipeline"] != ["FULL"]:
        raise AssertionError(f"FULL pipeline mode wrong: {records['pipeline']}")
    if records["depth"] != [True]:
        raise AssertionError("FULL with depth_auto=True should build the depth mesh")
    if _tracked(scene):
        raise AssertionError(f"FULL must not create walls: {[o.name for o in _tracked(scene)]}")
    if RunState.running:
        raise AssertionError("FULL: RunState.running left True")

    # 4. ALL without the depth model: FINISHED, no walls, no depth run.
    reset()
    depth_ready["value"] = False
    result = run_op("ALL")
    if result != {"FINISHED"}:
        raise AssertionError(f"ALL without model should finish, got {result}")
    if records["depth"]:
        raise AssertionError("depth pipeline must not run without the model")
    if _tracked(scene):
        raise AssertionError("ALL without model must not create walls")
    if summaries and "Ściany wymagają modelu głębi: kliknij Install Depth Model" not in summaries[-1]:
        raise AssertionError(f"ALL without model summary wrong: {summaries}")

    # 5. Exception inside find_surfaces: FINISHED, depth mesh stays, log message.
    reset()
    def broken_surfaces(*_args, **_kwargs):
        raise RuntimeError("celowy błąd szukania ścian")
    wall_objects.walls.find_surfaces = broken_surfaces
    result = run_op("ALL")
    if result != {"FINISHED"}:
        raise AssertionError(f"ALL with broken walls should still finish, got {result}")
    if settings.depth_object is not room_ob or scene.objects.get("Pokoj") is not room_ob:
        raise AssertionError("depth mesh lost after wall detection failure")
    if len(room_ob.data.vertices) < 25000:
        raise AssertionError("depth mesh geometry changed after wall detection failure")
    if _tracked(scene):
        raise AssertionError("walls created despite find_surfaces failure")
    if not any("Ściany nie powstały" in line for line in logs):
        raise AssertionError(f"failure not logged through utils.log: {logs}")
    if summaries and "Ściany nie powstały:" not in summaries[-1]:
        raise AssertionError(f"summary missing wall failure: {summaries}")
    if RunState.running:
        raise AssertionError("broken walls: RunState.running left True")

    # 6. Tracking error (PipelineError): CANCELLED and RunState.running back to False.
    # bpy.ops turns the operator's ERROR report into a RuntimeError in Python.
    reset()
    FakePipeline.fail = True
    try:
        result = run_op("ALL")
    except RuntimeError as ex:
        result = {"CANCELLED"}
        if "testowy błąd śledzenia" not in str(ex):
            raise AssertionError(f"unexpected tracking error message: {ex}")
    if result != {"CANCELLED"}:
        raise AssertionError(f"tracking error should cancel, got {result}")
    if RunState.running:
        raise AssertionError("RunState.running stayed True after PipelineError")
    if records["depth"]:
        raise AssertionError("depth must not run after tracking error")
    if _tracked(scene):
        raise AssertionError("walls created after tracking error")

    # 7. ALL with COLMAP engine uses ColmapPipeline with mode FULL.
    reset()
    settings.engine = "COLMAP"
    result = run_op("ALL")
    if result != {"FINISHED"}:
        raise AssertionError(f"ALL COLMAP should finish, got {result}")
    if records["colmap"] != ["FULL"] or records["pipeline"]:
        raise AssertionError(f"ALL COLMAP pipeline modes wrong: {records}")
    check_surfaces("ALL COLMAP")

    # 8. detect_in_scene messages and untouched walls when nothing found.
    reset()
    created, message = wall_objects.detect_in_scene(scene)
    if created != [] or "Siatka głębi" not in message:
        raise AssertionError(f"missing depth message wrong: {created}, {message}")
    settings.depth_object = room_ob
    bpy.context.view_layer.update()
    created, message = wall_objects.detect_in_scene(scene)
    if len(created) != 5 or message != "Znaleziono: podłoga, 4 ściany":
        raise AssertionError(f"detect_in_scene result wrong: {len(created)}, {message}")

    print("ALL_IN_ONE PASSED")
    return clip_path


_clip_path = None
try:
    _clip_path = run()
except Exception:
    traceback.print_exc()
    sys.exit(1)
finally:
    if _clip_path:
        try:
            os.remove(_clip_path)
        except OSError:
            pass
