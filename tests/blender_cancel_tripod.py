"""Blender test: a run stopped during the automatic tripod attempt must not leave the clip on the tripod solver.

The camera moves, so the tripod solver is only tried, never kept. The operator is driven step by step with its own
modal() code; Esc and a program error arrive while the tripod attempt is under way.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_cancel_tripod.py
"""

import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy

sys.dont_write_bytecode = True
# The footage of the engine test. Importing that file would run it, so only its helpers are executed.
ENGINE = Path(__file__).resolve().with_name("blender_engine_full.py")
base = {"__file__": str(ENGINE)}
exec(compile(ENGINE.read_text().split("\ndef _run_operator")[0], str(ENGINE), "exec"), base)
addon = base["addon"]

from autotrack_pointcloud.operators import AUTOTRACK_OT_track_solve as Operator  # noqa: E402
from autotrack_pointcloud.utils import RunState  # noqa: E402

# Blender does not let a script create a modal operator: a plain class with the same methods.
Driver = type("Driver", (), {k: v for k, v in vars(Operator).items() if not k.startswith(("__", "bl_", "rna_"))})
Driver.report = lambda self, kind, text: print("report", kind, text, flush=True)


def start(mode, clip):
    """Start a run and stop it at the first pause inside the tripod attempt."""
    op = Driver()
    op.mode = mode
    error = op._begin(bpy.context)
    assert error is None, "%s did not start: %s" % (mode, error)
    ts = clip.tracking.settings
    with op._override():
        for _ in op._gen:
            if ts.use_tripod_solver:
                return op
    raise AssertionError("%s finished without trying the tripod solver" % mode)


def check(name, clip, before, failures):
    ts = clip.tracking.settings
    rec = clip.tracking.objects.active.reconstruction
    print("%s: use_tripod_solver=%s, running=%s, rec.is_valid=%s" % (
        name, ts.use_tripod_solver, RunState.running, rec.is_valid), flush=True)
    if RunState.running:
        failures.append("%s: RunState.running is still True" % name)
    if ts.use_tripod_solver != before:
        failures.append("%s: use_tripod_solver is %s, was %s before the run" % (name, ts.use_tripod_solver, before))
        # The consequence for the user, who still has the result of an earlier good run
        # (its two settings are set by hand: this test does not go through the end of FULL).
        s = bpy.context.scene.autotrack_pc
        s.result_valid, s.solved_clip = True, clip
        if rec.is_valid and bpy.ops.autotrack.track_solve.poll():
            try:
                bpy.ops.autotrack.track_solve(mode='DENSIFY')
            except RuntimeError as ex:
                print("%s: DENSIFY then says: %s" % (name, str(ex).strip()), flush=True)
        ts.use_tripod_solver = before  # the next case starts clean


def run(folder):
    addon.register()
    s = bpy.context.scene.autotrack_pc
    clip = bpy.data.movieclips.load(base["_make_footage"](folder))
    s.clip = clip
    s.engine = 'BLENDER'
    s.depth_auto = False
    assert s.auto_tripod and not s.tripod
    before = clip.tracking.settings.use_tripod_solver
    failures = []

    op = start('FULL', clip)
    op.modal(bpy.context, SimpleNamespace(type='ESC', value='PRESS'))
    check("Esc", clip, before, failures)

    op = start('SOLVE', clip)

    def broken():
        raise ZeroDivisionError("injected program error")

    op._pipe._solve_once = broken
    try:
        for _ in range(100):
            op.modal(bpy.context, SimpleNamespace(type='TIMER', value='NOTHING'))
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("the injected error was never raised")
    check("program error", clip, before, failures)
    assert not failures, "\n".join(failures)


try:
    with tempfile.TemporaryDirectory(prefix="autotrack_cancel_") as tmp:
        run(tmp)
    print("OK: a stopped run leaves the tripod setting as it was")
except Exception:
    traceback.print_exc()
    sys.exit(1)
