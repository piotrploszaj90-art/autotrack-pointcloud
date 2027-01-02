# SPDX-License-Identifier: GPL-3.0-or-later
"""Readable message on disk space/file errors (no Blender/COLMAP)."""

import contextlib
import errno
import importlib.util
import sys
import types
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
PKG = "_at_blad_dysku_test_pkg"

BRAK_MIEJSCA = ("Out of disk space. Free up space or select a different working folder and try again")


def _load_operators():
    """Load operators.py with mocks for bpy and addon modules, without affecting other tests."""
    bpy = types.ModuleType("bpy")
    bpy.types = types.SimpleNamespace(Operator=type("Operator", (), {}))
    bpy.props = types.ModuleType("bpy.props")
    bpy.props.EnumProperty = lambda **kw: None
    bpy.props.BoolProperty = lambda **kw: None
    mathutils = types.ModuleType("mathutils")
    mathutils.Vector = type("Vector", (), {})
    mathutils.Matrix = type("Matrix", (), {})

    class PipelineError(Exception):
        pass

    class RunState:
        running = False
        progress = 0.0
        message = ""
        abort = None

    utils = types.ModuleType(PKG + ".utils")
    utils.PipelineError = PipelineError
    utils.RunState = RunState
    utils.log = lambda *a: None
    utils.redraw_all = lambda *a: None
    utils.get_clip = lambda c: None
    depth = types.ModuleType(PKG + ".depth")
    depth.DepthPipeline = None
    depth.DepthSetup = None
    overlay = types.ModuleType(PKG + ".overlay")
    overlay.invalidate = lambda: None
    pipeline = types.ModuleType(PKG + ".pipeline")
    pipeline.Pipeline = type("Pipeline", (), {})
    pipeline.PipelineError = PipelineError

    stubs = {
        "bpy": bpy,
        "bpy.props": bpy.props,
        "mathutils": mathutils,
        PKG: types.ModuleType(PKG),
        PKG + ".colmap_engine": types.ModuleType(PKG + ".colmap_engine"),
        PKG + ".depth": depth,
        PKG + ".overlay": overlay,
        PKG + ".scene_setup": types.ModuleType(PKG + ".scene_setup"),
        PKG + ".utils": utils,
        PKG + ".wall_objects": types.ModuleType(PKG + ".wall_objects"),
        PKG + ".pipeline": pipeline,
    }
    stubs[PKG].__path__ = [str(SRC / "autotrack_pointcloud")]

    sentinel = object()
    saved = {k: sys.modules.get(k, sentinel) for k in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location(
            PKG + ".operators", SRC / "autotrack_pointcloud" / "operators.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        for key, value in saved.items():
            if value is sentinel:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    return mod


operators = _load_operators()


def _raise_oserror(err):
    def fake_gen():
        raise err
        yield
    return fake_gen()


class BladDyskuTest(unittest.TestCase):
    def _op(self, cls, error, cleanup_name, begin=None):
        """Operator with cleaning and reporting mocks."""
        op = object.__new__(cls)
        cleaned = []
        reports = []
        setattr(op, cleanup_name, lambda ctx: cleaned.append(cleanup_name))
        op.report = lambda level, msg: reports.append((level, msg))
        op._gen = _raise_oserror(error)
        op._override = lambda: contextlib.nullcontext()
        op._begin = begin or (lambda ctx: None)
        op._make = lambda ctx: None
        op._pipe = types.SimpleNamespace(progress=0.0, message="", summary="")
        op._job = types.SimpleNamespace(progress=0.0, message="", summary="")
        op._timer = None
        return op, cleaned, reports

    def test_tekst_braku_miejsca(self):
        self.assertEqual(operators._blad_dysku(OSError(errno.ENOSPC, "No space left on device")),
                         BRAK_MIEJSCA)

    def test_tekst_innego_bledu_pliku(self):
        msg = operators._blad_dysku(OSError(errno.EACCES, "Permission denied"))
        self.assertEqual(msg, "Failed to write or read file (Permission denied). Check that the disk is connected and the folder allows writing, then try again")

    def test_modal_sledzenia_sprzata_i_raportuje(self):
        for err, expected in [
            (OSError(errno.ENOSPC, "No space left on device"), BRAK_MIEJSCA),
            (OSError(errno.EACCES, "Permission denied"),
             "Failed to write or read file (Permission denied). Check that the disk is connected and the folder allows writing, then try again"),
        ]:
            with self.subTest(errno=err.errno):
                op, cleaned, reports = self._op(
                    operators.AUTOTRACK_OT_track_solve, err, "_end")
                result = op.modal(None, types.SimpleNamespace(type='TIMER', value='PRESS'))
                self.assertEqual(result, {'FINISHED'})
                self.assertEqual(cleaned, ["_end"])
                self.assertEqual(reports, [({'ERROR'}, expected)])

    def test_execute_sledzenia_sprzata_i_raportuje(self):
        for err, expected in [
            (OSError(errno.ENOSPC, "No space left on device"), BRAK_MIEJSCA),
            (OSError(errno.EACCES, "Permission denied"),
             "Failed to write or read file (Permission denied). Check that the disk is connected and the folder allows writing, then try again"),
        ]:
            with self.subTest(errno=err.errno):
                op, cleaned, reports = self._op(
                    operators.AUTOTRACK_OT_track_solve, err, "_end")
                result = op.execute(None)
                self.assertEqual(result, {'CANCELLED'})
                self.assertEqual(cleaned, ["_end"])
                self.assertEqual(reports, [({'ERROR'}, expected)])

    def test_modal_instalacji_glebii_sprzata_i_raportuje(self):
        op, cleaned, reports = self._op(
            operators.AUTOTRACK_OT_depth_setup, OSError(errno.ENOSPC, "No space left on device"), "_finish")
        result = op.modal(None, types.SimpleNamespace(type='TIMER', value='PRESS'))
        self.assertEqual(result, {'FINISHED'})
        self.assertEqual(cleaned, ["_finish"])
        self.assertEqual(reports, [({'ERROR'}, BRAK_MIEJSCA)])

    def test_execute_instalacji_glebii_sprzata_i_raportuje(self):
        op, cleaned, reports = self._op(
            operators.AUTOTRACK_OT_depth_setup, OSError(errno.EACCES, "Permission denied"), "_finish")
        result = op.execute(None)
        self.assertEqual(result, {'CANCELLED'})
        self.assertEqual(cleaned, ["_finish"])
        self.assertEqual(reports, [({'ERROR'}, "Failed to write or read file (Permission denied). Check that the disk is connected and the folder allows writing, then try again")])

    def test_blad_siatki_glebii_nie_niszczy_dopasowania(self):
        class Fake:
            mode = 'FULL'
            _depth_built = False
            _summary = ""
            _depth_ready = True
            _pipe = types.SimpleNamespace(run=lambda: iter(()), summary="dopasowanie")

            def _copy_from_device(self, clip):
                if False:
                    yield

        class FailingDepth:
            def __init__(self, *args):
                pass

            def run(self):
                raise OSError(errno.ENOSPC, "No space left on device")
                yield

        orig = operators.depth.DepthPipeline
        operators.depth.DepthPipeline = FailingDepth
        try:
            op = Fake()
            settings = types.SimpleNamespace(result_valid=True)
            render = types.SimpleNamespace(resolution_x=1920, resolution_y=1080, resolution_percentage=100,
                                           fps=24, fps_base=1.0)
            scene = types.SimpleNamespace(render=render, frame_start=1, frame_end=250)
            gen = operators.AUTOTRACK_OT_track_solve._run_all(op, scene, None, settings, True)
            with self.assertRaises(StopIteration):
                while True:
                    next(gen)
        finally:
            operators.depth.DepthPipeline = orig
        self.assertIn("Depth mesh not built: " + BRAK_MIEJSCA, op._summary)
        self.assertFalse(op._depth_built)

    def test_inne_wyjatki_nadal_przechodza_po_sprzataniu(self):
        op, cleaned, _ = self._op(
            operators.AUTOTRACK_OT_track_solve, RuntimeError("inny błąd"), "_end")
        with self.assertRaises(RuntimeError):
            op.modal(None, types.SimpleNamespace(type='TIMER', value='PRESS'))
        self.assertEqual(cleaned, ["_end"])


if __name__ == "__main__":
    unittest.main()
