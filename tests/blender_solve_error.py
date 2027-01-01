"""Blender test: the solve error is lowered only while the model stays strong, and reported as it is.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_solve_error.py
"""

import os
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autotrack_pointcloud import colmap_engine as engine  # noqa: E402


def write_model(folder, error, counts):
    """A text model with this mean error where frame i sees the first counts[i] points."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "cameras.txt"), "w") as fh:
        fh.write("1 SIMPLE_RADIAL 1000 1000 1000 500 500 0\n")
    with open(os.path.join(folder, "images.txt"), "w") as fh:
        for i, count in enumerate(counts):
            fh.write("%d 1 0 0 0 0 0 0 1 f_%06d.png\n" % (i + 1, i + 1))
            fh.write(" ".join("%r 500 %d" % (500.0 + k + error, k + 1) for k in range(count)) + "\n")
    with open(os.path.join(folder, "points3D.txt"), "w") as fh:
        for k in range(max(counts)):
            seen = [i + 1 for i, count in enumerate(counts) if count > k]
            fh.write("%d %r 0 1 9 9 9 %r %s\n" % (k + 1, k / 1000.0, error, " ".join("%d 0" % i for i in seen)))


def lower(first, models, max_error=1.0, fail_at=None, smooth=True):
    """Run _lower_error; `models` maps a limit to the model COLMAP gives at it.
    Returns (error, counts) of the result, the limits used and the notes."""
    ws = tempfile.mkdtemp(prefix="solve_error_")
    real_filter = engine.observation_filter
    try:
        write_model(os.path.join(ws, "text"), *first)
        p = engine.ColmapPipeline.__new__(engine.ColmapPipeline)
        p.workspace, p.notes, p.last_error = ws, [], "failed"
        p.fixed_focal, p.fixed_distortion = [("x", 0)], [("x", 0)]
        p.s = types.SimpleNamespace(colmap_max_error=max_error, colmap_smooth_path=smooth)
        p._log = lambda text: None
        limits = []

        def fake_filter(src, dst, max_error, min_points=100, min_track=3, cancelled=None, binary=False):
            # fail_at cwiczy fallback _lower_error do COLMAP point_filtering.
            if max_error == fail_at:
                raise RuntimeError("symulowany blad filtra tekstowego")
            limits.append(max_error)
            return {"mean_error": 0.3, "share_kept": 0.9,
                    "min_points_per_frame": 100, "saved_frames": 0}

        engine.observation_filter = types.SimpleNamespace(filter_text_model=fake_filter)

        def colmap(label, title, command, options, p0, p1, total=0, stages=None):
            options = dict(options)
            yield True
            if command == "point_filtering":
                limits.append(options["max_reproj_error"])
                if limits[-1] == fail_at:
                    return 1
            elif command == "bundle_adjuster":
                assert options["BundleAdjustment.refine_focal_length"] == 0
                assert options["BundleAdjustment.refine_extra_params"] == 0
                write_model(options["output_path"], *models[limits[-1]])
            elif command == "model_converter":
                shutil.copytree(options["input_path"], options["output_path"], dirs_exist_ok=True)
            return 0

        p._colmap = colmap
        steps = p._lower_error(os.path.join(ws, "text"), True)
        while True:
            try:
                next(steps)
            except StopIteration as stop:
                text = stop.value
                break
        assert text == os.path.join(ws, "text"), text
        error, counts = engine._model_strength(text)
        return round(error, 3), list(counts.values()), limits, p.notes
    finally:
        engine.observation_filter = real_filter
        shutil.rmtree(ws, ignore_errors=True)


def test_lowering():
    many, fewer, few = [400] * 5, [360] * 5, [290] * 5
    # Good enough already: untouched (wygładzanie wł. -> cel 0.308).
    assert lower((0.30, many), {}) == (0.30, many, [], [])
    # Bez wygładzania cel 0.335: 0.33 jest już OK.
    assert lower((0.33, many), {}, smooth=False) == (0.33, many, [], [])
    # Only as strict as needed (z wygładzaniem 0.33 nie wystarcza, cel 0.308).
    error, counts, limits, notes = lower((0.40, many), {0.8: (0.33, fewer), 0.7: (0.30, fewer)})
    assert (error, counts, limits, notes) == (0.30, fewer, [0.8, 0.7], []), (error, limits, notes)
    # Schodzi do 0.55, gdy wcześniejsze progi nie wystarczą.
    models = {0.8: (0.36, fewer), 0.7: (0.33, fewer), 0.6: (0.32, fewer), 0.55: (0.30, fewer)}
    error, counts, limits, notes = lower((0.40, many), models)
    assert (error, counts, notes) == (0.30, fewer, []), (error, limits, notes)
    assert limits == [0.8, 0.7, 0.6, 0.6, 0.55], limits


def test_strong_model_stays():
    many, fewer = [400] * 5, [360] * 5
    # 260/400 = 65% < TIGHTER_MIN_SHARE 0.68.
    for name, bad in (("too few observations", [260] * 5), ("a lost frame", [400] * 4 + [0]),
                      ("a weak frame", [400] * 4 + [79])):  # strong frames may fall to 80
        error, counts, limits, notes = lower((0.40, many), {0.8: (0.36, fewer), 0.7: (0.30, bad), 0.6: (0.2, bad), 0.55: (0.2, bad)})
        assert (error, counts) == (0.36, fewer), (name, error, counts)
        assert limits[-1] == 0.7 and len(notes) == 1 and "0.36" in notes[0], (name, limits, notes)
    # A failing step keeps the last good model.
    error, counts, _limits, notes = lower((0.40, many), {0.8: (0.36, fewer)}, fail_at=0.7)
    assert (error, counts, len(notes)) == (0.36, fewer, 1)
    # A frame that was weak from the start does not stop the others.
    error, _counts, _limits, notes = lower((0.40, [400] * 5 + [80]), {0.8: (0.30, [380] * 5 + [70])})
    assert (error, notes) == (0.30, [])


def test_users_limit_is_kept():
    """A limit the user set lower is never loosened."""
    _error, _counts, limits, notes = lower((0.40, [400] * 5), {0.6: (0.36, [380] * 5), 0.55: (0.30, [360] * 5)}, max_error=0.7)
    assert limits == [0.6, 0.6, 0.55], limits
    error, _counts, limits, notes = lower((0.40, [400] * 5), {}, max_error=0.5)
    assert (error, limits, len(notes)) == (0.40, [], 1)


def test_reported_error_is_of_the_final_cameras():
    ws = tempfile.mkdtemp(prefix="solve_error_")
    try:
        write_model(ws, 0.3, [400] * 3)
        data = engine.read_model(ws)
    finally:
        shutil.rmtree(ws, ignore_errors=True)
    p = engine.ColmapPipeline.__new__(engine.ColmapPipeline)
    p.frame_of = {"f_%06d.png" % i: i for i in (1, 2, 3)}
    p._log = lambda text: None
    solved = np.diag([1.0, -1.0, -1.0, 1.0])
    assert abs(p._final_error(data, [1, 2, 3], [solved] * 3) - 0.3) < 1e-6
    moved = solved.copy()
    moved[0, 3] = -0.002  # shows every point 2 px further to the right
    assert abs(p._final_error(data, [1, 2], [solved, moved]) - (0.3 + 1.7) / 2.0) < 1e-6  # only their own cameras
    p.repeat_of = {}
    assert abs(p._final_error(data, [1, 3], [solved, moved]) - 1.0) < 1e-6
    # Frame 2 gets the camera halfway: its points are 1 px further to the right.
    assert abs(p._final_error(data, [1, 3], [solved, moved], filled=True) - (0.3 + 0.7 + 1.7) / 3.0) < 1e-6


def test_sparing_filter_keeps_weak_frames():
    """Filtr oszczedzajacy klatki pozwala dojsc do 0.55: slaba klatka 60 pkt zostaje."""
    ws = tempfile.mkdtemp(prefix="solve_error_sparing_")
    real_filter = engine.observation_filter
    try:
        write_model(os.path.join(ws, "text"), 0.40, [400, 400, 400, 400, 60])
        p = engine.ColmapPipeline.__new__(engine.ColmapPipeline)
        p.workspace, p.notes, p.last_error = ws, [], "failed"
        p.fixed_focal, p.fixed_distortion = [("x", 0)], [("x", 0)]
        p.s = types.SimpleNamespace(colmap_max_error=1.0, colmap_smooth_path=True)
        p._log = lambda text: None
        models = {0.8: (0.36, [380, 380, 380, 380, 55]),
                  0.7: (0.34, [360, 360, 360, 360, 50]),
                  0.6: (0.32, [340, 340, 340, 340, 45]),
                  0.55: (0.30, [320, 320, 320, 320, 42])}
        seen = []

        def fake_filter(src, dst, max_error, min_points=100, min_track=3, cancelled=None, binary=False):
            seen.append(max_error)
            write_model(dst, *models[max_error])
            return {"mean_error": models[max_error][0], "share_kept": 0.95,
                    "min_points_per_frame": min(models[max_error][1]), "saved_frames": 1}

        engine.observation_filter = types.SimpleNamespace(filter_text_model=fake_filter)

        def colmap(label, title, command, options, p0, p1, total=0, stages=None):
            options = dict(options)
            yield True
            if command == "bundle_adjuster":
                assert options["BundleAdjustment.refine_focal_length"] == 0
                write_model(options["output_path"], *models[seen[-1]])
            elif command == "model_converter":
                shutil.copytree(options["input_path"], options["output_path"], dirs_exist_ok=True)
            return 0

        p._colmap = colmap
        steps = p._lower_error(os.path.join(ws, "text"), True)
        while True:
            try:
                next(steps)
            except StopIteration as stop:
                text = stop.value
                break
        error, counts = engine._model_strength(text)
        counts = list(counts.values())
        assert abs(error - 0.30) < 1e-6, error
        assert counts == [320, 320, 320, 320, 42], counts
        assert seen == [0.8, 0.7, 0.6, 0.6, 0.55], seen
        assert min(counts) >= 0.5 * 60  # guard dla startowych 60 pkt
        assert not p.notes, p.notes
    finally:
        engine.observation_filter = real_filter
        shutil.rmtree(ws, ignore_errors=True)


def test_text_filter_yields_while_it_runs():
    """Filtr tekstowy trwający 0,3 s nie blokuje _lower_error: oczekiwanie na wątek daje co najmniej 2 yield."""
    ws = tempfile.mkdtemp(prefix="solve_error_thread_")
    real_filter = engine.observation_filter
    try:
        write_model(os.path.join(ws, "text"), 0.40, [400] * 5)
        p = engine.ColmapPipeline.__new__(engine.ColmapPipeline)
        p.workspace, p.notes, p.last_error = ws, [], "failed"
        p.fixed_focal, p.fixed_distortion = [("x", 0)], [("x", 0)]
        p.s = types.SimpleNamespace(colmap_max_error=1.0)
        p._log = lambda text: None
        calls = []

        def slow_filter(src, dst, max_error, min_points=100, min_track=3, cancelled=None, binary=False):
            time.sleep(0.3)
            write_model(dst, 0.36, [360] * 5)
            return {"mean_error": 0.36, "share_kept": 0.9,
                    "min_points_per_frame": 100, "saved_frames": 0}

        engine.observation_filter = types.SimpleNamespace(filter_text_model=slow_filter)

        def colmap(label, title, command, options, p0, p1, total=0, stages=None):
            options = dict(options)
            calls.append((label, command))
            yield True
            return 0

        p._colmap = colmap
        steps = p._lower_error(os.path.join(ws, "text"), True)
        next(steps)  # pierwszy yield to status przed filtrem
        filter_yields = 0
        while True:
            try:
                next(steps)
            except StopIteration:
                break
            if calls:
                break  # bieżący yield należy już do _adjust (colmap), nie do filtra
            filter_yields += 1
        assert calls, "pierwsza runda nie doszła do _adjust: %s" % calls
        assert filter_yields >= 2, "filtr 0,3 s dał tylko %d yield" % filter_yields
        steps.close()
    finally:
        engine.observation_filter = real_filter
        shutil.rmtree(ws, ignore_errors=True)


def test_closing_lower_error_waits_for_text_filter():
    """Zamknięcie generatora (Esc) w trakcie filtra nie rzuca i nie zostawia wątku piszącego do kasowanego folderu."""
    ws = tempfile.mkdtemp(prefix="solve_error_close_")
    real_filter = engine.observation_filter
    worker = []
    started = threading.Event()
    try:
        write_model(os.path.join(ws, "text"), 0.40, [400] * 5)
        p = engine.ColmapPipeline.__new__(engine.ColmapPipeline)
        p.workspace, p.notes, p.last_error = ws, [], "failed"
        p.fixed_focal, p.fixed_distortion = [("x", 0)], [("x", 0)]
        p.s = types.SimpleNamespace(colmap_max_error=1.0)
        p._log = lambda text: None

        def blocking_filter(src, dst, max_error, min_points=100, min_track=3, cancelled=None, binary=False):
            worker.append(threading.current_thread())
            started.set()
            end = time.time() + 5.0
            while not cancelled() and time.time() < end:
                time.sleep(0.02)
            write_model(dst, 0.36, [360] * 5)
            return {"mean_error": 0.36, "share_kept": 0.9,
                    "min_points_per_frame": 100, "saved_frames": 0}

        engine.observation_filter = types.SimpleNamespace(filter_text_model=blocking_filter)
        steps = p._lower_error(os.path.join(ws, "text"), True)
        next(steps)  # status
        next(steps)  # pierwszy yield oczekiwania na wątek; filtr już liczy
        assert started.wait(2.0), "wątek filtra nie wystartował"
        closing = time.time()
        try:
            steps.close()
        except BaseException as ex:  # close() nie może niczym rzucić
            raise AssertionError("close() w trakcie filtra rzucił %r" % ex)
        assert worker and not worker[0].is_alive(), "wątek filtra nadal działa po zamknięciu generatora"
        assert time.time() - closing < 2.0, "Esc czekał na koniec filtra zamiast go przerwać"
        shutil.rmtree(ws, ignore_errors=True)  # folder można usunąć bez wyścigu z wątkiem
    finally:
        engine.observation_filter = real_filter
        shutil.rmtree(ws, ignore_errors=True)



test_lowering()
test_strong_model_stays()
test_users_limit_is_kept()
test_reported_error_is_of_the_final_cameras()
test_sparing_filter_keeps_weak_frames()
test_text_filter_yields_while_it_runs()
test_closing_lower_error_waits_for_text_filter()
print("SOLVE_ERROR PASSED")
