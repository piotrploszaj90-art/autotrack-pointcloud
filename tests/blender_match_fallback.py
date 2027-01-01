"""Blender test for switching matching from the graphics card to the processor.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_match_fallback.py
"""

import os
import shutil
import sqlite3
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autotrack_pointcloud import colmap_engine, feature_check  # noqa: E402


def _init_db(path):
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER)"
        )
        connection.execute(
            "CREATE TABLE two_view_geometries "
            "(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER)"
        )
        for pair_id, rows in [(1, 10), (2, 12)]:
            connection.execute(
                "INSERT INTO matches (pair_id, rows, cols) VALUES (?, ?, 100)",
                (pair_id, rows),
            )
            connection.execute(
                "INSERT INTO two_view_geometries (pair_id, rows, cols) VALUES (?, ?, 100)",
                (pair_id, rows),
            )
        connection.commit()
    finally:
        connection.close()


def _rows(path, table):
    connection = sqlite3.connect(path)
    try:
        return dict(
            connection.execute("SELECT pair_id, rows FROM %s" % table).fetchall()
        )
    finally:
        connection.close()


def _drive(gen):
    while True:
        try:
            next(gen)
        except StopIteration as stop:
            return stop.value


def run():
    temp_dir = tempfile.mkdtemp(prefix="match_fallback_")
    try:
        db = os.path.join(temp_dir, "database.db")
        _init_db(db)

        calls = []
        logs = []
        counters = {"gpu": 0, "cpu": 0}

        pipeline = object.__new__(colmap_engine.ColmapPipeline)
        pipeline.match_gpu = [("FeatureMatching.type", "SIFT")]
        pipeline.match_cpu = [("FeatureMatching.type", "SIFT")]
        pipeline.notes = []
        pipeline.last_error = ""
        pipeline.t0 = time.time()
        pipeline._log = lambda text: logs.append(str(text))

        def fake_colmap(label, title, command, options, p0, p1, total=0, stages=None):
            opts = dict(options)
            database = opts.get("database_path")
            gpu = int(opts.get("FeatureMatching.use_gpu", 0))
            calls.append((label, gpu))
            if database is not None:
                connection = sqlite3.connect(database)
                try:
                    if gpu == 1:
                        base = 1000 + 100 * counters["gpu"]
                        counters["gpu"] += 1
                        for k in range(6):
                            pair_id = base + k
                            rows = 0 if k % 2 == 0 else None
                            connection.execute(
                                "INSERT OR REPLACE INTO matches (pair_id, rows, cols) VALUES (?, ?, 100)",
                                (pair_id, rows),
                            )
                            connection.execute(
                                "INSERT OR REPLACE INTO two_view_geometries "
                                "(pair_id, rows, cols) VALUES (?, ?, 100)",
                                (pair_id, rows),
                            )
                    else:
                        base = 5000 + 100 * counters["cpu"]
                        counters["cpu"] += 1
                        for k in range(4):
                            pair_id = base + k
                            connection.execute(
                                "INSERT OR REPLACE INTO matches (pair_id, rows, cols) VALUES (?, 25, 100)",
                                (pair_id,),
                            )
                            connection.execute(
                                "INSERT OR REPLACE INTO two_view_geometries "
                                "(pair_id, rows, cols) VALUES (?, 25, 100)",
                                (pair_id,),
                            )
                    connection.commit()
                finally:
                    connection.close()
            yield True
            return 0

        pipeline._colmap = fake_colmap
        options = [("database_path", db), ("SequentialMatching.overlap", 15)]

        # First call: GPU writes only empty pairs -> rejected, CPU runs instead.
        code = _drive(
            pipeline._colmap_gpu(
                "matching", "COLMAP: matching frames", "sequential_matcher",
                options, 0.3, 0.4,
            )
        )
        if code != 0:
            raise AssertionError(f"CPU fallback should succeed, got code {code}")
        if calls != [("matching", 1), ("matching_cpu", 0)]:
            raise AssertionError(f"expected GPU then CPU call, got {calls}")
        if pipeline.match_gpu is not None:
            raise AssertionError("match_gpu should be None after GPU failure")
        note = "Karta graficzna zawiodła (czy pamięć jest pełna?): użyto procesora"
        if pipeline.notes != [note]:
            raise AssertionError(f"expected one fallback note, got {pipeline.notes}")
        if not pipeline.last_error or "processor" not in pipeline.last_error.lower():
            raise AssertionError(f"last_error should describe GPU failure: {pipeline.last_error!r}")
        if not any(pipeline.last_error in line for line in logs):
            raise AssertionError(f"last_error not logged: {logs}")

        # Old pairs untouched, empty new pairs removed, good CPU pairs stored.
        expected_matches = {1: 10, 2: 12, 5000: 25, 5001: 25, 5002: 25, 5003: 25}
        if _rows(db, "matches") != expected_matches:
            raise AssertionError(f"matches wrong after fallback: {_rows(db, 'matches')}")
        if _rows(db, "two_view_geometries") != expected_matches:
            raise AssertionError(
                f"two_view_geometries wrong after fallback: {_rows(db, 'two_view_geometries')}"
            )
        if feature_check.matched_pairs(db) != set(expected_matches):
            raise AssertionError("matched_pairs wrong after fallback")

        # Next call must go straight to the processor (no card attempt).
        calls.clear()
        code = _drive(
            pipeline._colmap_gpu(
                "match_keyframes", "COLMAP: matching keyframes", "matches_importer",
                options, 0.4, 0.5,
            )
        )
        if code != 0:
            raise AssertionError(f"second CPU call should succeed, got code {code}")
        if calls != [("match_keyframes_cpu", 0)]:
            raise AssertionError(f"second call should use CPU only, got {calls}")
        if pipeline.notes != [note]:
            raise AssertionError(f"note duplicated on second call: {pipeline.notes}")
        expected_second = dict(expected_matches)
        for pair_id in (5100, 5101, 5102, 5103):
            expected_second[pair_id] = 25
        if _rows(db, "matches") != expected_second:
            raise AssertionError(f"matches wrong after second call: {_rows(db, 'matches')}")
        if _rows(db, "two_view_geometries") != expected_second:
            raise AssertionError("two_view_geometries wrong after second call")

        # Even if the card is tried again, the fallback note stays single.
        pipeline.match_gpu = [("FeatureMatching.type", "SIFT")]
        code = _drive(
            pipeline._colmap_gpu(
                "matching3", "COLMAP: matching frames", "sequential_matcher",
                options, 0.3, 0.4,
            )
        )
        if code != 0:
            raise AssertionError(f"third call CPU fallback failed: {code}")
        if pipeline.notes != [note]:
            raise AssertionError(f"fallback note should appear only once: {pipeline.notes}")

        # Missing database_path in options skips the check.
        pipeline2 = object.__new__(colmap_engine.ColmapPipeline)
        pipeline2.match_gpu = [("FeatureMatching.type", "SIFT")]
        pipeline2.match_cpu = [("FeatureMatching.type", "SIFT")]
        pipeline2.notes = []
        pipeline2.last_error = ""
        pipeline2.t0 = time.time()
        pipeline2._log = lambda text: logs.append(str(text))
        calls2 = []

        def fake_colmap2(label, title, command, options, p0, p1, total=0, stages=None):
            calls2.append((label, int(dict(options).get("FeatureMatching.use_gpu", 0))))
            yield True
            return 0

        pipeline2._colmap = fake_colmap2
        code = _drive(
            pipeline2._colmap_gpu(
                "matching", "COLMAP: matching frames", "sequential_matcher",
                [("SequentialMatching.overlap", 15)], 0.3, 0.4,
            )
        )
        if code != 0 or calls2 != [("matching", 1)]:
            raise AssertionError(f"missing database_path should skip check: {code}, {calls2}")
        if pipeline2.notes or pipeline2.last_error or pipeline2.match_gpu is None:
            raise AssertionError("missing database_path changed pipeline state")

        print("MATCH_FALLBACK PASSED")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
