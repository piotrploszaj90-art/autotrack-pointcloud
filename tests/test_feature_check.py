"""Tests for feature_check without Blender."""

import importlib.util
import sqlite3
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEATURE_PATH = ROOT / "src" / "autotrack_pointcloud" / "feature_check.py"
BUILD_DIR = ROOT / "build"


def _load_feature_check():
    spec = importlib.util.spec_from_file_location("feature_check", FEATURE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


feature_check = _load_feature_check()


class TestFeatureCheck(unittest.TestCase):
    def setUp(self):
        self.created = []

    def tearDown(self):
        for path in self.created:
            if path.exists():
                path.unlink()

    def make_match_db(self, name, matches, geometry=None, with_geometry_table=True):
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        path = BUILD_DIR / name
        if path.exists():
            path.unlink()
        connection = sqlite3.connect(path)
        try:
            connection.execute(
                "CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER)"
            )
            connection.executemany(
                "INSERT INTO matches (pair_id, rows, cols) VALUES (?, ?, 100)",
                matches,
            )
            if with_geometry_table:
                connection.execute(
                    "CREATE TABLE two_view_geometries "
                    "(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER)"
                )
                rows = matches if geometry is None else geometry
                connection.executemany(
                    "INSERT INTO two_view_geometries (pair_id, rows, cols) VALUES (?, ?, 100)",
                    rows,
                )
            connection.commit()
        finally:
            connection.close()
        self.created.append(path)
        return path

    @staticmethod
    def read_pairs(path, table):
        connection = sqlite3.connect(path)
        try:
            return dict(connection.execute(
                "SELECT pair_id, rows FROM %s" % table
            ).fetchall())
        finally:
            connection.close()

    def make_db(self, name, rows):
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        path = BUILD_DIR / name
        if path.exists():
            path.unlink()
        connection = sqlite3.connect(path)
        try:
            connection.execute(
                "CREATE TABLE keypoints (id INTEGER PRIMARY KEY, rows INTEGER)"
            )
            for index, count in enumerate(rows, start=1):
                connection.execute(
                    "INSERT INTO keypoints (id, rows) VALUES (?, ?)",
                    (index, count),
                )
            connection.commit()
        finally:
            connection.close()
        self.created.append(path)
        return path

    def test_all_frames_good(self):
        path = self.make_db("all_good.db", [100] * 20)
        ok, description = feature_check.features_ok(path, 20)
        self.assertTrue(ok)
        self.assertEqual(description, "20 of 20 frames have features")

    def test_empty_table(self):
        path = self.make_db("empty.db", [])
        ok, description = feature_check.features_ok(path, 20)
        self.assertFalse(ok)
        self.assertEqual(description, "0 of 20 frames have features")

    def test_only_10_of_20_in_db(self):
        path = self.make_db("ten_of_twenty.db", [100] * 10)
        ok, description = feature_check.features_ok(path, 20)
        self.assertFalse(ok)
        self.assertEqual(description, "10 of 20 frames have features")

    def test_exactly_80_percent_good(self):
        path = self.make_db("eighty_percent.db", [100] * 16 + [10] * 4)
        ok, description = feature_check.features_ok(path, 20)
        self.assertTrue(ok)
        self.assertEqual(description, "16 of 20 frames have features")

    def test_missing_file(self):
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        path = BUILD_DIR / "missing.db"
        if path.exists():
            path.unlink()
        ok, description = feature_check.features_ok(path, 20)
        self.assertFalse(ok)
        self.assertEqual(description, "0 of 20 frames have features")
        self.assertFalse(path.exists())

    def test_random_content(self):
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        path = BUILD_DIR / "random.db"
        if path.exists():
            path.unlink()
        path.write_bytes(b"not a sqlite database")
        self.created.append(path)
        ok, description = feature_check.features_ok(path, 20)
        self.assertFalse(ok)
        self.assertEqual(description, "0 of 20 frames have features")

    def test_expected_frames_zero(self):
        path = self.make_db("zero_expected.db", [100] * 20)
        ok, description = feature_check.features_ok(path, 0)
        self.assertFalse(ok)

    def test_missing_table(self):
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        path = BUILD_DIR / "no_table.db"
        if path.exists():
            path.unlink()
        connection = sqlite3.connect(path)
        try:
            connection.execute("CREATE TABLE other (id INTEGER)")
            connection.commit()
        finally:
            connection.close()
        self.created.append(path)
        ok, description = feature_check.features_ok(path, 20)
        self.assertFalse(ok)
        self.assertEqual(description, "0 of 20 frames have features")


    def test_matched_pairs(self):
        path = self.make_match_db("matched_pairs.db", [(1, 10), (2, 4)])
        self.assertEqual(feature_check.matched_pairs(path), {1, 2})
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        missing = BUILD_DIR / "matched_missing.db"
        if missing.exists():
            missing.unlink()
        self.assertEqual(feature_check.matched_pairs(missing), set())
        corrupt = BUILD_DIR / "matched_corrupt.db"
        if corrupt.exists():
            corrupt.unlink()
        corrupt.write_bytes(b"not a sqlite database")
        self.created.append(corrupt)
        self.assertEqual(feature_check.matched_pairs(corrupt), set())
        no_table = BUILD_DIR / "matched_no_table.db"
        if no_table.exists():
            no_table.unlink()
        connection = sqlite3.connect(no_table)
        try:
            connection.execute("CREATE TABLE other (id INTEGER)")
            connection.commit()
        finally:
            connection.close()
        self.created.append(no_table)
        self.assertEqual(feature_check.matched_pairs(no_table), set())

    def test_drop_only_empty_new_pairs(self):
        matches = [(1, 10), (2, 0)] + [
            (pair_id, rows)
            for pair_id, rows in [(11, 0), (12, None), (13, 0), (14, None), (15, 0), (16, 0)]
        ]
        path = self.make_match_db("drop_empty_new.db", matches)
        before = {1, 2}
        self.assertEqual(feature_check.matched_pairs(path), {1, 2, 11, 12, 13, 14, 15, 16})
        dropped = feature_check.drop_empty_new_pairs(path, before)
        self.assertEqual(dropped, 6)
        self.assertEqual(feature_check.matched_pairs(path), {1, 2})
        self.assertEqual(self.read_pairs(path, "matches"), {1: 10, 2: 0})
        self.assertEqual(self.read_pairs(path, "two_view_geometries"), {1: 10, 2: 0})

    def test_drop_keeps_all_when_one_new_has_matches(self):
        matches = [(1, 10), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 8)]
        path = self.make_match_db("drop_one_good.db", matches)
        before = feature_check.matched_pairs(path)
        before = before - {3, 4, 5, 6, 7}
        dropped = feature_check.drop_empty_new_pairs(path, before)
        self.assertEqual(dropped, 0)
        self.assertEqual(feature_check.matched_pairs(path), {1, 2, 3, 4, 5, 6, 7})
        self.assertEqual(self.read_pairs(path, "matches"), dict(matches))
        self.assertEqual(self.read_pairs(path, "two_view_geometries"), dict(matches))

    def test_drop_keeps_all_when_fewer_than_five_new(self):
        matches = [(1, 10), (2, 0), (3, None), (4, 0), (5, 0)]
        path = self.make_match_db("drop_four_new.db", matches)
        dropped = feature_check.drop_empty_new_pairs(path, {1})
        self.assertEqual(dropped, 0)
        self.assertEqual(feature_check.matched_pairs(path), {1, 2, 3, 4, 5})
        self.assertEqual(self.read_pairs(path, "matches"), {1: 10, 2: 0, 3: None, 4: 0, 5: 0})
        self.assertEqual(
            self.read_pairs(path, "two_view_geometries"),
            {1: 10, 2: 0, 3: None, 4: 0, 5: 0},
        )

    def test_drop_no_new_pairs(self):
        matches = [(1, 0), (2, 5)]
        path = self.make_match_db("drop_no_new.db", matches)
        dropped = feature_check.drop_empty_new_pairs(path, {1, 2, 99})
        self.assertEqual(dropped, 0)
        self.assertEqual(self.read_pairs(path, "matches"), {1: 0, 2: 5})
        self.assertEqual(self.read_pairs(path, "two_view_geometries"), {1: 0, 2: 5})

    def test_drop_bad_databases(self):
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        missing = BUILD_DIR / "drop_missing.db"
        if missing.exists():
            missing.unlink()
        self.assertEqual(feature_check.drop_empty_new_pairs(missing, set()), 0)
        self.assertFalse(missing.exists())

        corrupt = BUILD_DIR / "drop_corrupt.db"
        if corrupt.exists():
            corrupt.unlink()
        corrupt.write_bytes(b"not a sqlite database")
        self.created.append(corrupt)
        self.assertEqual(feature_check.drop_empty_new_pairs(corrupt, set()), 0)

        no_table = BUILD_DIR / "drop_no_table.db"
        if no_table.exists():
            no_table.unlink()
        connection = sqlite3.connect(no_table)
        try:
            connection.execute("CREATE TABLE other (id INTEGER)")
            connection.commit()
        finally:
            connection.close()
        self.created.append(no_table)
        self.assertEqual(feature_check.drop_empty_new_pairs(no_table, set()), 0)

        no_geometry = self.make_match_db(
            "drop_no_geometry.db",
            [(10, 0), (11, 0), (12, 0), (13, 0), (14, 0)],
            with_geometry_table=False,
        )
        self.assertEqual(feature_check.drop_empty_new_pairs(no_geometry, set()), 0)
        self.assertEqual(feature_check.matched_pairs(no_geometry), {10, 11, 12, 13, 14})


if __name__ == "__main__":
    unittest.main()
