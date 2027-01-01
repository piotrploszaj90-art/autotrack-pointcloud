"""Tests for cleaning up old work folders (no Blender)."""

import importlib.util
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_PATH = SRC / "autotrack_pointcloud" / "workspace_cleanup.py"
_spec = importlib.util.spec_from_file_location("autotrack_workspace_cleanup", _PATH)
cleanup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cleanup)


def _stamp(days_ago=0):
    """Folder name timestamp from the given number of days ago (negative = future)."""
    return (datetime.now() - timedelta(days=days_ago)).strftime("%Y%m%d_%H%M%S")


class RemoveOldJobFoldersTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _folder(self, name, with_file=True, marker=True):
        path = os.path.join(self.root, name)
        os.makedirs(path)
        if with_file:
            with open(os.path.join(path, "zawartosc.txt"), "w", encoding="utf-8") as fh:
                fh.write("x")
        if marker:
            self.assertTrue(cleanup.mark_temporary_workspace(path))
        return path

    def test_stare_wlasne_foldery_sa_usuwane(self):
        old_colmap = "moj_film_%s" % _stamp(3)
        old_depth = "clip_%s" % _stamp(10)
        p1 = self._folder(old_colmap)
        p2 = self._folder(old_depth)

        removed = cleanup.remove_old_job_folders(self.root)

        self.assertEqual(sorted(removed), sorted([old_colmap, old_depth]))
        self.assertFalse(os.path.exists(p1))
        self.assertFalse(os.path.exists(p2))

    def test_swiezy_folder_zostaje(self):
        name = "moj_film_%s" % _stamp(0)
        path = self._folder(name)

        self.assertEqual(cleanup.remove_old_job_folders(self.root), [])
        self.assertTrue(os.path.isdir(path))

    def test_cudze_foldery_zostaja(self):
        names = ["cudze_dane", "projekt", "autotrack_colmap", "autotrack_depth", "backup"]
        paths = [self._folder(name) for name in names]

        self.assertEqual(cleanup.remove_old_job_folders(self.root), [])
        for path in paths:
            self.assertTrue(os.path.isdir(path))

    def test_podobne_nazwy_zostaja(self):
        names = [
            "film_2020-01-01_12-00-00",   # dates with hyphens
            "film_20200101",              # sama data
            "film_20200101_1200",         # time too short
            "film_20200101_12000",        # five time digits
            "film_20200101_120000_bak",   # dopisek po czasie
            "film_stary",                 # brak daty
            "film_20201340_999999",       # niepoprawny kalendarzowo czas
        ]
        paths = [self._folder(name) for name in names]

        self.assertEqual(cleanup.remove_old_job_folders(self.root), [])
        for path in paths:
            self.assertTrue(os.path.isdir(path))

    def test_dowiazanie_do_folderu_zostaje_i_nie_kasuje_celu(self):
        target = os.path.join(self.root, "prawdziwy_folder")
        os.makedirs(target)
        with open(os.path.join(target, "dane.txt"), "w", encoding="utf-8") as fh:
            fh.write("nie usuwaj mnie")
        link_name = "film_%s" % _stamp(10)
        link_path = os.path.join(self.root, link_name)
        os.symlink(target, link_path)

        removed = cleanup.remove_old_job_folders(self.root)

        self.assertEqual(removed, [])
        self.assertTrue(os.path.islink(link_path))
        self.assertTrue(os.path.isdir(target))
        self.assertTrue(os.path.isfile(os.path.join(target, "dane.txt")))

    def test_plik_zamiast_folderu_zostaje(self):
        name = "film_%s" % _stamp(10)
        path = os.path.join(self.root, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("jestem zwyklym plikiem")

        self.assertEqual(cleanup.remove_old_job_folders(self.root), [])
        self.assertTrue(os.path.isfile(path))

    def test_przyszla_data_zostaje(self):
        name = "film_%s" % _stamp(-3)
        path = self._folder(name)

        self.assertEqual(cleanup.remove_old_job_folders(self.root), [])
        self.assertTrue(os.path.isdir(path))

    def test_parametr_days_zmienia_prog(self):
        name = "film_%s" % _stamp(3)
        path = self._folder(name)

        # Three days is below the five-day limit: the folder stays.
        self.assertEqual(cleanup.remove_old_job_folders(self.root, days=5), [])
        self.assertTrue(os.path.isdir(path))

        # With a two-day limit it is older than the limit: it is removed.
        removed = cleanup.remove_old_job_folders(self.root, days=2)
        self.assertEqual(removed, [name])
        self.assertFalse(os.path.exists(path))

    def test_brak_folderu_i_pusta_sciezka_nie_wybuchaja(self):
        self.assertEqual(
            cleanup.remove_old_job_folders(os.path.join(self.root, "nie_ma_tutaj")), [])
        self.assertEqual(cleanup.remove_old_job_folders(""), [])
        self.assertEqual(cleanup.remove_old_job_folders(None), [])

    def test_stary_folder_bez_znacznika_zostaje(self):
        # K2: a folder kept on purpose (or from an older version) must not disappear.
        name = "film_%s" % _stamp(10)
        path = self._folder(name, marker=False)

        self.assertEqual(cleanup.remove_old_job_folders(self.root), [])
        self.assertTrue(os.path.isdir(path))

    def test_znacznik_dowiazanie_nie_upowaznia_do_usuniecia(self):
        name = "film_%s" % _stamp(10)
        path = self._folder(name, marker=False)
        target = os.path.join(self.root, "cel_znacznika")
        with open(target, "w", encoding="utf-8") as fh:
            fh.write("x")
        os.symlink(target, os.path.join(path, cleanup.MARKER_NAME))

        self.assertEqual(cleanup.remove_old_job_folders(self.root), [])
        self.assertTrue(os.path.isdir(path))
        self.assertTrue(os.path.isfile(target))

    def test_znacznik_jako_katalog_nie_wystarcza(self):
        name = "film_%s" % _stamp(10)
        path = self._folder(name, marker=False)
        os.makedirs(os.path.join(path, cleanup.MARKER_NAME))

        self.assertEqual(cleanup.remove_old_job_folders(self.root), [])
        self.assertTrue(os.path.isdir(path))

    def test_po_usunieciu_folderu_ze_znacznikiem_parent_jest_pusty(self):
        # The marker is inside the job folder, so rmtree of the job empties the parent:
        # the later os.rmdir(parent) in _cleanup still succeeds.
        parent = os.path.join(self.root, "autotrack_colmap")
        os.makedirs(parent)
        name = "film_%s" % _stamp(3)
        path = os.path.join(parent, name)
        os.makedirs(path)
        cleanup.mark_temporary_workspace(path)

        self.assertEqual(cleanup.remove_old_job_folders(parent), [name])
        os.rmdir(parent)
        self.assertFalse(os.path.exists(parent))

    def test_mark_tworzy_zwykly_plik(self):
        path = self._folder("film_%s" % _stamp(0), marker=False)

        self.assertTrue(cleanup.mark_temporary_workspace(path))
        marker = os.path.join(path, cleanup.MARKER_NAME)
        self.assertTrue(os.path.isfile(marker))
        self.assertFalse(os.path.islink(marker))

    def test_mark_nie_wybucha_przy_bledzie_zapisu(self):
        missing = os.path.join(self.root, "brak_folderu", "job")
        self.assertFalse(cleanup.mark_temporary_workspace(missing))


class NigdyNiePrzerywaTest(unittest.TestCase):
    def test_nieusuwalny_folder_i_zdjety_znacznik(self):
        from unittest import mock
        mod = cleanup
        with tempfile.TemporaryDirectory() as root:
            old = os.path.join(root, "film_20200101_120000")
            os.makedirs(old)
            mod.mark_temporary_workspace(old)
            with mock.patch.object(mod.os, "scandir", side_effect=PermissionError("access denied")):
                self.assertEqual(cleanup.remove_old_job_folders(root), [])
            with mock.patch.object(mod.shutil, "rmtree", lambda *a, **k: None):
                self.assertEqual(cleanup.remove_old_job_folders(root), [])
            mod.keep_workspace(old)
            self.assertEqual(cleanup.remove_old_job_folders(root), [])
            self.assertTrue(os.path.isdir(old))


if __name__ == "__main__":
    unittest.main()
