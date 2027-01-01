# SPDX-License-Identifier: GPL-3.0-or-later
"""Free disk space is checked before a model download (no Blender, no network)."""

import collections
import hashlib
import importlib
import io
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from tests import atrapa_bpy

SRC = Path(__file__).resolve().parents[1] / "src" / "autotrack_pointcloud"
PKG = "_at_free_space_test_pkg"
MB = 1 << 20
MODEL = 'LARGE'
PAYLOAD = b"tiny stand-in for the model file"
Usage = collections.namedtuple("Usage", "total used free")


def _load_depth():
    atrapa_bpy.install()
    package = types.ModuleType(PKG)
    package.__path__ = [str(SRC)]
    sys.modules[PKG] = package
    return importlib.import_module(PKG + ".depth")


class _Response(io.BytesIO):
    headers = {"Content-Length": str(len(PAYLOAD))}


class ModelFreeSpace(unittest.TestCase):
    def setUp(self):
        self.depth = _load_depth()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name
        # The real downloader runs; only the network and the expected file are replaced.
        self.urlopen = mock.Mock(side_effect=lambda *a, **kw: _Response(PAYLOAD))
        for patcher in (
                mock.patch.dict(os.environ, {self.depth.ENV_DEPTH: self.folder}),
                mock.patch.dict(self.depth.MODELS[MODEL],
                                {"bytes": len(PAYLOAD), "sha256": hashlib.sha256(PAYLOAD).hexdigest()}),
                mock.patch.object(self.depth.bpy.app, "online_access", True, create=True),
                mock.patch("urllib.request.urlopen", self.urlopen)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _setup_model(self, **disk_usage):
        with mock.patch("shutil.disk_usage", **disk_usage):
            setup = self.depth.DepthSetup(runtime=False, model=MODEL)
            for _ in setup.run():
                pass
        return setup

    def _free(self, mb):
        return {"return_value": Usage(10 ** 12, 10 ** 12 - mb * MB, mb * MB)}

    def _files(self):
        return [name for _, _, names in os.walk(self.folder) for name in names]

    def _assert_downloaded(self, setup):
        self.assertTrue(setup.succeeded)
        self.urlopen.assert_called_once()
        self.assertEqual(Path(self.depth.model_path(MODEL)).read_bytes(), PAYLOAD)

    def test_too_little_space_stops_before_the_download(self):
        size_mb = self.depth.MODELS[MODEL]["size_mb"]
        error = None
        try:
            self._setup_model(**self._free(10))
        except self.depth.PipelineError as ex:
            error = str(ex)
        self.assertFalse(self.urlopen.called, "the download started with 10 MB free")
        self.assertIsNotNone(error, "no error with 10 MB free")
        self.assertIn("space", error.lower())
        numbers = [int(n) for n in re.findall(r"(\d+) MB", error)]
        self.assertTrue(any(n >= size_mb for n in numbers), "no needed size in MB: %s" % error)
        self.assertEqual(self._files(), [])

    def test_enough_space_downloads(self):
        self._assert_downloaded(self._setup_model(**self._free(100000)))

    def test_present_model_ignores_low_space(self):
        path = Path(self.depth.model_path(MODEL))
        path.parent.mkdir(parents=True)
        path.write_bytes(PAYLOAD)
        setup = self._setup_model(**self._free(10))
        self.assertTrue(setup.succeeded)
        self.urlopen.assert_not_called()

    def test_unknown_free_space_downloads(self):
        self._assert_downloaded(self._setup_model(side_effect=OSError("no statvfs")))


if __name__ == "__main__":
    unittest.main()
