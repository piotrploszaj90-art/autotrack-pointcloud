"""Blender test for the messages of a failed model download or runtime install.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_model_install_messages.py
"""

import errno
import hashlib
import os
import shutil
import socket
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autotrack_pointcloud import depth, i18n  # noqa: E402
from autotrack_pointcloud.utils import PipelineError  # noqa: E402

DATA = b"model" * 1000
KEY = "TEST"
ENGLISH = ("Downloading", "failed", "Check the internet", "Choose another", "try again",
           "disk space", "Successfully installed")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(DATA)))
        self.end_headers()
        # "/broken" closes the connection half way.
        self.wfile.write(DATA[:len(DATA) // 2] if self.path == "/broken" else DATA)

    def log_message(self, *args):
        pass


def _closed_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _model(url, sha256=None):
    depth.MODELS[KEY] = {
        "file": "test.onnx", "kind": "dav2", "size_mb": 1, "label": "Test model",
        "url": url, "bytes": len(DATA), "sha256": sha256 or hashlib.sha256(DATA).hexdigest(),
    }


def _error(setup):
    """The text of the PipelineError of a setup run, or None when it succeeded."""
    try:
        for _ in setup.run():
            pass
    except PipelineError as ex:
        return str(ex)
    return None


def _download_error():
    text = _error(depth.DepthSetup(runtime=False, model=KEY))
    parts = list(Path(os.environ[depth.ENV_DEPTH]).rglob("*.part"))
    assert not parts, "left behind: %s" % parts
    assert text is None or not depth.model_ready(KEY), "failed, but the model is there"
    return text


def _check(text, wanted=(), unwanted=()):
    assert text is not None, "no error"
    for word in wanted:
        assert word.lower() in text.lower(), "missing %r in: %s" % (word, text)
    for word in unwanted:
        assert word.lower() not in text.lower(), "unwanted %r in: %s" % (word, text)


def read_only_folder(base):
    _model(base + "/ok")
    models = Path(os.environ[depth.ENV_DEPTH]) / "models"
    models.mkdir()
    models.chmod(0o500)
    try:
        assert not os.access(models, os.W_OK), "run the test as a normal user, not root"
        return _download_error()
    finally:
        models.chmod(0o700)


def disk_full(base):
    _model(base + "/ok")
    original = os.fdopen
    writes = []

    def full(*args, **kwargs):
        fh = original(*args, **kwargs)

        def write(data):
            writes.append(len(data))
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

        class Full:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                fh.close()

            def __getattr__(self, name):
                return write if name == "write" else getattr(fh, name)

        return Full()

    os.fdopen = full
    try:
        text = _download_error()
    finally:
        os.fdopen = original
    assert writes, "the full disk was not simulated"
    return text


def closed_port(base):
    _model("http://127.0.0.1:%d/ok" % _closed_port())
    _check(_download_error(), ["Check the internet connection"])


def broken_connection(base):
    _model(base + "/broken")
    _check(_download_error(), ["Check the internet connection"])


def bad_checksum(base):
    _model(base + "/ok", sha256="0" * 64)
    _check(_download_error(), ["Check the internet connection"])


def good_download(base):
    _model(base + "/ok")
    text = _download_error()
    assert text is None, text
    assert depth.model_ready(KEY), "the model is not ready"


def _pip_error(code, tail):
    def pip(self, *args):
        yield True
        return code, tail

    original = (depth.DepthSetup._pip, depth.nvidia_linux, depth.runtime_ready)
    depth.DepthSetup._pip = pip
    depth.nvidia_linux = lambda: False
    depth.runtime_ready = lambda: False
    try:
        return _error(depth.DepthSetup(runtime=True))
    finally:
        depth.DepthSetup._pip, depth.nvidia_linux, depth.runtime_ready = original


def pip_unusable(base):
    return _pip_error(0, b"Collecting onnxruntime\nSuccessfully installed onnxruntime-1.0\n")


def pip_failed(base):
    _check(_pip_error(1, b"ERROR: no matching distribution\n"), ["ERROR: no matching distribution"])


def test_1(base):
    _check(read_only_folder(base), ["another", "folder"], ["internet", "Errno"])


def test_2(base):
    _check(disk_full(base), ["disk"], ["internet"])


def test_5(base):
    _check(pip_unusable(base), ["again"], ["Successfully installed"])


def polish_1(base):
    _check(read_only_folder(base), ["inny folder"], ("internet", "Errno") + ENGLISH)


def polish_2(base):
    _check(disk_full(base), ["dysk"], ("internet",) + ENGLISH)


def polish_5(base):
    _check(pip_unusable(base), unwanted=ENGLISH)


def _language(code):
    view = bpy.context.preferences.view
    view.language = code
    view.use_translate_interface = True


def run():
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            del os.environ[name]
    bpy.context.preferences.system.use_online_access = True
    assert bpy.app.online_access, "online access is off"
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d" % server.server_address[1]
    i18n.register()
    original_env = os.environ.get(depth.ENV_DEPTH)
    failed = []
    try:
        for language, tests in (
                ("en_US", (test_1, test_2, closed_port, broken_connection, bad_checksum,
                           good_download, test_5, pip_failed)),
                ("pl_PL", (polish_1, polish_2, polish_5))):
            _language(language)
            if language == "pl_PL":
                assert i18n.tr("Already installed") != "Already installed", "no Polish translation"
            for test in tests:
                folder = tempfile.mkdtemp(prefix="autotrack_test_")
                os.environ[depth.ENV_DEPTH] = folder
                try:
                    test(base)
                    print("ok   %s" % test.__name__)
                except Exception as ex:
                    failed.append(test.__name__)
                    print("FAIL %s: %r" % (test.__name__, ex))
                finally:
                    shutil.rmtree(folder, ignore_errors=True)
    finally:
        depth.MODELS.pop(KEY, None)
        if original_env is None:
            os.environ.pop(depth.ENV_DEPTH, None)
        else:
            os.environ[depth.ENV_DEPTH] = original_env
        i18n.unregister()
        server.shutdown()
        server.server_close()
    assert not failed, "failed: %s" % ", ".join(failed)


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    print("model_install_messages PASSED")
