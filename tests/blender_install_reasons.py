"""Blender test: a failed model download or runtime install tells the user the real reason.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 --python tests/blender_install_reasons.py
"""

import os
import re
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

KEY = "TEST"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_error(int(self.path.strip("/")))

    def log_message(self, *args):
        pass


def _closed_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _error(setup):
    """The text of the PipelineError of a setup run, or None when it succeeded."""
    try:
        for _ in setup.run():
            pass
    except PipelineError as ex:
        return str(ex)
    return None


def _fetch_error(url):
    depth.MODELS[KEY] = {"file": "test.onnx", "kind": "dav2", "size_mb": 1, "label": "Test model",
                         "url": url, "bytes": 5, "sha256": "0" * 64}
    return _error(depth.DepthSetup(runtime=False, model=KEY))


def _install_error():
    original = (depth.nvidia_linux, depth.runtime_ready)
    depth.nvidia_linux = lambda: False
    depth.runtime_ready = lambda: False
    try:
        return _error(depth.DepthSetup(runtime=True))
    finally:
        depth.nvidia_linux, depth.runtime_ready = original


def _has(text, word):
    assert word.lower() in text.lower(), "missing %r in: %s" % (word, text)


def _has_not(text, word):
    assert word.lower() not in text.lower(), "unwanted %r in: %s" % (word, text)


def _number(text, number):
    assert re.search(r"\b%d\b" % number, text), "missing number %d in: %s" % (number, text)


def gone(code):
    def test(base, polish):
        text = _fetch_error("%s/%d" % (base, code))
        assert text is not None, "no error"
        _number(text, code)
        _has_not(text, "internet")
        if polish:
            _has(text, "serwer")
            _has(text, "zaktualizuj")
        else:
            _has(text, "server")
            assert re.search(r"no longer|not [^.]*any ?more", text, re.I), "does not say the file is gone: %s" % text
            _has(text, "update the add-on")
    return test


def busy(code):
    def test(base, polish):
        text = _fetch_error("%s/%d" % (base, code))
        assert text is not None, "no error"
        _number(text, code)
        _has_not(text, "internet")
        _has(text, "później" if polish else "later")
    return test


def closed_port(base, polish):
    text = _fetch_error("http://127.0.0.1:%d/ok" % _closed_port())
    assert text is not None, "no error"
    _has(text, "internet")


def pip_offline(base, polish):
    saved = dict(os.environ)
    for name in list(os.environ):
        if name.startswith("PIP_"):
            del os.environ[name]
    os.environ.update(PIP_INDEX_URL="http://127.0.0.1:%d/simple" % _closed_port(),
                      PIP_RETRIES="0", PIP_CONFIG_FILE=os.devnull)
    try:
        text = _install_error()
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert text is not None, "no error"
    _has(text, "internet")


def pip_silent(base, polish):
    script = os.path.join(os.environ[depth.ENV_DEPTH], "silent_python")
    with open(script, "w") as fh:
        fh.write("#!/bin/sh\nexit 3\n")
    os.chmod(script, 0o700)
    original = depth.python_program
    depth.python_program = lambda: script
    try:
        text = _install_error()
    finally:
        depth.python_program = original
    assert text is not None, "no error"
    assert not text.rstrip(" .").endswith(":"), "nothing after the colon: %r" % text
    _number(text, 3)


CASES = (("1 http_404", gone(404)), ("1 http_410", gone(410)),
         ("2 http_503", busy(503)), ("2 http_429", busy(429)),
         ("3 closed_port", closed_port), ("4 pip_offline", pip_offline), ("5 pip_silent", pip_silent))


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
        for language in ("en_US", "pl_PL"):
            _language(language)
            polish = language == "pl_PL"
            if polish:
                assert i18n.tr("Already installed") != "Already installed", "no Polish translation"
            for name, test in CASES:
                label = "%s %s" % (name, language)
                folder = tempfile.mkdtemp(prefix="autotrack_test_")
                os.environ[depth.ENV_DEPTH] = folder
                try:
                    test(base, polish)
                    print("ok   %s" % label)
                except Exception as ex:
                    failed.append(label)
                    print("FAIL %s: %r" % (label, ex))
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
    sys.dont_write_bytecode = True
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    print("install_reasons PASSED")
