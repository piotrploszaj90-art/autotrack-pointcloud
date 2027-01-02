# SPDX-License-Identifier: GPL-3.0-or-later
"""Depth mesh: a solid, coloured surface of the filmed scene.

Key frames of the solved shot go through an AI depth model (Depth Anything)
in a separate process (depth_worker.py, run with Blender's own Python). Their
depth is scaled to the camera solve with the solved points and fused into one
mesh, which is placed next to the point cloud under the AutoTrack root, so it
lines up with the footage in camera view and follows Orient Scene.

ONNX Runtime and the model are not part of the add-on. The add-on
preferences (or the panel) download them into the depth folder.
"""

import errno
import hashlib
import importlib.machinery
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import urllib.error
import urllib.request

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .i18n import tr
from . import geometry
from . import gpu_memory
from . import scene_setup
from . import upright
from . import wall_objects
from .utils import PipelineError, camera_tracking_object, child_command, log, make_job_folder, scene_has_object, stop_program, work_base
from .workspace_cleanup import keep_workspace, mark_temporary_workspace, remove_old_job_folders

WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "depth_worker.py")
ENV_DEPTH = "AUTOTRACK_DEPTH"
ENV_WORKSPACE = "AUTOTRACK_COLMAP_WORKSPACE"
MESH_NAME = "AutoTrack Depth Mesh"
# The scene is turned upright after the depth mesh only when its walls and floor agree on it.
UPRIGHT_MIN_CONFIDENCE = 0.5
# The camera vertical replaces the scene's only when they differ by more than this (degrees).
UPRIGHT_CAMERA_MIN_TURN = 8.0
UPRIGHT_MIN_TURN = 0.5  # degrees
MATERIAL_NAME = "AutoTrack Depth Mesh"
COLOR_ATTR = "Col"
RUNTIME_PACKAGE = "onnxruntime-directml" if sys.platform == "win32" else "onnxruntime"
# Linux with an NVIDIA driver: the CUDA build of ONNX Runtime together with
# NVIDIA's CUDA and cuDNN libraries from PyPI (no CUDA toolkit needed).
GPU_RUNTIME_REQUIREMENT = "onnxruntime-gpu[cuda,cudnn]"
GPU_RUNTIME_MB = 1500        # download
GPU_RUNTIME_DISK_MB = 2500   # installed
CPU_RUNTIME_MB = 30
# The CUDA 13 libraries of the GPU runtime need at least this NVIDIA driver.
MIN_NVIDIA_DRIVER = 580
# Estimated free memory needed on the card before the depth worker may use it.
# Cautious guess, not measured yet.
DEPTH_GPU_MIN_FREE_MB = 2500
# The models are pinned to a commit of their repository, so that the exact
# size and SHA-256 below stay valid; a damaged or partial file is not "installed".
MODELS = {
    'LARGE': {
        "file": "da3_mono_large_fp16.onnx", "kind": "da3", "size_mb": 656,
        "label": "Depth Anything 3 Large",
        "url": "https://huggingface.co/Jens-Duttke/Depth-Anything-3-MONO-ONNX/resolve/"
               "17ee0593a09b26b69e0922f1e794fa32b025349e/da-v3-mono-large_fp16_opset21_optimized.onnx",
        "bytes": 687732291,
        "sha256": "33f7e4e609bb13ba7874edcc274a92a6ca5cbea8d1c54abeb1dbb2e7441fb764",
    },
    'SMALL': {
        "file": "dav2_small.onnx", "kind": "dav2", "size_mb": 95,
        "label": "Depth Anything 2 Small",
        "url": "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/"
               "4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx",
        "bytes": 99060839,
        "sha256": "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
    },
}
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
_PROGRESS = re.compile(rb"AT_PROGRESS ([0-9.]+) ([^\r\n]*)")
_ERROR = re.compile(rb"AT_ERROR ([^\r\n]*)")
_DONE = re.compile(rb"AT_DONE ([^\r\n]*)")


# ---------------------------------------------------------------------------
# Where the runtime and the models live
# ---------------------------------------------------------------------------

def _preferences():
    try:
        return bpy.context.preferences.addons[__package__].preferences
    except (KeyError, AttributeError):
        return None


def depth_folder(create=False):
    """Folder with ONNX Runtime (site-packages) and the models."""
    prefs = _preferences()
    hint = getattr(prefs, "depth_dir", "") or os.environ.get(ENV_DEPTH, "")
    if hint:
        # Subprocesses (pip, the depth worker) run in other folders: pass absolute paths only.
        folder = os.path.abspath(os.path.expanduser(bpy.path.abspath(hint)))
    else:
        try:
            folder = bpy.utils.extension_path_user(__package__, path="depth", create=create)
        except (ValueError, TypeError, AttributeError):  # installed as a legacy add-on
            folder = os.path.join(bpy.utils.user_resource('DATAFILES'), "autotrack_depth")
    folder = os.path.normpath(folder)
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def _runtime_tag():
    """Platform and Python of this Blender, e.g. linux_x86_64-cp313."""
    return "%s-cp%d%d" % (re.sub(r"[^A-Za-z0-9]+", "_", sysconfig.get_platform()), *sys.version_info[:2])


def _has_runtime(folder):
    """True when `folder` holds an ONNX Runtime built for this platform and Python.

    A depth folder can be shared between Windows and Linux, or used by two
    Blender versions with different Pythons: a runtime of the other system
    must not count as installed.
    """
    capi = os.path.join(folder, "onnxruntime", "capi")
    try:
        names = os.listdir(capi)
    except OSError:
        return False
    suffixes = importlib.machinery.EXTENSION_SUFFIXES
    if not any(n.startswith("onnxruntime_pybind11_state") and n.endswith(tuple(suffixes)) for n in names):
        return False
    python = "cp%d%d" % sys.version_info[:2]
    system = "win" if sys.platform == "win32" else ("macosx" if sys.platform == "darwin" else "linux")
    tags = []
    try:
        for entry in os.listdir(folder):
            if entry.startswith("onnxruntime") and entry.endswith(".dist-info"):
                with open(os.path.join(folder, entry, "WHEEL"), encoding="utf-8") as fh:
                    tags += [ln.split(":", 1)[1].strip() for ln in fh if ln.startswith("Tag:")]
    except OSError:
        pass
    # A tag is python-abi-platform, e.g. cp313-cp313-manylinux_2_28_x86_64 or cp313-cp313-win_amd64.
    return not tags or any((t.startswith(python + "-") or t.startswith("py3-")) and system in t.split("-")[-1]
                           for t in tags)


def site_packages():
    """The runtime folder: the shared 'site-packages' when it fits this system, else one per platform and Python."""
    base = depth_folder()
    shared = os.path.join(base, "site-packages")
    if _has_runtime(shared):
        return shared
    own = os.path.join(base, "site-packages-" + _runtime_tag())
    if _has_runtime(own) or os.path.isdir(os.path.join(shared, "onnxruntime")):
        return own
    return shared


def runtime_ready():
    return _has_runtime(site_packages())


def nvidia_driver_version():
    """Major version of the loaded NVIDIA kernel driver on Linux, or 0."""
    try:
        with open("/proc/driver/nvidia/version", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return 0
    match = re.search(r"Kernel Module[^\n]*?\s(\d+)\.\d+", text) or re.search(r"\s(\d{3,})\.\d+\.\d+\s", text)
    return int(match.group(1)) if match else 0


def nvidia_linux():
    """True on Linux with an NVIDIA card the CUDA build of ONNX Runtime can use:
    the driver is loaded, new enough for CUDA 13, and its device is accessible
    (not hidden by a container or a sandbox)."""
    if not sys.platform.startswith("linux"):
        return False
    if nvidia_driver_version() < MIN_NVIDIA_DRIVER:
        return False
    return os.access("/dev/nvidiactl", os.R_OK | os.W_OK)


def gpu_runtime_ready():
    """True when the installed ONNX Runtime is the CUDA build and NVIDIA's libraries are next to it."""
    folder = site_packages()
    try:
        names = os.listdir(os.path.join(folder, "onnxruntime", "capi"))
    except OSError:
        return False
    return (any(n.startswith("libonnxruntime_providers_cuda") for n in names)
            and os.path.isdir(os.path.join(folder, "nvidia")))


def runtime_size_mb():
    """Download size of the runtime the setup would install on this computer."""
    return GPU_RUNTIME_MB if nvidia_linux() else CPU_RUNTIME_MB


# Free GPU MB that made gpu_providers skip the card this call, or None.
_GPU_SKIP_FREE_MB = None


def gpu_providers(settings):
    """ONNX Runtime execution providers for the depth worker, best first."""
    global _GPU_SKIP_FREE_MB
    _GPU_SKIP_FREE_MB = None
    if settings.depth_use_gpu:
        if sys.platform == "win32":
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
        if nvidia_linux() and gpu_runtime_ready():
            free_mb = gpu_memory.free_memory_mb()
            if not gpu_memory.enough_memory(DEPTH_GPU_MIN_FREE_MB, free_mb):
                _GPU_SKIP_FREE_MB = free_mb
                return ["CPUExecutionProvider"]
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def model_path(key):
    return os.path.join(depth_folder(), "models", MODELS[key]["file"])


def model_ready(key):
    path = model_path(key)
    try:
        size = os.path.getsize(path)
    except OSError:
        return False
    expected = MODELS[key].get("bytes")
    return size == expected if expected else size > 1_000_000


def ready(settings):
    return runtime_ready() and model_ready(settings.depth_model)


def python_program():
    """Blender's own Python interpreter (it has numpy)."""
    exe = sys.executable
    if exe and os.path.isfile(exe) and os.path.basename(exe).lower().startswith("python"):
        return exe
    version = "%d.%d" % bpy.app.version[:2]
    base = os.path.dirname(bpy.app.binary_path)
    bin_dirs = [os.path.join(base, version, "python", "bin"),
                os.path.join(os.path.dirname(base), "Resources", version, "python", "bin")]
    for folder in bin_dirs:
        if os.path.isdir(folder):
            for name in sorted(os.listdir(folder)):
                if name.lower().startswith("python") and not name.endswith(".dll"):
                    return os.path.join(folder, name)
    raise PipelineError(tr("Blender Python not found"))


# ---------------------------------------------------------------------------
# Running a helper program
# ---------------------------------------------------------------------------

class _Job:
    """A program running in the background whose output goes to a log file."""

    def __init__(self, args, log_path, cwd=None, env=None):
        self.log_path = log_path
        self.handle = open(log_path, "wb")
        try:
            self.proc = subprocess.Popen(child_command(args), stdout=self.handle, stderr=subprocess.STDOUT,
                                         cwd=cwd, env=env, creationflags=_NO_WINDOW)
        except OSError:
            self.handle.close()
            raise

    def running(self):
        return self.proc.poll() is None

    def tail(self, size=6000):
        try:
            with open(self.log_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - size))
                return fh.read()
        except OSError:
            return b""

    def finish(self):
        code = self.proc.returncode
        self.handle.close()
        return code

    def stop(self):
        stop_program(self.proc)
        if not self.handle.closed:
            self.handle.close()


def _last_line(text, limit=3):
    lines = [ln.strip() for ln in text.decode("utf-8", "replace").splitlines() if ln.strip()]
    return " | ".join(lines[-limit:])


# no package found for this Python, or no connection
_PIP_NO_PACKAGE = ("no matching distribution", "from versions: none", "newconnectionerror",
                   "failed to establish a new connection", "connecttimeouterror", "readtimeouterror",
                   "read timed out", "connection broken", "connection refused", "connection reset",
                   "proxyerror", "name resolution", "getaddrinfo failed")


def _pip_reason(code, tail):
    """Why pip failed, in the user's words."""
    # a retried connection that later worked is not the reason
    text = "\n".join(ln for ln in tail.decode("utf-8", "replace").lower().splitlines()
                     if not ln.lstrip().startswith("warning: retrying"))
    if any(sign in text for sign in _PIP_NO_PACKAGE):
        return tr("Check the internet connection. If it works, ONNX Runtime may have no version for this Blender (%s)") % _last_line(tail)
    return _last_line(tail) or tr("pip stopped without a message (exit code %s)") % code


# ---------------------------------------------------------------------------
# Installing the runtime and downloading the models
# ---------------------------------------------------------------------------

def _remove_stale_parts(path, age=600.0):
    """Delete temporary files of earlier, interrupted downloads of `path` (not of a download still running)."""
    folder, base = os.path.split(path)
    now = time.time()
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        if name.startswith(base + ".") and name.endswith(".part"):
            part = os.path.join(folder, name)
            try:
                if now - os.path.getmtime(part) > age:
                    os.remove(part)
            except OSError:
                pass


_NO_SPACE = (errno.ENOSPC, errno.EDQUOT)
_NO_WRITE = (errno.EACCES, errno.EPERM, errno.EROFS)


class _Download(threading.Thread):
    def __init__(self, url, path, size=0, sha256=""):
        super().__init__(daemon=True)
        self.url = url
        self.path = path
        self.size = size
        self.sha256 = sha256
        self.total = 0
        self.done = 0
        self.error = None
        self.errno = None
        self.http = None
        self.cancel = False

    def run(self):
        # Every download writes its own temporary file: a cancelled download that
        # is still blocked in a read must not remove the file of the next attempt.
        part = None
        try:
            fd, part = tempfile.mkstemp(dir=os.path.dirname(self.path),
                                        prefix=os.path.basename(self.path) + ".", suffix=".part")
            digest = hashlib.sha256()
            request = urllib.request.Request(self.url, headers={"User-Agent": "AutoTrack-Blender-add-on"})
            with os.fdopen(fd, "wb") as fh, urllib.request.urlopen(request, timeout=60) as response:
                self.total = int(response.headers.get("Content-Length") or 0) or self.size
                while not self.cancel:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    digest.update(chunk)
                    self.done += len(chunk)
            if self.cancel:
                os.remove(part)
                return
            if self.total and self.done != self.total:
                raise OSError("download incomplete (%d of %d bytes)" % (self.done, self.total))
            if self.size and self.done != self.size:
                raise OSError("the file has %d bytes instead of %d" % (self.done, self.size))
            if self.sha256 and digest.hexdigest() != self.sha256:
                raise OSError("the file is damaged (SHA-256 does not match)")
            try:  # mkstemp makes the file private; a model folder can be shared
                mask = os.umask(0)
                os.umask(mask)
                os.chmod(part, 0o666 & ~mask)
            except OSError:
                pass
            os.replace(part, self.path)
        except Exception as ex:
            self.error = str(ex)
            if isinstance(ex, urllib.error.HTTPError):
                self.http = ex.code
            # urllib keeps a network errno in .reason; SSLError numbers are not system errnos.
            if not isinstance(ex, ssl.SSLError):
                self.errno = getattr(ex, "errno", None)
            if part is not None:
                try:
                    os.remove(part)
                except OSError:
                    pass


class DepthSetup:
    """Installs ONNX Runtime and/or downloads a model. Same interface as the pipelines."""

    def __init__(self, runtime=True, model=None, gpu=None):
        self.runtime = runtime
        self.model = model
        # gpu: None = the CUDA runtime on a fresh install on Linux with an NVIDIA
        # driver; True = also replace an installed processor-only runtime.
        self.gpu = gpu
        self.progress = 0.0
        self.message = ""
        self.summary = ""
        self.succeeded = False
        self._job = None
        self._download = None

    def _status(self, progress, message):
        self.progress = progress
        self.message = message

    def _wants_gpu(self):
        if not nvidia_linux() or gpu_runtime_ready():
            return False
        return self.gpu is True or (self.gpu is None and not runtime_ready())

    def run(self):
        try:
            want_gpu = self.runtime and self._wants_gpu()
            missing = ((self.runtime and (want_gpu or not runtime_ready()))
                       or (self.model and not model_ready(self.model)))
            if missing and not bpy.app.online_access:
                raise PipelineError(tr("Online access is off: allow it in Preferences > System > Network"))
            folder = depth_folder(create=True)
            done = []
            if want_gpu:
                try:
                    yield from self._install(folder, gpu=True)
                    done.append("ONNX Runtime for NVIDIA graphics cards (CUDA)")
                except PipelineError as ex:
                    if runtime_ready():
                        raise
                    log("the CUDA runtime failed (%s), installing the processor-only runtime" % ex)
                    yield from self._install(folder)
                    done.append("ONNX Runtime (processor only, the CUDA build failed: %s)" % ex)
            elif self.runtime and not runtime_ready():
                yield from self._install(folder)
                done.append("ONNX Runtime")
            if self.model and not model_ready(self.model):
                yield from self._fetch(self.model)
                done.append(MODELS[self.model]["label"])
            self.summary = (tr("Installed: %s") % ", ".join(done)) if done else tr("Already installed")
            self.succeeded = True
        except OSError as ex:
            if ex.errno in _NO_SPACE:
                raise PipelineError(tr("Not enough disk space in the depth folder %s. Free some space or choose another Depth Folder in the add-on preferences") % depth_folder())
            raise PipelineError(tr("Cannot write to the depth folder %s: %s. Choose another Depth Folder in the add-on preferences") % (depth_folder(), ex.strerror or ex))
        finally:
            if self._job is not None:
                self._job.stop()
            if self._download is not None and self._download.is_alive():
                self._download.cancel = True

    def _pip(self, folder, env, pip_args, label, log_name, seconds):
        """Run pip with Blender's Python in the background; yields while it runs, returns (code, log tail)."""
        args = [python_program(), "-I", "-m", "pip"] + pip_args
        self._job = _Job(args, os.path.join(folder, log_name), cwd=folder, env=env)
        started = time.time()
        while self._job.running():
            elapsed = time.time() - started
            self._status(min(0.3, 0.3 * elapsed / seconds), "%s (%d s)" % (label, elapsed))
            if bpy.app.background:
                time.sleep(0.1)
            yield True
        code = self._job.finish()
        tail = self._job.tail()
        self._job = None
        return code, tail

    def _gpu_packages(self, folder, env):
        """Exact versions of onnxruntime-gpu and the NVIDIA libraries it needs.

        pip resolves the dependencies in a dry run; only onnxruntime-gpu and the
        nvidia-* packages are installed afterwards (numpy and the rest of the
        dependencies are Blender's own or not needed), all in ONE pip run because
        separate runs with --target replace the shared nvidia/ folder.
        """
        report = os.path.join(folder, "tmp", "gpu_report.json")
        code, tail = yield from self._pip(
            folder, env, ["install", "--dry-run", "--quiet", "--ignore-installed", "--no-cache-dir",
                          "--report", report, GPU_RUNTIME_REQUIREMENT],
            "Resolving ONNX Runtime for NVIDIA cards", "install_resolve.log", 600.0)
        if code != 0:
            raise PipelineError(tr("Resolving the CUDA runtime failed: %s") % _pip_reason(code, tail))
        try:
            with open(report, encoding="utf-8") as fh:
                items = json.load(fh).get("install", [])
            packages = []
            for item in items:
                meta = item["metadata"]
                name = meta["name"].lower().replace("_", "-")
                if name == "onnxruntime-gpu" or name.startswith("nvidia-"):
                    packages.append("%s==%s" % (name, meta["version"]))
        except (OSError, ValueError, KeyError, TypeError) as ex:
            raise PipelineError(tr("Resolving the CUDA runtime failed: %s") % ex)
        if not any(p.startswith("onnxruntime-gpu==") for p in packages):
            raise PipelineError(tr("Resolving the CUDA runtime failed: onnxruntime-gpu has no build for this Python"))
        return packages

    def _install(self, folder, gpu=False):
        temp = os.path.join(folder, "tmp")
        os.makedirs(temp, exist_ok=True)
        env = dict(os.environ)
        # PIP_USER / PIP_REQUIRE_VIRTUALENV from the user's shell or pip.conf would make pip refuse --target.
        env.update(TMP=temp, TEMP=temp, TMPDIR=temp, PIP_NO_INPUT="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
                   PIP_USER="0", PIP_REQUIRE_VIRTUALENV="0")
        try:
            if gpu:
                free_mb = shutil.disk_usage(folder).free // 1048576
                if free_mb < GPU_RUNTIME_DISK_MB + 1000:
                    raise PipelineError(tr("Not enough disk space for the CUDA runtime (%d MB free, about %d MB needed)")
                                        % (free_mb, GPU_RUNTIME_DISK_MB + 1000))
                packages = yield from self._gpu_packages(folder, env)
                label = "Installing ONNX Runtime for NVIDIA cards, about %d MB" % GPU_RUNTIME_MB
                seconds = 600.0
            else:
                packages = [RUNTIME_PACKAGE]
                label = "Installing ONNX Runtime"
                seconds = 60.0
            target = site_packages()
            log("installing %s into %s" % (" ".join(packages), target))
            code, tail = yield from self._pip(
                folder, env, ["install", "--no-deps", "--no-cache-dir", "--upgrade", "--target", target] + packages,
                label, "install.log", seconds)
        finally:
            if self._job is not None:  # cancelled while pip runs: stop it before removing its files
                self._job.stop()
                self._job = None
            shutil.rmtree(temp, ignore_errors=True)
        if code != 0:
            raise PipelineError(tr("Installing ONNX Runtime failed: %s") % _pip_reason(code, tail))
        if not runtime_ready() or (gpu and not gpu_runtime_ready()):
            raise PipelineError(tr("ONNX Runtime was installed but does not work. Try the installation again"))

    def _fetch(self, key):
        info = MODELS[key]
        path = model_path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _remove_stale_parts(path)
        try:
            free_mb = shutil.disk_usage(os.path.dirname(path)).free // 1048576
        except OSError:
            free_mb = None  # unknown: download anyway
        if free_mb is not None and free_mb < info["size_mb"] + 100:
            raise PipelineError(tr("Not enough disk space for %s (%d MB free, about %d MB needed)")
                                % (info["label"], free_mb, info["size_mb"] + 100))
        self._download = _Download(info["url"], path, info.get("bytes", 0), info.get("sha256", ""))
        self._download.start()
        while self._download.is_alive():
            d = self._download
            total = d.total or info["size_mb"] * 1048576
            fraction = min(1.0, d.done / total)
            self._status(0.3 + 0.7 * fraction, tr("Downloading %s: %d of %d MB") % (
                info["label"], d.done // 1048576, total // 1048576))
            if bpy.app.background:
                time.sleep(0.1)
            yield True
        error, code, http = self._download.error, self._download.errno, self._download.http
        self._download = None
        if code in _NO_SPACE + _NO_WRITE:
            raise OSError(code, os.strerror(code))  # run() words it
        if http in (404, 410):
            raise PipelineError(tr("Downloading %s failed: the file is no longer on the server (HTTP error %d). Update the add-on")
                                % (info["label"], http))
        if http is not None and (http in (408, 429) or http >= 500):
            raise PipelineError(tr("Downloading %s failed: the server is not answering right now (HTTP error %d). Try again later")
                                % (info["label"], http))
        if http is not None and http >= 400:
            raise PipelineError(tr("Downloading %s failed: the server refused the request (HTTP error %d). Update the add-on or try again later")
                                % (info["label"], http))
        if error or not model_ready(key):
            raise PipelineError(tr("Downloading %s failed: %s. Check the internet connection and try again") % (info["label"], error or tr("file missing")))


# ---------------------------------------------------------------------------
# Scene data
# ---------------------------------------------------------------------------

def solved_frames(scene, clip, s):
    """Clip frames with a solved camera, and the camera positions at them (reconstruction space)."""
    path = s.path_object
    if path is not None and path.type == 'MESH':
        attr = path.data.attributes.get(scene_setup.PATH_FRAME_ATTR)
        count = len(path.data.vertices)
        if attr is not None and count >= 2 and len(attr.data) == count:
            frames = np.empty(count, dtype=np.int32)
            attr.data.foreach_get("value", frames)
            pos = np.empty(count * 3, dtype=np.float32)
            path.data.vertices.foreach_get("co", pos)
            return frames, pos.reshape(count, 3).astype(np.float64)
    if s.result_engine != 'COLMAP':
        _, tobj = camera_tracking_object(clip)
        if tobj.reconstruction.is_valid:
            frames, pos, _, _ = scene_setup.camera_arrays(clip)
            return frames, pos
    first = max(1, scene.frame_start - clip.frame_start + 1)
    last = min(clip.frame_duration, scene.frame_end - clip.frame_start + 1)
    frames = np.arange(first, last + 1, dtype=np.int32)
    return frames, None


def _capped_steps(step):
    """Steps normalised to sum 1, each at most 3 times the median step, or None when all are zero.

    A gap in the solved frames or one far-off camera would otherwise take a
    large share of the key frames' spacing and leave few for the rest.
    """
    step = np.asarray(step, dtype=np.float64)
    median = float(np.median(step)) if len(step) else 0.0
    if median > 0.0:
        step = np.minimum(step, 3.0 * median)
    total = float(step.sum())
    return step / total if total > 0.0 else None


def choose_key_frames(frames, pos, count):
    """`count` frames spread evenly over time and camera travel."""
    frames = np.asarray(frames)
    n = len(frames)
    if n <= count:
        return [int(f) for f in frames]
    step = _capped_steps(np.diff(frames))
    if step is None:
        step = np.full(n - 1, 1.0 / (n - 1))
    if pos is not None and len(pos) == n:
        travel = _capped_steps(np.linalg.norm(np.diff(pos, axis=0), axis=1))
        if travel is not None:
            step = 0.5 * step + 0.5 * travel
    cum = np.r_[0.0, np.cumsum(step)]
    targets = np.linspace(0.0, cum[-1], count)
    picked = set(np.clip(np.searchsorted(cum, targets), 0, n - 1).tolist())
    while len(picked) < count:  # several targets fell on one frame: fill the widest gaps
        order = sorted(picked)
        gaps = [(cum[b] - cum[a], a, b) for a, b in zip(order[:-1], order[1:]) if b - a > 1]
        if not gaps:
            break
        _, a, b = max(gaps)
        picked.add(int(np.clip(np.searchsorted(cum, 0.5 * (cum[a] + cum[b])), a + 1, b - 1)))
    return [int(frames[i]) for i in sorted(picked)]


def _intrinsics(clip, width, height):
    tcam = clip.tracking.camera
    w0, h0 = clip.size
    scale = width / w0 if w0 > 0 else 1.0
    fx = tcam.focal_length_pixels * scale
    aspect = tcam.pixel_aspect if tcam.pixel_aspect > 0.0 else 1.0
    ppx, ppy = tcam.principal_point_pixels
    k = [0.0, 0.0, 0.0]
    if tcam.distortion_model == 'POLYNOMIAL':
        k = [tcam.k1, tcam.k2, tcam.k3]
    else:
        log("depth mesh: the %s distortion model is treated as no distortion" % tcam.distortion_model)
    return {"fx": fx, "fy": fx * aspect, "cx": ppx * scale, "cy": (h0 - ppy) * scale, "k": k}


def _cloud_ranges(mesh):
    """Points of the cloud and the first/last frame each was seen on (0 when unknown)."""
    return scene_setup.read_cloud(mesh)[0], scene_setup.read_ranges(mesh)


# ---------------------------------------------------------------------------
# The mesh in the scene
# ---------------------------------------------------------------------------

def _material():
    mat = bpy.data.materials.get(MATERIAL_NAME)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(MATERIAL_NAME)
    if mat.node_tree is None:
        mat.use_nodes = True
    tree = mat.node_tree
    bsdf = next((n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        bsdf = tree.nodes.new('ShaderNodeBsdfPrincipled')
        out = next((n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL'), None) or \
            tree.nodes.new('ShaderNodeOutputMaterial')
        tree.links.new(bsdf.outputs[0], out.inputs[0])
    node = tree.nodes.new('ShaderNodeVertexColor')
    node.layer_name = COLOR_ATTR
    node.location = (bsdf.location.x - 300, bsdf.location.y)
    tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    rough = bsdf.inputs.get("Roughness")
    if rough is not None:
        rough.default_value = 0.9
    return mat


def make_mesh(verts, quads, colors):
    mesh = bpy.data.meshes.new(MESH_NAME)
    nv, nq = len(verts), len(quads)
    mesh.vertices.add(nv)
    mesh.vertices.foreach_set("co", np.ascontiguousarray(verts, dtype=np.float32).ravel())
    mesh.loops.add(4 * nq)
    mesh.loops.foreach_set("vertex_index", np.ascontiguousarray(quads, dtype=np.int32).ravel())
    mesh.polygons.add(nq)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 4 * nq, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    try:
        mesh.shade_smooth()
    except AttributeError:
        mesh.polygons.foreach_set("use_smooth", np.ones(nq, dtype=bool))
    rgba = np.ones((nv, 4), dtype=np.float32)
    rgba[:, :3] = geometry.srgb_to_linear(colors.astype(np.float32) / 255.0)
    attr = mesh.color_attributes.new(COLOR_ATTR, 'FLOAT_COLOR', 'POINT')
    attr.data.foreach_set("color", rgba.ravel())
    try:
        mesh.attributes.active_color_name = COLOR_ATTR
        mesh.attributes.default_color_name = COLOR_ATTR
    except AttributeError:
        pass
    mesh.materials.append(_material())
    return mesh


def set_depth_mesh(scene, clip, s, verts, quads, colors):
    coll = scene_setup.ensure_collection(scene, s)
    root = s.root_object
    if not scene_has_object(scene, root):
        raise PipelineError(tr("Missing AutoTrack main object: re-run Track & Solve"))
    mesh = make_mesh(verts, quads, colors)
    ob = s.depth_object
    if not scene_has_object(scene, ob) or ob.type != 'MESH':
        ob = bpy.data.objects.new(MESH_NAME, mesh)
        # The mesh stands for the filmed scene: in renders it only catches the shadows of added objects
        # (Cycles). A rebuilt mesh keeps the object and so the user's choice.
        ob.is_shadow_catcher = True
        coll.objects.link(ob)
        s.depth_object = ob
    else:
        old = ob.data
        if old is not None and len(old.materials) and any(m is not None for m in old.materials):
            # Keep materials the user gave the mesh (shadow catcher, holdout...).
            mesh.materials.clear()
            for mat in old.materials:
                mesh.materials.append(mat)
        ob.data = mesh
        if ob.data != mesh:  # an object in Edit Mode keeps its mesh
            bpy.data.meshes.remove(mesh)
            raise PipelineError(tr("Depth mesh is in Edit Mode: switch to Object Mode and rebuild"))
        if old is not None and old.users == 0:
            bpy.data.meshes.remove(old)
    scene_setup._reset_child(ob, root)
    s.depth_outdated = False
    s.depth_show = True  # detected walls hide it; a newly built one is to be seen
    return ob


def _camera_up(s):
    """World vertical of the camera path when it should replace the scene's, else None."""
    stored = scene_setup._stored_camera(s)
    if stored is None:
        return None
    up, reliable = geometry.level_vertical(stored[1], stored[2])
    if not reliable:
        return None
    up = (s.path_object.matrix_world.to_3x3() @ Vector(up.tolist())).normalized()
    current = Vector((0.0, 0.0, 1.0))
    if upright.angle(up, current) <= UPRIGHT_CAMERA_MIN_TURN:
        return None
    mesh = s.depth_object.data
    count = len(mesh.polygons)
    normals = np.empty(count * 3, dtype=np.float32)
    areas = np.empty(count, dtype=np.float32)
    mesh.polygons.foreach_get("normal", normals)
    mesh.polygons.foreach_get("area", areas)
    normals = normals.reshape(count, 3)
    to_local = s.depth_object.matrix_world.to_3x3().inverted_safe()
    shares = [upright.aligned_share(normals, areas, to_local @ v) for v in (up, current)]
    return np.array(up) if shares[0] >= shares[1] else None


def refine_upright(scene, s):
    """Turn the root (camera, points and mesh together) until the scene stands upright.

    The walls and the floor of the depth mesh decide when they agree on a vertical. When they do not
    (a warped mesh of dark footage), the vertical of a level-held camera is used if it is reliable,
    differs clearly from the current one and does not leave less of the mesh vertical or horizontal.
    Returns the angle in degrees, 0 when the scene was left as it was."""
    root = s.root_object
    bpy.context.view_layer.update()
    surfaces = []

    def find(up):
        surfaces[:] = wall_objects.surfaces_from_object(s.depth_object, up=tuple(up))
        return surfaces

    up, confidence = upright.estimate_up(find)
    if confidence < UPRIGHT_MIN_CONFIDENCE:
        up = _camera_up(s)
        if up is None:
            return 0.0
        find(up)  # the floor as seen with this vertical, for the pivot
    turn = upright.angle(up, (0.0, 0.0, 1.0))
    if turn <= UPRIGHT_MIN_TURN:
        return 0.0
    # Around the middle of the floor, which so stays at its height.
    floor = [surface for surface in surfaces if surface["kind"] == "floor"]
    pivot = Vector(floor[0]["corners"].mean(axis=0).tolist()) if floor else Vector((0.0, 0.0, 0.0))
    rotation = Vector(up.tolist()).rotation_difference(Vector((0.0, 0.0, 1.0))).to_matrix().to_4x4()
    root.matrix_world = Matrix.Translation(pivot) @ rotation @ Matrix.Translation(-pivot) @ root.matrix_world
    bpy.context.view_layer.update()
    return turn


def show_colors_in_solid_view(context):
    """Solid view shows the mesh colours (Attribute colour) in every 3D viewport.

    All screens of all workspaces are changed, also 3D views that are not
    shown right now (an area switched to another editor keeps its 3D view).
    """
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type != 'VIEW_3D':
                    continue
                shading = space.shading
                if shading.color_type in {'MATERIAL', 'OBJECT', 'SINGLE'}:
                    shading.color_type = 'VERTEX'
            if area.type == 'VIEW_3D':
                area.tag_redraw()


# ---------------------------------------------------------------------------
# Building the depth mesh
# ---------------------------------------------------------------------------

class DepthPipeline:
    """Build Depth Mesh. Same interface as pipeline.Pipeline (generator `run`)."""

    def __init__(self, scene, clip, settings):
        self.scene = scene
        self.clip = clip
        self.s = settings
        self.progress = 0.0
        self.message = ""
        self.summary = ""
        self.succeeded = False
        self.cancelled = False
        self.workspace = None
        self._job = None
        self.t0 = time.time()

    def _status(self, progress, message):
        self.progress = progress
        self.message = message

    def _log(self, text):
        log("%6.1fs  depth: %s" % (time.time() - self.t0, text))

    def run(self):
        try:
            yield from self._prepare()
            yield from self._frames()
            result = yield from self._worker()
            yield from self._import(result)
            self.succeeded = True
        except GeneratorExit:  # Esc: the files of a cancelled job are not needed
            self.cancelled = True
            raise
        finally:
            if self._job is not None:
                self._job.stop()
                self._job = None
            self._cleanup()

    def _prepare(self):
        s = self.s
        if not runtime_ready():
            raise PipelineError(tr("Depth model is not installed: click Install Depth Model (or use addon preferences)"))
        if not model_ready(s.depth_model):
            raise PipelineError(tr("%s is not downloaded: click Install Depth Model") % MODELS[s.depth_model]["label"])
        if not s.result_valid or not scene_has_object(self.scene, s.camera_object) or \
                not scene_has_object(self.scene, s.cloud_object):
            raise PipelineError(tr("Solve the camera first (Track & Solve)"))
        if scene_has_object(self.scene, s.depth_object) and s.depth_object.mode != 'OBJECT':
            raise PipelineError(tr("Depth mesh is in Edit Mode: switch to Object Mode first"))
        frames, pos = solved_frames(self.scene, self.clip, s)
        if len(frames) < 2:
            raise PipelineError(tr("Camera is solved on less than 2 frames"))
        self.keys = choose_key_frames(frames, pos, s.depth_frames)
        prefs = _preferences()
        base = work_base(getattr(prefs, "workspace_dir", ""), ENV_WORKSPACE)
        job_root = os.path.join(base, "autotrack_depth")
        if not s.depth_keep_files:
            removed = remove_old_job_folders(job_root)
            if removed:
                self._log("deleted old working folders (%d): %s" % (len(removed), ", ".join(removed)))
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(self.clip.name)[0])[:40] or "clip"
        workspace = os.path.join(job_root, "%s_%s" % (name, time.strftime("%Y%m%d_%H%M%S")))
        self.workspace = make_job_folder(base, workspace)
        if not s.depth_keep_files:
            mark_temporary_workspace(self.workspace)
        self._log("%d key frames of %d solved, workspace %s" % (len(self.keys), len(frames), self.workspace))
        self._status(0.01, tr("Preparing the depth mesh"))
        yield True

    def _frames(self):
        """Footage of the key frames and the camera on them."""
        scene, clip, s = self.scene, self.clip, self.s
        root, cam_ob = s.root_object, s.camera_object
        reader = scene_setup.FrameReader(clip)
        current = scene.frame_current
        self.items = []
        width = height = 0
        try:
            for n, frame in enumerate(self.keys):
                image = reader.read(frame)
                if image is None:
                    if reader.failed:
                        raise PipelineError(tr("Could not read the footage. Check that the footage file is still in its place"))
                    continue
                rgb = image[::-1, :, :3]
                if reader.is_linear:
                    rgb = geometry.linear_to_srgb(rgb)
                rgb8 = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
                height, width = rgb8.shape[:2]
                image_name = "frame_%05d.npy" % frame
                np.save(os.path.join(self.workspace, image_name), rgb8)
                # Camera relative to the root = reconstruction space of the solve.
                scene.frame_set(frame + clip.frame_start - 1)
                local = np.array(root.matrix_world.inverted() @ cam_ob.matrix_world, dtype=np.float64)
                rot = local[:3, :3] / np.linalg.norm(local[:3, :3], axis=0)
                # Blender cameras look along -Z with +Y up; the worker uses +Z forward, +Y down.
                rot_cv = (rot @ np.diag([1.0, -1.0, -1.0])).T
                trans_cv = -rot_cv @ local[:3, 3]
                self.items.append({"frame": frame, "image": image_name, "rot": rot_cv.tolist(),
                                   "trans": trans_cv.tolist()})
                self._status(0.01 + 0.14 * (n + 1) / len(self.keys),
                             tr("Reading key frame %d of %d") % (n + 1, len(self.keys)))
                yield True
        finally:
            reader.close()
            scene.frame_set(current)
        if len(self.items) < 2:
            raise PipelineError(tr("Too few keyframes could be read from video"))
        self.width, self.height = width, height

    def _worker(self):
        s = self.s
        pos, ranges = _cloud_ranges(s.cloud_object.data)
        if len(pos) < 20:
            raise PipelineError(tr("Point cloud has too few points to scale depth"))
        np.save(os.path.join(self.workspace, "points.npy"), pos.astype(np.float32))
        np.save(os.path.join(self.workspace, "ranges.npy"), ranges)
        model = MODELS[s.depth_model]
        providers = gpu_providers(s)
        job = {
            "site_packages": site_packages(),
            "model": {"path": model_path(s.depth_model), "kind": model["kind"]},
            "providers": providers,
            "width": self.width, "height": self.height,
            "camera": _intrinsics(self.clip, self.width, self.height),
            "points": "points.npy", "ranges": "ranges.npy",
            "frames": self.items,
            "fusion": {"detail": s.depth_detail, "range": s.depth_range},
            "output": "mesh.npz",
        }
        keys = scene_setup.camera_keys(s.camera_object) if s.result_engine == 'COLMAP' else None
        if keys is not None:
            # The whole path, to take a jump of its scale out. Blender cameras look along -Z with +Y up.
            at, turns, centers = keys
            np.savez(os.path.join(self.workspace, "track.npz"), frames=at - self.clip.frame_start + 1,
                     rot=np.transpose(turns @ np.diag([1.0, -1.0, -1.0]), (0, 2, 1)), centers=centers,
                     error=s.result_error)
            job["track"] = "track.npz"
        job_path = os.path.join(self.workspace, "job.json")
        with open(job_path, "w", encoding="utf-8") as fh:
            json.dump(job, fh)
        args = [python_program(), "-I", WORKER_SCRIPT, job_path]
        self._log("worker: %s" % " ".join(args))
        try:
            self._job = _Job(args, os.path.join(self.workspace, "depth.log"), cwd=self.workspace)
        except OSError as ex:
            raise PipelineError(tr("Failed to start depth process: %s") % ex)
        started = time.time()
        checked = 0.0
        while self._job.running():
            now = time.time()
            if now - checked > 0.4:
                checked = now
                found = _PROGRESS.findall(self._job.tail())
                if found:
                    fraction, text = found[-1]
                    self._status(0.15 + 0.82 * min(1.0, float(fraction)),
                                 "%s (%d s)" % (text.decode("utf-8", "replace"), now - started))
            if bpy.app.background:
                time.sleep(0.05)
            yield True
        code = self._job.finish()
        tail = self._job.tail(20000)
        self._job = None
        for line in tail.decode("utf-8", "replace").splitlines():
            if line.startswith("AT_INFO "):
                self._log(line[8:])
        errors = _ERROR.findall(tail)
        done = _DONE.findall(tail)
        if code != 0 or not done:
            if errors:
                reason = errors[-1].decode("utf-8", "replace")
            elif code is not None and code < 0:  # POSIX: killed by a signal
                reason = ("the depth process was killed (signal %d), probably out of memory: "
                          "try Detail: Medium or fewer Key Frames" % -code)
            else:
                plain = b"\n".join(ln for ln in tail.splitlines()
                                    if not ln.startswith((b"AT_PROGRESS", b"AT_INFO")))
                reason = _last_line(plain) or "the depth process stopped (exit code %s)" % code
            raise PipelineError(tr("Depth mesh failed: %s (log: %s)") % (reason, os.path.join(self.workspace, "depth.log")))
        return json.loads(done[-1].decode("utf-8", "replace"))

    def _import(self, result):
        s = self.s
        self._status(0.97, tr("Adding the depth mesh to the scene"))
        yield True
        data = np.load(os.path.join(self.workspace, "mesh.npz"))
        verts, quads, colors = data["verts"], data["quads"], data["colors"]
        if len(quads) == 0:
            raise PipelineError(tr("Depth mesh came out empty"))
        steady = result.get("track_error") is not None
        if steady:
            fixed = np.load(os.path.join(self.workspace, "steady_track.npz"))
            turns = np.transpose(fixed["rot"], (0, 2, 1)) @ np.diag([1.0, -1.0, -1.0])
            scene_setup.replace_track(self.scene, self.clip, s, turns, fixed["centers"], fixed["points"], fixed["keep"])
            s.result_error = result["track_error"]
        set_depth_mesh(self.scene, self.clip, s, verts, quads, colors)
        turned = 0.0
        if getattr(s, "upright_refine_depth", True):
            try:
                turned = refine_upright(self.scene, s)
                self._log("upright: scene turned by %.1f degrees" % turned if turned else
                          "upright: scene left as it is (upright already, or its surfaces do not agree)")
            except Exception as ex:
                self._log("upright: not checked (%s)" % ex)
        s.show_overlay = False
        faces = result["faces"]
        # How far the depths of different key frames still differ after matching them.
        s.depth_message = tr("%s triangles, %d frames, spread %.1f%%") % (
            ("%dk" % round(faces / 1000.0)) if faces >= 10000 else str(faces), result["views"],
            100.0 * result.get("agreement", result["error"]))
        if turned:
            s.depth_message += tr(", upright corrected by %.1f°") % turned
        if steady:
            s.depth_message += tr(", scale jump of the camera path corrected")
        if _GPU_SKIP_FREE_MB is not None:
            s.depth_message += tr(" GPU is busy (%d MB free): CPU was used. Close other programs to speed up") % round(_GPU_SKIP_FREE_MB)
        self.summary = tr("Depth Mesh: %s, solved points %.1f%% (%s, %.0f s)") % (
            s.depth_message, 100.0 * result["error"], "GPU" if result.get("gpu") else "CPU", time.time() - self.t0)
        self._log(self.summary)
        self._status(1.0, "Done")
        yield False

    def _cleanup(self):
        if self.workspace is None:
            return
        if self.s.depth_keep_files:
            keep_workspace(self.workspace)  # also when switched on during the run
        if (self.succeeded or self.cancelled) and not self.s.depth_keep_files:
            shutil.rmtree(self.workspace, ignore_errors=True)
            try:
                os.rmdir(os.path.dirname(self.workspace))
            except OSError:
                pass
        elif not self.succeeded:
            if not self.s.depth_keep_files:  # the footage copies are large; keep the job, points and log
                try:
                    for name in os.listdir(self.workspace):
                        if name.startswith("frame_") and name.endswith(".npy"):
                            os.remove(os.path.join(self.workspace, name))
                except OSError:
                    pass
            self._log("files kept for inspection: %s" % self.workspace)
