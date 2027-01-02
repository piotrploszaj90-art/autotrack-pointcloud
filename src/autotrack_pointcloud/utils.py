# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared helpers: clip lookup, logging, clip-editor context handling."""

import errno
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile

import bpy
from .i18n import tr
import numpy as np

# Frames of track path drawn in the Movie Clip Editor while tracking.
TRACK_PATH_FRAMES = 10
# Blender keeps decoded frames of the clip in a cache of up to 4 GB by default.
# Tracking reads the footage in order, so a smaller cache costs little time and
# keeps long shots from filling the memory. The old limit is restored afterwards.
CACHE_LIMIT_MB = 1024


class PipelineError(Exception):
    """A problem the user should be told about (not a bug)."""


class RunState:
    """Progress of the running Track & Solve job (drawn by the panels)."""
    running = False
    progress = 0.0
    message = ""
    # Ends the running job when the add-on is disabled or reloaded under it.
    abort = None


def abort_running_job():
    """Stop a running job and give back what it holds (timer, clip editor, cache limit)."""
    abort, RunState.abort = RunState.abort, None
    if abort is not None:
        try:
            abort()
        except Exception as ex:  # never fail while unregistering
            log("could not stop the running job:", ex)
    RunState.running = False
    RunState.progress = 0.0
    RunState.message = ""


def child_command(args):
    """Command line of a helper program that must not outlive Blender.

    On Linux the program gets SIGKILL when Blender dies (crash, kill): Popen
    runs from Blender's main thread, so 'setpriv --pdeathsig' ties it to Blender.
    """
    if sys.platform.startswith("linux"):
        setpriv = shutil.which("setpriv")
        if setpriv:
            return [setpriv, "--pdeathsig", "KILL", "--"] + list(args)
    return list(args)


def stop_program(proc):
    """Kill a running helper program together with the programs it started."""
    if proc.poll() is not None:
        return  # already reaped: its PID may belong to another process by now
    try:
        if os.name == "nt":
            _kill_tree_windows(proc)
        else:
            children = _descendants(proc.pid)  # before the kill re-parents them
            proc.kill()
            for pid in children:
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def _descendants(root):
    """PIDs of all programs started below `root`; empty when 'ps' cannot tell."""
    children = {}
    try:
        done = subprocess.run(["ps", "-A", "-o", "pid=", "-o", "ppid="], capture_output=True, timeout=5)
        if done.returncode != 0:
            return []
        for line in done.stdout.splitlines():
            pid, parent = map(int, line.split())
            children.setdefault(parent, []).append(pid)
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    found, queue, seen = [], [root], {root}
    while queue:
        for pid in children.get(queue.pop(), ()):
            if pid > 1 and pid != os.getpid() and pid not in seen:
                seen.add(pid)
                queue.append(pid)
                found.append(pid)
    return found


def _kill_tree_windows(proc):
    try:
        done = subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                              timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if done.returncode == 0:
            return
    except (OSError, subprocess.SubprocessError):
        pass
    proc.kill()


def log(*args):
    print("[AutoTrack]", *args)


def work_base(folder, env_name):
    """Absolute folder for the large temporary files of a job (frames, COLMAP database, depth jobs).

    `folder` is the Work Folder of the preferences, `env_name` an environment
    variable that overrides it. Without either, Windows uses the system
    temporary folder; Linux and macOS use the user's cache folder, because
    /tmp is often kept in RAM (tmpfs) and a long clip needs several GB.
    """
    base = folder or os.environ.get(env_name, "")
    if base:
        return os.path.abspath(os.path.expanduser(bpy.path.abspath(base)))
    if sys.platform == "win32":
        return tempfile.gettempdir()
    if sys.platform == "darwin":
        cache = os.path.expanduser("~/Library/Caches")
    else:
        cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(cache, "autotrack")


def make_job_folder(base, path):
    """Create the folder of a job; `base` is the Work Folder named to the user when it cannot be used."""
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as ex:
        if ex.errno == errno.ENOSPC:
            raise
        raise PipelineError(tr("Cannot write to the Work Folder %s (%s). Choose a different Work Folder in the "
                               "add-on preferences and try again") % (base, ex.strerror or ex)) from None
    return path


# A phone or camera connected over USB (MTP/PTP), as Linux desktops mount it (GNOME gvfs, KDE kio-fuse).
_DEVICE_MOUNT = re.compile(r"[\\/](?:gvfs[\\/](?:mtp|gphoto2|afc):|kio-fuse-[^\\/]+[\\/](?:mtp|gphoto2|afc)[\\/])")


def clip_path(clip):
    """Absolute path of a clip's file (the first image of a sequence)."""
    return os.path.normpath(bpy.path.abspath(clip.filepath, library=clip.library))


def on_device(path):
    """True for a file on a phone or camera reached over USB rather than on a disk."""
    return _DEVICE_MOUNT.search(path) is not None


def _has_frame(path):
    """Whether the folder of path still holds a frame of its image series."""
    folder, name = os.path.split(path)
    # The frame number is the last run of digits before the extension; a name without one stands alone.
    stem, ext = os.path.splitext(name)
    parts = re.fullmatch(r'(.*?)(?:\d+)(\D*)', stem, re.DOTALL)
    pattern = re.compile(re.escape(parts[1]) + r'\d+' + re.escape(parts[2] + ext) if parts else re.escape(name))
    try:
        with os.scandir(folder) as entries:
            return any(pattern.fullmatch(entry.name) and entry.is_file() for entry in entries)
    except OSError:
        return False


def missing_file(clip, last_frame):
    """Name of the file whose absence ends an image sequence, when work up to last_frame (a clip
    frame) reaches that end and the series goes on in the folder. Else None."""
    if clip.source != 'SEQUENCE' or last_frame < clip.frame_duration:
        return None
    folder, name = os.path.split(clip_path(clip))
    stem, ext = os.path.splitext(name)
    parts = re.fullmatch(r'(.*?)(\d+)(\D*)', stem, re.DOTALL)
    if parts is None:
        return None
    head, digits, tail = parts[1], parts[2], parts[3] + ext
    pattern = re.compile(re.escape(head) + r'(\d{%d})' % len(digits) + re.escape(tail))
    try:
        with os.scandir(folder) as entries:
            matches = (pattern.fullmatch(entry.name) for entry in entries if entry.is_file())
            numbers = {int(match[1]) for match in matches if match}
    except OSError:
        return None
    number = int(digits) + max(0, clip.frame_offset)
    while number in numbers:
        number += 1
    if number > max(numbers, default=0):
        return None
    return "%s%0*d%s" % (head, len(digits), number, tail)


def footage_problem(clip):
    """Why the clip's footage cannot be read now, or None when it can."""
    path = clip_path(clip)
    readable = _has_frame(path) if clip.source == 'SEQUENCE' else os.path.isfile(path)
    if readable:
        return None
    if on_device(path):
        return (tr("The video is on a phone or camera that cannot be read now (disconnected cable or locked "
                   "phone?). Connect and unlock the device or copy the video to disk and open it from there"))
    return tr("Missing video file: %s") % path


def get_settings(context):
    return context.scene.autotrack_pc


def get_clip(context):
    """The movie clip the add-on should work on, or None."""
    space = context.space_data
    if space is not None and space.type == 'CLIP_EDITOR' and space.clip is not None:
        return space.clip
    scene = context.scene
    settings = scene.autotrack_pc
    if settings.clip is not None:
        return settings.clip
    if scene.active_clip is not None:
        return scene.active_clip
    screen = context.screen
    if screen is not None:
        for area in screen.areas:
            if area.type == 'CLIP_EDITOR' and area.spaces.active.clip is not None:
                return area.spaces.active.clip
    if len(bpy.data.movieclips) == 1:
        return bpy.data.movieclips[0]
    return None


def camera_tracking_object(clip):
    """Return (index, object) of the camera tracking object of a clip."""
    objects = clip.tracking.objects
    for i, ob in enumerate(objects):
        if ob.is_camera:
            return i, ob
    return 0, objects[0]


def redraw_all(types=('VIEW_3D', 'CLIP_EDITOR')):
    wm = bpy.context.window_manager
    if wm is None:
        return
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type in types:
                area.tag_redraw()


def scene_has_object(scene, ob):
    if ob is None:
        return False
    try:
        return scene.objects.get(ob.name) == ob
    except ReferenceError:
        return False


class ClipContext:
    """Provides a Movie Clip Editor area for the clip operators.

    Uses the current area when it already is a clip editor, otherwise any clip
    editor of the window, otherwise it temporarily turns an area into one and
    restores it in release().
    """

    def __init__(self, context, clip):
        self.clip = clip
        self.window = context.window
        if self.window is None:
            self.window = context.window_manager.windows[0]
        self._area_ptr = None
        self._restore_ui_type = None
        self._restore_space = None
        self._restore_cache_limit = None
        self._restore_proxy_size = None

    def acquire(self, context):
        screen = self.window.screen
        area = None
        ctx_area = context.area
        if ctx_area is not None and ctx_area.type == 'CLIP_EDITOR':
            area = ctx_area
        if area is None:
            for a in screen.areas:
                if a.type == 'CLIP_EDITOR':
                    area = a
                    break
        if area is None:
            area = ctx_area
            if area is None:
                area = max(screen.areas, key=lambda a: a.width * a.height)
            self._restore_ui_type = area.ui_type
            area.ui_type = 'CLIP_EDITOR'
        self._area_ptr = area.as_pointer()
        system = bpy.context.preferences.system
        if self._restore_cache_limit is None:
            self._restore_cache_limit = system.memory_cache_limit
            system.memory_cache_limit = min(self._restore_cache_limit, CACHE_LIMIT_MB)
        space = area.spaces.active
        if self._restore_ui_type is None:
            self._restore_space = (space.mode, space.view)
        space.clip = self.clip
        space.mode = 'TRACKING'
        space.view = 'CLIP'
        # Detection and tracking read the frames the editor previews, so a
        # reduced proxy size would change the results (or find no frames at all
        # when the proxy files are missing). Work on full frames.
        if self._restore_proxy_size is None:
            self._restore_proxy_size = space.clip_user.proxy_render_size
        space.clip_user.proxy_render_size = 'FULL'
        # Keep the editor readable while many tracks are alive: disabled markers
        # (the ends of lost tracks) and long track paths turn it into a tangle.
        # These are display settings only; the results do not depend on them.
        space.show_disabled = False
        space.path_length = TRACK_PATH_FRAMES
        return area

    @property
    def converted(self):
        return self._restore_ui_type is not None

    def area(self):
        screen = self.window.screen
        for a in screen.areas:
            if a.as_pointer() == self._area_ptr:
                return a
        return None

    def space(self):
        area = self.area()
        return area.spaces.active if area is not None else None

    def override(self):
        area = self.area()
        if area is None or area.type != 'CLIP_EDITOR':
            raise RuntimeError(tr("The Movie Clip Editor used for tracking was closed"))
        region = None
        for r in area.regions:
            if r.type == 'WINDOW':
                region = r
                break
        return bpy.context.temp_override(window=self.window, screen=self.window.screen, area=area, region=region)

    def tag_redraw(self):
        area = self.area()
        if area is not None:
            area.tag_redraw()

    def release(self):
        if self._restore_cache_limit is not None:
            try:
                bpy.context.preferences.system.memory_cache_limit = self._restore_cache_limit
            except Exception as ex:  # Never fail while cleaning up.
                log("could not restore the memory cache limit:", ex)
            self._restore_cache_limit = None
        area = self.area()
        if area is None:
            return
        # Before the ui_type: a converted area is no clip editor afterwards.
        if self._restore_proxy_size is not None and area.type == 'CLIP_EDITOR':
            try:
                area.spaces.active.clip_user.proxy_render_size = self._restore_proxy_size
            except Exception as ex:  # Never fail while cleaning up.
                log("could not restore the proxy preview size:", ex)
            self._restore_proxy_size = None
        try:
            if self._restore_ui_type is not None:
                area.ui_type = self._restore_ui_type
            elif self._restore_space is not None and area.type == 'CLIP_EDITOR':
                space = area.spaces.active
                space.mode, space.view = self._restore_space
        except Exception as ex:  # Never fail while cleaning up.
            log("could not restore the editor:", ex)
        self._restore_ui_type = None
        self._restore_space = None


def marker_arrays(track):
    """Return (frames, coords, enabled) NumPy arrays for all markers of a track."""
    markers = track.markers
    count = len(markers)
    frames = np.empty(count, dtype=np.int32)
    coords = np.empty(count * 2, dtype=np.float32)
    mute = np.empty(count, dtype=bool)
    markers.foreach_get("frame", frames)
    markers.foreach_get("co", coords)
    markers.foreach_get("mute", mute)
    return frames, coords.reshape(count, 2), ~mute


def gather_positions(tracks, sfra, efra, width, height):
    """(tracks, frames, 2) pixel positions, NaN where a track is not tracked."""
    n_frames = efra - sfra + 1
    positions = np.full((len(tracks), n_frames, 2), np.nan, dtype=np.float32)
    size = np.array([width, height], dtype=np.float32)
    for i, track in enumerate(tracks):
        frames, coords, enabled = marker_arrays(track)
        ok = enabled & (frames >= sfra) & (frames <= efra)
        positions[i, frames[ok] - sfra] = coords[ok] * size
    return positions
