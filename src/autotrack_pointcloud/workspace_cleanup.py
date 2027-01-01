# SPDX-License-Identifier: GPL-3.0-or-later
"""Removing old add-on work folders (COLMAP and depth).

Folders with calculations have exactly the name ``<film>_RRRRMMDD_GGMMSS``
and lie directly in the ``autotrack_colmap`` or
``autotrack_depth`` folder in the common work folder. When a new computation
starts, we only clean up such folders of our own, older than two days.
Never touch folders of other names, links, or files.

The module does not import bpy, so it also works with regular Python for tests.
"""

import os
import re
import shutil
from datetime import datetime, timedelta

DEFAULT_MAX_AGE_DAYS = 2

# Marker of a folder created as temporary. Folders without it (kept on purpose
# by the user or made by an older add-on version) are never removed.
MARKER_NAME = ".autotrack_tymczasowy"

# Any movie name, then date and time at the end of the name.
_JOB_NAME = re.compile(
    r"^(?P<stem>.+)_(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})"
    r"_(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})$"
)

_MARKER_TEXT = (
    "Working folder for the AutoTrack Point Cloud add-on.\nThis hidden file means the folder "
    "is temporary and the add-on may delete it after two days. Without this file, the add-on "
    "will never delete this folder.\n"
)


def mark_temporary_workspace(workspace):
    """Zapisuje w folderze znacznik folderu tymczasowego.

    Returns True when marker was created. Save error (e.g. no space or permissions)
    does not interrupt the computation: we return False, and the folder will simply not be cleaned.
    """
    try:
        with open(os.path.join(workspace, MARKER_NAME), "w", encoding="utf-8") as fh:
            fh.write(_MARKER_TEXT)
        return True
    except OSError:
        return False


def keep_workspace(workspace):
    """Removes the marker: the folder becomes permanent."""
    try:
        os.remove(os.path.join(workspace, MARKER_NAME))
    except OSError:
        pass


def _job_timestamp(name):
    """Time from date in folder name, or None if the name does not match our pattern."""
    match = _JOB_NAME.match(name)
    if match is None:
        return None
    try:
        return datetime(
            int(match["year"]), int(match["month"]), int(match["day"]),
            int(match["hour"]), int(match["minute"]), int(match["second"]),
        )
    except ValueError:
        return None  # e.g. month 13 or hour 99


def remove_old_job_folders(root, days=DEFAULT_MAX_AGE_DAYS, now=None):
    """Removes direct folders in ``root`` older than ``days`` days.

    Returns list of deleted folder names. Safeguards:

    * name must fully match the date-and-hour pattern,
    * entry must be a regular folder (not a link or file),
    * age is calculated from the date in the name; future dates remain,
    * only direct children of ``root`` are considered.

    Lack of ``root`` folder (or empty path) is not an error and returns an empty list.
    """
    if not root or not os.path.isdir(root):
        return []
    root_abs = os.path.abspath(root)
    moment = now or datetime.now()
    cutoff = moment - timedelta(days=days)
    removed = []
    try:
        with os.scandir(root_abs) as scan:
            entries = list(scan)
    except OSError:
        return []  # cleaning never interrupts the computation
    for entry in entries:
        created = _job_timestamp(entry.name)
        if created is None or created >= cutoff:
            continue
        # is_symlink() before is_dir(): a link to a folder must not be removed.
        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
            continue
        path = entry.path
        # Second safeguard: path must lie directly in root and not be a link.
        if os.path.dirname(os.path.abspath(path)) != root_abs:
            continue
        if os.path.islink(path) or not os.path.isdir(path):
            continue
        # Folder must have a regular marker file. A mere link to a marker
        # (or no marker) is not enough: the folder may have been kept on purpose.
        marker_path = os.path.join(path, MARKER_NAME)
        if os.path.islink(marker_path) or not os.path.isfile(marker_path):
            continue
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.exists(path):
            removed.append(entry.name)
    return removed
