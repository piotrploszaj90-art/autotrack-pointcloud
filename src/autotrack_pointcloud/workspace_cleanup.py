# SPDX-License-Identifier: GPL-3.0-or-later
"""Usuwanie starych folderów roboczych dodatku (COLMAP i głębia).

Foldery z obliczeniami mają dokładnie nazwę ``<film>_RRRRMMDD_GGMMSS``
i leżą bezpośrednio w folderze ``autotrack_colmap`` albo
``autotrack_depth`` we wspólnym folderze roboczym. Przy starcie nowego
liczenia sprzątamy tylko takie własne foldery, starsze niż dwa dni.
Nigdy nie ruszamy folderów o innych nazwach, dowiązań ani plików.

Moduł nie importuje bpy, żeby działał też w zwykłym Pythonie z testami.
"""

import os
import re
import shutil
from datetime import datetime, timedelta

DEFAULT_MAX_AGE_DAYS = 2

# Znacznik folderu utworzonego jako tymczasowy. Foldery bez niego (celowo
# zachowane przez użytkownika albo ze starszej wersji dodatku) nigdy nie są usuwane.
MARKER_NAME = ".autotrack_tymczasowy"

# Dowolna nazwa filmu, potem data i godzina na samym końcu nazwy.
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

    Zwraca True, gdy znacznik powstał. Błąd zapisu (np. brak miejsca lub uprawnień)
    nie przerywa liczenia: zwracamy False, a folder po prostu nie będzie czyszczony.
    """
    try:
        with open(os.path.join(workspace, MARKER_NAME), "w", encoding="utf-8") as fh:
            fh.write(_MARKER_TEXT)
        return True
    except OSError:
        return False


def keep_workspace(workspace):
    """Zdejmuje znacznik: folder zostaje na stałe."""
    try:
        os.remove(os.path.join(workspace, MARKER_NAME))
    except OSError:
        pass


def _job_timestamp(name):
    """Czas z daty w nazwie folderu albo None, gdy nazwa nie jest naszym wzorcem."""
    match = _JOB_NAME.match(name)
    if match is None:
        return None
    try:
        return datetime(
            int(match["year"]), int(match["month"]), int(match["day"]),
            int(match["hour"]), int(match["minute"]), int(match["second"]),
        )
    except ValueError:
        return None  # np. miesiąc 13 albo godzina 99


def remove_old_job_folders(root, days=DEFAULT_MAX_AGE_DAYS, now=None):
    """Usuwa bezpośrednie foldery w ``root`` starsze niż ``days`` dni.

    Zwraca listę nazw usuniętych folderów. Bezpieczniki:

    * nazwa musi w całości pasować do wzorca z datą i godziną,
    * wpis musi być zwykłym folderem (nie dowiązaniem ani plikiem),
    * wiek liczy się z daty w nazwie; przyszłe daty zostają,
    * rozpatrywane są tylko bezpośrednie dzieci ``root``.

    Brak folderu ``root`` (albo pusta ścieżka) nie jest błędem i zwraca pustą listę.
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
        return []  # sprzątanie nigdy nie przerywa liczenia
    for entry in entries:
        created = _job_timestamp(entry.name)
        if created is None or created >= cutoff:
            continue
        # is_symlink() przed is_dir(): dowiązanie do folderu nie może być usunięte.
        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
            continue
        path = entry.path
        # Druga osłona: ścieżka musi leżeć bezpośrednio w root i nie być dowiązaniem.
        if os.path.dirname(os.path.abspath(path)) != root_abs:
            continue
        if os.path.islink(path) or not os.path.isdir(path):
            continue
        # Folder musi mieć zwykły plik-znacznik. Samo dowiązanie znacznika
        # (ani jego brak) nie wystarcza: wtedy folder mógł być zachowany celowo.
        marker_path = os.path.join(path, MARKER_NAME)
        if os.path.islink(marker_path) or not os.path.isfile(marker_path):
            continue
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.exists(path):
            removed.append(entry.name)
    return removed
