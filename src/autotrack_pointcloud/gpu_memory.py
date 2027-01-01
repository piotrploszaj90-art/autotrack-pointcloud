# SPDX-License-Identifier: GPL-3.0-or-later
"""Dostępna pamięć na karcie graficznej (sam biblioteka standardowa, bez bpy).

Gdy karta jest zajęta przez inny program, dodatek nie powinien na niej liczyć.
``free_memory_mb`` zwraca największą spośród wolnych MB na kartach albo ``None``,
gdy to nie wiadomo (brak programu, błąd, czas, dziwny wynik) — nigdy nie rzuca.
"""

import subprocess


def free_memory_mb(run=subprocess.run):
    """Wolne MB na karcie z największą wolną pamięcią, albo None gdy nie wiadomo."""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", None)
    kwargs = {"capture_output": True, "text": True, "timeout": 5}
    if creationflags is not None:
        kwargs["creationflags"] = creationflags
    try:
        result = run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            **kwargs,
        )
    except Exception:
        return None
    if result is None:
        return None
    if getattr(result, "returncode", 1) != 0:
        return None
    out = getattr(result, "stdout", None)
    if not isinstance(out, str):
        return None
    values = []
    for token in out.replace(",", "\n").split():
        try:
            value = float(token)
        except (TypeError, ValueError):
            continue
        if value == value and value >= 0:
            values.append(value)
    if not values:
        return None
    return max(values)


def enough_memory(needed_mb, free_mb):
    """True gdy brak danych (None) albo free_mb wystarcza."""
    if free_mb is None:
        return True
    try:
        needed = float(needed_mb)
        free = float(free_mb)
    except (TypeError, ValueError):
        return True
    if not (needed == needed) or not (free == free):
        return True
    return free >= needed
