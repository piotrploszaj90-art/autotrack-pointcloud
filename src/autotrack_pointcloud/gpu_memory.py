# SPDX-License-Identifier: GPL-3.0-or-later
"""Available GPU memory (standard library only, no bpy).

If the card is busy with another program, the add-on should not count on it.
``free_memory_mb`` returns the largest free memory in MB among the cards or ``None``,
if unknown (missing program, error, timeout, odd output) and never raises.
"""

import subprocess


def free_memory_mb(run=subprocess.run):
    """Free MB on card with largest free memory, or None if unknown."""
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
    """True when no data (None) or free_mb is sufficient."""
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
