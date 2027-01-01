# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera make and model written into a movie file.

Phones and many cameras store their model in the QuickTime / MP4 metadata
(moov atom). The sensor and the lens are not stored there, but the model name
tells which camera it was, so the user can look up the rest. Only the metadata
atoms are read: the video is never decoded.

This module does not import bpy, so it can be tested on its own.
"""

import os
import struct

MAX_METADATA_BYTES = 64 * 1024 * 1024

# Metadata names that hold the camera make and model: QuickTime text atoms in
# 'udta' (\xa9mak, \xa9mod) and keys of the 'meta' item list.
ROLES = {
    b'\xa9mak': "make", b'\xa9mod': "model",
    "com.apple.quicktime.make": "make", "com.apple.quicktime.model": "model",
    "com.android.manufacturer": "make", "com.android.model": "model",
}


def _atoms(data, start, end, top_level=False):
    """(type, body start, end) of every box between start and end."""
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, pos)
        header = 8
        if size == 1:
            if pos + 16 > end:
                return
            size = struct.unpack_from(">Q", data, pos + 8)[0]
            header = 16
        elif size == 0:
            if top_level:
                size = end - pos
            else:
                return
        if size < header or pos + size > end:
            return
        yield kind, pos + header, pos + size
        pos += size


def _data_text(data, start, end):
    """Text of the 'data' box inside a metadata item."""
    for kind, body, stop in _atoms(data, start, end):
        if kind == b'data':
            return data[body + 8:stop].decode("utf-8", "ignore").strip("\x00 \t\r\n")
    return ""


def _quicktime_text(data, start, end):
    """Text of a QuickTime text atom (2-byte length, 2-byte language, text)."""
    if end - start < 4:
        return ""
    length = struct.unpack_from(">H", data, start)[0]
    return data[start + 4:min(end, start + 4 + length)].decode("utf-8", "ignore").strip("\x00 \t\r\n")


def _keys(data, start, end):
    """Key names of a 'keys' box, in order. Item indices of 'ilst' refer to them."""
    names = []
    if end - start < 8:
        return names
    count = struct.unpack_from(">I", data, start + 4)[0]
    pos = start + 8
    for _ in range(count):
        if pos + 8 > end:
            break
        size = struct.unpack_from(">I", data, pos)[0]
        if size < 8 or pos + size > end:
            break
        names.append(data[pos + 8:pos + size].decode("utf-8", "ignore"))
        pos += size
    return names


def _walk(data, start, end, found, depth, keys_out):
    if depth > 6:
        return
    for kind, body, stop in _atoms(data, start, end, top_level=(depth == 0)):
        if kind in (b'moov', b'udta'):
            _walk(data, body, stop, found, depth + 1, keys_out)
        elif kind == b'meta':
            # QuickTime meta has no version and flags; ISO meta has four bytes of them.
            children = body if data[body + 4:body + 8] in (b'hdlr', b'keys', b'ilst') else body + 4
            _walk(data, children, stop, found, depth + 1, keys_out)
        elif kind == b'keys':
            keys_out[:] = _keys(data, body, stop)
        elif kind == b'ilst':
            for item, ibody, istop in _atoms(data, body, stop, top_level=False):
                if len(item) == 4 and item[:3] == b'\x00\x00\x00' and 1 <= item[3] <= len(keys_out):
                    name = keys_out[item[3] - 1]
                else:
                    name = item.decode("latin-1")
                role = ROLES.get(name) or ROLES.get(item)
                text = _data_text(data, ibody, istop) if role else ""
                if text:
                    found.setdefault(role, text[:256])
        elif kind in ROLES:
            text = _data_text(data, body, stop) or _quicktime_text(data, body, stop)
            if text:
                found.setdefault(ROLES[kind], text[:256])


def parse_metadata(data):
    """Dict with 'make' and/or 'model' found in a moov atom body (bytes)."""
    found = {}
    _walk(data, 0, len(data), found, 0, [])
    return found


def read_device(path):
    """'Apple iPhone 15 Pro' style name of the camera that wrote the file, or ''."""
    try:
        size_file = os.path.getsize(path)
        with open(path, "rb") as fh:
            pos = 0
            while pos + 8 <= size_file:
                fh.seek(pos)
                head = fh.read(16)
                size, kind = struct.unpack_from(">I4s", head, 0)
                header = 8
                if size == 1 and len(head) >= 16:
                    size = struct.unpack_from(">Q", head, 8)[0]
                    header = 16
                elif size == 0:
                    size = size_file - pos
                if size < header:
                    break
                if kind == b'moov':
                    if size > MAX_METADATA_BYTES:
                        return ""
                    fh.seek(pos + header)
                    info = parse_metadata(fh.read(size - header))
                    return device_name(info.get("make", ""), info.get("model", ""))
                pos += size
    except (OSError, struct.error):
        return ""
    return ""


def device_name(make, model):
    """Combine make and model without repeating the make ('Apple iPhone 15 Pro')."""
    make, model = make.strip()[:256], model.strip()[:256]
    if make and model and make.lower() not in model.lower():
        return "%s %s" % (make, model)
    return model or make
