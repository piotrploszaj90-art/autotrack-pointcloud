"""Decide which camera poses to keep when some frames are blurred or poorly solved."""

import math
import statistics


def reliable_frames(frames, counts, max_gap=12, max_share=0.1):
    """Return True for each frame to keep, False for a blurred one to drop.

    A frame is weak when its point count is below ``min(50, 0.1 * median)``,
    and a frame with no points is weak even when the median is 0.
    The first and last frames are always kept and count as good. A weak
    frame is also kept when the nearest good frames before and after it are
    more than ``max_gap`` frame numbers apart. If dropping would remove
    more than ``max_share`` of all frames, every frame is kept.
    """
    if len(frames) < 3:
        return [True] * len(frames)
    threshold = min(50, 0.1 * statistics.median(counts))
    weak = [count <= 0 or count < threshold for count in counts]
    good = [not weak[i] or i == 0 or i == len(frames) - 1 for i in range(len(frames))]
    keep = list(good)
    for i in range(1, len(frames) - 1):
        if not weak[i]:
            continue
        before = next((j for j in range(i - 1, -1, -1) if good[j]), None)
        after = next((j for j in range(i + 1, len(frames)) if good[j]), None)
        if before is not None and after is not None and frames[after] - frames[before] > max_gap:
            keep[i] = True
    if keep.count(False) > max_share * len(frames):
        return [True] * len(frames)
    return keep


def uncertain_frames(frames, counts, offsets, already=0, few=50, max_offset=3.0, max_gap=12, max_share=0.1):
    """Return True for each frame to keep, False for one whose solved camera is not to be trusted.

    ``offsets`` are the (x, y, z) distances, in typical steps of the camera, that are
    left between each frame and the smooth path after smoothing. A frame is uncertain
    when it has fewer than ``few`` points and is more than ``max_offset`` steps away.
    It is kept when a frame next to it is off the path the same way: that is a real jolt.
    The worst frames go first, and only while the kept frames around them stay within
    ``max_gap`` frame numbers and no more than ``max_share`` of all frames are gone,
    counting the ``already`` dropped ones. The first and last frames are always kept.
    """
    size = [math.hypot(*offset) for offset in offsets]
    keep = [True] * len(frames)

    def confirmed(i):
        return any(frames[j] - frames[i] in (-1, 1) and math.dist(offsets[i], offsets[j]) < 0.5 * size[i]
                   for j in (i - 1, i + 1))

    worst = sorted((i for i in range(1, len(frames) - 1)
                    if counts[i] < few and size[i] > max_offset and not confirmed(i)),
                   key=lambda i: -size[i])
    left = int(max_share * (len(frames) + already)) - already
    for i in worst:
        if left <= 0:
            break
        before = next(j for j in range(i - 1, -1, -1) if keep[j])
        after = next(j for j in range(i + 1, len(frames)) if keep[j])
        if frames[after] - frames[before] <= max_gap:
            keep[i] = False
            left -= 1
    return keep
