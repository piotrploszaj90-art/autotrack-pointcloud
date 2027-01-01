"""Check whether COLMAP actually found features in its database."""

import os
import sqlite3


def features_ok(database, expected_frames, min_points=50, min_share=0.8):
    """Return (ok, description) for the given COLMAP database.

    ``ok`` is True when at least ``min_share`` of ``expected_frames``
    frames have ``min_points`` or more points in the ``keypoints``
    table. Frames without a row count as empty.
    """
    try:
        if expected_frames <= 0:
            return (False, "invalid expected_frames")
    except TypeError:
        return (False, "invalid expected_frames")

    try:
        if not os.path.isfile(database):
            return (False, f"0 of {expected_frames} frames have features")
    except TypeError:
        return (False, f"0 of {expected_frames} frames have features")

    connection = None
    try:
        connection = sqlite3.connect(database)
        cursor = connection.cursor()
        cursor.execute(
            "SELECT COUNT(*) FROM keypoints WHERE rows >= ?", (min_points,)
        )
        good = cursor.fetchone()[0]
    except Exception:
        return (False, f"0 of {expected_frames} frames have features")
    finally:
        if connection is not None:
            connection.close()

    ok = good >= min_share * expected_frames
    return (ok, f"{good} of {expected_frames} frames have features")


def matched_pairs(database):
    """Set of pair_id values in the ``matches`` table (empty on any problem)."""
    if not database:
        return set()
    connection = None
    try:
        if not os.path.isfile(database):
            return set()
        connection = sqlite3.connect(database)
        cursor = connection.cursor()
        cursor.execute("SELECT pair_id FROM matches")
        return {int(row[0]) for row in cursor.fetchall()}
    except Exception:
        return set()
    finally:
        if connection is not None:
            connection.close()


def _delete_pair_chunks(cursor, table, pair_ids, chunk=400):
    for start in range(0, len(pair_ids), chunk):
        part = pair_ids[start:start + chunk]
        marks = ",".join("?" * len(part))
        cursor.execute(
            "DELETE FROM %s WHERE pair_id IN (%s)" % (table, marks), part
        )


def drop_empty_new_pairs(database, before):
    """Remove new match pairs that have no matches at all (COLMAP GPU failure).

    ``before`` is the set of pair_ids that existed before matching. When at
    least 5 new pairs exist and every new pair has ``rows`` equal to 0 or
    NULL, they are deleted from ``matches`` and ``two_view_geometries`` in one
    transaction and their count is returned. Otherwise nothing changes and 0
    is returned. Old pairs from ``before`` are never touched.
    """
    if not database:
        return 0
    try:
        old = set(int(value) for value in (before or ()))
    except Exception:
        old = set()
    connection = None
    try:
        if not os.path.isfile(database):
            return 0
        connection = sqlite3.connect(database)
        cursor = connection.cursor()
        cursor.execute("SELECT pair_id, rows FROM matches")
        new_ids = []
        for pair_id, rows in cursor.fetchall():
            pair_id = int(pair_id)
            if pair_id in old:
                continue
            if rows is not None and rows != 0:
                return 0
            new_ids.append(pair_id)
        if len(new_ids) < 5:
            return 0
        _delete_pair_chunks(cursor, "matches", new_ids)
        _delete_pair_chunks(cursor, "two_view_geometries", new_ids)
        connection.commit()
        return len(new_ids)
    except Exception:
        if connection is not None:
            try:
                connection.rollback()
            except Exception:
                pass
        return 0
    finally:
        if connection is not None:
            connection.close()
