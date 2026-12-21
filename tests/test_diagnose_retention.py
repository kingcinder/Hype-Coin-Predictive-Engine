"""Tests for the retention-wedge diagnostic (``scripts/diagnose_retention.py``).

The competing-writer probe (``_db_lock_held``) is the one piece of the script
whose answer depends on OS file-locking semantics: it must report a held
single-writer lock on both POSIX (``fcntl.flock``) and Windows
(``msvcrt.locking`` byte 0, the byte ``storage.database`` locks) and must
never keep a lock itself. The pure helpers (``_sqlite_path`` / ``_parse_ts``)
get cheap pins alongside.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts.diagnose_retention import _db_lock_held, _parse_ts, _sqlite_path


def _hold_writer_lock(lock_path: Path) -> int:
    """Take the single-writer lock the way ``storage.database`` does."""
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT)
    os.write(fd, b"lock")
    os.lseek(fd, 0, os.SEEK_SET)
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def test_db_lock_held_empty_path_is_false() -> None:
    assert _db_lock_held("") is False


def test_db_lock_held_missing_lock_file_is_false(tmp_path: Path) -> None:
    assert _db_lock_held(str(tmp_path / "serpent.db")) is False


def test_db_lock_held_free_lock_is_false_and_not_kept(tmp_path: Path) -> None:
    db_path = tmp_path / "serpent.db"
    (tmp_path / "serpent.db.lock").write_bytes(b"lock")
    assert _db_lock_held(str(db_path)) is False
    # The probe must release what it took: a second probe still sees it free,
    # and a real writer can still acquire it afterwards.
    assert _db_lock_held(str(db_path)) is False
    fd = _hold_writer_lock(tmp_path / "serpent.db.lock")
    os.close(fd)


def test_db_lock_held_detects_a_live_writer(tmp_path: Path) -> None:
    db_path = tmp_path / "serpent.db"
    fd = _hold_writer_lock(tmp_path / "serpent.db.lock")
    try:
        assert _db_lock_held(str(db_path)) is True
    finally:
        os.close(fd)
    assert _db_lock_held(str(db_path)) is False


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("sqlite:////data/serpent.db", "/data/serpent.db"),
        ("sqlite+pysqlite:////data/serpent.db", "/data/serpent.db"),
        ("postgresql://localhost/serpent", None),
    ],
)
def test_sqlite_path(url: str, expected: str | None) -> None:
    assert _sqlite_path(url) == expected


def test_parse_ts_handles_z_naive_and_garbage() -> None:
    assert _parse_ts("2026-12-21T03:00:00Z") == datetime(2026, 12, 21, 3, tzinfo=UTC)
    assert _parse_ts("2026-12-21T03:00:00") == datetime(2026, 12, 21, 3, tzinfo=UTC)
    assert _parse_ts(None) is None
    assert _parse_ts("not-a-date") is None
