"""Tests for scripts/verify_phase_pit.py (point-in-time phase verification).

The script is a read-only audit tool run against real engine DBs, so it
must survive malformed rows (NULL / unparseable timestamps, NULL feature
values) instead of crashing the whole verification.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_phase_pit.py"

T0 = "2026-11-01T00:00:00Z"
T1 = "2026-11-01T01:00:00Z"
T2 = "2026-11-01T02:00:00Z"
T3 = "2026-11-01T03:00:00Z"


def _make_db(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE lifecycle_events (asset_id INTEGER, ts TEXT, observed_at TEXT, phase TEXT)"
    )
    con.execute(
        "CREATE TABLE features (asset_id INTEGER, decision_ts TEXT, feature_name TEXT, "
        "feature_value REAL, missing_flag INTEGER, observed_at TEXT)"
    )
    return con


def _run(db_path: Path, out_path: Path) -> dict:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--db", str(db_path), "--out", str(out_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(out_path.read_text(encoding="utf-8"))


def test_well_formed_counts(tmp_path: Path) -> None:
    db = tmp_path / "engine.db"
    con = _make_db(db)
    con.executemany(
        "INSERT INTO lifecycle_events VALUES (?, ?, ?, ?)",
        [
            (1, T0, T0, "seeding"),
            (1, T1, T1, "ignition"),
        ],
    )
    con.executemany(
        "INSERT INTO features VALUES (?, ?, 'lifecycle_phase', ?, 0, ?)",
        [
            (1, T2, 1.0, T2),  # matched: latest event ignition (rank 1)
            (1, T2, 0.0, T2),  # mismatched: stored seeding, recomputed 1
            (2, T2, 0.0, T2),  # no events for asset 2
            (1, T2, 1.0, T3),  # violation: observed after decision (still matched)
        ],
    )
    con.commit()
    con.close()

    stats = _run(db, tmp_path / "report.json")
    assert stats["checked"] == 4
    assert stats["matched"] == 2
    assert stats["mismatched"] == 1
    assert stats["no_determining_event"] == 1
    assert stats["violations"] == 1


def test_malformed_rows_do_not_crash(tmp_path: Path) -> None:
    db = tmp_path / "engine.db"
    con = _make_db(db)
    con.executemany(
        "INSERT INTO lifecycle_events VALUES (?, ?, ?, ?)",
        [
            (1, None, T0, "seeding"),  # NULL event ts: cannot be placed, skipped
            (1, "not-a-date", T0, "seeding"),  # unparseable event ts: skipped
            (1, T1, T1, "ignition"),
            (1, T2, None, "parabolic"),  # NULL observed_at: never determining
        ],
    )
    con.executemany(
        "INSERT INTO features VALUES (?, ?, 'lifecycle_phase', ?, 0, ?)",
        [
            (1, T3, 1.0, T3),  # matched via ignition (parabolic not observed yet)
            (1, None, 0.0, T3),  # NULL decision_ts: no determining event
            (1, T3, None, T3),  # NULL feature_value: mismatch, not a crash
        ],
    )
    con.commit()
    con.close()

    stats = _run(db, tmp_path / "report.json")
    assert stats["checked"] == 3
    assert stats["matched"] == 1
    assert stats["mismatched"] == 1
    assert stats["no_determining_event"] == 1
    assert stats["violations"] == 0
