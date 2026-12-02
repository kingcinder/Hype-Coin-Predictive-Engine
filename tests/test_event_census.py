"""Tests for scripts/event_census.py: run it as a subprocess against a
tiny seeded SQLite DB and assert the exact census numbers in stdout."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "event_census.py"

V1 = "gbm-hist-v1"
V2 = "gbm-hist-v2-event"
TS = "2026-11-01 00:00:00"


def _run(db_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--db", str(db_path)],
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=60,
    )


def _seed_full_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE forecasts (
                id INTEGER PRIMARY KEY,
                asset_id INTEGER NOT NULL,
                decision_ts TEXT NOT NULL,
                model_version TEXT NOT NULL,
                p_event REAL,
                expected_peak_gain_pct REAL
            );
            CREATE TABLE labels (
                id INTEGER PRIMARY KEY,
                asset_id INTEGER NOT NULL,
                ts TEXT NOT NULL,
                label_type TEXT NOT NULL,
                label_value TEXT NOT NULL
            );
            CREATE TABLE system_health (
                id INTEGER PRIMARY KEY,
                component TEXT NOT NULL,
                ts TEXT NOT NULL,
                state TEXT NOT NULL,
                error_count INTEGER NOT NULL DEFAULT 0,
                message TEXT
            );
            """
        )
        # 2 v1 forecasts, 3 v2 forecasts (2 with p_event, 1 with a gain).
        conn.executemany(
            "INSERT INTO forecasts (asset_id, decision_ts, model_version, p_event,"
            " expected_peak_gain_pct) VALUES (?, ?, ?, ?, ?)",
            [
                (1, "2026-12-01 00:00:00", V1, None, None),
                (2, "2026-12-01 01:00:00", V1, None, None),
                (1, "2026-12-02 00:00:00", V2, 0.7, 0.5),
                (2, "2026-12-02 01:00:00", V2, 0.3, None),
                (3, "2026-12-02 02:00:00", V2, None, None),
            ],
        )
        # Labels: 2 completed events, 1 completed no-event, 4 censored.
        labels: list[tuple[int, str, str]] = []
        for asset_id in (1, 2):
            labels.append((asset_id, "event_occurred", "1"))
            labels.append((asset_id, "event_complete", "1"))
        labels.append((3, "event_occurred", "0"))
        labels.append((3, "event_complete", "1"))
        for asset_id in (4, 5, 6, 7):
            labels.append((asset_id, "event_censored", "1"))
        conn.executemany(
            "INSERT INTO labels (asset_id, ts, label_type, label_value) VALUES (?, ?, ?, ?)",
            [(asset_id, TS, label_type, value) for asset_id, label_type, value in labels],
        )
        # Health: 4 forecast rows (only latest 3 print), 1 forecast_event row.
        conn.executemany(
            "INSERT INTO system_health (component, ts, state, error_count, message)"
            " VALUES (?, ?, ?, ?, ?)",
            [
                ("forecast", "2026-12-02 01:00:00", "ok", 0, "oldest"),
                ("forecast", "2026-12-02 02:00:00", "ok", 0, None),
                ("forecast", "2026-12-02 03:00:00", "yellow", 1, "drift"),
                ("forecast", "2026-12-02 04:00:00", "ok", 0, "latest"),
                ("forecast_event", "2026-12-02 05:00:00", "ok", 0, "event ok"),
                ("scoring", "2026-12-02 06:00:00", "ok", 0, "not forecast"),
            ],
        )
        conn.commit()
    finally:
        conn.close()


def test_event_census_full_db(tmp_path: Path) -> None:
    db_path = tmp_path / "census.db"
    _seed_full_db(db_path)

    result = _run(db_path)

    assert result.returncode == 0, result.stderr
    out = result.stdout
    # (1) forecasts by model version
    assert "forecasts_total: 5" in out
    assert f"forecast: model_version={V1} count=2 max_decision_ts=2026-12-01 01:00:00" in out
    assert f"forecast: model_version={V2} count=3 max_decision_ts=2026-12-02 02:00:00" in out
    # (2) event forecast column fill
    assert f"event_model_version: {V2}" in out
    assert f"event_forecasts: model_version={V2} count=3" in out
    assert "event_forecast_p_event_not_null: 2" in out
    assert "event_forecast_expected_peak_gain_pct_not_null: 1" in out
    # (3) label census + derived lines
    assert "label: label_type=event_occurred label_value=1 count=2" in out
    assert "label: label_type=event_occurred label_value=0 count=1" in out
    assert "label: label_type=event_complete label_value=1 count=3" in out
    assert "label: label_type=event_censored label_value=1 count=4" in out
    assert "completed_points: 3" in out
    assert "censored_points: 4" in out
    assert "completed_events: 2" in out
    assert "completed_no_events: 1" in out
    # (5) labels total + event decision points (7 distinct assets at one ts)
    assert "labels_total: 10" in out
    assert "event_label_rows: 10" in out
    assert "event_decision_points: 7" in out
    # (4) health: latest 3 per component, other components excluded
    assert (
        "health: component=forecast ts=2026-12-02 04:00:00 state=ok "
        "error_count=0 message=latest"
    ) in out
    assert "health: component=forecast ts=2026-12-02 02:00:00" in out
    assert "2026-12-02 01:00:00" not in out  # 4th-oldest forecast row is cut
    assert (
        "health: component=forecast_event ts=2026-12-02 05:00:00 state=ok "
        "error_count=0 message=event ok"
    ) in out
    assert "component=scoring" not in out


def test_event_census_pre_0044_db(tmp_path: Path) -> None:
    db_path = tmp_path / "old.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE forecasts (
                id INTEGER PRIMARY KEY,
                asset_id INTEGER NOT NULL,
                decision_ts TEXT NOT NULL,
                model_version TEXT NOT NULL
            );
            CREATE TABLE labels (
                id INTEGER PRIMARY KEY,
                asset_id INTEGER NOT NULL,
                ts TEXT NOT NULL,
                label_type TEXT NOT NULL,
                label_value TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO forecasts (asset_id, decision_ts, model_version) VALUES (?, ?, ?)",
            (1, "2026-12-01 00:00:00", V1),
        )
        conn.commit()
    finally:
        conn.close()

    result = _run(db_path)

    assert result.returncode == 0, result.stderr
    assert "columns: absent (pre-0044)" in result.stdout
    assert "health: absent" in result.stdout  # no system_health table either
    assert "forecasts_total: 1" in result.stdout


def test_event_census_missing_db(tmp_path: Path) -> None:
    result = _run(tmp_path / "nope.db")
    assert result.returncode == 2
