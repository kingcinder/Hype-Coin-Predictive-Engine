#!/usr/bin/env python3
"""Event-layer census — a stable, greppable snapshot of the event DB.

Opens the SQLite database READ-ONLY (URI ``mode=ro``) and never writes.
Used at deploy time and by verifiers to answer, from the live DB alone:
are v2 event forecasts being written, are event labels resolving or
piling up censored, and what did the forecast health rows last say?

Usage:
  python scripts/event_census.py --db <path>

Exit codes: 0 on success, 2 when the DB file does not exist.

Output format (one fact per line, ``key: value`` / ``key=value`` pairs,
stable ordering so output can be diffed and grepped):

  event_census: db=<path>
  forecasts_total: <n>
  forecast: model_version=<v> count=<n> max_decision_ts=<ts|none>
  event_model_version: <v>            (common.config if importable,
                                        else the literal gbm-hist-v2-event)
  event_forecasts: model_version=<v> count=<n>
  event_forecast_p_event_not_null: <n>
  event_forecast_expected_peak_gain_pct_not_null: <n>
      -- or, on a pre-migration-0044 DB without those columns:
  event_forecast_columns: absent (pre-0044)
  labels_total: <n>
  label: label_type=event_occurred label_value=<val> count=<n>   (per value)
  label: label_type=event_complete label_value=<val> count=<n>   (per value)
  label: label_type=event_censored label_value=<val> count=<n>   (per value)
  completed_points: <n>       (rows with label_type=event_complete)
  censored_points: <n>        (rows with label_type=event_censored)
  completed_events: <n>       (event_occurred rows with value "1")
  completed_no_events: <n>    (event_occurred rows with value "0")
  event_label_rows: <n>       (rows across all event_* label types)
  event_decision_points: <n>  (distinct (asset_id, ts) among event labels)
  health: component=<c> ts=<ts> state=<s> error_count=<n> message=<m>
      -- the latest 3 system_health rows per component, for components
         forecast and forecast_event; ``health: component=<c> rows=0``
         when a component has no rows, ``health: absent`` when the
         system_health table itself is missing.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path
from urllib.parse import quote

REPO = Path(__file__).resolve().parents[1]

DEFAULT_EVENT_MODEL_VERSION = "gbm-hist-v2-event"

# Event label types, mirroring forecast/labels.py.
EVENT_LABEL_TYPES = (
    "event_occurred",
    "event_hours_to_peak",
    "event_peak_gain_pct",
    "event_hours_to_trough",
    "event_post_peak_drawdown_pct",
    "event_forward_max_drawdown_pct",
    "event_complete",
    "event_censored",
)

HEALTH_COMPONENTS = ("forecast", "forecast_event")
HEALTH_ROWS_PER_COMPONENT = 3


def _event_model_version() -> str:
    """The v2 event model version from settings, else the literal."""
    try:
        sys.path.insert(0, str(REPO))
        from common.config import get_settings

        version = getattr(get_settings(), "forecast_event_model_version", None)
        if version:
            return str(version)
    except Exception:
        pass
    return DEFAULT_EVENT_MODEL_VERSION


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _count(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> int:
    return int(conn.execute(sql, params).fetchone()[0])


def census(db_path: Path) -> list[str]:
    lines: list[str] = [f"event_census: db={db_path}"]
    uri = f"file:{quote(str(db_path))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        event_version = _event_model_version()

        # (1) Forecasts grouped by model version.
        if _table_exists(conn, "forecasts"):
            lines.append(f"forecasts_total: {_count(conn, 'SELECT COUNT(*) FROM forecasts')}")
            for version, count, max_ts in conn.execute(
                "SELECT model_version, COUNT(*), MAX(decision_ts) FROM forecasts "
                "GROUP BY model_version ORDER BY model_version"
            ):
                lines.append(
                    f"forecast: model_version={version} count={count} "
                    f"max_decision_ts={max_ts if max_ts is not None else 'none'}"
                )

            # (2) Event (v2) forecast column fill, guarded for pre-0044 DBs.
            lines.append(f"event_model_version: {event_version}")
            event_count = _count(
                conn,
                "SELECT COUNT(*) FROM forecasts WHERE model_version = ?",
                (event_version,),
            )
            lines.append(f"event_forecasts: model_version={event_version} count={event_count}")
            forecast_columns = _columns(conn, "forecasts")
            if "p_event" in forecast_columns and "expected_peak_gain_pct" in forecast_columns:
                p_event_count = _count(
                    conn,
                    "SELECT COUNT(*) FROM forecasts "
                    "WHERE model_version = ? AND p_event IS NOT NULL",
                    (event_version,),
                )
                gain_count = _count(
                    conn,
                    "SELECT COUNT(*) FROM forecasts "
                    "WHERE model_version = ? AND expected_peak_gain_pct IS NOT NULL",
                    (event_version,),
                )
                lines.append(f"event_forecast_p_event_not_null: {p_event_count}")
                lines.append(f"event_forecast_expected_peak_gain_pct_not_null: {gain_count}")
            else:
                lines.append("event_forecast_columns: absent (pre-0044)")
        else:
            lines.append("forecasts: absent")

        # (3) + (5) Label census.
        if _table_exists(conn, "labels"):
            lines.append(f"labels_total: {_count(conn, 'SELECT COUNT(*) FROM labels')}")
            for label_type in ("event_occurred", "event_complete", "event_censored"):
                for value, count in conn.execute(
                    "SELECT label_value, COUNT(*) FROM labels WHERE label_type = ? "
                    "GROUP BY label_value ORDER BY label_value",
                    (label_type,),
                ):
                    lines.append(
                        f"label: label_type={label_type} label_value={value} count={count}"
                    )
            completed_points = _count(
                conn, "SELECT COUNT(*) FROM labels WHERE label_type = 'event_complete'"
            )
            censored_points = _count(
                conn, "SELECT COUNT(*) FROM labels WHERE label_type = 'event_censored'"
            )
            completed_events = _count(
                conn,
                "SELECT COUNT(*) FROM labels "
                "WHERE label_type = 'event_occurred' AND label_value = '1'",
            )
            completed_no_events = _count(
                conn,
                "SELECT COUNT(*) FROM labels "
                "WHERE label_type = 'event_occurred' AND label_value = '0'",
            )
            lines.append(f"completed_points: {completed_points}")
            lines.append(f"censored_points: {censored_points}")
            lines.append(f"completed_events: {completed_events}")
            lines.append(f"completed_no_events: {completed_no_events}")

            placeholders = ", ".join("?" for _ in EVENT_LABEL_TYPES)
            event_rows = _count(
                conn,
                f"SELECT COUNT(*) FROM labels WHERE label_type IN ({placeholders})",
                EVENT_LABEL_TYPES,
            )
            decision_points = _count(
                conn,
                "SELECT COUNT(*) FROM (SELECT DISTINCT asset_id, ts FROM labels "
                f"WHERE label_type IN ({placeholders}))",
                EVENT_LABEL_TYPES,
            )
            lines.append(f"event_label_rows: {event_rows}")
            lines.append(f"event_decision_points: {decision_points}")
        else:
            lines.append("labels: absent")

        # (4) Latest forecast health rows.
        if _table_exists(conn, "system_health"):
            for component in HEALTH_COMPONENTS:
                rows = conn.execute(
                    "SELECT ts, state, error_count, message FROM system_health "
                    "WHERE component = ? ORDER BY ts DESC, id DESC LIMIT ?",
                    (component, HEALTH_ROWS_PER_COMPONENT),
                ).fetchall()
                if not rows:
                    lines.append(f"health: component={component} rows=0")
                for ts, state, error_count, message in rows:
                    lines.append(
                        f"health: component={component} ts={ts} state={state} "
                        f"error_count={error_count} message={message or ''}"
                    )
        else:
            lines.append("health: absent")
    finally:
        conn.close()
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Event-layer census (read-only).")
    parser.add_argument("--db", required=True, help="Path to the SQLite database file.")
    args = parser.parse_args(argv)

    db_path = Path(args.db)
    if not db_path.is_file():
        print(f"error: db not found: {db_path}", file=sys.stderr)
        return 2

    for line in census(db_path):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
