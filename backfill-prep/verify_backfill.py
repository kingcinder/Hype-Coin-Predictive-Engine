#!/usr/bin/env python3
"""Post-backfill verification pack for the Serpent Circle VPS engine.

Proves (or refutes) that the historical backfill produced real labels,
a trainable sample pool, live forecasts, and a healthy post-restart
service. Every database read is SELECT-only: the SQLite file is opened
through a ``mode=ro`` URI and ``PRAGMA query_only`` is set, and the
SQLAlchemy session used for the engine's own progress function is bound
to a read-only connection creator. The script never controls the
service and never writes anywhere.

Run it on the VPS as a user who can read the systemd journal:

    sudo env PYTHONDONTWRITEBYTECODE=1 \
        /opt/serpent/.venv/bin/python \
        /opt/serpent/backfill-prep/verify_backfill.py

Exit code is 0 only when every must-pass check passes. N-A is used
only where a check's inputs genuinely do not exist (documented per
check in VERIFY.md); an N-A never fails the run.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

EXPECTED_MODEL_VERSION = "gbm-hist-v1"
MIN_SAMPLES_FALLBACK = 30
FORECAST_FRESH_MAX_AGE_HOURS = 2.0
# The VPS live DB era: the fresh database's first live rows were observed
# on 2026-12-01 (launch 2026-11-30 20:56 PST = 2026-12-01 04:56 UTC).
# Imported codypc-era rows carry observed_at timestamps before this.
LIVE_ERA_OBSERVED_START = "2026-12-01 00:00:00"

BINARY_CORE = ("ignition", "collapse")
CONTINUOUS_MISSION = (
    "forward_max_gain_pct",
    "forward_max_drawdown_pct",
    "hours_to_peak",
    "hours_to_trough",
)
HARVEST_MISSION = (
    "executable_peak_gain_s02",
    "executable_peak_gain_s10",
    "executable_peak_gain_s25",
    "collapse_confirmed",
    "second_leg",
)
EXIT_WINDOW_MISSION = (
    "exit_window_feasible_s02",
    "exit_window_feasible_s10",
    "exit_window_feasible_s25",
)
BINARY_TYPES = BINARY_CORE + ("collapse_confirmed", "second_leg") + EXIT_WINDOW_MISSION

_RESULTS: list[dict[str, Any]] = []


def report(check: str, status: str, must: bool, details: str) -> None:
    _RESULTS.append({"check": check, "status": status, "must": must})
    tag = "must-pass" if must else "info"
    print(f"[{status:<4}] {check} ({tag}) — {details}")


def parse_ts(raw: Any) -> datetime | None:
    """Parse a stored timestamp into a naive-UTC datetime (DB convention)."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        dt = raw
    else:
        text = str(raw).strip().replace("T", " ").replace("Z", "")
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def now_utc() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def fmt_age(ts: datetime | None, now: datetime) -> str:
    if ts is None:
        return "n/a"
    hours = (now - ts).total_seconds() / 3600.0
    return f"{hours:.2f}h ago"


# --------------------------------------------------------------------------
# Database access (read-only)
# --------------------------------------------------------------------------


def open_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    conn.row_factory = sqlite3.Row
    return conn


def label_census(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    census: dict[str, dict[str, Any]] = {}
    for row in conn.execute(
        "SELECT label_type, COUNT(*) AS n, COUNT(DISTINCT label_value) AS distinct_values, "
        "MIN(CAST(label_value AS REAL)) AS min_value, MAX(CAST(label_value AS REAL)) AS max_value "
        "FROM labels GROUP BY label_type"
    ):
        census[row["label_type"]] = {
            "total": row["n"],
            "distinct_values": row["distinct_values"],
            "min": row["min_value"],
            "max": row["max_value"],
            "by_value": {},
        }
    placeholders = ",".join("?" * len(BINARY_TYPES))
    for row in conn.execute(
        "SELECT label_type, label_value, COUNT(*) AS n FROM labels "
        f"WHERE label_type IN ({placeholders}) GROUP BY label_type, label_value",
        BINARY_TYPES,
    ):
        census.setdefault(row["label_type"], {"total": 0, "by_value": {}})["by_value"][
            row["label_value"]
        ] = row["n"]
    return census


def engine_progress(db_path: Path, engine_root: Path) -> dict[str, Any]:
    """The engine's own sample recount, on a read-only SQLAlchemy session."""
    os.chdir(engine_root)
    if str(engine_root) not in sys.path:
        sys.path.insert(0, str(engine_root))
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from data_lake.labels import label_generation_progress

    def _ro_creator() -> sqlite3.Connection:
        return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)

    engine = create_engine("sqlite://", creator=_ro_creator)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as session:
        progress = label_generation_progress(session)
        session.rollback()
    engine.dispose()
    return progress


# --------------------------------------------------------------------------
# Service / journal evidence
# --------------------------------------------------------------------------


def run_cmd(args: list[str], timeout: int = 60) -> tuple[int, str]:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout or ""
    except Exception as exc:  # noqa: BLE001 - evidence gathering must not crash the pack
        return 1, f"<{type(exc).__name__}: {exc}>"


def service_start_time() -> datetime | None:
    rc, out = run_cmd(
        ["systemctl", "show", "serpent.service", "-p", "ExecMainStartTimestamp", "--value"]
    )
    if rc != 0 or not out.strip():
        return None
    text = out.strip()
    # "Tue 2026-12-01 20:07:42 UTC" — drop the weekday token.
    parts = text.split(" ", 1)
    candidate = parts[1] if len(parts) == 2 and parts[0].isalpha() else text
    for fmt in ("%Y-%m-%d %H:%M:%S %Z", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(candidate, fmt)
        except ValueError:
            continue
    return parse_ts(candidate)


def journal_events(limit: int = 5000) -> list[dict[str, Any]]:
    rc, out = run_cmd(
        ["journalctl", "-u", "serpent.service", "-o", "cat", "-n", str(limit), "--no-pager"],
        timeout=120,
    )
    if rc != 0:
        return []
    events: list[dict[str, Any]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "event" in obj:
            events.append(obj)
    return events


def api_engine_status() -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/engine/status", timeout=5) as resp:
            return json.loads(resp.read().decode())
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def check_label_census(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    census = label_census(conn)
    total = sum(v["total"] for v in census.values())
    print(f"  label census (total rows: {total}):")
    for label_type in sorted(census):
        info = census[label_type]
        if label_type in BINARY_TYPES:
            split = ", ".join(f"{k}={v}" for k, v in sorted(info["by_value"].items()))
            print(f"    {label_type}: {info['total']} ({split})")
        else:
            print(
                f"    {label_type}: {info['total']} "
                f"(distinct={info['distinct_values']}, min={info['min']}, max={info['max']})"
            )
    for label_type in (
        CONTINUOUS_MISSION + HARVEST_MISSION + EXIT_WINDOW_MISSION + ("harvest_window_start_hours",)
    ):
        if label_type not in census:
            print(f"    {label_type}: 0")

    core_ok = True
    core_bits = []
    for label_type in BINARY_CORE:
        by_value = census.get(label_type, {}).get("by_value", {})
        n0, n1 = int(by_value.get("0", 0)), int(by_value.get("1", 0))
        core_bits.append(f"{label_type}: 0={n0} 1={n1}")
        core_ok = core_ok and n0 > 0 and n1 > 0
    report(
        "label_census_core",
        "PASS" if core_ok else "FAIL",
        True,
        "ignition and collapse each need >0 rows at BOTH values; " + "; ".join(core_bits),
    )

    cont_bits = [f"{t}={census.get(t, {}).get('total', 0)}" for t in CONTINUOUS_MISSION]
    cont_ok = all(census.get(t, {}).get("total", 0) > 0 for t in CONTINUOUS_MISSION)
    report(
        "label_census_mission_continuous",
        "PASS" if cont_ok else "FAIL",
        True,
        "forward-path labels written wherever a forward path was earned; " + ", ".join(cont_bits),
    )

    # Input-availability proxies for the conditional mission groups. The
    # harvest labels exist iff an evaluated point had a usable depth path;
    # exit-window labels additionally need a volume print. Proxied here by
    # assets that carry labels AND have the corresponding raw inputs.
    depth_assets = conn.execute(
        "SELECT COUNT(DISTINCT l.asset_id) FROM labels l "
        "JOIN pairs p ON p.base_asset_id = l.asset_id "
        "JOIN liquidity_snapshots ls ON ls.pool_id = p.pool_id "
        "WHERE ls.reserve_usd IS NOT NULL AND ls.reserve_usd > 0"
    ).fetchone()[0]
    exit_assets = conn.execute(
        "SELECT COUNT(DISTINCT l.asset_id) FROM labels l "
        "JOIN pairs p ON p.base_asset_id = l.asset_id "
        "JOIN liquidity_snapshots ls ON ls.pool_id = p.pool_id "
        "WHERE ls.reserve_usd IS NOT NULL AND ls.reserve_usd > 0 "
        "AND EXISTS (SELECT 1 FROM market_snapshots ms WHERE ms.pair_id = p.id "
        "AND ms.volume_usd IS NOT NULL)"
    ).fetchone()[0]

    harvest_bits = [f"{t}={census.get(t, {}).get('total', 0)}" for t in HARVEST_MISSION]
    if depth_assets > 0:
        harvest_ok = all(census.get(t, {}).get("total", 0) > 0 for t in HARVEST_MISSION)
        report(
            "label_census_mission_harvest",
            "PASS" if harvest_ok else "FAIL",
            True,
            f"depth input present for {depth_assets} labeled assets; " + ", ".join(harvest_bits),
        )
    else:
        report(
            "label_census_mission_harvest",
            "N-A",
            False,
            "no labeled asset has a positive-depth liquidity path, so harvest "
            "labels are absent by design (absence, not zeros)",
        )

    exit_bits = [f"{t}={census.get(t, {}).get('total', 0)}" for t in EXIT_WINDOW_MISSION]
    if exit_assets > 0:
        exit_ok = all(census.get(t, {}).get("total", 0) > 0 for t in EXIT_WINDOW_MISSION)
        report(
            "label_census_mission_exit_window",
            "PASS" if exit_ok else "FAIL",
            True,
            f"depth+volume inputs present for {exit_assets} labeled assets; "
            + ", ".join(exit_bits),
        )
    else:
        report(
            "label_census_mission_exit_window",
            "N-A",
            False,
            "no labeled asset has both a depth path and volume prints, so "
            "exit-window labels are absent by design",
        )
    return census


def check_samples(db_path: Path, engine_root: Path) -> None:
    try:
        progress = engine_progress(db_path, engine_root)
    except Exception as exc:  # noqa: BLE001
        report("training_samples", "FAIL", True, f"label_generation_progress raised: {exc}")
        return
    usable = int(progress.get("usable_forecast_samples", 0))
    ready = bool(progress.get("ready_to_train", False))
    minimum = int(progress.get("min_samples_required", MIN_SAMPLES_FALLBACK))
    ok = usable >= max(MIN_SAMPLES_FALLBACK, minimum) and ready
    report(
        "training_samples",
        "PASS" if ok else "FAIL",
        True,
        f"engine's own recount: usable_forecast_samples={usable} "
        f"(min {minimum}), ready_to_train={ready}, "
        f"total_labels={progress.get('total_labels')}, "
        f"unique_assets_labeled={progress.get('unique_assets_labeled')}",
    )


def live_boundary(conn: sqlite3.Connection) -> datetime | None:
    row = conn.execute(
        "SELECT MIN(decision_ts) FROM features WHERE observed_at >= ?",
        (LIVE_ERA_OBSERVED_START,),
    ).fetchone()
    return parse_ts(row[0]) if row else None


def check_forecasts(conn: sqlite3.Connection, now: datetime) -> None:
    total = conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]
    versions = {
        r["model_version"]: r["n"]
        for r in conn.execute(
            "SELECT model_version, COUNT(*) AS n FROM forecasts GROUP BY model_version"
        )
    }
    max_decision = parse_ts(conn.execute("SELECT MAX(decision_ts) FROM forecasts").fetchone()[0])
    max_observed = parse_ts(conn.execute("SELECT MAX(observed_at) FROM forecasts").fetchone()[0])

    boundary = live_boundary(conn)
    split_bits = "boundary unavailable"
    if boundary is not None:
        boundary_text = boundary.strftime("%Y-%m-%d %H:%M:%S")
        rows = conn.execute(
            "SELECT grp, COUNT(*) AS rows_n, COUNT(DISTINCT asset_id) AS assets_n FROM ("
            "  SELECT f.asset_id, CASE "
            "    WHEN hi.asset_id IS NOT NULL AND hl.asset_id IS NOT NULL THEN 'both' "
            "    WHEN hi.asset_id IS NOT NULL THEN 'imported_only' "
            "    WHEN hl.asset_id IS NOT NULL THEN 'live_only' "
            "    ELSE 'unclassified' END AS grp "
            "  FROM forecasts f "
            "  LEFT JOIN (SELECT DISTINCT asset_id FROM features WHERE decision_ts < ?) hi "
            "    ON hi.asset_id = f.asset_id "
            "  LEFT JOIN (SELECT DISTINCT asset_id FROM features WHERE observed_at >= ?) hl "
            "    ON hl.asset_id = f.asset_id"
            ") GROUP BY grp",
            (boundary_text, LIVE_ERA_OBSERVED_START),
        ).fetchall()
        split_bits = (
            "; ".join(f"{r['grp']}: {r['rows_n']} rows / {r['assets_n']} assets" for r in rows)
            or "no rows"
        )

    version_ok = total > 0 and set(versions) == {EXPECTED_MODEL_VERSION}
    fresh_ok = (
        max_observed is not None
        and (now - max_observed).total_seconds() <= FORECAST_FRESH_MAX_AGE_HOURS * 3600
    )
    ok = total > 0 and version_ok and fresh_ok
    report(
        "forecasts_present",
        "PASS" if ok else "FAIL",
        True,
        f"count={total}; versions={versions} (expected only '{EXPECTED_MODEL_VERSION}'); "
        f"latest decision_ts={max_decision} ({fmt_age(max_decision, now)}), "
        f"latest observed_at={max_observed} ({fmt_age(max_observed, now)}), "
        f"freshness bar <={FORECAST_FRESH_MAX_AGE_HOURS}h; split by asset origin — {split_bits}",
    )


def check_forecast_health(conn: sqlite3.Connection) -> None:
    row = conn.execute(
        "SELECT ts, state, message FROM system_health WHERE component = 'forecast' "
        "ORDER BY ts DESC LIMIT 1"
    ).fetchone()
    if row is None:
        report("forecast_health_row", "FAIL", True, "no system_health row for component='forecast'")
        return
    message = row["message"] or ""
    ok = (
        row["state"] == "ok"
        and "forecasts" in message
        and "labeled samples" in message
        and "insufficient" not in message
    )
    report(
        "forecast_health_row",
        "PASS" if ok else "FAIL",
        True,
        f"latest forecast health: ts={row['ts']} state={row['state']} message={message!r}",
    )


def check_retention(conn: sqlite3.Connection) -> None:
    boundary = live_boundary(conn)
    if boundary is None:
        report("retention_safety", "N-A", False, "no live-era features found; boundary undefined")
        return
    boundary_text = boundary.strftime("%Y-%m-%d %H:%M:%S")
    row = conn.execute(
        "WITH imported AS ("
        "  SELECT asset_id, decision_ts FROM features WHERE decision_ts < ? "
        "  GROUP BY asset_id, decision_ts"
        ") SELECT COUNT(*) AS total_keys, COALESCE(SUM(CASE WHEN EXISTS ("
        "  SELECT 1 FROM labels l WHERE l.asset_id = imported.asset_id "
        "  AND datetime(l.ts) = datetime(imported.decision_ts)"
        ") THEN 1 ELSE 0 END), 0) AS labeled_keys FROM imported",
        (boundary_text,),
    ).fetchone()
    total_keys, labeled_keys = int(row["total_keys"]), int(row["labeled_keys"])
    if total_keys == 0:
        report(
            "retention_safety",
            "N-A",
            False,
            f"no imported feature keys older than the live frontier ({boundary_text}) present yet",
        )
        return
    report(
        "retention_safety",
        "PASS",
        False,
        f"imported feature keys (decision_ts < live frontier {boundary_text}): {total_keys}; "
        f"carrying >=1 label (features-retention Rule 1 keeps these forever): {labeled_keys}; "
        f"unlabeled/prunable (expected for density-censored points): {total_keys - labeled_keys}",
    )


def check_service(conn: sqlite3.Connection, now: datetime) -> None:
    rc, active = run_cmd(["systemctl", "is-active", "serpent.service"])
    active = active.strip()
    report(
        "service_active",
        "PASS" if active == "active" else "FAIL",
        True,
        f"systemctl is-active serpent.service -> {active!r} (rc={rc})",
    )

    started = service_start_time()
    events = journal_events()
    scans = [e for e in events if e.get("event") == "engine_scan_complete"]
    scan_ok = False
    scan_detail = "no engine_scan_complete found in journal tail"
    if scans:
        last = scans[-1]
        last_ts = parse_ts(last.get("timestamp"))
        if started is not None and last_ts is not None:
            scan_ok = last_ts >= started
            scan_detail = (
                f"latest engine_scan_complete at {last.get('timestamp')} "
                f"(iteration {last.get('iteration')}); service started {started} UTC; "
                f"after restart: {scan_ok}"
            )
        else:
            scan_ok = True
            scan_detail = (
                f"latest engine_scan_complete at {last.get('timestamp')} "
                f"(iteration {last.get('iteration')}); restart-time comparison unavailable"
            )
    else:
        status = api_engine_status()
        if status and status.get("status") == "running":
            scan = status.get("scan", {})
            scan_ok = bool(scan.get("completed_at") or int(scan.get("iteration", 0)) >= 1)
            scan_detail = (
                f"journal unavailable; API /engine/status: status=running, "
                f"phase={scan.get('phase')}, iteration={scan.get('iteration')}, "
                f"completed_at set: {scan.get('completed_at') is not None}"
            )
    report("latest_scan_completed", "PASS" if scan_ok else "FAIL", True, scan_detail)

    trainings = [e for e in events if e.get("event") == "engine_forecast_training_complete"]
    since_start = []
    if started is not None:
        for event in trainings:
            ts = parse_ts(event.get("timestamp"))
            if ts is not None and ts >= started:
                since_start.append(event)
    stage_status: str | None = None
    stage_detail = ""
    if since_start:
        result = since_start[-1].get("result", {})
        stage_status = str(result.get("status"))
        stage_detail = (
            f"latest post-restart engine_forecast_training_complete at "
            f"{since_start[-1].get('timestamp')}: status={stage_status}, "
            f"samples={result.get('samples')}, forecasts={result.get('forecasts')}"
        )
    else:
        row = conn.execute(
            "SELECT ts, state, message FROM system_health WHERE component = 'forecast' "
            "ORDER BY ts DESC LIMIT 1"
        ).fetchone()
        if row is not None and row["state"] == "ok":
            stage_status = "ok"
            stage_detail = (
                "no training run logged since restart (cadence-gated; expected once a "
                f"model exists), but latest forecast health row is ok at {row['ts']}: "
                f"{row['message']!r}"
            )
        elif trainings:
            result = trainings[-1].get("result", {})
            stage_status = str(result.get("status"))
            stage_detail = (
                f"no post-restart forecast run yet; latest overall at "
                f"{trainings[-1].get('timestamp')}: status={stage_status}, "
                f"samples={result.get('samples')}"
            )
    if stage_status is None:
        report(
            "forecast_stage_clean",
            "N-A",
            False,
            "no forecast-stage evidence available (journal empty and no ok health row); "
            "re-run after the first full post-restart cycle",
        )
    else:
        bad = stage_status in ("insufficient_data", "error")
        report(
            "forecast_stage_clean",
            "FAIL" if bad else "PASS",
            True,
            stage_detail + " — bar: latest forecast stage must not report insufficient_data",
        )


# --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        default=None,
        help="SQLite DB path (default: <engine-root>/serpent.db)",
    )
    parser.add_argument(
        "--engine-root",
        default=None,
        help="engine tree root (default: parent of this script's directory)",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    engine_root = Path(args.engine_root).resolve() if args.engine_root else script_dir.parent
    db_path = Path(args.db).resolve() if args.db else engine_root / "serpent.db"

    print("=== Serpent Circle post-backfill verification pack ===")
    print(f"db: {db_path} (read-only) | engine root: {engine_root} | now (UTC): {now_utc()}")
    before = script_dir / "counts-before.txt"
    if before.exists():
        print(f"before-counts ({before}): " + "; ".join(before.read_text().splitlines()))

    if not db_path.exists():
        print(f"[FAIL] database_missing (must-pass) — {db_path} does not exist")
        return 1

    now = now_utc()
    conn = open_ro(db_path)
    try:
        totals = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("assets", "features", "market_snapshots", "labels", "forecasts")
        }
        print("totals: " + ", ".join(f"{k}={v}" for k, v in totals.items()))
        check_label_census(conn)
        check_samples(db_path, engine_root)
        check_forecasts(conn, now)
        check_forecast_health(conn)
        check_retention(conn)
        check_service(conn, now)
    finally:
        conn.close()

    failed = [r for r in _RESULTS if r["must"] and r["status"] == "FAIL"]
    passed = [r for r in _RESULTS if r["status"] == "PASS"]
    na = [r for r in _RESULTS if r["status"] == "N-A"]
    print(
        f"=== SUMMARY: {len(passed)} PASS, {len(failed)} FAIL (must-pass), "
        f"{len(na)} N-A — verdict: {'PASS' if not failed else 'FAIL'} ==="
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
