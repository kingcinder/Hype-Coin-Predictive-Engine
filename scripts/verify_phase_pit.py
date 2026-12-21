"""Verify stored ``lifecycle_phase`` feature values are point-in-time correct.

Recomputes the phase from lifecycle events (``ts <= decision`` AND
``observed_at <= decision``, latest by ``ts``) — the exact rule in
``features/factory.py::_lifecycle_phase`` — and compares it against the
stored feature value.  Reports matches, mismatches, rows with no
determining event, and point-in-time violations (feature ``observed_at``
after its ``decision_ts``).

Read-only: opens the DB in URI read-only mode and never writes.  Malformed
rows (NULL or unparseable timestamps, NULL feature values) are counted,
never fatal: an event whose ``ts`` cannot be parsed cannot be placed in
time and is skipped, a feature row with no parseable ``decision_ts`` counts
as having no determining event, and an unparseable stored value counts as
a mismatch.

Usage:
    .venv/bin/python scripts/verify_phase_pit.py --db serpent.db.v3-lab-2026-11-20
    .venv/bin/python scripts/verify_phase_pit.py --db <path> --out reports/phase-pit-check.json
"""

from __future__ import annotations

import argparse
import bisect
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

PHASE_RANK = {
    "seeding": 0,
    "ignition": 1,
    "parabolic": 2,
    "saturation": 3,
    "collapse": 4,
    # dead / rugged / survivor / anything unrecognised ranks 5, mirroring
    # pump_physics.engine.phase_rank's default.
}


def _rank(phase: str | None) -> int:
    if phase is None:
        return 5
    return PHASE_RANK.get(phase, 5)


def _parse(value: str | None) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="path to engine DB (read-only)")
    parser.add_argument("--out", default="", help="optional JSON report path")
    args = parser.parse_args()

    db_path = Path(args.db).resolve()
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()

    # Lifecycle events are few (~4k): load them all, grouped per asset,
    # sorted by ts.  Each entry is (ts, observed_at, rank); observed_at may
    # be None (such an event is never determining), but an event with no
    # parseable ts cannot be ordered and is skipped.
    events: dict[int, list[tuple[datetime, datetime | None, int]]] = {}
    event_ts: dict[int, list[datetime]] = {}
    for asset_id, ts, observed_at, phase in cur.execute(
        "SELECT asset_id, ts, observed_at, phase FROM lifecycle_events ORDER BY asset_id, ts"
    ):
        event_time = _parse(ts)
        if event_time is None:
            continue
        events.setdefault(asset_id, []).append((event_time, _parse(observed_at), _rank(phase)))
    for asset_id, rows in events.items():
        event_ts[asset_id] = [row[0] for row in rows]

    checked = 0
    matched = 0
    mismatched = 0
    no_determining_event = 0
    violations = 0
    mismatch_examples: list[dict[str, object]] = []
    no_event_examples: list[dict[str, object]] = []
    for asset_id, decision_ts, feature_value, observed_at in cur.execute(
        "SELECT asset_id, decision_ts, feature_value, observed_at FROM features "
        "WHERE feature_name = 'lifecycle_phase' AND missing_flag = 0 "
        "ORDER BY asset_id, decision_ts"
    ):
        checked += 1
        decision = _parse(decision_ts)
        observed = _parse(observed_at)
        if decision is None:
            no_determining_event += 1
            if len(no_event_examples) < 5:
                no_event_examples.append(
                    {
                        "asset_id": asset_id,
                        "decision_ts": decision_ts,
                        "feature_value": feature_value,
                    }
                )
            continue
        if observed is not None and observed > decision:
            violations += 1
        rows = events.get(asset_id, [])
        # Latest event by ts with ts <= decision AND observed_at <= decision:
        # take the ts<=decision prefix, scan it backwards for the first row
        # whose observed_at is also <= decision.
        determining: tuple[datetime, datetime | None, int] | None = None
        if rows:
            idx = bisect.bisect_right(event_ts[asset_id], decision) - 1
            while idx >= 0:
                event_observed = rows[idx][1]
                if event_observed is not None and event_observed <= decision:
                    determining = rows[idx]
                    break
                idx -= 1
        if determining is None:
            no_determining_event += 1
            if len(no_event_examples) < 5:
                no_event_examples.append(
                    {
                        "asset_id": asset_id,
                        "decision_ts": decision_ts,
                        "feature_value": feature_value,
                    }
                )
            continue
        det_ts, det_observed, det_rank = determining
        try:
            stored = float(feature_value)
        except (TypeError, ValueError):
            stored = None
        if stored is not None and abs(det_rank - stored) < 1e-9:
            matched += 1
        else:
            mismatched += 1
            if len(mismatch_examples) < 5:
                mismatch_examples.append(
                    {
                        "asset_id": asset_id,
                        "decision_ts": decision_ts,
                        "feature_value": feature_value,
                        "recomputed": det_rank,
                        "event_ts": det_ts.isoformat(),
                        "event_observed_at": det_observed.isoformat()
                        if det_observed is not None
                        else None,
                    }
                )
    con.close()

    stats: dict[str, object] = {
        "checked": checked,
        "matched": matched,
        "mismatched": mismatched,
        "no_determining_event": no_determining_event,
        "violations": violations,
        "mismatch_examples": mismatch_examples,
        "no_event_examples": no_event_examples,
    }
    total = checked or 1
    print(
        f"checked={checked} matched={matched} "
        f"({100.0 * matched / total:.2f}%) "
        f"mismatched={mismatched} "
        f"no_determining_event={no_determining_event} "
        f"violations_observed_after_decision={violations}"
    )
    for example in mismatch_examples:
        print("MISMATCH:", example)
    for example in no_event_examples:
        print("NO-EVENT:", example)
    if args.out:
        Path(args.out).write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"WROTE: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
