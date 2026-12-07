"""Set-based features loader for the Hype-Coin history import campaign.

Replicates the official tool's (import_snapshot_history.py) features
merge semantics exactly, for the case its own preflights prove:
  * every source asset maps bijectively to a target asset (natural key
    (chain slug, address), the tool's fk resolution),
  * decision_ts canonicalization (the tool's _norm_ts) is injective on
    both sides, so raw-string equality == instant equality,
  * the source carries no duplicate canonical natural keys,
  * no source canonical key collides with a target key
    (=> the tool would classify every row as inserted, 0 identical,
     0 conflicting).
If any preflight fails, the loader aborts having written nothing.
The append itself is a single transaction: carried columns copied
byte-identically, asset_id remapped to the target id, fresh target ids
assigned by SQLite -- exactly the tool's candidate-row construction.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


def _norm_ts(value):
    if not isinstance(value, str):
        return value
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed


def _canon(value):
    n = _norm_ts(value)
    return ("D" + n.isoformat()) if isinstance(n, datetime) else ("R" + str(n))


class PreflightError(RuntimeError):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--report-json", required=True)
    ap.add_argument("--cache-gb", type=float, default=20.0)
    args = ap.parse_args()
    t0 = time.time()

    target = sqlite3.connect(str(args.target), uri=True, isolation_level=None)
    target.execute(f"PRAGMA cache_size = -{int(args.cache_gb * 1024 * 1024)}")
    target.execute("PRAGMA journal_mode = WAL")
    target.execute("PRAGMA synchronous = NORMAL")
    src_uri = "file:///" + str(args.source).replace("\\", "/") + "?mode=ro"
    target.execute(f"ATTACH DATABASE '{src_uri}' AS src")

    # ---- carried columns, the tool's rule (target order, minus id, in source)
    tgt_cols = [r[1] for r in target.execute("PRAGMA table_info(features)").fetchall()]
    src_cols = {r[1] for r in target.execute("PRAGMA src.table_info(features)").fetchall()}
    carried = [c for c in tgt_cols if c != "id" and c in src_cols]
    src_count = target.execute("SELECT COUNT(*) FROM src.features").fetchone()[0]

    # ---- P0+P1: every distinct decision_ts on both sides matches the
    # strict fixed-width format (zero-padded, space separator, 6-digit
    # fraction, no zone suffix), under which raw-string equality is
    # exactly instant equality; and _norm_ts canonicalization is
    # injective per side (belt and braces -- the tool's own semantics).
    import re

    ts_fmt = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{6}$")
    canon_maps = {}
    for side, tbl in (("src", "src.features"), ("tgt", "features")):
        raws = [r[0] for r in target.execute(f"SELECT DISTINCT decision_ts FROM {tbl}")]
        bad = [v for v in raws if not (isinstance(v, str) and ts_fmt.match(v))]
        if bad:
            raise PreflightError(f"P0 FAIL: non-uniform decision_ts format on {side}: {bad[:3]}")
        mapping = {raw: _canon(raw) for raw in raws}
        if len(set(mapping.values())) != len(mapping):
            raise PreflightError(f"P1 FAIL: ts canonicalization not injective on {side}")
        canon_maps[side] = mapping

    # ---- P2: asset map complete + bijective
    target.execute(
        """CREATE TEMP TABLE asset_map AS
           SELECT sa.id AS src_id, ta.id AS tgt_id
           FROM src.assets sa
           JOIN src.chains sc ON sc.id = sa.chain_id
           JOIN chains tc ON tc.slug = sc.slug
           JOIN assets ta ON ta.chain_id = tc.id AND ta.address = sa.address"""
    )
    n_src_assets = target.execute("SELECT COUNT(*) FROM src.assets").fetchone()[0]
    n_map, n_map_src, n_map_tgt = target.execute(
        "SELECT COUNT(*), COUNT(DISTINCT src_id), COUNT(DISTINCT tgt_id) FROM asset_map"
    ).fetchone()
    if not (n_map == n_map_src == n_map_tgt == n_src_assets):
        raise PreflightError(
            f"P2 FAIL: asset map not bijective/complete: map={n_map} "
            f"distinct_src={n_map_src} distinct_tgt={n_map_tgt} src_assets={n_src_assets}"
        )
    unmapped = target.execute(
        """SELECT COUNT(*) FROM (SELECT DISTINCT asset_id FROM src.features) d
           LEFT JOIN asset_map m ON m.src_id = d.asset_id WHERE m.src_id IS NULL"""
    ).fetchone()[0]
    if unmapped:
        raise PreflightError(f"P2 FAIL: {unmapped} feature asset_ids unmapped")

    # ---- grouped source keys (temp, indexed). Under P0/P1, raw-string
    # keys ARE canonical keys, so grouping and probing use raw values.
    target.execute(
        """CREATE TEMP TABLE src_keys AS
           SELECT m.tgt_id AS asset_id, f.decision_ts AS decision_ts,
                  f.feature_name AS feature_name, COUNT(*) AS c
           FROM src.features f
           JOIN asset_map m ON m.src_id = f.asset_id
           GROUP BY m.tgt_id, f.decision_ts, f.feature_name"""
    )
    target.execute("CREATE INDEX idx_src_keys ON src_keys(asset_id, decision_ts, feature_name)")

    # ---- P3: no duplicate canonical keys inside the source
    dup = target.execute("SELECT COUNT(*) FROM src_keys WHERE c > 1").fetchone()[0]
    if dup:
        raise PreflightError(f"P3 FAIL: {dup} duplicate canonical keys in source")

    # ---- P4: no collision with target keys -- a single index join
    # against the features table's own UNIQUE autoindex
    # (asset_id, decision_ts, feature_name); no target materialization.
    collisions = target.execute(
        """SELECT COUNT(*) FROM src_keys k
           JOIN features t ON t.asset_id = k.asset_id
                          AND t.decision_ts = k.decision_ts
                          AND t.feature_name = k.feature_name"""
    ).fetchone()[0]
    if collisions:
        raise PreflightError(f"P4 FAIL: {collisions} source keys collide with target")

    # ---- append, one transaction
    select_cols = ", ".join(
        "m.tgt_id" if col == "asset_id" else f'f."{col}"' for col in carried
    )
    col_list = ", ".join(f'"{c}"' for c in carried)
    target.execute("BEGIN")
    try:
        cur = target.execute(
            f'INSERT INTO features ({col_list}) SELECT {select_cols} '
            "FROM src.features f JOIN asset_map m ON m.src_id = f.asset_id"
        )
        inserted = cur.rowcount
        if inserted != src_count:
            raise PreflightError(
                f"APPEND FAIL: inserted {inserted} != source rows {src_count}"
            )
        target.execute("COMMIT")
    except BaseException:
        target.execute("ROLLBACK")
        raise

    total = target.execute("SELECT COUNT(*) FROM features").fetchone()[0]
    report = {
        "loader": "features_loader.py (set-based, tool-semantics preflights)",
        "source": str(args.source),
        "target": str(args.target),
        "preflights": {
            "ts_injective_src_values": len(canon_maps["src"]),
            "ts_injective_tgt_values": len(canon_maps["tgt"]),
            "asset_map_bijective": n_map,
            "source_duplicate_keys": 0,
            "target_collisions": 0,
        },
        "tables": {
            "features": {
                "source_rows": src_count,
                "inserted": inserted,
                "skipped_identical": 0,
                "skipped_conflicting": 0,
                "evidence_refs_nulled": 0,
            }
        },
        "target_features_total": total,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["tables"]))
    print(f"LOADER_DONE inserted={inserted} target_total={total} elapsed={report['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PreflightError as exc:
        print(f"PREFLIGHT_ABORT: {exc}", file=sys.stderr)
        raise SystemExit(2)
