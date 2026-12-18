# Backfill Import Rehearsal — Results

Run 2026-12-01 ~22:21–22:25 UTC on the VPS, against scratch files only.
The live `/opt/serpent/serpent.db` was never opened for writing and
`serpent.service` was never stopped or restarted.

- **Target (scratch):** copy of `backups/serpent-20261201-first.db` (539,746,304 B)
- **Extract (synthetic):** sampled from that same backup — all ids shifted
  +10,000,000; one chain slug mutated (insert-new cascade), one source name
  mutated, 5 asset addresses mutated, 2 pool addresses mutated; fact
  timestamps shifted +365 days (extract-side `datetime()`), so fact rows
  take the insert path in run 1 and the collision path in run 2.
  Extract contents: chains 3, sources 23, venues 74, assets 798, pools 567,
  pairs 867, features 900, market_snapshots 344, liquidity_snapshots 344.
- **Import script:** `import_backfill.py` (this directory) —
  `import_backfill.py --target <db> --extract <db>`, single transaction,
  natural-key remap in FK order, facts via INSERT OR IGNORE with
  `raw_evidence_id` set NULL, timestamps copied column-to-column in SQL.

## Verification (independent Python recomputation vs the SQL import)

| Check | Result |
|---|---|
| Run 1 inserted counts == expected deltas (all 9 tables) | **PASS** — chains 1, sources 1, venues 12, assets 717, pools 449, pairs 806, features 900, market 344, liquidity 344 |
| Target row-count deltas == expected | **PASS** (identical numbers) |
| No duplicate natural keys in any dimension table | **PASS** (0 in all six) |
| No new FK violations (`PRAGMA foreign_key_check` diff) | **PASS** — 0 pre-existing in the backup copy, 0 after |
| Timestamps byte-identical, sampled facts (50 per fact table) | **PASS** — 150/150 identical |
| Run 2 inserts zero rows (idempotence) | **PASS** — 0 inserted in all 9 tables, counts unchanged |

Both the reuse-existing path (81 assets, 118 pools, 61 pairs, most
chains/sources/venues) and the insert-new path (mutated chain cascade:
717 assets / 449 pools / 806 pairs) were exercised and matched the
independent expectation exactly.

## Timing

- Run 1: **0.65 s** wall for 3,574 inserted rows (1,588 facts), including
  ATTACH, map builds over a 2,610-asset / 5,574-pair target, and two full
  `foreign_key_check` passes over a target holding 1.35M feature rows.
- Run 2 (all-collision): **0.60 s** — i.e. at rehearsal scale the time is
  almost entirely fixed overhead, not per-row insert cost.

**Extrapolation to the real several-GB extract (honest, with caveats):**
fixed overhead is ~1 s scale even on the live-size target (FK checks grow
with the target's fact tables — the live DB has ~2.7M features, roughly
2× the rehearsal copy). The real cost driver will be bulk fact inserts
into indexed tables (features carries a unique index + two secondary
indexes; insert throughput degrades as the table outgrows cache). The
scoped real extract is expected to hold on the order of 1–10M fact rows;
at a conservative blended 5k–50k rows/s that is **~1–35 minutes** of
import time. Plan the stopped-service window at ~1 hour and the import
will not be the long pole.

## Procedure bugs found

**None in the import procedure** — all checks passed on the first run.
Design points confirmed or worth knowing for the real run:

1. `pools.chain_id` and `venues.chain_id` are **nullable** in the schema.
   The script remaps them with LEFT JOIN + `IS` matching; verified working
   (mutated-chain pools/venues inserted under the new chain id).
2. Existing dimension rows are **reused as-is, never updated**: an extract
   pool whose `(chain_id, address)` already exists in the target keeps the
   target's base/quote asset links even if the extract's differ (hit in
   rehearsal by pools of mutated assets). This is per spec.
3. The script aborts with full rollback if any extract dimension row
   fails to map (coverage assert per dimension) or if the import would
   introduce a new FK violation; pre-existing violations are only counted
   (the backup copy has none).
4. The synthetic extract's `datetime()` timestamp shift can reformat
   fractional seconds — an extract-construction artifact only. The import
   itself is byte-faithful, proven by check 5 above.
