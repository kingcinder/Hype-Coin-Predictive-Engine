#!/usr/bin/env python3
"""Import snapshot history from an old serpent.db into a live one.

Track A (2026-12-03): the event labeler (``forecast.labels.
generate_event_labels``) can only resolve a decision point once the
snapshots covering its forward path exist. The VPS has collected
snapshots only since 2026-11-30, so every slow event is still
censored there. The old engine database holds months of earlier
history; this tool merges that history into a target DB so the old
decision points can resolve under the current code.

WHAT THE LABELER CONSUMES (read from source, not assumed):

- ``features`` — the decision points themselves:
  ``generate_event_labels`` iterates the distinct
  ``(Feature.asset_id, Feature.decision_ts)`` pairs
  (forecast/labels.py). Without the old feature rows there are no
  old decision points and the imported snapshots are inert.
- ``market_snapshots`` — the entry price and the forward price path,
  read via ``backtest.runner.point_in_time_market_rows``: snapshots
  of every pair whose ``base_asset_id`` is the decision asset,
  gated on ``ts`` / ``observed_at``. The labeler reads ``pair_id``,
  ``ts``, ``observed_at``, ``price_usd``; the whole row is carried
  so the record stays complete.
- ``pairs`` — the join between assets and snapshots
  (``Pair.base_asset_id``), plus the reference chain the pair and
  snapshot rows hang from: ``venues``, ``chains``, ``assets``,
  ``pools``, ``sources``.

``labels`` are deliberately NOT imported: they are the labeler's
OUTPUT, and the source DB's labels were computed under older
semantics — importing a stale ``event_complete="1"`` row would make
the target labeler skip a point it should recompute. Labels are
regenerated on the target after the import. ``liquidity_snapshots``
and ``holders`` are not read by the event labeler and are out of
scope.

MERGE SEMANTICS — insert-missing-only:

- Identity is each table's own declared unique constraint (the
  codebase's definition of "same row"), with foreign keys resolved
  through parent natural keys, so source and target surrogate ids
  never need to agree:

    chains            (slug)
    sources           (name)
    venues            (name, chain)
    assets            (chain, address)
    pools             (chain, address)
    pairs             (venue, base_asset, quote_asset, pool)
    features          (asset, decision_ts, feature_name)
    market_snapshots  (pair, ts, source)

- A source row whose natural key already exists in the target is
  SKIPPED — never updated, never deleted. Skips are classified
  ``skipped_identical`` (carried columns agree) vs
  ``skipped_conflicting`` (same identity, different payload — the
  target's row wins and the difference is reported, not merged).
  The classification ignores ``created_at`` / ``updated_at``
  bookkeeping and ``market_snapshots.raw_evidence_id`` (see below).
- Re-running the merge inserts zero rows: idempotent by
  construction.
- Datetime key components (``features.decision_ts``,
  ``market_snapshots.ts``) are compared as parsed instants, not raw
  strings, so the same instant stored with different string
  formatting still dedupes. Carried values are always copied
  byte-identically from the source row.
- ``market_snapshots.raw_evidence_id`` points into
  ``raw_evidence_items``, which is NOT imported (the evidence lake
  is not snapshot history and the labeler never reads the pointer).
  Inserted snapshots carry NULL there; the report counts how many
  source pointers were dropped (``evidence_refs_nulled``).
- Schema tolerance: only columns present in BOTH databases are
  carried (the source may predate the target's alembic head). A
  target column that is NOT NULL, has no default, and cannot be
  carried aborts the merge — the tool never fabricates values.
- Everything runs in one transaction; ``--dry-run`` rolls it back
  after computing the identical report. The tool takes no backup —
  the operator's backup discipline owns that (it prints a reminder).

MEMORY — the merge streams, it does not materialize:

- The leaf tables (``features``, ``market_snapshots`` — nothing in
  scope references them) are merged in keyset-paginated batches
  (``--batch-size``, default 1000): source rows are read in
  ``id``-ordered windows, and for each batch only the target rows
  matching that batch's natural keys are fetched (a TEMP staging
  table of the batch's non-datetime key components joined against
  the target, plus a padded window on the datetime component;
  exact key matching — parsed instants included — happens in
  Python). Peak memory is bounded by the batch size and the
  target's row density inside one batch window, never by table
  size. This is the fix for the merge-A OOM on the VPS, where the
  old full-materialization path needed 40G+ for 56M source +
  17.7M target feature rows against 11.9G of RAM.
- The six reference tables keep the materialized path: their
  identity maps must stay resident anyway (children resolve
  foreign keys through them), and at their real sizes (tens of
  thousands of rows) that is a few megabytes. The path is GUARDED:
  if a reference table's source or target row count ever exceeds
  ``_FULL_MATERIALIZATION_ROW_LIMIT`` the merge aborts with a
  named error instead of silently OOMing — growing past the limit
  means the table needs a streaming path of its own first.

Usage::

    python scripts/import_snapshot_history.py \
        --source /path/to/old-serpent.db --target /path/to/serpent.db
    python scripts/import_snapshot_history.py \
        --source old.db --target live.db --dry-run --report-json report.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Table specs, in dependency order (parents before children).
#
# Key component kinds:
#   ("col", column)              — raw stored value
#   ("ts", column)               — datetime, compared as a parsed instant
#   ("fk", column, parent_table) — resolved to the parent's natural key
# fk_remap maps every in-scope FK column to its parent table so inserted
# rows point at TARGET ids, never at source ids.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TableSpec:
    name: str
    key: tuple[tuple[str, ...], ...]
    fk_remap: dict[str, str]


TABLE_SPECS: tuple[TableSpec, ...] = (
    TableSpec("chains", (("col", "slug"),), {}),
    TableSpec("sources", (("col", "name"),), {}),
    TableSpec(
        "venues",
        (("col", "name"), ("fk", "chain_id", "chains")),
        {"chain_id": "chains"},
    ),
    TableSpec(
        "assets",
        (("fk", "chain_id", "chains"), ("col", "address")),
        {"chain_id": "chains"},
    ),
    TableSpec(
        "pools",
        (("fk", "chain_id", "chains"), ("col", "address")),
        {"chain_id": "chains", "base_asset_id": "assets", "quote_asset_id": "assets"},
    ),
    TableSpec(
        "pairs",
        (
            ("fk", "venue_id", "venues"),
            ("fk", "base_asset_id", "assets"),
            ("fk", "quote_asset_id", "assets"),
            ("fk", "pool_id", "pools"),
        ),
        {
            "venue_id": "venues",
            "chain_id": "chains",
            "base_asset_id": "assets",
            "quote_asset_id": "assets",
            "pool_id": "pools",
        },
    ),
    TableSpec(
        "features",
        (("fk", "asset_id", "assets"), ("ts", "decision_ts"), ("col", "feature_name")),
        {"asset_id": "assets"},
    ),
    TableSpec(
        "market_snapshots",
        (("fk", "pair_id", "pairs"), ("ts", "ts"), ("fk", "source_id", "sources")),
        {"pair_id": "pairs", "source_id": "sources"},
    ),
)

# Columns excluded from the identical/conflicting payload comparison:
# row-keeping timestamps (a re-observed row differs there without any
# history content differing) and the evidence pointer the import does
# not carry.
_COMPARE_EXCLUDE = {"created_at", "updated_at", "raw_evidence_id"}

# Leaf tables (nothing in scope references them) are merged through
# the streaming path (see the module docstring): keyset-paginated
# source reads + per-batch target lookups, so memory stays bounded
# regardless of their size. Parent tables are inserted row-by-row so
# their new target ids can be registered for child resolution.
_STREAMING_TABLES = {"features", "market_snapshots"}

# Default source rows per streaming batch (CLI: --batch-size).
_DEFAULT_BATCH_SIZE = 1000

# The non-leaf (reference) tables are still merged by materializing
# both sides: their identity maps must stay resident for child FK
# resolution regardless, so a streaming variant would not bound
# memory the way it does for the leaves. At their real sizes (tens
# of thousands of rows) the materialization is a few megabytes. This
# limit makes the assumption loud instead of silent: a reference
# table that grows past it aborts the merge with a named error
# rather than OOMing the box (the merge-A failure shape).
_FULL_MATERIALIZATION_ROW_LIMIT = 250_000

# Datetime-window padding for the streaming target lookup. Stored
# datetime strings are ISO variants whose date part can shift by
# under a day against the UTC instant (timezone offsets), so a
# ±2-day string window around the batch's instant range is a safe
# coarse filter; exact instant matching happens in Python.
_TS_WINDOW_PAD_DAYS = 2


@dataclass
class TableReport:
    source_rows: int = 0
    inserted: int = 0
    skipped_identical: int = 0
    skipped_conflicting: int = 0
    evidence_refs_nulled: int = 0


@dataclass
class MergeReport:
    tables: dict[str, TableReport] = field(default_factory=dict)
    dry_run: bool = False
    foreign_key_violations: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "foreign_key_violations": self.foreign_key_violations,
            "tables": {
                name: {
                    "source_rows": rep.source_rows,
                    "inserted": rep.inserted,
                    "skipped_identical": rep.skipped_identical,
                    "skipped_conflicting": rep.skipped_conflicting,
                    "evidence_refs_nulled": rep.evidence_refs_nulled,
                }
                for name, rep in self.tables.items()
            },
        }


class MergeError(RuntimeError):
    """The merge cannot proceed without fabricating data."""


@dataclass
class _Context:
    """Identity maps built up table by table, in dependency order."""

    # Per table: row id in that DB -> fully-resolved natural key.
    source_keys: dict[str, dict[int, tuple[Any, ...]]] = field(default_factory=dict)
    target_keys: dict[str, dict[int, tuple[Any, ...]]] = field(default_factory=dict)
    # Per table: natural key -> target id / target row as stored.
    target_id_by_key: dict[str, dict[tuple[Any, ...], int]] = field(default_factory=dict)
    target_row_by_key: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = field(
        default_factory=dict
    )


def _norm_ts(value: Any) -> Any:
    """Normalize a stored datetime string to a naive-UTC datetime for
    key comparison; unparseable values compare as their raw selves."""
    if not isinstance(value, str):
        return value
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed


def _table_columns(conn: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return [{"name": row[1], "notnull": bool(row[3]), "default": row[4]} for row in rows]


def _fetch_dicts(conn: sqlite3.Connection, table: str, columns: list[str]) -> list[dict[str, Any]]:
    cols = ", ".join(f'"{c}"' for c in columns)
    cursor = conn.execute(f'SELECT {cols} FROM "{table}"')
    names = [desc[0] for desc in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def _key_for(
    spec: TableSpec,
    row: dict[str, Any],
    id_to_key: dict[str, dict[int, tuple[Any, ...]]],
    *,
    owner: str,
) -> tuple[Any, ...]:
    """A row's fully-resolved natural key. ``id_to_key`` is the
    id -> natural-key map set of the DB the row came from (parents
    must already be processed)."""
    parts: list[Any] = []
    for component in spec.key:
        kind = component[0]
        if kind == "col":
            parts.append(row[component[1]])
        elif kind == "ts":
            parts.append(_norm_ts(row[component[1]]))
        elif kind == "fk":
            fk_value = row[component[1]]
            if fk_value is None:
                parts.append(None)
            else:
                parent_table = component[2]
                parent_key = id_to_key[parent_table].get(int(fk_value))
                if parent_key is None:
                    raise MergeError(
                        f"{owner} row in {spec.name} references missing "
                        f"{parent_table} id {fk_value}"
                    )
                parts.append(parent_key)
        else:  # pragma: no cover - spec authoring error
            raise MergeError(f"unknown key component kind {kind!r} in {spec.name}")
    return tuple(parts)


def _candidate_row(
    spec: TableSpec, source_row: dict[str, Any], carried: list[str], ctx: _Context
) -> dict[str, Any]:
    """The row as it would land in the target: carried columns copied
    byte-identically, FK columns remapped to target ids, the evidence
    pointer nulled."""
    candidate: dict[str, Any] = {}
    for col in carried:
        if col == "raw_evidence_id" and spec.name == "market_snapshots":
            candidate[col] = None
        elif col in spec.fk_remap:
            fk_value = source_row[col]
            if fk_value is None:
                candidate[col] = None
            else:
                parent_table = spec.fk_remap[col]
                parent_key = ctx.source_keys[parent_table][int(fk_value)]
                candidate[col] = ctx.target_id_by_key[parent_table][parent_key]
        else:
            candidate[col] = source_row[col]
    return candidate


def _payloads_agree(
    candidate: dict[str, Any], existing_row: dict[str, Any], carried: list[str]
) -> bool:
    return all(
        candidate.get(col) == existing_row.get(col)
        for col in carried
        if col not in _COMPARE_EXCLUDE
    )


def merge_history(
    source_path: str | Path,
    target_path: str | Path,
    *,
    dry_run: bool = False,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    cache_gb: float | None = None,
) -> MergeReport:
    """Merge the labeler's snapshot history from ``source_path`` into
    ``target_path``, insert-missing-only. See the module docstring."""
    source_path = Path(source_path)
    target_path = Path(target_path)
    if not source_path.is_file():
        raise MergeError(f"source DB not found: {source_path}")
    if not target_path.is_file():
        raise MergeError(f"target DB not found: {target_path}")
    if source_path.resolve() == target_path.resolve():
        raise MergeError("source and target are the same file; refusing to merge")
    if batch_size < 1:
        raise MergeError(f"batch_size must be >= 1, got {batch_size}")

    source = sqlite3.connect(f"file:{source_path}?mode=ro", uri=True)
    target = sqlite3.connect(str(target_path))
    if cache_gb is not None:
        if cache_gb <= 0:
            raise MergeError(f"cache_gb must be > 0, got {cache_gb}")
        cache_kib = int(cache_gb * 1024 * 1024)
        for conn in (source, target):
            conn.execute(f"PRAGMA cache_size = -{cache_kib}")
    try:
        return _merge(source, target, dry_run=dry_run, batch_size=batch_size)
    finally:
        source.close()
        target.close()


def _merge(
    source: sqlite3.Connection,
    target: sqlite3.Connection,
    *,
    dry_run: bool,
    batch_size: int,
) -> MergeReport:
    report = MergeReport(dry_run=dry_run)
    ctx = _Context()
    target.execute("BEGIN")
    try:
        for spec in TABLE_SPECS:
            rep = TableReport()
            report.tables[spec.name] = rep
            _merge_table(
                spec, source=source, target=target, rep=rep, ctx=ctx, batch_size=batch_size
            )
        violations = target.execute("PRAGMA foreign_key_check").fetchall()
        report.foreign_key_violations = len(violations)
    except BaseException:
        target.execute("ROLLBACK")
        raise
    if dry_run:
        target.execute("ROLLBACK")
    else:
        target.execute("COMMIT")
    return report


def _merge_table(
    spec: TableSpec,
    *,
    source: sqlite3.Connection,
    target: sqlite3.Connection,
    rep: TableReport,
    ctx: _Context,
    batch_size: int,
) -> None:
    source_cols_info = _table_columns(source, spec.name)
    target_cols_info = _table_columns(target, spec.name)
    if not source_cols_info:
        raise MergeError(f"table {spec.name} missing from source DB")
    if not target_cols_info:
        raise MergeError(f"table {spec.name} missing from target DB")
    source_col_names = {c["name"] for c in source_cols_info}
    target_col_names = [c["name"] for c in target_cols_info]
    carried = [name for name in target_col_names if name != "id" and name in source_col_names]
    # A target column we cannot carry must be fillable by the DB itself.
    uncoverable = [
        c["name"]
        for c in target_cols_info
        if c["name"] != "id" and c["name"] not in carried and c["notnull"] and c["default"] is None
    ]
    if uncoverable:
        raise MergeError(
            f"target table {spec.name} has NOT NULL columns with no default "
            f"that the source cannot supply: {uncoverable}"
        )
    # Every column the identity/remap logic touches must exist on both
    # sides — fail here with a named column, not mid-merge with a KeyError.
    spec_columns = {comp[1] for comp in spec.key} | set(spec.fk_remap)
    missing = spec_columns - source_col_names - {"id"}
    missing |= spec_columns - set(target_col_names)
    if missing:
        raise MergeError(
            f"table {spec.name}: identity/remap columns missing from a schema: {sorted(missing)}"
        )

    if spec.name in _STREAMING_TABLES:
        _merge_table_streaming(
            spec,
            source=source,
            target=target,
            rep=rep,
            ctx=ctx,
            carried=carried,
            target_col_names=target_col_names,
            batch_size=batch_size,
        )
    else:
        _merge_table_materialized(
            spec,
            source=source,
            target=target,
            rep=rep,
            ctx=ctx,
            carried=carried,
            target_col_names=target_col_names,
        )


def _merge_table_materialized(
    spec: TableSpec,
    *,
    source: sqlite3.Connection,
    target: sqlite3.Connection,
    rep: TableReport,
    ctx: _Context,
    carried: list[str],
    target_col_names: list[str],
) -> None:
    """The original full-materialization merge, kept for the six
    reference tables. Their identity maps must stay resident for
    child FK resolution anyway, so streaming them would not bound
    memory — but the row-count guard below keeps the size assumption
    loud: past ``_FULL_MATERIALIZATION_ROW_LIMIT`` rows on either
    side this aborts with a named error instead of OOMing."""
    for owner, conn in (("source", source), ("target", target)):
        count = int(conn.execute(f'SELECT COUNT(*) FROM "{spec.name}"').fetchone()[0])
        if count > _FULL_MATERIALIZATION_ROW_LIMIT:
            raise MergeError(
                f"table {spec.name} has {count} {owner} rows, above the "
                f"full-materialization limit of {_FULL_MATERIALIZATION_ROW_LIMIT}; "
                "reference tables are merged in memory by design (their identity "
                "maps must stay resident for child FK resolution) — this table "
                "needs a streaming path before it can be merged at this size"
            )

    # Index the target's existing rows by natural key.
    index: dict[tuple[Any, ...], tuple[int, dict[str, Any]]] = {}
    keys_of_target: dict[int, tuple[Any, ...]] = {}
    for row in _fetch_dicts(target, spec.name, target_col_names):
        key = _key_for(spec, row, ctx.target_keys, owner="target")
        index[key] = (int(row["id"]), row)
        keys_of_target[int(row["id"])] = key
    ctx.target_keys[spec.name] = keys_of_target
    ctx.target_id_by_key[spec.name] = {key: row_id for key, (row_id, _) in index.items()}
    ctx.target_row_by_key[spec.name] = {key: row for key, (_, row) in index.items()}

    source_rows = _fetch_dicts(source, spec.name, ["id", *carried])
    rep.source_rows = len(source_rows)
    keys_of_source: dict[int, tuple[Any, ...]] = {}
    ctx.source_keys[spec.name] = keys_of_source

    placeholders = ", ".join("?" for _ in carried)
    col_list = ", ".join(f'"{c}"' for c in carried)
    insert_sql = f'INSERT INTO "{spec.name}" ({col_list}) VALUES ({placeholders})'

    for row in source_rows:
        key = _key_for(spec, row, ctx.source_keys, owner="source")
        keys_of_source[int(row["id"])] = key
        existing = index.get(key)
        if existing is not None:
            _, existing_row = existing
            candidate = _candidate_row(spec, row, carried, ctx)
            if _payloads_agree(candidate, existing_row, carried):
                rep.skipped_identical += 1
            else:
                rep.skipped_conflicting += 1
            continue

        candidate = _candidate_row(spec, row, carried, ctx)
        values = tuple(candidate[col] for col in carried)
        cursor = target.execute(insert_sql, values)
        lastrowid = cursor.lastrowid
        if lastrowid is None:
            raise MergeError(f"insert into {spec.name} produced no rowid")
        new_id = int(lastrowid)
        index[key] = (new_id, candidate)
        keys_of_target[new_id] = key
        ctx.target_id_by_key[spec.name][key] = new_id
        rep.inserted += 1


def _iter_source_batches(
    conn: sqlite3.Connection, table: str, columns: list[str], batch_size: int
) -> Any:
    """Keyset-paginated source reads: ``id``-ordered windows of at
    most ``batch_size`` rows. ``id`` is the integer primary key both
    schemas carry; ordering by it makes batch composition — and so
    the merge report — independent of the batch size."""
    cols = ", ".join(f'"{c}"' for c in columns)
    last_id: int | None = None
    while True:
        if last_id is None:
            cursor = conn.execute(
                f'SELECT {cols} FROM "{table}" ORDER BY id LIMIT ?', (batch_size,)
            )
        else:
            cursor = conn.execute(
                f'SELECT {cols} FROM "{table}" WHERE id > ? ORDER BY id LIMIT ?',
                (last_id, batch_size),
            )
        names = [desc[0] for desc in cursor.description]
        rows = [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]
        if not rows:
            return
        yield rows
        last_id = int(rows[-1]["id"])
        if len(rows) < batch_size:
            return


def _lookup_value(spec: TableSpec, key: tuple[Any, ...], idx: int, ctx: _Context) -> Any:
    """One non-datetime key component translated into target space:
    raw stored values pass through; FK components become the TARGET
    id of the parent row with that natural key."""
    component = spec.key[idx]
    if component[0] == "col":
        return key[idx]
    parent_key = key[idx]
    if parent_key is None:
        return None
    return ctx.target_id_by_key[component[2]][parent_key]


def _fetch_target_row_for_key(
    target: sqlite3.Connection,
    spec: TableSpec,
    *,
    target_col_names: list[str],
    key: tuple[Any, ...],
    ctx: _Context,
) -> dict[str, Any] | None:
    """Single-key target lookup, used for keys whose lookup tuple
    contains a NULL component (a NULL never matches through the
    staging-table join, so these go one by one with null-safe
    ``IS ?`` comparisons and Python-side exact key matching)."""
    conds: list[str] = []
    params: list[Any] = []
    for idx, component in enumerate(spec.key):
        if component[0] == "ts":
            continue
        conds.append(f'"{component[1]}" IS ?')
        params.append(_lookup_value(spec, key, idx, ctx))
    cols = ", ".join(f'"{c}"' for c in target_col_names)
    cursor = target.execute(f'SELECT {cols} FROM "{spec.name}" WHERE {" AND ".join(conds)}', params)
    names = [desc[0] for desc in cursor.description]
    for raw in cursor.fetchall():
        row = dict(zip(names, raw, strict=True))
        if _key_for(spec, row, ctx.target_keys, owner="target") == key:
            return row
    return None


def _fetch_target_rows_for_batch(
    target: sqlite3.Connection,
    spec: TableSpec,
    *,
    target_col_names: list[str],
    keys: list[tuple[Any, ...]],
    ctx: _Context,
) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Fetch ONLY the target rows whose natural keys appear in this
    batch. The batch's non-datetime key components (FKs already
    translated to target ids) are staged in a TEMP table and joined
    against the target; when the spec has exactly one datetime key
    component and every batch value parses to an instant, a padded
    string window on that column narrows the join further. Exact
    matching — parsed instants included — is done in Python against
    the batch's key set, so stored-string formatting differences
    still dedupe exactly as the materialized path deduped. Rows
    inserted earlier in this same merge are visible to the join
    (same connection, same transaction), which is what keeps
    duplicate source keys across batch boundaries classified
    against the row this run inserted."""
    wanted = set(keys)
    found: dict[tuple[Any, ...], dict[str, Any]] = {}
    plain_idx = [i for i, comp in enumerate(spec.key) if comp[0] != "ts"]
    ts_idx = [i for i, comp in enumerate(spec.key) if comp[0] == "ts"]

    bulk_keys: list[tuple[Any, ...]] = []
    fallback_keys: list[tuple[Any, ...]] = []
    for key in wanted:
        if not plain_idx or any(_lookup_value(spec, key, idx, ctx) is None for idx in plain_idx):
            fallback_keys.append(key)
        else:
            bulk_keys.append(key)

    if bulk_keys:
        staging = f"_merge_lookup_{spec.name}"
        staging_cols = ", ".join(f'"{spec.key[i][1]}"' for i in plain_idx)
        target.execute(f'CREATE TEMP TABLE IF NOT EXISTS "{staging}" ({staging_cols})')
        try:
            target.execute(f'DELETE FROM "{staging}"')
            placeholders = ", ".join("?" for _ in plain_idx)
            distinct_tuples = list(
                dict.fromkeys(
                    tuple(_lookup_value(spec, key, idx, ctx) for idx in plain_idx)
                    for key in bulk_keys
                )
            )
            target.executemany(f'INSERT INTO "{staging}" VALUES ({placeholders})', distinct_tuples)
            window_sql = ""
            window_params: tuple[Any, ...] = ()
            if len(ts_idx) == 1:
                instants = [key[ts_idx[0]] for key in bulk_keys]
                if all(isinstance(value, datetime) for value in instants):
                    pad = timedelta(days=_TS_WINDOW_PAD_DAYS)
                    low = (min(instants) - pad).date().isoformat()
                    # "~" sorts after every separator a stored ISO
                    # string can carry, so the bound covers the whole
                    # of the high date (see _TS_WINDOW_PAD_DAYS).
                    high = (max(instants) + pad).date().isoformat() + "~"
                    window_sql = f' AND t."{spec.key[ts_idx[0]][1]}" BETWEEN ? AND ?'
                    window_params = (low, high)
            join = " AND ".join(f't."{spec.key[i][1]}" = s."{spec.key[i][1]}"' for i in plain_idx)
            cols_sql = ", ".join(f't."{c}"' for c in target_col_names)
            cursor = target.execute(
                f'SELECT {cols_sql} FROM "{spec.name}" t JOIN "{staging}" s ON {join}{window_sql}',
                window_params,
            )
            names = [desc[0] for desc in cursor.description]
            for raw in cursor.fetchall():
                row = dict(zip(names, raw, strict=True))
                row_key = _key_for(spec, row, ctx.target_keys, owner="target")
                if row_key in wanted:
                    found[row_key] = row
        finally:
            target.execute(f'DROP TABLE IF EXISTS "{staging}"')

    for key in fallback_keys:
        fetched = _fetch_target_row_for_key(
            target, spec, target_col_names=target_col_names, key=key, ctx=ctx
        )
        if fetched is not None:
            found[key] = fetched
    return found


def _merge_table_streaming(
    spec: TableSpec,
    *,
    source: sqlite3.Connection,
    target: sqlite3.Connection,
    rep: TableReport,
    ctx: _Context,
    carried: list[str],
    target_col_names: list[str],
    batch_size: int,
) -> None:
    """Streaming merge for the leaf tables. Per batch: one paginated
    source window, one bounded target lookup for that window's keys,
    one ``executemany`` insert. Nothing is retained across batches —
    leaf tables have no children, so the per-table identity maps the
    materialized path builds stay empty here instead of growing to
    table size (they were half the old path's memory)."""
    ctx.source_keys[spec.name] = {}
    ctx.target_keys[spec.name] = {}
    ctx.target_id_by_key[spec.name] = {}
    ctx.target_row_by_key[spec.name] = {}

    placeholders = ", ".join("?" for _ in carried)
    col_list = ", ".join(f'"{c}"' for c in carried)
    insert_sql = f'INSERT INTO "{spec.name}" ({col_list}) VALUES ({placeholders})'

    for batch in _iter_source_batches(source, spec.name, ["id", *carried], batch_size):
        rep.source_rows += len(batch)
        keys = [_key_for(spec, row, ctx.source_keys, owner="source") for row in batch]
        existing_rows = _fetch_target_rows_for_batch(
            target, spec, target_col_names=target_col_names, keys=keys, ctx=ctx
        )
        # Keys inserted earlier in THIS batch: a duplicate source row
        # later in the same window classifies against the candidate
        # its first occurrence produced, exactly as the materialized
        # path classified against its in-memory index.
        batch_index: dict[tuple[Any, ...], dict[str, Any]] = {}
        pending: list[tuple[Any, ...]] = []
        for row, key in zip(batch, keys, strict=True):
            if key in batch_index:
                existing_row: dict[str, Any] | None = batch_index[key]
            else:
                existing_row = existing_rows.get(key)
            candidate = _candidate_row(spec, row, carried, ctx)
            if existing_row is not None:
                if _payloads_agree(candidate, existing_row, carried):
                    rep.skipped_identical += 1
                else:
                    rep.skipped_conflicting += 1
                continue
            if spec.name == "market_snapshots" and row.get("raw_evidence_id") is not None:
                rep.evidence_refs_nulled += 1
            pending.append(tuple(candidate[col] for col in carried))
            batch_index[key] = candidate
            rep.inserted += 1
        if pending:
            target.executemany(insert_sql, pending)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge snapshot history from an old serpent.db into a "
        "target DB, insert-missing-only (see module docstring)."
    )
    parser.add_argument("--source", required=True, help="old serpent.db (read-only)")
    parser.add_argument("--target", required=True, help="target serpent.db (merged into)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="compute the full report, then roll back — target untouched",
    )
    parser.add_argument("--report-json", help="also write the merge report as JSON to this path")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=_DEFAULT_BATCH_SIZE,
        help="source rows per streaming batch for the leaf tables "
        f"(features, market_snapshots; default {_DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--cache-gb",
        type=float,
        default=None,
        help="SQLite page cache per connection, in GiB (sets PRAGMA "
        "cache_size on both connections; default: SQLite's own default)",
    )
    args = parser.parse_args(argv)

    print(
        "NOTE: this tool takes no backup of the target. Back the target up before a live run.",
        file=sys.stderr,
    )
    try:
        report = merge_history(
            args.source,
            args.target,
            dry_run=args.dry_run,
            batch_size=args.batch_size,
            cache_gb=args.cache_gb,
        )
    except MergeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    header = (
        f"{'table':<18} {'source':>8} {'inserted':>9} {'skip==':>7} {'skip!=':>7} {'nulled':>7}"
    )
    print(header)
    for name, rep in report.tables.items():
        print(
            f"{name:<18} {rep.source_rows:>8} {rep.inserted:>9} "
            f"{rep.skipped_identical:>7} {rep.skipped_conflicting:>7} "
            f"{rep.evidence_refs_nulled:>7}"
        )
    print(f"foreign_key_check violations in target after merge: {report.foreign_key_violations}")
    if report.dry_run:
        print("DRY RUN — transaction rolled back, target unchanged.")
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
