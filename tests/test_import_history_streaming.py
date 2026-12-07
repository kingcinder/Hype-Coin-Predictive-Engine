"""Streaming-path proof for scripts/import_snapshot_history.

The leaf tables (features, market_snapshots) are merged in
keyset-paginated batches with per-batch target lookups. Two things
must hold:

1. Batch-boundary correctness — the MergeReport (and the resulting
   target DB) is identical for a tiny batch size and the default,
   including identical/conflicting mixes straddling batch
   boundaries, duplicate source keys whose first occurrence was
   inserted by an earlier batch, and the same instant stored under
   different string formatting in source vs target.
2. Scale shape — a synthetic features table large enough that the
   old full-materialization path would be visibly heavy merges
   with exact accounting under a bounded tracemalloc peak.
"""

from __future__ import annotations

import shutil
import sqlite3
import tracemalloc
from datetime import datetime, timedelta
from pathlib import Path

from scripts.import_snapshot_history import merge_history
from tests.test_import_history import _hash_db, build_source, build_target

_SCHEMA = """
CREATE TABLE chains (id INTEGER PRIMARY KEY, slug TEXT, name TEXT);
CREATE TABLE sources (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE venues (id INTEGER PRIMARY KEY, name TEXT, chain_id INTEGER);
CREATE TABLE assets (id INTEGER PRIMARY KEY, chain_id INTEGER, address TEXT);
CREATE TABLE pools (
    id INTEGER PRIMARY KEY, chain_id INTEGER, address TEXT,
    base_asset_id INTEGER, quote_asset_id INTEGER
);
CREATE TABLE pairs (
    id INTEGER PRIMARY KEY, venue_id INTEGER, chain_id INTEGER,
    base_asset_id INTEGER, quote_asset_id INTEGER, pool_id INTEGER
);
CREATE TABLE features (
    id INTEGER PRIMARY KEY, asset_id INTEGER, decision_ts TEXT,
    feature_name TEXT, feature_value REAL
);
CREATE TABLE market_snapshots (
    id INTEGER PRIMARY KEY, pair_id INTEGER, ts TEXT, source_id INTEGER,
    price_usd REAL, raw_evidence_id INTEGER
);
"""

T0 = "2026-05-01 00:00:00"
T1 = "2026-05-01 01:00:00"
T2 = "2026-05-01 02:00:00"


def _parents(conn: sqlite3.Connection, *, base: int) -> None:
    """One full reference chain; ``base`` shifts surrogate ids so
    source and target ids never agree."""
    conn.execute("INSERT INTO chains VALUES (?, 'solana', 'Solana')", (base + 1,))
    conn.execute("INSERT INTO sources VALUES (?, 'geckoterminal')", (base + 2,))
    conn.execute("INSERT INTO venues VALUES (?, 'raydium', ?)", (base + 3, base + 1))
    conn.execute("INSERT INTO assets VALUES (?, ?, 'AddrAAA')", (base + 4, base + 1))
    conn.execute("INSERT INTO assets VALUES (?, ?, 'AddrUSDC')", (base + 5, base + 1))
    conn.execute(
        "INSERT INTO pools VALUES (?, ?, 'PoolAAA', ?, ?)",
        (base + 6, base + 1, base + 4, base + 5),
    )
    conn.execute(
        "INSERT INTO pairs VALUES (?, ?, ?, ?, ?, ?)",
        (base + 7, base + 3, base + 1, base + 4, base + 5, base + 6),
    )


def _build_duplicate_fixture(source: Path, target: Path) -> None:
    """Source features (in id order) designed so that, at batch
    size 2, duplicates and skips straddle batch boundaries:

    1: key A v1.0  — new, inserted (batch 1)
    2: key B v2.0  — target-identical skip (batch 1)
    3: key A v1.0  — duplicate of the row batch 1 inserted:
                     identical skip, resolved via the target lookup
                     of a LATER batch (batch 2)
    4: key A v9.9  — duplicate, conflicting skip (batch 2)
    5: key C v3.0  — target-conflicting skip (batch 3)
    6: key D v4.0  — new, inserted (batch 3)
    7: key E v5.0  — new, inserted (batch 4)
    8: key E v5.0  — duplicate WITHIN one batch: identical skip
                     against the batch-local index (batch 4)

    Snapshots: one new row carrying a dangling evidence pointer,
    and one row whose target twin stores the same instant in a
    different string format. The KEY dedupes (parsed instants), so
    the row is skipped — classified conflicting, because payload
    agreement compares the raw carried strings, exactly as the
    pre-streaming tool classified it.
    """
    src = sqlite3.connect(source)
    src.executescript(_SCHEMA)
    _parents(src, base=100)
    asset = 104
    src.executemany(
        "INSERT INTO features (asset_id, decision_ts, feature_name, feature_value)"
        " VALUES (?, ?, ?, ?)",
        [
            (asset, T0, "momentum", 1.0),
            (asset, T0, "volume", 2.0),
            (asset, T0, "momentum", 1.0),
            (asset, T0, "momentum", 9.9),
            (asset, T1, "momentum", 3.0),
            (asset, T1, "volume", 4.0),
            (asset, T2, "momentum", 5.0),
            (asset, T2, "momentum", 5.0),
        ],
    )
    src.executemany(
        "INSERT INTO market_snapshots (pair_id, ts, source_id, price_usd, raw_evidence_id)"
        " VALUES (?, ?, ?, ?, ?)",
        [
            (107, T0, 102, 1.0, 999),  # new; evidence pointer nulled
            (107, T1, 102, 1.1, None),  # target twin, other ts format
        ],
    )
    src.commit()
    src.close()

    tgt = sqlite3.connect(target)
    tgt.executescript(_SCHEMA)
    _parents(tgt, base=0)
    tgt.executemany(
        "INSERT INTO features (asset_id, decision_ts, feature_name, feature_value)"
        " VALUES (?, ?, ?, ?)",
        [
            (4, T0, "volume", 2.0),  # key B, identical
            (4, T1, "momentum", 8.8),  # key C, conflicting (source 3.0)
        ],
    )
    tgt.execute(
        "INSERT INTO market_snapshots (pair_id, ts, source_id, price_usd, raw_evidence_id)"
        " VALUES (?, ?, ?, ?, ?)",
        (7, "2026-05-01T01:00:00+00:00", 2, 1.1, None),  # == T1 instant
    )
    tgt.commit()
    tgt.close()


def test_batch_boundary_duplicates_and_format_variants(tmp_path: Path) -> None:
    reports: dict[int, dict] = {}
    hashes: dict[int, dict] = {}
    for batch_size in (2, 1000):
        source = tmp_path / f"source-{batch_size}.db"
        target = tmp_path / f"target-{batch_size}.db"
        _build_duplicate_fixture(source, target)
        report = merge_history(source, target, batch_size=batch_size)
        reports[batch_size] = report.to_dict()
        hashes[batch_size] = _hash_db(target)
        features = report.tables["features"]
        assert (features.source_rows, features.inserted) == (8, 3)
        assert (features.skipped_identical, features.skipped_conflicting) == (3, 2)
        snapshots = report.tables["market_snapshots"]
        assert (snapshots.source_rows, snapshots.inserted) == (2, 1)
        assert (snapshots.skipped_identical, snapshots.skipped_conflicting) == (0, 1)
        assert snapshots.evidence_refs_nulled == 1
        # Idempotent at this batch size too.
        second = merge_history(source, target, batch_size=batch_size)
        assert second.tables["features"].inserted == 0
        assert second.tables["market_snapshots"].inserted == 0
    assert reports[2] == reports[1000]
    assert hashes[2] == hashes[1000]


def test_batch_size_does_not_change_report_on_standard_fixtures(tmp_path: Path) -> None:
    # Build ONCE and copy the files per run: the SQLAlchemy fixtures
    # stamp created_at/updated_at at build time, so separate builds
    # are not byte-comparable — copies of one build are.
    built_source = tmp_path / "built-source.db"
    built_target = tmp_path / "built-target.db"
    build_source(built_source)
    build_target(built_target)
    reports: dict[int, dict] = {}
    hashes: dict[int, dict] = {}
    for batch_size in (2, 3, 1000):
        source = tmp_path / f"source-{batch_size}.db"
        target = tmp_path / f"target-{batch_size}.db"
        shutil.copyfile(built_source, source)
        shutil.copyfile(built_target, target)
        reports[batch_size] = merge_history(source, target, batch_size=batch_size).to_dict()
        hashes[batch_size] = _hash_db(target)
    assert reports[2] == reports[3] == reports[1000]
    assert hashes[2] == hashes[3] == hashes[1000]


# ---------------------------------------------------------------------------
# Scale shape: 240k source features against 40k pre-existing target
# rows (30k identical + 10k conflicting overlaps). The old path would
# have materialized all 280k rows as Python dicts on both sides,
# plus a full target index; the streaming path must keep its
# tracemalloc peak a small fraction of that.
# ---------------------------------------------------------------------------

_SCALE_ASSETS = 50
_SCALE_PER_ASSET = 4800
_SCALE_SOURCE_ROWS = _SCALE_ASSETS * _SCALE_PER_ASSET  # 240_000
_SCALE_IDENTICAL = 30_000
_SCALE_CONFLICTING = 10_000
_PEAK_LIMIT_BYTES = 64 * 1024 * 1024


def _scale_feature_rows(start: int, stop: int, *, value_delta: float = 0.0):
    """Deterministic (asset_id, decision_ts, feature_name, value)
    rows for source-row positions [start, stop) in generator order
    (asset-major; per asset 120 hourly timestamps x 40 names)."""
    base = datetime(2026, 1, 1)
    for pos in range(start, stop):
        asset_offset, j = divmod(pos, _SCALE_PER_ASSET)
        ts = base + timedelta(hours=j // 40)
        yield (
            asset_offset + 1,
            ts.strftime("%Y-%m-%d %H:%M:%S"),
            f"f{j % 40}",
            float(j) + value_delta,
        )


def _scale_parents(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO chains VALUES (1, 'solana', 'Solana')")
    conn.execute("INSERT INTO sources VALUES (1, 'geckoterminal')")
    conn.execute("INSERT INTO venues VALUES (1, 'raydium', 1)")
    for asset_id in range(1, _SCALE_ASSETS + 1):
        conn.execute("INSERT INTO assets VALUES (?, 1, ?)", (asset_id, f"Addr{asset_id:04d}"))
    conn.execute("INSERT INTO pools VALUES (1, 1, 'PoolAAA', 1, 2)")
    conn.execute("INSERT INTO pairs VALUES (1, 1, 1, 1, 2, 1)")


def _build_scale_dbs(source: Path, target: Path) -> None:
    src = sqlite3.connect(source)
    src.executescript(_SCHEMA)
    _scale_parents(src)
    src.execute(
        "CREATE UNIQUE INDEX ux_features_key ON features (asset_id, decision_ts, feature_name)"
    )
    chunk: list[tuple] = []
    for row in _scale_feature_rows(0, _SCALE_SOURCE_ROWS):
        chunk.append(row)
        if len(chunk) >= 10_000:
            src.executemany(
                "INSERT INTO features (asset_id, decision_ts, feature_name, feature_value)"
                " VALUES (?, ?, ?, ?)",
                chunk,
            )
            chunk.clear()
    if chunk:
        src.executemany(
            "INSERT INTO features (asset_id, decision_ts, feature_name, feature_value)"
            " VALUES (?, ?, ?, ?)",
            chunk,
        )
    src.commit()
    src.close()

    tgt = sqlite3.connect(target)
    tgt.executescript(_SCHEMA)
    _scale_parents(tgt)
    tgt.execute(
        "CREATE UNIQUE INDEX ux_features_key ON features (asset_id, decision_ts, feature_name)"
    )
    tgt.executemany(
        "INSERT INTO features (asset_id, decision_ts, feature_name, feature_value)"
        " VALUES (?, ?, ?, ?)",
        _scale_feature_rows(0, _SCALE_IDENTICAL),
    )
    tgt.executemany(
        "INSERT INTO features (asset_id, decision_ts, feature_name, feature_value)"
        " VALUES (?, ?, ?, ?)",
        _scale_feature_rows(
            _SCALE_IDENTICAL,
            _SCALE_IDENTICAL + _SCALE_CONFLICTING,
            value_delta=1000.0,
        ),
    )
    tgt.commit()
    tgt.close()


def test_streaming_scale_shape_bounded_memory(tmp_path: Path) -> None:
    source = tmp_path / "scale-source.db"
    target = tmp_path / "scale-target.db"
    _build_scale_dbs(source, target)

    tracemalloc.start()
    try:
        report = merge_history(source, target, batch_size=500)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    features = report.tables["features"]
    assert features.source_rows == _SCALE_SOURCE_ROWS
    assert features.inserted == _SCALE_SOURCE_ROWS - _SCALE_IDENTICAL - _SCALE_CONFLICTING
    assert features.skipped_identical == _SCALE_IDENTICAL
    assert features.skipped_conflicting == _SCALE_CONFLICTING
    assert (
        features.inserted + features.skipped_identical + features.skipped_conflicting
        == features.source_rows
    )
    assert report.foreign_key_violations == 0
    assert peak < _PEAK_LIMIT_BYTES, (
        f"streaming merge peaked at {peak / 2**20:.1f} MiB of traced Python "
        f"allocations; limit is {_PEAK_LIMIT_BYTES / 2**20:.0f} MiB — the "
        "merge must stay batch-bounded, not table-bounded"
    )

    second = merge_history(source, target, batch_size=500)
    assert second.tables["features"].inserted == 0
    assert second.tables["features"].skipped_identical == (_SCALE_SOURCE_ROWS - _SCALE_CONFLICTING)
    assert second.tables["features"].skipped_conflicting == _SCALE_CONFLICTING
