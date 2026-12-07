"""Insert-missing-only history import (scripts/import_snapshot_history).

Proof shape: a small source fixture DB and a target fixture DB with
deliberately overlapping rows and deliberately different surrogate
ids. The merge must (a) insert exactly the missing rows, (b) skip
every existing natural key — identical or conflicting — without
touching the target's bytes (verified by per-row hashes of every
in-scope table before/after), and (c) insert zero rows on a second
run. A final test runs the real event labeler over a merged DB and
shows an imported October decision point resolving to a completed
event — the import actually feeds the labeler.
"""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from forecast.labels import (
    LABEL_EVENT_COMPLETE,
    LABEL_EVENT_OCCURRED,
    LABEL_EVENT_PEAK_GAIN,
    generate_event_labels,
)
from scripts.import_snapshot_history import TABLE_SPECS, merge_history
from storage import models
from storage.database import Base

T0 = datetime(2026, 5, 1, 0, 0)  # target-era decision point
T1 = datetime(2026, 10, 2, 0, 0)  # imported October decision point
H = timedelta(hours=1)

IN_SCOPE_TABLES = [spec.name for spec in TABLE_SPECS]


def _create_db(path: Path) -> Session:
    engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    return Session(engine)


def _chain(session: Session, *, row_id: int, slug: str, name: str) -> None:
    session.add(
        models.Chain(
            id=row_id,
            slug=slug,
            name=name,
            vm_type="svm",
            native_symbol="SOL",
            finality_profile={},
        )
    )


def _source_row(session: Session, *, row_id: int, name: str) -> None:
    session.add(
        models.Source(id=row_id, name=name, source_type="market", tier="primary", enabled=True)
    )


def _venue(session: Session, *, row_id: int, name: str, chain_id: int) -> None:
    session.add(models.Venue(id=row_id, venue_type="dex", name=name, chain_id=chain_id))


def _asset(
    session: Session,
    *,
    row_id: int,
    chain_id: int,
    address: str,
    symbol: str,
    name: str,
    first_seen_at: datetime,
) -> None:
    session.add(
        models.Asset(
            id=row_id,
            chain_id=chain_id,
            address=address,
            symbol=symbol,
            name=name,
            first_seen_at=first_seen_at,
        )
    )


def _pool(
    session: Session,
    *,
    row_id: int,
    chain_id: int,
    address: str,
    base_asset_id: int,
    quote_asset_id: int,
) -> None:
    session.add(
        models.Pool(
            id=row_id,
            chain_id=chain_id,
            address=address,
            dex_id="raydium",
            base_asset_id=base_asset_id,
            quote_asset_id=quote_asset_id,
            created_at_source=T0,
        )
    )


def _pair(
    session: Session,
    *,
    row_id: int,
    venue_id: int,
    chain_id: int,
    base_asset_id: int,
    quote_asset_id: int,
    pool_id: int | None,
) -> None:
    session.add(
        models.Pair(
            id=row_id,
            venue_id=venue_id,
            chain_id=chain_id,
            base_asset_id=base_asset_id,
            quote_asset_id=quote_asset_id,
            pool_id=pool_id,
            created_at_source=T0,
        )
    )


def _feature(
    session: Session,
    *,
    asset_id: int,
    decision_ts: datetime,
    feature_name: str,
    feature_value: float,
) -> None:
    session.add(
        models.Feature(
            asset_id=asset_id,
            decision_ts=decision_ts,
            observed_at=decision_ts,
            feature_name=feature_name,
            feature_value=feature_value,
            source_count=1,
            freshness_score=0.5,
            missing_flag=False,
            source_refs={},
        )
    )


def _snapshot(
    session: Session,
    *,
    pair_id: int,
    source_id: int,
    ts: datetime,
    price: float,
    raw_evidence_id: int | None = None,
) -> None:
    session.add(
        models.MarketSnapshot(
            pair_id=pair_id,
            source_id=source_id,
            ts=ts,
            observed_at=ts,
            open=price,
            high=price,
            low=price,
            close=price,
            price_usd=price,
            volume_usd=100.0,
            raw_evidence_id=raw_evidence_id,
        )
    )


def build_target(path: Path) -> None:
    """The 'live' DB: one chain/source/venue/asset/pair, a May
    decision point, and two snapshots."""
    session = _create_db(path)
    _chain(session, row_id=1, slug="solana", name="Solana")
    _source_row(session, row_id=1, name="geckoterminal")
    _venue(session, row_id=1, name="raydium", chain_id=1)
    _asset(
        session,
        row_id=1,
        chain_id=1,
        address="AddrAAA",
        symbol="AAA",
        name="Asset A",
        first_seen_at=T0,
    )
    _asset(
        session,
        row_id=2,
        chain_id=1,
        address="AddrUSDC",
        symbol="USDC",
        name="USD Coin",
        first_seen_at=T0,
    )
    _pool(session, row_id=1, chain_id=1, address="PoolAAA", base_asset_id=1, quote_asset_id=2)
    _pair(
        session,
        row_id=1,
        venue_id=1,
        chain_id=1,
        base_asset_id=1,
        quote_asset_id=2,
        pool_id=1,
    )
    _feature(session, asset_id=1, decision_ts=T0, feature_name="momentum", feature_value=1.5)
    _feature(session, asset_id=1, decision_ts=T0, feature_name="volume", feature_value=10.0)
    _snapshot(session, pair_id=1, source_id=1, ts=T0, price=1.0)
    _snapshot(session, pair_id=1, source_id=1, ts=T0 + H, price=1.1)
    session.commit()
    session.close()


def build_source(path: Path) -> None:
    """The 'old' DB: same natural keys under different surrogate ids,
    plus new chains/assets/pairs/features and the October price path
    (entry 1.0, peak 2.2 at +4h, confirmed crash to 0.9 at +5h)."""
    session = _create_db(path)
    _chain(session, row_id=11, slug="solana", name="Solana")
    _chain(session, row_id=12, slug="ethereum", name="Ethereum")
    _source_row(session, row_id=21, name="geckoterminal")
    _source_row(session, row_id=22, name="dexscreener")
    _venue(session, row_id=31, name="raydium", chain_id=11)
    _venue(session, row_id=32, name="orca", chain_id=11)
    # AAA exists in the target with a different name: conflicting skip.
    _asset(
        session,
        row_id=41,
        chain_id=11,
        address="AddrAAA",
        symbol="AAA",
        name="Asset A RENAMED",
        first_seen_at=T0,
    )
    _asset(
        session,
        row_id=42,
        chain_id=11,
        address="AddrUSDC",
        symbol="USDC",
        name="USD Coin",
        first_seen_at=T0,
    )
    _asset(
        session,
        row_id=43,
        chain_id=11,
        address="AddrCCC",
        symbol="CCC",
        name="Asset C",
        first_seen_at=T1,
    )
    _pool(session, row_id=51, chain_id=11, address="PoolAAA", base_asset_id=41, quote_asset_id=42)
    _pool(session, row_id=52, chain_id=11, address="PoolCCC", base_asset_id=43, quote_asset_id=42)
    _pair(
        session,
        row_id=61,
        venue_id=31,
        chain_id=11,
        base_asset_id=41,
        quote_asset_id=42,
        pool_id=51,
    )
    _pair(
        session,
        row_id=62,
        venue_id=32,
        chain_id=11,
        base_asset_id=43,
        quote_asset_id=42,
        pool_id=52,
    )
    # Same asset/venue as pair 61 but no pool: a distinct natural key.
    _pair(
        session,
        row_id=63,
        venue_id=31,
        chain_id=11,
        base_asset_id=41,
        quote_asset_id=42,
        pool_id=None,
    )
    # Overlapping features: one conflicting value, one identical.
    _feature(session, asset_id=41, decision_ts=T0, feature_name="momentum", feature_value=9.9)
    _feature(session, asset_id=41, decision_ts=T0, feature_name="volume", feature_value=10.0)
    # New decision points (October).
    _feature(session, asset_id=41, decision_ts=T1, feature_name="momentum", feature_value=2.0)
    _feature(session, asset_id=43, decision_ts=T1, feature_name="momentum", feature_value=3.0)
    # Overlapping snapshots: T0 conflicts (price 5.0 vs target 1.0),
    # T0+1h is identical.
    _snapshot(session, pair_id=61, source_id=21, ts=T0, price=5.0)
    _snapshot(session, pair_id=61, source_id=21, ts=T0 + H, price=1.1)
    # The October path on the shared pair. The entry row carries a
    # dangling evidence pointer (999) that the import must null.
    _snapshot(session, pair_id=61, source_id=21, ts=T1, price=1.0, raw_evidence_id=999)
    for hours, price in [
        (1, 1.05),
        (2, 1.30),
        (3, 1.80),
        (4, 2.20),
        (5, 0.90),
        (6, 0.95),
        (7, 0.90),
        (8, 0.92),
    ]:
        _snapshot(session, pair_id=61, source_id=21, ts=T1 + hours * H, price=price)
    # Snapshots for the new CCC pair.
    _snapshot(session, pair_id=62, source_id=21, ts=T1, price=0.5)
    _snapshot(session, pair_id=62, source_id=21, ts=T1 + H, price=0.55)
    session.commit()
    session.close()


def _hash_db(path: Path) -> dict[str, dict[int, str]]:
    """Per-row sha256 over every in-scope table, keyed by row id."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        hashes: dict[str, dict[int, str]] = {}
        for table in IN_SCOPE_TABLES:
            columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
            cols = ", ".join(f'"{c}"' for c in columns)
            table_hashes: dict[int, str] = {}
            for row in conn.execute(f'SELECT {cols} FROM "{table}"'):
                row_dict = dict(zip(columns, row, strict=True))
                digest = hashlib.sha256(repr(row).encode()).hexdigest()
                table_hashes[int(row_dict["id"])] = digest
            hashes[table] = table_hashes
        return hashes
    finally:
        conn.close()


@pytest.fixture()
def fixture_dbs(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source.db"
    target = tmp_path / "target.db"
    build_source(source)
    build_target(target)
    return source, target


EXPECTED_RUN1 = {
    # table: (source_rows, inserted, skipped_identical, skipped_conflicting)
    "chains": (2, 1, 1, 0),
    "sources": (2, 1, 1, 0),
    "venues": (2, 1, 1, 0),
    "assets": (3, 1, 1, 1),
    "pools": (2, 1, 1, 0),
    "pairs": (3, 2, 1, 0),
    "features": (4, 2, 1, 1),
    "market_snapshots": (13, 11, 1, 1),
}


def test_merge_counts_and_idempotence(fixture_dbs: tuple[Path, Path]) -> None:
    source, target = fixture_dbs
    before = _hash_db(target)

    report = merge_history(source, target)
    assert report.foreign_key_violations == 0
    for table, (rows, inserted, skip_id, skip_conf) in EXPECTED_RUN1.items():
        rep = report.tables[table]
        assert (rep.source_rows, rep.inserted, rep.skipped_identical, rep.skipped_conflicting) == (
            rows,
            inserted,
            skip_id,
            skip_conf,
        ), table
    assert report.tables["market_snapshots"].evidence_refs_nulled == 1

    after_first = _hash_db(target)
    for table in IN_SCOPE_TABLES:
        # Zero overwrites: every pre-existing row byte-identical.
        for row_id, digest in before[table].items():
            assert after_first[table][row_id] == digest, f"{table} id {row_id} changed"
        # Row-count delta equals the reported insert count.
        assert len(after_first[table]) - len(before[table]) == EXPECTED_RUN1[table][1]

    second = merge_history(source, target)
    for table in IN_SCOPE_TABLES:
        rep = second.tables[table]
        assert rep.inserted == 0, table
        assert rep.skipped_identical + rep.skipped_conflicting == rep.source_rows, table
    # Second run changed nothing at all.
    assert _hash_db(target) == after_first


def test_dry_run_reports_without_writing(fixture_dbs: tuple[Path, Path]) -> None:
    source, target = fixture_dbs
    before = _hash_db(target)
    report = merge_history(source, target, dry_run=True)
    assert report.tables["market_snapshots"].inserted == EXPECTED_RUN1["market_snapshots"][1]
    assert report.tables["features"].inserted == EXPECTED_RUN1["features"][1]
    assert _hash_db(target) == before


def test_conflicting_rows_keep_target_values(fixture_dbs: tuple[Path, Path]) -> None:
    source, target = fixture_dbs
    merge_history(source, target)
    engine = create_engine(f"sqlite:///{target}")
    with Session(engine) as session:
        asset = session.scalar(select(models.Asset).where(models.Asset.address == "AddrAAA"))
        assert asset is not None and asset.name == "Asset A"  # not "Asset A RENAMED"
        feature = session.scalar(
            select(models.Feature).where(
                models.Feature.asset_id == asset.id,
                models.Feature.decision_ts == T0,
                models.Feature.feature_name == "momentum",
            )
        )
        assert feature is not None and feature.feature_value == 1.5  # not 9.9
        pair = session.scalar(
            select(models.Pair)
            .where(models.Pair.base_asset_id == asset.id)
            .order_by(models.Pair.id)
            .limit(1)
        )
        snap = session.scalar(
            select(models.MarketSnapshot).where(
                models.MarketSnapshot.pair_id == pair.id,
                models.MarketSnapshot.ts == T0,
            )
        )
        assert snap is not None and snap.price_usd == 1.0  # not 5.0
        # The imported entry snapshot's dangling evidence pointer is NULL.
        entry = session.scalar(
            select(models.MarketSnapshot).where(
                models.MarketSnapshot.pair_id == pair.id,
                models.MarketSnapshot.ts == T1,
            )
        )
        assert entry is not None and entry.raw_evidence_id is None


def test_imported_history_resolves_in_event_labeler(fixture_dbs: tuple[Path, Path]) -> None:
    source, target = fixture_dbs
    engine = create_engine(f"sqlite:///{target}")
    generation_ts = T1 + 48 * H

    with Session(engine) as session:
        generate_event_labels(session, decision_ts=generation_ts)
        session.commit()
        pre = session.scalars(select(models.Label).where(models.Label.ts == T1)).all()
    assert pre == []  # no October decision point exists yet

    merge_history(source, target)

    with Session(engine) as session:
        counts = generate_event_labels(session, decision_ts=generation_ts)
        session.commit()
        labels = {
            row.label_type: row.label_value
            for row in session.scalars(select(models.Label).where(models.Label.ts == T1))
        }
    assert counts["completed_events"] >= 1
    assert labels[LABEL_EVENT_COMPLETE] == "1"
    assert labels[LABEL_EVENT_OCCURRED] == "1"
    assert labels[LABEL_EVENT_PEAK_GAIN] == "1.200000"
