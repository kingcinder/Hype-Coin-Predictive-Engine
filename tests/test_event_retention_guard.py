"""Event-horizon guard for features retention (ops.features_retention).

Regression tests for the retention data-loss risk in the horizon audit
(§9): the keep-rules tested for a forward price within 24h and the
mission-horizon guard was 168h -- 6x under the 1008h event cap
(``forecast_event_cap_hours``). Feature rows for slow events were pruned
before their event labels could resolve, silently destroying week-scale
training data.

The guard now: Rule 6's effective horizon is
``max(mission_horizon, event_cap)`` with the forward-price look-ahead at
the event cap, and Rule 7 keeps any entry-priced feature key younger
than the cap with no ``event_complete="1"`` label. Rows older than the
cap prune exactly as before.

Fixture: one asset on a fixed timeline (T0 = newest decision_ts):

- ``T0 - 1100h``: labelable (entry + forward print), no labels -- older
  than the cap, pruned as before.
- ``T0 - 500h``: labelable, NO resolved event label -- inside the cap,
  survives (previously pruned: past the 168h mission horizon).
- ``T0 - 300h``: entry print at -301h, its ONLY forward print at +72h
  (-228h) -- outside the old 24h forward test, inside the cap, survives.
- ``T0 - 1h`` / ``T0``: newest keys (latest/pending keeps).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from common.config import Settings
from ops.features_retention import run_features_retention
from storage import models
from storage.database import Base
from storage.repository import (
    get_or_create_chain,
    get_or_create_source,
    insert_market_snapshot_once,
    upsert_asset,
    upsert_pool_and_pair,
)

T0 = datetime(2026, 11, 21, 8, 0, tzinfo=UTC)
H = timedelta(hours=1)


@pytest.fixture()
def engine(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path}/event-retention-test.db")
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture()
def settings() -> Settings:
    # Deliberately does NOT override forecast_event_cap_hours: the guard
    # must read the shipped cap (1008) from settings.
    return Settings(
        _env_file=None,
        features_retention_enabled=True,
        features_retention_cadence_hours=24.0,
        features_retention_pending_hours=24.0,
        features_retention_resolving_hours=72.0,
        features_retention_latest_per_asset=2,
        features_retention_max_rows_per_pass=0,
        features_retention_batch_size=1000,
        forecast_forward_hours=24,
    )


def _seed(engine) -> int:
    """Seed the one-asset timeline; return the asset id."""
    with Session(engine) as session:
        chain = get_or_create_chain(
            session, "solana", name="Solana", vm_type="solana", native_symbol="SOL"
        )
        source = get_or_create_source(
            session,
            name="dexscreener",
            source_type="market_data",
            tier="venue",
            base_url="https://api.dexscreener.com",
        )
        quote = upsert_asset(
            session,
            chain_id=chain.id,
            address="So11111111111111111111111111111111111111112",
            symbol="WSOL",
            name="Wrapped SOL",
            first_seen_at=T0 - 1300 * H,
        )
        asset = upsert_asset(
            session,
            chain_id=chain.id,
            address="AssetE1111111111111111111111111111111111",
            symbol="TE",
            name="Token E",
            first_seen_at=T0 - 1300 * H,
        )
        _, pair = upsert_pool_and_pair(
            session,
            chain_id=chain.id,
            dex_id="raydium",
            pair_address="PairE1111111111111111111111111111111111",
            base_asset_id=asset.id,
            quote_asset_id=quote.id,
            created_at_source=T0 - 1300 * H,
        )
        # Entry prints precede each decision point; forward prints:
        # -1099h (+1h after the -1100h point), -499h (+1h after the
        # -500h point), -228h (+72h after the -300h point -- its ONLY
        # forward print), -1h/T0 for the newest points.
        for ts, price in (
            (T0 - 1101 * H, 0.001),
            (T0 - 1099 * H, 0.0011),
            (T0 - 501 * H, 0.002),
            (T0 - 499 * H, 0.0021),
            (T0 - 301 * H, 0.003),
            (T0 - 228 * H, 0.0036),
            (T0 - 2 * H, 0.004),
            (T0 - 1 * H, 0.0041),
        ):
            insert_market_snapshot_once(
                session,
                pair_id=pair.id,
                source_id=source.id,
                ts=ts,
                observed_at=ts,
                price_usd=price,
                volume_usd=1000.0,
                buys=1,
                sells=0,
            )
        for ts in (T0 - 1100 * H, T0 - 500 * H, T0 - 300 * H, T0 - 1 * H, T0):
            session.add(
                models.Feature(
                    asset_id=asset.id,
                    decision_ts=ts,
                    observed_at=ts,
                    feature_name="liquidity_depth",
                    feature_value=1.0,
                    source_count=1,
                    freshness_score=1.0,
                    missing_flag=False,
                    source_refs={},
                )
            )
        session.commit()
        return asset.id


def _keys(engine, asset_id: int) -> set[datetime]:
    with Session(engine) as session:
        rows = session.query(models.Feature).filter_by(asset_id=asset_id).all()
        return {
            row.decision_ts if row.decision_ts.tzinfo else row.decision_ts.replace(tzinfo=UTC)
            for row in rows
        }


def test_unresolved_event_point_at_500h_survives(engine, settings):
    # 500h old, entry + forward print, ZERO labels (no event_complete,
    # no event_censored resolution): an event decision point whose event
    # may still resolve inside the 1008h cap. The old 168h mission
    # horizon pruned this row.
    asset_id = _seed(engine)
    result = run_features_retention(engine, settings=settings)
    assert result.get("error") is None
    assert T0 - 500 * H in _keys(engine, asset_id)


def test_point_older_than_event_cap_is_pruned_as_before(engine, settings):
    # 1100h old (> 1008h cap), same labelable shape: pruned exactly as
    # the existing retention tests assert for old rows.
    asset_id = _seed(engine)
    result = run_features_retention(engine, settings=settings)
    assert result.get("error") is None
    assert T0 - 1100 * H not in _keys(engine, asset_id)
    assert result["rows_pruned"] == 1
    assert _keys(engine, asset_id) == {T0 - 500 * H, T0 - 300 * H, T0 - 1 * H, T0}


def test_forward_price_at_plus_72h_keeps_row(engine, settings):
    # The -300h point's only forward print is at +72h: outside the old
    # 24h forward-price test (Rules 3/6), inside the event cap. The
    # cap look-ahead must count it as labelable and keep the row.
    asset_id = _seed(engine)
    result = run_features_retention(engine, settings=settings)
    assert result.get("error") is None
    assert T0 - 300 * H in _keys(engine, asset_id)


def test_guard_reads_cap_from_settings_not_hardcoded(engine, settings):
    # With a 200h cap configured, the 500h and 300h points are beyond
    # the horizon and prune -- proving the guard follows
    # forecast_event_cap_hours rather than a hard-coded 1008. The
    # mission horizon is pinned to the same 200h: Rule 6's effective
    # horizon is max(mission, cap) by design, and the production
    # mission default (1056h) would otherwise dominate the small cap.
    asset_id = _seed(engine)
    small_cap = settings.model_copy(
        update={
            "forecast_event_cap_hours": 200,
            "features_retention_mission_horizon_hours": 200.0,
        }
    )
    result = run_features_retention(engine, settings=small_cap)
    assert result.get("error") is None
    remaining = _keys(engine, asset_id)
    assert T0 - 500 * H not in remaining
    assert T0 - 300 * H not in remaining
    assert T0 - 1100 * H not in remaining
