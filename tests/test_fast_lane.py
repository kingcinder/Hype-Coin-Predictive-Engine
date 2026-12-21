from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from common.config import Settings
from ingestion.fast_lane import FastLane
from storage import models
from storage.repository import (
    insert_market_snapshot_once,
    upsert_asset,
    upsert_pool_and_pair,
)
from tests.conftest import seed_reference

BASE = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)


def _asset(session, suffix: str, points: list[tuple[float, float, float]]):
    """points: (hours_before_BASE, price, volume). Returns (asset, pair)."""
    chain, source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address=f"Tok{suffix}",
        symbol=f"T{suffix}",
        name=None,
        first_seen_at=BASE - timedelta(days=1),
    )
    quote = upsert_asset(
        session,
        chain_id=chain.id,
        address="USDCq",
        symbol="USDC",
        name=None,
        first_seen_at=BASE - timedelta(days=365),
    )
    _pool, pair = upsert_pool_and_pair(
        session,
        chain_id=chain.id,
        dex_id="raydium",
        pair_address=f"Pair{suffix}",
        base_asset_id=asset.id,
        quote_asset_id=quote.id,
        created_at_source=BASE - timedelta(days=1),
    )
    for hours_ago, price, vol in points:
        ts = BASE - timedelta(hours=hours_ago)
        insert_market_snapshot_once(
            session,
            pair_id=pair.id,
            source_id=source.id,
            ts=ts,
            observed_at=ts,
            price_usd=price,
            volume_usd=vol,
            buys=10,
            sells=5,
            trades=15,
        )
    session.commit()
    return asset, pair


def _score(session, asset_id: int, priority: float, *, ts: datetime = BASE):
    session.add(
        models.Score(
            asset_id=asset_id,
            decision_ts=ts,
            observed_at=ts,
            hype=1,
            ethos=1,
            risk=1,
            liquidity_access=1,
            manipulation=1,
            confidence=1,
            uncertainty=1,
            catalyst=1,
            exit_risk=1,
            research_priority=priority,
            risk_band="GREEN",
            confidence_source="fallback",
            model_version="mvp-rules-v1",
        )
    )
    session.commit()


def _forecast(session, asset_id: int, *, p_event=None, p_ignition=0.1, ts: datetime = BASE):
    session.add(
        models.Forecast(
            asset_id=asset_id,
            decision_ts=ts,
            observed_at=ts,
            p_ignition_24h=p_ignition,
            p_collapse_24h=0.1,
            p_event=p_event,
            model_version="gbm-hist-v2-event" if p_event is not None else "gbm-hist-v1",
        )
    )
    session.commit()


def _payload(suffix: str, price: float = 1.20):
    return [
        {
            "chainId": "solana",
            "dexId": "raydium",
            "pairAddress": f"Pair{suffix}",
            "baseToken": {"address": f"Tok{suffix}", "symbol": f"T{suffix}"},
            "quoteToken": {"address": "USDCq", "symbol": "USDC"},
            "priceUsd": str(price),
            "volume": {"h1": 5000},
            "liquidity": {"usd": 100000},
            "txns": {"h1": {"buys": 12, "sells": 3}},
        }
    ]


def _lane(session, fetcher=None, **overrides):
    return FastLane(Settings(**overrides), pair_fetcher=fetcher or (lambda c, a: []))


FLAT = [(3, 1.0, 100.0), (2, 1.0, 100.0), (1, 1.0, 100.0), (0, 1.0, 100.0)]


def test_promotion_on_gain(session):
    asset, _ = _asset(session, "G", [(2, 1.0, 100), (1, 1.0, 100), (0, 1.15, 100)])
    lane = _lane(session)
    res = lane.run_pass(session, now=BASE)
    assert asset.id in lane.registry
    assert "gain" in lane.registry[asset.id].triggers
    assert res["promoted"] == 1


def test_promotion_on_phase(session):
    asset, _ = _asset(session, "P", FLAT)
    session.add(
        models.LifecycleEvent(
            asset_id=asset.id,
            phase="parabolic",
            event_type="phase_transition",
            ts=BASE,
            observed_at=BASE,
            confidence=0.5,
            details={},
        )
    )
    session.commit()
    lane = _lane(session)
    lane.run_pass(session, now=BASE)
    assert "phase" in lane.registry[asset.id].triggers


def test_promotion_on_volume(session):
    asset, _ = _asset(session, "V", [(3, 1.0, 100), (2, 1.0, 100), (1, 1.0, 100), (0, 1.0, 400)])
    lane = _lane(session)
    lane.run_pass(session, now=BASE)
    assert "volume" in lane.registry[asset.id].triggers


def test_promotion_on_p_event_and_fallback(session):
    a1, _ = _asset(session, "E1", FLAT)
    _forecast(session, a1.id, p_event=0.7)
    a2, _ = _asset(session, "E2", [(3, 2.0, 100), (2, 2.0, 100), (1, 2.0, 100), (0, 2.0, 100)])
    _forecast(session, a2.id, p_event=None, p_ignition=0.6)
    lane = _lane(session)
    lane.run_pass(session, now=BASE)
    assert "p_event" in lane.registry[a1.id].triggers
    assert "p_event" in lane.registry[a2.id].triggers


def test_no_promotion_when_flat(session):
    asset, _ = _asset(session, "N", FLAT)
    lane = _lane(session)
    lane.run_pass(session, now=BASE)
    assert asset.id not in lane.registry


def test_cap_and_displacement(session):
    a1, _ = _asset(session, "C1", [(1, 1.0, 100), (0, 1.15, 100)])
    _score(session, a1.id, 10.0)
    a2, _ = _asset(session, "C2", [(1, 1.0, 100), (0, 1.15, 100)])
    _score(session, a2.id, 50.0)
    lane = _lane(session, fast_lane_max_assets=1)
    lane.run_pass(session, now=BASE)
    assert list(lane.registry) == [a2.id]  # highest ranked wins the single slot
    # A lower-ranked newcomer must NOT displace.
    a3, _ = _asset(session, "C3", [(1, 1.0, 100), (0, 1.15, 100)])
    _score(session, a3.id, 20.0)
    lane.run_pass(session, now=BASE + timedelta(minutes=1))
    assert list(lane.registry) == [a2.id]
    # A higher-ranked newcomer displaces the lowest.
    a4, _ = _asset(session, "C4", [(1, 1.0, 100), (0, 1.15, 100)])
    _score(session, a4.id, 90.0)
    lane.run_pass(session, now=BASE + timedelta(minutes=2))
    assert list(lane.registry) == [a4.id]


def test_demotion_on_quiet_expiry(session):
    asset, _ = _asset(session, "Q", [(1, 1.0, 100), (0, 1.15, 100)])
    lane = _lane(session)
    lane.run_pass(session, now=BASE)
    assert asset.id in lane.registry
    lane.run_pass(session, now=BASE + timedelta(hours=37))
    assert asset.id not in lane.registry


def test_demotion_on_event_resolution(session):
    asset, _ = _asset(session, "R", [(1, 1.0, 100), (0, 1.15, 100)])
    lane = _lane(session)
    lane.run_pass(session, now=BASE)
    assert asset.id in lane.registry
    session.add(
        models.Label(
            asset_id=asset.id,
            ts=BASE + timedelta(hours=1),
            observed_at=BASE + timedelta(hours=1),
            label_type="event_complete",
            label_value="1",
            label_source="event-labels:test",
        )
    )
    session.commit()
    lane.run_pass(session, now=BASE + timedelta(hours=2))
    assert asset.id not in lane.registry


def test_poll_inserts_minute_snapshots_only_for_promoted(session):
    promoted, pair_p = _asset(session, "M1", [(1, 1.0, 100), (0, 1.15, 100)])
    other, pair_o = _asset(session, "M2", FLAT)
    calls = []

    def fetcher(chain, address):
        calls.append(address)
        return _payload("M1") if address == "TokM1" else _payload("M2")

    lane = _lane(session, fetcher)
    poll_time = BASE + timedelta(minutes=5, seconds=30)
    lane.run_pass(session, now=poll_time)
    rows_p = session.scalars(
        select(models.MarketSnapshot).where(
            models.MarketSnapshot.pair_id == pair_p.id,
            models.MarketSnapshot.ts == BASE + timedelta(minutes=5),
        )
    ).all()
    assert len(rows_p) == 1 and rows_p[0].price_usd == pytest.approx(1.20)
    rows_o = session.scalars(
        select(models.MarketSnapshot).where(
            models.MarketSnapshot.pair_id == pair_o.id,
            models.MarketSnapshot.ts > BASE,
        )
    ).all()
    assert rows_o == []
    assert "TokM2" not in calls


def test_backfill_unavailable_without_candle_client(session):
    asset, _ = _asset(session, "B", [(1, 1.0, 100), (0, 1.15, 100)])
    lane = _lane(session)
    lane.run_pass(session, now=BASE)
    assert lane.registry[asset.id].backfill_status == "unavailable"


def test_backfill_with_fake_candle_client(session):
    asset, pair = _asset(session, "B2", [(1, 1.0, 100), (0, 1.15, 100)])

    def candles(chain, address):
        return [{"ts": BASE - timedelta(minutes=30), "close": 1.05, "volume_usd": 10}]

    lane = FastLane(Settings(), pair_fetcher=lambda c, a: [], candle_fetcher=candles)
    lane.run_pass(session, now=BASE)
    assert lane.registry[asset.id].backfill_status == "backfilled"
    row = session.scalar(
        select(models.MarketSnapshot).where(
            models.MarketSnapshot.pair_id == pair.id,
            models.MarketSnapshot.ts == BASE - timedelta(minutes=30),
        )
    )
    assert row is not None and row.observed_at.replace(tzinfo=UTC) == BASE


class _429(Exception):
    status_code = 429


def test_429_blocks_promotions_and_backs_off(session):
    asset, _ = _asset(session, "X", [(1, 1.0, 100), (0, 1.15, 100)])

    def bad_fetcher(chain, address):
        raise _429("rate limited 429")

    lane = _lane(session, bad_fetcher)
    res = lane.run_pass(session, now=BASE)
    assert lane.promotions_blocked is True
    assert lane.backoff_factor >= 2.0
    assert res["promotions_blocked"] is True
    health = session.scalar(
        select(models.SystemHealth).where(models.SystemHealth.component == "fast_lane")
    )
    assert health is not None and health.state == "yellow"
    # Next pass in cooldown: no new promotions attempted.
    a2, _ = _asset(session, "X2", [(1, 1.0, 100), (0, 1.15, 100)])
    lane.run_pass(session, now=BASE + timedelta(minutes=5))
    assert a2.id not in lane.registry


def test_disabled_lane_is_noop(session):
    asset, _ = _asset(session, "D", [(1, 1.0, 100), (0, 1.15, 100)])
    lane = _lane(session, fast_lane_enabled=False)
    res = lane.run_pass(session, now=BASE)
    assert res.get("skipped") == "disabled" and not lane.registry
