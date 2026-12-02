"""Realistic FAST-event fixture for event labels.

One asset on a 5-minute cadence over ~30h with a deterministic noisy
path (no RNG anywhere — the "noise" is a fixed pattern list cycled by
step index, so the fixture is byte-identical on every run):

- 0h–10h:    idle around 1.00 (±3% pattern noise)
- 10h–10.75h: ignition 1.00 -> 2.60 over 45 minutes (peak exactly 2.60
  at +10.75h, the unique global maximum of the path)
- 10.75h–12.75h: chop around 2.35 (±8%, max 2.538 < peak)
- 12.75h–15.75h: fall of ~65% from the peak, 2.35 -> 0.91, over 3h
- 15.75h–30h: stays down around 0.91 (±3%)

Features are seeded at four decision points:

- idle point (+5h, entry 1.00): the event completes;
  hours_to_peak ~= 5.75h (peak at +10.75h).
- pre-ignition point (+9.5h, 30 min before ignition, entry 0.99): the
  event completes; hours_to_peak ~= 1.25h, peak gain ~= +163%.
- fall point (+14h, after the peak, mid-fall): its own forward path
  never rises +20%, and the 1008h cap has not elapsed at generation
  time (end of fixture, +30h) -> right-censored only.
- chop point (+11.5h, entry 2.538 at a chop high): forward rise from
  its entry is < 20% (the peak is in its past, not its future) and the
  cap has not elapsed -> right-censored only.

Tolerance bands (all well inside ±25% of the asserted quantity):
hours_to_peak ±0.5h on 5.75h, ±0.25h on 1.25h; peak gain ±0.20 on ~1.63.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from sqlalchemy import select

from forecast.labels import (
    LABEL_EVENT_CENSORED,
    LABEL_EVENT_COMPLETE,
    LABEL_EVENT_HOURS_TO_PEAK,
    LABEL_EVENT_OCCURRED,
    LABEL_EVENT_PEAK_GAIN,
    LABEL_EVENT_POST_PEAK_DRAWDOWN,
    generate_event_labels,
)
from storage import models
from storage.repository import (
    insert_market_snapshot_once,
    upsert_asset,
    upsert_feature,
    upsert_pool_and_pair,
)
from tests.conftest import seed_reference

T0 = datetime(2026, 5, 1, 0, 0)  # naive for SQLite compatibility
STEP = timedelta(minutes=5)
TOTAL_STEPS = 360  # 30 hours at 5-minute cadence
GENERATION_TS = T0 + timedelta(hours=30)

PEAK_PRICE = 2.60
PEAK_TS = T0 + timedelta(hours=10.75)

IDLE_TS = T0 + timedelta(hours=5)
PRE_IGNITION_TS = T0 + timedelta(hours=9.5)
CHOP_TS = T0 + timedelta(hours=11.5)
FALL_TS = T0 + timedelta(hours=14)
DECISION_POINTS = (IDLE_TS, PRE_IGNITION_TS, CHOP_TS, FALL_TS)

# Fixed pseudo-noise patterns (fractions), cycled by step index.
_IDLE_NOISE = (0.00, 0.02, -0.02, 0.03, -0.01, 0.01, -0.03, 0.02, -0.01, 0.00)
_CHOP_NOISE = (0.08, -0.07, 0.05, -0.05, 0.07, -0.08, 0.04, -0.04)
_FALL_NOISE = (0.01, -0.01, 0.02, -0.02, 0.00, 0.01, -0.01, 0.00)
_DOWN_NOISE = (0.02, -0.02, 0.01, -0.03, 0.00, 0.03, -0.01, 0.01)


def _price_at(step: int) -> float:
    """Deterministic fixture price at a 5-minute step index."""
    t_hours = step * 5 / 60.0
    if step < 120:  # idle, t < 10h
        return 1.00 * (1.0 + _IDLE_NOISE[step % len(_IDLE_NOISE)])
    if step <= 129:  # ignition, 10h <= t <= 10.75h
        if step == 129:
            return PEAK_PRICE
        base = 1.00 + (PEAK_PRICE - 1.00) * (step - 120) / 9.0
        return base * (1.0 + 0.5 * _IDLE_NOISE[step % len(_IDLE_NOISE)])
    if step <= 153:  # chop, 10.75h < t <= 12.75h around 2.35
        k = step - 130
        return 2.35 * (1.0 + _CHOP_NOISE[k % len(_CHOP_NOISE)])
    if step <= 189:  # fall, 12.75h < t <= 15.75h: 2.35 -> 0.91
        base = 2.35 + (0.91 - 2.35) * (step - 153) / 36.0
        return base * (1.0 + _FALL_NOISE[step % len(_FALL_NOISE)])
    # stays down around 0.91
    return 0.91 * (1.0 + _DOWN_NOISE[step % len(_DOWN_NOISE)])


def _fixture_points() -> list[tuple[datetime, float]]:
    return [(T0 + step * STEP, _price_at(step)) for step in range(TOTAL_STEPS + 1)]


def _seed(session):
    chain, source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address="AddrFASTFX1111111111111111111111111111111111",
        symbol="FASTFX",
        name="FASTFX",
        first_seen_at=T0,
    )
    quote = upsert_asset(
        session,
        chain_id=chain.id,
        address="QuoteFASTFX11111111111111111111111111111111",
        symbol="USDC",
        name="USD Coin",
        first_seen_at=T0 - timedelta(days=365),
    )
    _pool, pair = upsert_pool_and_pair(
        session,
        chain_id=chain.id,
        dex_id="raydium",
        pair_address="PairFASTFX1111111111111111111111111111111111",
        base_asset_id=asset.id,
        quote_asset_id=quote.id,
        created_at_source=T0,
    )
    for ts, price in _fixture_points():
        insert_market_snapshot_once(
            session,
            pair_id=pair.id,
            source_id=source.id,
            ts=ts,
            observed_at=ts,
            price_usd=price,
            volume_usd=1_000,
            buys=10,
            sells=5,
        )
    for decision_ts in DECISION_POINTS:
        upsert_feature(
            session,
            asset_id=asset.id,
            decision_ts=decision_ts,
            feature_name="liquidity_depth",
            feature_value=200_000.0,
            source_count=1,
            freshness_score=1.0,
            missing_flag=False,
        )
    return asset


def _label_value(session, asset_id: int, ts: datetime, label_type: str) -> str | None:
    row = session.scalar(
        select(models.Label).where(
            models.Label.asset_id == asset_id,
            models.Label.ts == ts,
            models.Label.label_type == label_type,
        )
    )
    return row.label_value if row is not None else None


def _run(session):
    asset = _seed(session)
    session.commit()
    counts = generate_event_labels(session, decision_ts=GENERATION_TS)
    session.commit()
    return asset, counts


def test_fixture_is_deterministic_and_peak_is_unique():
    points_a = _fixture_points()
    points_b = _fixture_points()
    assert points_a == points_b
    assert len(points_a) == TOTAL_STEPS + 1
    peak_ts, peak_price = max(points_a, key=lambda point: point[1])
    assert peak_price == pytest.approx(PEAK_PRICE)
    assert peak_ts == PEAK_TS
    # Entry prices the band assertions below are built on.
    by_ts = dict(points_a)
    assert by_ts[IDLE_TS] == pytest.approx(1.00)
    assert by_ts[PRE_IGNITION_TS] == pytest.approx(0.99)
    assert by_ts[CHOP_TS] == pytest.approx(2.35 * 1.08)


def test_idle_point_completes_with_long_hours_to_peak(session):
    asset, _counts = _run(session)
    assert _label_value(session, asset.id, IDLE_TS, LABEL_EVENT_OCCURRED) == "1"
    assert _label_value(session, asset.id, IDLE_TS, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, IDLE_TS, LABEL_EVENT_CENSORED) is None
    # Peak at +10.75h from a +5h decision point: 5.75h, band ±0.5h.
    hours_to_peak = float(_label_value(session, asset.id, IDLE_TS, LABEL_EVENT_HOURS_TO_PEAK))
    assert hours_to_peak == pytest.approx(5.75, abs=0.5)
    # Entry 1.00 -> peak 2.60 is a +160% gain, band ±0.20.
    peak_gain = float(_label_value(session, asset.id, IDLE_TS, LABEL_EVENT_PEAK_GAIN))
    assert peak_gain == pytest.approx(1.60, abs=0.20)


def test_pre_ignition_point_completes_fast(session):
    asset, _counts = _run(session)
    assert _label_value(session, asset.id, PRE_IGNITION_TS, LABEL_EVENT_OCCURRED) == "1"
    assert _label_value(session, asset.id, PRE_IGNITION_TS, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, PRE_IGNITION_TS, LABEL_EVENT_CENSORED) is None
    # 30 min before the 10h ignition, peak at +10.75h: 1.25h, band ±0.25h.
    hours_to_peak = float(
        _label_value(session, asset.id, PRE_IGNITION_TS, LABEL_EVENT_HOURS_TO_PEAK)
    )
    assert hours_to_peak == pytest.approx(1.25, abs=0.25)
    # Entry 0.99 -> peak 2.60 is a ~+163% gain, band ±0.20.
    peak_gain = float(_label_value(session, asset.id, PRE_IGNITION_TS, LABEL_EVENT_PEAK_GAIN))
    assert peak_gain == pytest.approx(1.63, abs=0.20)
    # Post-peak trough sits ~65% below the peak, band ±0.10.
    drawdown = float(
        _label_value(session, asset.id, PRE_IGNITION_TS, LABEL_EVENT_POST_PEAK_DRAWDOWN)
    )
    assert drawdown == pytest.approx(-0.65, abs=0.10)


def test_fall_point_is_censored(session):
    asset, _counts = _run(session)
    # After the peak, mid-fall: no qualifying rise in its own forward
    # path and the cap has not elapsed -> censored only, no claims.
    assert _label_value(session, asset.id, FALL_TS, LABEL_EVENT_CENSORED) == "1"
    assert _label_value(session, asset.id, FALL_TS, LABEL_EVENT_OCCURRED) is None
    assert _label_value(session, asset.id, FALL_TS, LABEL_EVENT_COMPLETE) is None
    assert _label_value(session, asset.id, FALL_TS, LABEL_EVENT_HOURS_TO_PEAK) is None


def test_chop_point_near_top_is_censored(session):
    asset, _counts = _run(session)
    # Entry at a chop high (2.538): the remaining forward path never
    # rises +20% from there, and the cap has not elapsed -> censored.
    assert _label_value(session, asset.id, CHOP_TS, LABEL_EVENT_CENSORED) == "1"
    assert _label_value(session, asset.id, CHOP_TS, LABEL_EVENT_OCCURRED) is None
    assert _label_value(session, asset.id, CHOP_TS, LABEL_EVENT_COMPLETE) is None
    assert _label_value(session, asset.id, CHOP_TS, LABEL_EVENT_PEAK_GAIN) is None


def test_counts_split_two_completed_two_censored(session):
    _asset, counts = _run(session)
    assert counts["completed_events"] == 2
    assert counts["censored"] == 2
    assert counts["completed_no_events"] == 0
    assert counts["skipped_existing_complete"] == 0
