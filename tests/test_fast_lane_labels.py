"""Fast-lane END-TO-END label tests: fixture 1 at three resolutions.

Aligned with ``~/workspace/event-build/fixtures.md`` fixture 1 — a
45-minute ignition to a confirmed peak:

- anchors (t, price): (0, 1.0000), (45 min, 2.6000), (50 min, 2.6000),
  (8h, 0.8500), (24h, 0.8500); entry 1.0000 at the decision point t=0;
  generation time t = 24h.
- Canonical fixture-1 expectations on the fixture's own 5-minute
  cadence: peak 2.6000 first reached at 0.7500h (tie with 0.8333h
  breaks to the earliest), ``forward_max_gain`` equivalent
  (``event_peak_gain_pct``) = 1.600000, event completes / confirmed.

These tests pin what resolution does to that SAME event:

1. Hourly-only data: the event still completes, but the peak time is
   only the hourly argmax print. Sampling the fixture-1 piecewise-
   linear path on the hourly grid, the highest forward print is at
   t=1h (price ~2.5593, on the decline just after the 50-min plateau),
   so ``event_hours_to_peak`` = 1.000000 — NOT the true 0.75h. The
   peak print is the first forward row, so its bracket is
   (decision time, next print) = 2h: ``event_peak_bracket_hours`` >= 1h
   and ``event_peak_interval_censored`` = "1".
2. Fast-lane-density (5-minute) data through the event window: the
   label side resolves the sub-hour event minute-accurately —
   ``event_hours_to_peak`` = 0.75h (within one 5-minute step),
   bracket = 10 minutes < 1h, ``event_peak_interval_censored`` = "0".
   Snapshots are seeded directly as ``market_snapshots``: this tests
   the LABEL side's consumption of mixed resolution; driving the
   actual poller is ``tests/test_fast_lane.py``'s job.
3. Mixed path: hourly history BEFORE the decision point, 5-minute
   data after it (promotion mid-flight) — the peak is still
   minute-accurate. This is the promotion payoff case.
4. Seam-level promotion integration: via the lane module's public
   surface (``FastLane.run_pass`` with a fake pair fetcher, the same
   seam ``tests/test_fast_lane.py`` uses), promoting an asset and
   running its due poll writes a new minute-timestamped
   ``market_snapshots`` row. Kept thin on purpose.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from common.config import Settings
from forecast.labels import (
    LABEL_EVENT_CENSORED,
    LABEL_EVENT_COMPLETE,
    LABEL_EVENT_HOURS_TO_PEAK,
    LABEL_EVENT_OCCURRED,
    LABEL_EVENT_PEAK_BRACKET,
    LABEL_EVENT_PEAK_GAIN,
    LABEL_EVENT_PEAK_INTERVAL_CENSORED,
    generate_event_labels,
)
from ingestion.fast_lane import FastLane
from storage import models
from storage.repository import (
    insert_market_snapshot_once,
    upsert_asset,
    upsert_feature,
    upsert_pool_and_pair,
)
from tests.conftest import seed_reference

T0 = datetime(2026, 5, 1, 0, 0)  # naive for SQLite compatibility
GENERATION_TS = T0 + timedelta(hours=24)

# Fixture-1 anchors: (t_hours, price). See fixtures.md §4.
_FIXTURE1_ANCHORS: tuple[tuple[float, float], ...] = (
    (0.0, 1.0000),
    (0.75, 2.6000),
    (50.0 / 60.0, 2.6000),
    (8.0, 0.8500),
    (24.0, 0.8500),
)


def _fixture1_price(t_hours: float) -> float:
    """Piecewise-linear interpolation of the fixture-1 anchors."""
    anchors = _FIXTURE1_ANCHORS
    if t_hours <= anchors[0][0]:
        return anchors[0][1]
    for (t_a, p_a), (t_b, p_b) in zip(anchors, anchors[1:]):
        if t_a <= t_hours <= t_b:
            if t_b == t_a:
                return p_b
            return p_a + (p_b - p_a) * (t_hours - t_a) / (t_b - t_a)
    return anchors[-1][1]


def _seed(session, symbol: str, points: list[tuple[datetime, float]]):
    """Seed one asset + pair + snapshots at the given (ts, price)
    points, plus a feature at T0 so T0 is the decision point."""
    chain, source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address=f"Addr{symbol}11111111111111111111111111111111111",
        symbol=symbol,
        name=symbol,
        first_seen_at=T0 - timedelta(days=1),
    )
    quote = upsert_asset(
        session,
        chain_id=chain.id,
        address=f"Quote{symbol}1111111111111111111111111111111111",
        symbol="USDC",
        name="USD Coin",
        first_seen_at=T0 - timedelta(days=365),
    )
    _pool, pair = upsert_pool_and_pair(
        session,
        chain_id=chain.id,
        dex_id="raydium",
        pair_address=f"Pair{symbol}1111111111111111111111111111111111",
        base_asset_id=asset.id,
        quote_asset_id=quote.id,
        created_at_source=T0 - timedelta(days=1),
    )
    for ts, price in points:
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
    upsert_feature(
        session,
        asset_id=asset.id,
        decision_ts=T0,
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


def _run_labels(session, symbol: str, points: list[tuple[datetime, float]]):
    asset = _seed(session, symbol, points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=GENERATION_TS)
    session.commit()
    return asset, counts


def _hourly_fixture1_points() -> list[tuple[datetime, float]]:
    """Fixture-1 path sampled on the hourly grid, t=0..24h."""
    return [(T0 + timedelta(hours=h), _fixture1_price(float(h))) for h in range(25)]


def _five_minute_fixture1_points(
    *, start_step: int = 0, end_step: int = 288
) -> list[tuple[datetime, float]]:
    """Fixture-1 path sampled on the 5-minute grid (fixture cadence)."""
    return [
        (T0 + timedelta(minutes=5 * step), _fixture1_price(5 * step / 60.0))
        for step in range(start_step, end_step + 1)
    ]


# --------------------------------------------------------------------- (1)
def test_hourly_only_fixture1_event_completes_but_peak_is_interval_censored(session):
    asset, counts = _run_labels(session, "FLHOUR", _hourly_fixture1_points())

    # The event completes on hourly data alone.
    assert counts["completed_events"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None

    # Pinned hourly argmax: the highest hourly forward print is t=1h
    # (~2.5593 on the post-plateau decline), so hours_to_peak is 1h —
    # the hourly print time, NOT fixture 1's true 0.75h peak.
    hours_to_peak = float(
        _label_value(session, asset.id, T0, LABEL_EVENT_HOURS_TO_PEAK)
    )
    assert hours_to_peak == pytest.approx(1.0, abs=1e-6)

    # The peak print is the first forward row: bracket spans
    # (decision time, t=2h print) = 2h — at least the 1h step width.
    bracket = float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_BRACKET))
    assert bracket >= 1.0
    assert bracket == pytest.approx(2.0, abs=1e-6)
    assert (
        _label_value(session, asset.id, T0, LABEL_EVENT_PEAK_INTERVAL_CENSORED)
        == "1"
    )


# --------------------------------------------------------------------- (2)
def test_fast_lane_density_fixture1_peak_is_minute_accurate(session):
    asset, counts = _run_labels(session, "FLDENSE", _five_minute_fixture1_points())

    assert counts["completed_events"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None

    # Fixture-1 canonical values (fixtures.md §4): peak 2.6000 at
    # 0.7500h, max gain 1.600000 — resolved within one 5-minute step.
    hours_to_peak = float(
        _label_value(session, asset.id, T0, LABEL_EVENT_HOURS_TO_PEAK)
    )
    assert hours_to_peak == pytest.approx(0.75, abs=5.0 / 60.0)
    peak_gain = float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_GAIN))
    assert peak_gain == pytest.approx(1.600000, abs=1e-6)

    # Neighbouring prints at 40 and 50 minutes: bracket = 10 minutes.
    bracket = float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_BRACKET))
    assert bracket < 1.0
    assert bracket == pytest.approx(10.0 / 60.0, abs=1e-6)
    assert (
        _label_value(session, asset.id, T0, LABEL_EVENT_PEAK_INTERVAL_CENSORED)
        == "0"
    )


# --------------------------------------------------------------------- (3)
def test_mixed_hourly_history_then_promoted_peak_is_minute_accurate(session):
    # Hourly history before the decision point (flat at entry price),
    # then 5-minute snapshots after it — promotion mid-flight.
    history = [(T0 - timedelta(hours=h), 1.0000) for h in (3, 2, 1)]
    points = history + _five_minute_fixture1_points()
    asset, counts = _run_labels(session, "FLMIXED", points)

    assert counts["completed_events"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"

    # Despite the hourly history, the peak is minute-accurate.
    hours_to_peak = float(
        _label_value(session, asset.id, T0, LABEL_EVENT_HOURS_TO_PEAK)
    )
    assert hours_to_peak == pytest.approx(0.75, abs=5.0 / 60.0)
    bracket = float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_BRACKET))
    assert bracket < 1.0
    assert bracket == pytest.approx(10.0 / 60.0, abs=1e-6)
    assert (
        _label_value(session, asset.id, T0, LABEL_EVENT_PEAK_INTERVAL_CENSORED)
        == "0"
    )


# --------------------------------------------------------------------- (4)
def test_fast_lane_promotion_poll_writes_minute_snapshots(session):
    # Thin seam check at the lane's public surface — FastLane.run_pass
    # with a fake pair fetcher (the seam tests/test_fast_lane.py uses).
    # Deep lane behaviour (triggers, demotion, backoff) lives there.
    base = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
    chain, source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address="TokFLSEAM",
        symbol="FLSEAM",
        name=None,
        first_seen_at=base - timedelta(days=1),
    )
    quote = upsert_asset(
        session,
        chain_id=chain.id,
        address="USDCq",
        symbol="USDC",
        name=None,
        first_seen_at=base - timedelta(days=365),
    )
    _pool, pair = upsert_pool_and_pair(
        session,
        chain_id=chain.id,
        dex_id="raydium",
        pair_address="PairFLSEAM",
        base_asset_id=asset.id,
        quote_asset_id=quote.id,
        created_at_source=base - timedelta(days=1),
    )
    # Hourly seed with a +15% latest move: a gain-trigger promotion.
    for hours_ago, price in ((1, 1.0), (0, 1.15)):
        ts = base - timedelta(hours=hours_ago)
        insert_market_snapshot_once(
            session,
            pair_id=pair.id,
            source_id=source.id,
            ts=ts,
            observed_at=ts,
            price_usd=price,
            volume_usd=100,
            buys=10,
            sells=5,
            trades=15,
        )
    session.commit()

    def fake_fetch(chain_slug: str, address: str) -> list[dict]:
        return [
            {
                "chainId": "solana",
                "dexId": "raydium",
                "pairAddress": "PairFLSEAM",
                "baseToken": {"address": "TokFLSEAM", "symbol": "FLSEAM"},
                "quoteToken": {"address": "USDCq", "symbol": "USDC"},
                "priceUsd": "1.20",
                "volume": {"h1": 5000},
                "liquidity": {"usd": 100000},
                "txns": {"h1": {"buys": 12, "sells": 3}},
            }
        ]

    lane = FastLane(Settings(), pair_fetcher=fake_fetch)
    # Poll time carries seconds: the lane must floor to the minute.
    poll_time = base + timedelta(minutes=5, seconds=30)
    result = lane.run_pass(session, now=poll_time)
    session.commit()

    assert asset.id in lane.registry
    assert result["polled"] >= 1
    assert result["snapshots"] >= 1
    rows = session.scalars(
        select(models.MarketSnapshot).where(
            models.MarketSnapshot.pair_id == pair.id,
            models.MarketSnapshot.ts == base + timedelta(minutes=5),
        )
    ).all()
    assert len(rows) == 1
    assert rows[0].price_usd == pytest.approx(1.20)
