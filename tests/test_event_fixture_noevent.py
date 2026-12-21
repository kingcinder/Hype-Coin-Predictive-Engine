"""NO-EVENT fixture tests for event labels (design 2026-12-02 §1).

Focused on the two ways "no event" can be falsely claimed:

1. Boundary errors at the ignition threshold — a +19% rise is a
   completed no-event, a rise of exactly +20.0% IS an event (the
   threshold is >=). Together the near-miss and threshold-graze cases
   pin that boundary from both sides.
2. The false-zero trap — the cap elapsing on the CLOCK is not enough:
   a completed no-event also needs sufficient forward evidence over
   the whole cap (``forward_evidence_sufficient``). When snapshots stop
   halfway through the cap, the point is right-censored
   (``event_censored`` only), never ``event_occurred="0"``.

The flat sufficient-evidence happy path lives in
``tests/test_event_labels.py`` and is not duplicated here.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from sqlalchemy import select

from forecast.labels import (
    LABEL_EVENT_CENSORED,
    LABEL_EVENT_COMPLETE,
    LABEL_EVENT_FORWARD_MAX_DRAWDOWN,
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
CAP_HOURS = 1008


def _seed_asset(session, *, symbol: str, points: list[tuple[float, float]]):
    """Seed one asset + pair + snapshots at (offset_hours, price) from T0,
    plus a feature at T0 so T0 is a decision point."""
    chain, source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address=f"Addr{symbol}11111111111111111111111111111111111",
        symbol=symbol,
        name=symbol,
        first_seen_at=T0,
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
        created_at_source=T0,
    )
    for offset_hours, price in points:
        ts = T0 + timedelta(hours=offset_hours)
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


def _dense_flat_points(price_fn) -> list[tuple[float, float]]:
    """One snapshot per 6h across the whole cap — the forward-evidence
    density rule (>= 1 per 6h + final-quartile presence) is satisfied."""
    return [(float(h), price_fn(h)) for h in range(0, CAP_HOURS + 1, 6)]


def test_slow_bleed_is_completed_no_event(session):
    # Price declines steadily 40% over 2 weeks (336h), then holds at
    # 0.60 for the rest of the cap, with dense snapshots throughout.
    # A decline is a completed no-event, not a censored point: the cap
    # elapsed AND the evidence covers the whole cap.
    def price(h: float) -> float:
        if h <= 336:
            return 1.0 - 0.40 * (h / 336.0)
        return 0.60

    asset = _seed_asset(session, symbol="BLEED", points=_dense_flat_points(price))
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=CAP_HOURS))
    session.commit()
    assert counts["completed_no_events"] == 1
    assert counts["completed_events"] == 0
    assert counts["censored"] == 0
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "0"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None
    assert float(
        _label_value(session, asset.id, T0, LABEL_EVENT_FORWARD_MAX_DRAWDOWN)
    ) == pytest.approx(-0.40, abs=0.01)


def test_near_miss_below_threshold_is_completed_no_event(session):
    # Price rises +19% — just under the 0.20 ignition threshold — then
    # falls back to entry and stays there. Cap elapses with sufficient
    # evidence -> completed no-event. 19% is not an event.
    def price(h: float) -> float:
        if h == 48:
            return 1.19
        return 1.0

    asset = _seed_asset(session, symbol="NEAR", points=_dense_flat_points(price))
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=CAP_HOURS))
    session.commit()
    assert counts["completed_no_events"] == 1
    assert counts["completed_events"] == 0
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "0"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None


def test_threshold_graze_at_exactly_twenty_percent_is_event(session):
    # A rise of exactly +20.0% at one print, then a 60% fall from that
    # peak (1.20 -> 0.48, past the 50% collapse-confirm line, with no
    # recovery to within 20% of the peak within 4h) -> that IS an
    # event: the threshold is >=. Together with the near-miss case
    # this pins the boundary.
    points = [
        (0, 1.0),
        (6, 1.20),
        (12, 0.48),
        (18, 0.48),
        (24, 0.48),
        (30, 0.48),
    ]
    asset = _seed_asset(session, symbol="GRAZE", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts["completed_events"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None
    assert float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_GAIN)) == pytest.approx(0.20)
    assert float(
        _label_value(session, asset.id, T0, LABEL_EVENT_POST_PEAK_DRAWDOWN)
    ) == pytest.approx(0.48 / 1.20 - 1.0)


def test_thin_tail_is_censored_not_no_event(session):
    # Dense snapshots for the first half of the cap, then snapshots
    # stop entirely: data ends at cap/2 while generation time is
    # beyond the cap. The cap "elapsed" on the clock, but evidence in
    # the final quartile is absent -> censored, NOT a no-event. This
    # is the false-zero trap: assert only event_censored exists.
    points = [(float(h), 1.0) for h in range(0, CAP_HOURS // 2 + 1, 6)]
    asset = _seed_asset(session, symbol="THIN", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=CAP_HOURS + 192))
    session.commit()
    assert counts["censored"] == 1
    assert counts["completed_no_events"] == 0
    assert counts["completed_events"] == 0
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) is None
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) is None
    assert _label_value(session, asset.id, T0, LABEL_EVENT_FORWARD_MAX_DRAWDOWN) is None
