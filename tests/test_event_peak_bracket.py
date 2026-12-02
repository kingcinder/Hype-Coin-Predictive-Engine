"""Event peak-time precision accounting (mixed-resolution paths).

A completed event's ``event_hours_to_peak`` is the argmax PRINT time.
On a minute-cadence (fast-lane) path that is minute-accurate; on an
hourly path the true peak lies somewhere in the interval between the
prints either side of the argmax — a [0,1h]-class bracket, not a
point. ``generate_event_labels`` therefore also emits, for completed
events only:

- ``event_peak_bracket_hours``: the width in hours of the interval
  ``(ts_{k-1}, ts_{k+1})`` around the peak print at forward index k
  (decision time as the left bound for k=0; the scan end —
  ``min(cap end, generation decision_ts)`` — as the right bound when
  the peak print is the last forward row);
- ``event_peak_interval_censored``: ``"1"`` iff the bracket exceeds
  1.0h (sub-hour precision NOT achieved), else ``"0"``.

No-event completions and censored points emit NEITHER label.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pytest
from sqlalchemy import select

from forecast.labels import (
    LABEL_EVENT_CENSORED,
    LABEL_EVENT_COMPLETE,
    LABEL_EVENT_OCCURRED,
    LABEL_EVENT_PEAK_BRACKET,
    LABEL_EVENT_PEAK_INTERVAL_CENSORED,
    event_peak_bracket_hours,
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
    """Seed one asset + pair + snapshots at (offset_minutes, price)
    from T0, plus a feature at T0 so T0 is a decision point."""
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
    for offset_minutes, price in points:
        ts = T0 + timedelta(minutes=offset_minutes)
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


def _sharp_peak_points(step_minutes: float, steps_after_fall: int) -> list[tuple[float, float]]:
    """The same sharp-peak shape at any cadence: entry 1.0, 1.1 one
    step later, peak 1.5 at step 2, then 0.7 (a >50% fall from the
    peak, held low well past the 4h recovery window)."""
    points = [
        (0.0, 1.0),
        (step_minutes, 1.1),
        (2 * step_minutes, 1.5),
        (3 * step_minutes, 0.7),
    ]
    points += [
        ((3 + i) * step_minutes, 0.7) for i in range(1, steps_after_fall + 1)
    ]
    return points


def test_five_minute_cadence_peak_bracket_is_two_steps(session):
    # (a) Fast-lane path: peak print at +10min, neighbours at +5min
    # and +15min -> bracket = 10 minutes, sub-hour precision achieved.
    asset = _seed_asset(
        session,
        symbol="BRKFAST",
        points=_sharp_peak_points(5.0, steps_after_fall=60),
    )
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts["completed_events"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "1"
    bracket = float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_BRACKET))
    assert bracket == pytest.approx(10.0 / 60.0, abs=1e-6)
    assert _label_value(session, asset.id, T0, LABEL_EVENT_PEAK_INTERVAL_CENSORED) == "0"


def test_hourly_cadence_peak_bracket_is_two_hours(session):
    # (b) Hourly path, same shape: peak print at +2h, neighbours at
    # +1h and +3h -> bracket = 2h, interval-censored.
    asset = _seed_asset(
        session,
        symbol="BRKSLOW",
        points=_sharp_peak_points(60.0, steps_after_fall=8),
    )
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts["completed_events"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "1"
    bracket = float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_BRACKET))
    assert bracket == pytest.approx(2.0, abs=1e-6)
    assert _label_value(session, asset.id, T0, LABEL_EVENT_PEAK_INTERVAL_CENSORED) == "1"


def test_peak_at_last_forward_row_uses_scan_end_bound(session):
    # (c) Peak print is the LAST forward row: the right bound is the
    # scan end, not a neighbouring print. Exercised directly on the
    # bracket helper — under the current confirmation rule a
    # completed event's peak always has a later crossing row in the
    # forward set, so this bound is the defensive path, and it is
    # pinned here exactly: left = the +1h print, right = scan end
    # +10h -> bracket 9h, finite and wider than the 1h single-step
    # width.
    points = [
        (T0 + timedelta(hours=1), 1.1),
        (T0 + timedelta(hours=2), 1.5),
    ]
    bracket = event_peak_bracket_hours(
        points,
        peak_ts=T0 + timedelta(hours=2),
        start=T0,
        scan_end=T0 + timedelta(hours=10),
    )
    assert math.isfinite(bracket)
    assert bracket == pytest.approx(9.0)
    assert bracket > 1.0  # the single-step (hourly) width


def test_peak_bracket_finite_when_generation_runs_past_data_end(session):
    # (c, integration) Hourly shape, generation 48h after T0 while
    # data ends at +11h: the completed event's bracket is finite and
    # wider than the 1h single-step width.
    asset = _seed_asset(
        session,
        symbol="BRKEND",
        points=_sharp_peak_points(60.0, steps_after_fall=8),
    )
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts["completed_events"] == 1
    bracket = float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_BRACKET))
    assert math.isfinite(bracket)
    assert bracket > 1.0


def test_no_event_completion_emits_neither_bracket_label(session):
    # (d) Flat price, one snapshot per 6h across the whole cap, cap
    # fully elapsed -> completed no-event. Neither bracket label is
    # emitted: there is no peak whose precision could be accounted.
    points = [(float(h * 60), 1.0) for h in range(0, CAP_HOURS + 1, 6)]
    asset = _seed_asset(session, symbol="BRKFLAT", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=CAP_HOURS))
    session.commit()
    assert counts["completed_no_events"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "0"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None
    assert _label_value(session, asset.id, T0, LABEL_EVENT_PEAK_BRACKET) is None
    assert _label_value(session, asset.id, T0, LABEL_EVENT_PEAK_INTERVAL_CENSORED) is None
