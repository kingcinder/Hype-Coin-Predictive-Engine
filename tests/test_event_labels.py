"""Event labels (event-based forecasting, design 2026-12-02 §1/§2).

`generate_event_labels` resolves each feature decision point into
exactly one state: a completed event (qualifying rise >= +20% to a
peak confirmed by the harvest collapse rule — fall >= 50% from peak,
no recovery to within 20% of peak within 4h), a completed no-event
(cap fully elapsed with sufficient forward evidence), or right-censored
(an explicit `event_censored` row only — never `event_occurred="0"`).
The event timescale is variable, 45 minutes to weeks; the 1008h cap is
a censoring boundary, not a window.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from sqlalchemy import select

from forecast.labels import (
    CENSORING_CAUSE_CAP_NOT_REACHED,
    CENSORING_CAUSE_HISTORY_ENDED,
    CENSORING_CAUSE_THIN_EVIDENCE,
    CENSORING_CAUSE_UNCONFIRMED_PEAK,
    LABEL_EVENT_CENSORED,
    LABEL_EVENT_CENSORING_CAUSE,
    LABEL_EVENT_COMPLETE,
    LABEL_EVENT_FORWARD_MAX_DRAWDOWN,
    LABEL_EVENT_HOURS_TO_PEAK,
    LABEL_EVENT_HOURS_TO_TROUGH,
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
    _add_points(session, pair_id=pair.id, source_id=source.id, points=points)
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
    return asset, pair, source


def _add_points(session, *, pair_id: int, source_id: int, points: list[tuple[float, float]]):
    for offset_hours, price in points:
        ts = T0 + timedelta(hours=offset_hours)
        insert_market_snapshot_once(
            session,
            pair_id=pair_id,
            source_id=source_id,
            ts=ts,
            observed_at=ts,
            price_usd=price,
            volume_usd=1_000,
            buys=10,
            sells=5,
        )


def _label_value(session, asset_id: int, ts: datetime, label_type: str) -> str | None:
    row = session.scalar(
        select(models.Label).where(
            models.Label.asset_id == asset_id,
            models.Label.ts == ts,
            models.Label.label_type == label_type,
        )
    )
    return row.label_value if row is not None else None


def test_forty_five_minute_ignition_completes(session):
    # Entry 1.0 at T0; peak 1.5 at +0.75h (+50%); then a >50% fall from
    # the peak at +1h that does not recover to within 20% of the peak
    # (1.20) within 4h -> peak confirmed, event completes fast.
    asset, _pair, _source = _seed_asset(
        session,
        symbol="FAST",
        points=[(0, 1.0), (0.5, 1.1), (0.75, 1.5), (1, 0.7), (2, 0.7), (3, 0.7), (5, 0.7)],
    )
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts["completed_events"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None
    assert float(_label_value(session, asset.id, T0, LABEL_EVENT_HOURS_TO_PEAK)) == pytest.approx(
        0.75
    )
    assert float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_GAIN)) == pytest.approx(0.5)
    assert float(
        _label_value(session, asset.id, T0, LABEL_EVENT_POST_PEAK_DRAWDOWN)
    ) == pytest.approx(0.7 / 1.5 - 1.0)
    assert float(_label_value(session, asset.id, T0, LABEL_EVENT_HOURS_TO_TROUGH)) == pytest.approx(
        1.0
    )


def test_three_week_slow_build_completes(session):
    # Generated snapshot rows, not real time: a daily grind up for
    # 21 days to 2.0 (peak at +504h), then a >50% fall held low.
    points: list[tuple[float, float]] = [(0, 1.0)]
    for day in range(1, 22):
        points.append((day * 24.0, 1.0 + day * (1.0 / 21.0)))
    points.append((22 * 24.0, 0.9))  # fall of 55% from the 2.0 peak
    for hour in (6, 12, 18, 24):
        points.append((22 * 24.0 + hour, 0.9))  # no recovery within/after 4h
    asset, _pair, _source = _seed_asset(session, symbol="SLOW", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(days=30))
    session.commit()
    assert counts["completed_events"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    hours_to_peak = float(_label_value(session, asset.id, T0, LABEL_EVENT_HOURS_TO_PEAK))
    assert hours_to_peak == pytest.approx(504.0)
    assert float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_GAIN)) == pytest.approx(1.0)


def test_still_rising_into_data_end_is_censored_only(session):
    # Price rises steadily for 48h and is still rising at data end:
    # the running peak is the last print and is unconfirmed. The point
    # is right-censored — ONLY the censored row, no occurred claim.
    points = [(float(h), 1.0 + 0.05 * h) for h in range(49)]
    asset, _pair, _source = _seed_asset(session, symbol="RISING", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts["censored"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) is None
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) is None
    assert _label_value(session, asset.id, T0, LABEL_EVENT_HOURS_TO_PEAK) is None


def test_no_event_completes_after_cap_with_sufficient_evidence(session):
    # Flat price, one snapshot per 6h across the whole 1008h cap
    # (the forward-evidence density rule: >= 1 per 6h + final-quartile
    # presence) and the cap fully elapsed -> a real no-event claim.
    points = [(float(h), 1.0) for h in range(0, CAP_HOURS + 1, 6)]
    asset, _pair, _source = _seed_asset(session, symbol="FLAT", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=CAP_HOURS))
    session.commit()
    assert counts["completed_no_events"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "0"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None
    assert float(
        _label_value(session, asset.id, T0, LABEL_EVENT_FORWARD_MAX_DRAWDOWN)
    ) == pytest.approx(0.0)


def test_censored_point_completes_on_later_run(session):
    # Run 1: still rising at data end -> censored only.
    points = [(float(h), 1.0 + 0.05 * h) for h in range(49)]  # peak 3.4 at +48h
    asset, pair, source = _seed_asset(session, symbol="LATE", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts["censored"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) == "1"

    # More data arrives: a >50% fall from the peak, held low.
    _add_points(
        session,
        pair_id=pair.id,
        source_id=source.id,
        points=[(49, 1.5), (50, 1.5), (53, 1.5), (60, 1.5)],
    )
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=60))
    session.commit()
    assert counts["completed_events"] == 1
    # The censored row is deleted and replaced by the completed set.
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert float(_label_value(session, asset.id, T0, LABEL_EVENT_HOURS_TO_PEAK)) == pytest.approx(
        48.0
    )

    # Run 3: already complete -> skipped, idempotent.
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=60))
    session.commit()
    assert counts["skipped_existing_complete"] == 1
    assert counts["completed_events"] == 0


# ── Censoring causes (S06 taxonomy, validation-spec §2.3) ──────────────────
#
# Every censored point carries an event_censoring_cause row naming why,
# in the same vocabulary validation/resolution.py grades with. The
# cause is a per-run diagnosis: rewritten while the point stays
# censored, deleted with the censored row on completion.


def _cause(session, asset_id: int) -> str | None:
    return _label_value(session, asset_id, T0, LABEL_EVENT_CENSORING_CAUSE)


def test_censored_unconfirmed_peak_cause(session):
    # Still rising at data end: the rise was OBSERVED (the prints cross
    # +20%) but no peak confirmed — unconfirmed peak, and explicitly
    # not thin evidence (S06's pinned precedence).
    points = [(float(h), 1.0 + 0.05 * h) for h in range(49)]
    asset, _pair, _source = _seed_asset(session, symbol="CAUSEUP", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts["censored"] == 1
    assert counts[CENSORING_CAUSE_UNCONFIRMED_PEAK] == 1
    assert _cause(session, asset.id) == CENSORING_CAUSE_UNCONFIRMED_PEAK
    assert _cause(session, asset.id) != CENSORING_CAUSE_THIN_EVIDENCE


def test_censored_cap_not_reached_cause(session):
    # Flat, dense, prints reach the generation hour, cap far away:
    # the episode is simply still accruing.
    points = [(float(h), 1.0) for h in range(49)]
    asset, _pair, _source = _seed_asset(session, symbol="CAUSECAP", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts["censored"] == 1
    assert counts[CENSORING_CAUSE_CAP_NOT_REACHED] == 1
    assert _cause(session, asset.id) == CENSORING_CAUSE_CAP_NOT_REACHED


def test_censored_history_ended_cause(session):
    # Flat and dense for 48h, then the stream stops; generation runs
    # 12h later (inside the 24h end-coverage tolerance, so the observed
    # span still reads dense) with the cap far away: history ended.
    points = [(float(h), 1.0) for h in range(49)]
    asset, _pair, _source = _seed_asset(session, symbol="CAUSEEND", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=60))
    session.commit()
    assert counts["censored"] == 1
    assert counts[CENSORING_CAUSE_HISTORY_ENDED] == 1
    assert _cause(session, asset.id) == CENSORING_CAUSE_HISTORY_ENDED


def test_censored_thin_evidence_cause_inside_cap(session):
    # A 30h hole in the prints (hours 11..39 missing) with the cap
    # still in the future: a peak could hide in the gap.
    points = [(float(h), 1.0) for h in range(0, 11)] + [(float(h), 1.0) for h in range(40, 49)]
    asset, _pair, _source = _seed_asset(session, symbol="CAUSETHIN", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts["censored"] == 1
    assert counts[CENSORING_CAUSE_THIN_EVIDENCE] == 1
    assert _cause(session, asset.id) == CENSORING_CAUSE_THIN_EVIDENCE


def test_censored_thin_evidence_cause_at_cap(session):
    # Prints stop after 100h and the cap fully elapses: no no-event
    # claim can be earned on that evidence — censored as thin, never
    # resolved to event_occurred="0".
    points = [(float(h), 1.0) for h in range(0, 101, 6)]
    asset, _pair, _source = _seed_asset(session, symbol="CAUSETHINCAP", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=CAP_HOURS))
    session.commit()
    assert counts["censored"] == 1
    assert counts["completed_no_events"] == 0
    assert counts[CENSORING_CAUSE_THIN_EVIDENCE] == 1
    assert _cause(session, asset.id) == CENSORING_CAUSE_THIN_EVIDENCE
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) is None


def test_censoring_cause_row_deleted_on_completion(session):
    # Run 1: rising, censored with the unconfirmed-peak cause.
    points = [(float(h), 1.0 + 0.05 * h) for h in range(49)]  # peak 3.4 at +48h
    asset, pair, source = _seed_asset(session, symbol="CAUSELATE", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts["censored"] == 1
    assert _cause(session, asset.id) == CENSORING_CAUSE_UNCONFIRMED_PEAK

    # Run 2: the peak confirms; the completed set replaces BOTH rows.
    _add_points(
        session,
        pair_id=pair.id,
        source_id=source.id,
        points=[(49, 1.5), (50, 1.5), (53, 1.5), (60, 1.5)],
    )
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=60))
    session.commit()
    assert counts["completed_events"] == 1
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None
    assert _cause(session, asset.id) is None
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
