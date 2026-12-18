"""Edge-case censoring tests for event labels (design 2026-12-02 §1/§2).

The happy paths live in ``tests/test_event_labels.py`` (fast/slow
completed events, a completed no-event after the cap, still-rising
censoring, and a censored point completing on a later run). This file
covers the censoring *edges* around them — the places where a sloppy
implementation would most plausibly write a lie:

- a no-event claim (``event_occurred="0"``) before the 1008h cap has
  elapsed, or after it has elapsed on evidence too thin to support it;
- an event claim for a rise whose peak never confirmed (a fall that
  gives back less than half the peak's gain over the entry price —
  the gain-relative confirmation rule, amendment 2026-12-07 — or no
  fall at all) before the data ran out.

In every case below the ONLY rows written for the decision point must
be ``event_censored="1"`` plus its ``event_censoring_cause`` row (the
S06 taxonomy adopted at integration — a censored point names why): no
``event_occurred`` (either value), no ``event_complete``, and none of
the completed-event measurements.
"""

from __future__ import annotations

from datetime import datetime, timedelta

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
    LABEL_EVENT_OBSERVED_SPAN_HOURS,
    LABEL_EVENT_OCCURRED,
    LABEL_EVENT_PEAK_BRACKET,
    LABEL_EVENT_PEAK_GAIN,
    LABEL_EVENT_PEAK_INTERVAL_CENSORED,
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

# Every label type a completed point can carry. A censored point must
# carry NONE of these — only ``event_censored`` and its cause row.

_CENSORING_CAUSES = (
    CENSORING_CAUSE_CAP_NOT_REACHED,
    CENSORING_CAUSE_HISTORY_ENDED,
    CENSORING_CAUSE_THIN_EVIDENCE,
    CENSORING_CAUSE_UNCONFIRMED_PEAK,
)
_COMPLETED_LABEL_TYPES = (
    LABEL_EVENT_OCCURRED,
    LABEL_EVENT_HOURS_TO_PEAK,
    LABEL_EVENT_PEAK_GAIN,
    LABEL_EVENT_PEAK_BRACKET,
    LABEL_EVENT_PEAK_INTERVAL_CENSORED,
    LABEL_EVENT_HOURS_TO_TROUGH,
    LABEL_EVENT_POST_PEAK_DRAWDOWN,
    LABEL_EVENT_FORWARD_MAX_DRAWDOWN,
    LABEL_EVENT_COMPLETE,
)


def _seed_asset(session, *, symbol: str, points: list[tuple[float, float]]):
    """Seed one asset + pair + snapshots at (offset_hours, price) from T0,
    plus a feature at T0 so T0 is a decision point.

    Same seeding approach as ``tests/test_event_labels.py``.
    """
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
    return asset, pair, source


def _label_rows(session, asset_id: int, ts: datetime) -> list[models.Label]:
    return list(
        session.scalars(
            select(models.Label).where(
                models.Label.asset_id == asset_id,
                models.Label.ts == ts,
            )
        )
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


def _assert_censored_only(session, asset_id: int, counts: dict) -> None:
    """The point resolved as censored and ONLY censored: exactly the
    censored row plus its censoring-cause row, and no completed-state
    claim at all — in particular no ``event_occurred="0"``."""
    assert counts["censored"] == 1
    assert counts["completed_events"] == 0
    assert counts["completed_no_events"] == 0
    assert _label_value(session, asset_id, T0, LABEL_EVENT_CENSORED) == "1"
    for label_type in _COMPLETED_LABEL_TYPES:
        assert _label_value(session, asset_id, T0, label_type) is None, label_type
    rows = _label_rows(session, asset_id, T0)
    # Track B added the observed-span row to the censored set: it
    # records the span actually observed (the denomination a future
    # negative may claim) and makes no outcome claim, so the
    # censored-only contract — no completed-state label, above all no
    # event_occurred="0" — is unchanged.
    assert sorted(row.label_type for row in rows) == [
        LABEL_EVENT_CENSORED,
        LABEL_EVENT_CENSORING_CAUSE,
        LABEL_EVENT_OBSERVED_SPAN_HOURS,
    ]
    cause = _label_value(session, asset_id, T0, LABEL_EVENT_CENSORING_CAUSE)
    assert cause in _CENSORING_CAUSES
    assert counts[cause] == 1


def _assert_cause(session, asset_id: int, expected: str) -> None:
    assert _label_value(session, asset_id, T0, LABEL_EVENT_CENSORING_CAUSE) == expected


def test_flat_price_before_cap_elapsed_is_censored_not_no_event(session):
    # (1) Flat price with dense evidence, but only 48h of the 1008h cap
    # have elapsed at decision time. The no-event branch requires
    # t0 + cap <= decision_ts; before that, claiming event_occurred="0"
    # would be a lie — the rise could still happen in the remaining
    # 960h. Censored only.
    points = [(float(h), 1.0) for h in range(0, 49, 6)]
    asset, _pair, _source = _seed_asset(session, symbol="EARLYFLAT", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    _assert_censored_only(session, asset.id, counts)
    _assert_cause(session, asset.id, CENSORING_CAUSE_CAP_NOT_REACHED)


def test_cap_elapsed_but_evidence_stops_halfway_is_censored_not_no_event(session):
    # (2) The cap HAS fully elapsed (decision at t0 + 1008h) and the
    # price never rose — but snapshots stop at +504h, halfway through
    # the cap span. forward_evidence_sufficient(cap) fails twice over:
    # 84 forward snapshots against the 168 the 1-per-6h density rule
    # requires, and none in the cap's final quartile (+756h..+1008h).
    # Absence of snapshots is not evidence of absence of a rise, so
    # this is censored, NOT a completed no-event.
    points = [(float(h), 1.0) for h in range(0, CAP_HOURS // 2 + 1, 6)]
    asset, _pair, _source = _seed_asset(session, symbol="HALFSPAN", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=CAP_HOURS))
    session.commit()
    _assert_censored_only(session, asset.id, counts)
    _assert_cause(session, asset.id, CENSORING_CAUSE_THIN_EVIDENCE)


def test_rise_holding_more_than_half_its_gain_is_censored_peak_unconfirmed(session):
    # (3) RE-DERIVED for the gain-relative confirmation rule
    # (amendment 2026-12-07). Qualifying rise: 1.0 -> 1.5 at +2h
    # (+50% >= the +20% threshold), a gain of 0.50. The price then
    # falls to 1.30 and holds: it retains 0.30 of the gain (60% —
    # more than half), never reaching the gain-relative cross line
    # at entry + 0.5 * gain = 1.25. The peak is unconfirmed, so no
    # event_occurred row and no peak measurements: censored only.
    # (The pre-amendment version of this case fell to 1.05 and was
    # censored because the price-based cross line sat at 0.75; under
    # the gain-relative rule that path CONFIRMS — see the next test.)
    points = [
        (0, 1.0),
        (1, 1.2),
        (2, 1.5),  # peak
        (3, 1.30),  # gives back 40% of the gain; cross line is 1.25
        (4, 1.30),
        (6, 1.30),
        (10, 1.30),  # data ends, still holding 60% of the gain
    ]
    asset, _pair, _source = _seed_asset(session, symbol="SHALLOWFALL", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=10))
    session.commit()
    _assert_censored_only(session, asset.id, counts)
    _assert_cause(session, asset.id, CENSORING_CAUSE_UNCONFIRMED_PEAK)


def test_rise_giving_back_over_half_its_gain_completes_under_gain_relative(session):
    # (3b) The pre-amendment case (3) path, re-derived: the same rise
    # to 1.5, then a fall to 1.05 — only 30% below the peak PRICE, so
    # the old price-based cross line (50% of peak = 0.75) was never
    # crossed and the point was censored as an unconfirmed peak. But
    # the fall gives back (1.5 - 1.05) / 0.5 = 90% of the gain, far
    # past the gain-relative cross line (1.25), and no print recovers
    # to the gain-relative recovery line (1 + 0.8 * 0.5 = 1.40)
    # within 4h of the crossing: the peak CONFIRMS and the point
    # completes as an event. This is the pump-and-hold shape the
    # amendment exists to resolve instead of censoring.
    points = [
        (0, 1.0),
        (1, 1.2),
        (2, 1.5),  # peak
        (3, 1.05),  # -30% from peak price; -90% of the gain
        (4, 1.05),
        (6, 1.05),
        (10, 1.05),
    ]
    asset, _pair, _source = _seed_asset(session, symbol="GIVEBACK", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=10))
    session.commit()
    assert counts["completed_events"] == 1
    assert counts["censored"] == 0
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORING_CAUSE) is None
    assert float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_GAIN)) == 0.5


def test_rise_still_at_peak_at_data_end_is_censored(session):
    # (4) Qualifying rise to 1.5 at +2h, and the price is STILL at the
    # peak when the data ends at +48h: no fall at all, let alone the
    # 50% fall confirmation requires. The running peak is the last
    # print and is unconfirmed — censored only. (Distinct from the
    # still-*rising* case in test_event_labels.py: here the price has
    # stopped rising and sits flat on the peak.)
    points = [
        (0, 1.0),
        (1, 1.25),
        (2, 1.5),  # peak reached
        (3, 1.5),
        (10, 1.5),
        (24, 1.5),
        (48, 1.5),  # data ends at the peak
    ]
    asset, _pair, _source = _seed_asset(session, symbol="ATPEAK", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    _assert_censored_only(session, asset.id, counts)
    _assert_cause(session, asset.id, CENSORING_CAUSE_UNCONFIRMED_PEAK)


def test_no_forward_rows_at_all_writes_censored_row(session):
    # (5) Contract, as implemented in generate_event_labels: a decision
    # point WITH an entry snapshot at-or-before t0 but NO forward rows
    # (t0 < ts <= t0 + cap) is NOT skipped silently — it falls through
    # to the censored branch and writes the event_censored row plus its
    # cause row (cap_not_reached: nothing observed, window accruing).
    # (The generator's silent `continue` fires only when there is no
    # entry snapshot at all, which is not this case: the snapshot at
    # t0 itself is the entry print, it just is not a forward row.)
    # With no forward evidence, neither an event nor a no-event claim
    # is supportable at any decision time, so censored is correct.
    asset, _pair, _source = _seed_asset(session, symbol="NOFWD", points=[(0, 1.0)])
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    _assert_censored_only(session, asset.id, counts)
    _assert_cause(session, asset.id, CENSORING_CAUSE_CAP_NOT_REACHED)


def test_censored_point_rerun_yields_exactly_one_censored_row(session):
    # (6) Idempotence on the censored state: a censored point is not
    # "complete", so a second run re-enters the censored branch — it
    # must upsert the same rows, not stack duplicates. After two runs
    # there is exactly one event_censored row (and exactly one cause
    # row beside it) for the point.
    points = [(float(h), 1.0) for h in range(0, 49, 6)]
    asset, _pair, _source = _seed_asset(session, symbol="TWICE", points=points)
    session.commit()

    counts_first = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    _assert_censored_only(session, asset.id, counts_first)

    counts_second = generate_event_labels(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert counts_second["censored"] == 1
    assert counts_second["skipped_existing_complete"] == 0
    censored_rows = [
        row for row in _label_rows(session, asset.id, T0) if row.label_type == LABEL_EVENT_CENSORED
    ]
    assert len(censored_rows) == 1
    assert censored_rows[0].label_value == "1"
    cause_rows = [
        row
        for row in _label_rows(session, asset.id, T0)
        if row.label_type == LABEL_EVENT_CENSORING_CAUSE
    ]
    assert len(cause_rows) == 1
    _assert_censored_only(session, asset.id, counts_second)
    _assert_cause(session, asset.id, CENSORING_CAUSE_CAP_NOT_REACHED)
