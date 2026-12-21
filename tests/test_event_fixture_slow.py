"""Realistic SLOW-event fixture for event labels (design 2026-12-02 §1/§2).

One asset over ~26 days (624h), built from a piecewise-linear price
path sampled on an IRREGULAR cadence — intervals of 1h/2h/3h from a
fixed repeating pattern, plus every path anchor forced in — unlike
``test_event_labels.py``'s three-week case, which uses regular daily
rows. The path:

- a slow grind 1.00 -> 1.85 over the first 3 weeks (0-504h), with
  multi-day plateaus at 1.25 (96-168h), 1.50 (216-288h) and 1.70
  (408-480h);
- a 25% mid-build dip: 1.50 -> 1.125 at 300h, recovering to 1.50 by
  324h. RE-DERIVED 2026-12-07 (gain-relative confirmation,
  amendment 3): measured on the day-0 entry (1.00), the dip gives
  back 75% of the plateau's +50% gain — past the gain-relative cross
  line (1.25) — so the dip segment in isolation DOES confirm the
  plateau peak under the current rule. The day-0 event is unaffected:
  ``event_peak_confirmed`` judges the GLOBAL peak of the full forward
  series (the final 3.10), never a mid-build local peak. Under the
  retired price-based rule the dip confirmed nothing (its line sat
  at 0.75); the pinned segment expectation changed with the rule —
  see ``test_mid_build_dip_does_not_confirm_a_peak``;
- a 35-hour TOTAL GAP in week 2 (no snapshots with 178h < ts < 212h;
  the surviving neighbours are 178h and 213h);
- a final acceleration 1.85 -> 3.10 over 504-552h (peak at 552h,
  exactly 23 days after day 0), then a 55% fall to 1.395 over
  552-600h (the peak confirmation), then flat to 624h.

Total fixture size: 300 snapshots.

Decision points (Features): day 0 (0h), day 10 mid-plateau (240h,
entry 1.50), and 612h — 12h before the fixture's end, whose 1008h cap
has not elapsed at generation time (624h), so it is right-censored.

Density / gap interaction (pinned, not hidden): completed EVENTS are
not gated by ``forward_evidence_sufficient`` in
``generate_event_labels`` — only completed NO-events are. Under the
S05 span+cadence rule (adopted at integration, superseding the
count/final-quartile rule this fixture was written against), the
35h week-2 gap IS a hole at the path's own ~2-3h cadence, so the
observed 624h horizon no longer earns a negative claim despite its
299 stamps; the pre-gap span, where coverage is complete at the
demonstrated cadence, still does. Over the full 1008h cap the rule
also fails (the data ends at 624h, far from the claimed end). Those
failures would block a no-event claim at day 0; they do not censor
the day-0 / day-10 events, whose confirmed peaks are the evidence.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from common.config import get_settings
from forecast.labels import (
    LABEL_EVENT_CENSORED,
    LABEL_EVENT_COMPLETE,
    LABEL_EVENT_FORWARD_MAX_DRAWDOWN,
    LABEL_EVENT_HOURS_TO_PEAK,
    LABEL_EVENT_HOURS_TO_TROUGH,
    LABEL_EVENT_OCCURRED,
    LABEL_EVENT_PEAK_GAIN,
    LABEL_EVENT_POST_PEAK_DRAWDOWN,
    event_peak_confirmed,
    forward_evidence_sufficient,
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
END_HOURS = 624.0  # ~26 days
PEAK_HOURS = 552.0  # exactly 23 days after day 0
DAY10_HOURS = 240.0
LATE_HOURS = END_HOURS - 12.0  # 612h: cap (1008h) far from elapsed
GAP_OPEN, GAP_CLOSE = 178.0, 212.0  # drop every snapshot strictly inside

# Piecewise-linear price path anchors: (offset_hours, price).
ANCHORS: list[tuple[float, float]] = [
    (0.0, 1.00),
    (96.0, 1.25),
    (168.0, 1.25),  # plateau A ends
    (216.0, 1.50),
    (288.0, 1.50),  # plateau B ends (day 10 = 240h sits inside it)
    (300.0, 1.125),  # 25% mid-build dip low
    (324.0, 1.50),  # dip fully recovered
    (408.0, 1.70),
    (480.0, 1.70),  # plateau C ends
    (504.0, 1.85),  # end of the 3-week grind
    (552.0, 3.10),  # peak, after the final acceleration
    (600.0, 1.395),  # 55% fall from the peak complete
    (624.0, 1.395),  # flat to the end
]

# Irregular sampling cadence (hours), repeating; averages 2h.
_INTERVAL_PATTERN = (2.0, 3.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0)


def _price_at(offset_hours: float) -> float:
    for (t0, p0), (t1, p1) in zip(ANCHORS, ANCHORS[1:], strict=True):
        if t0 <= offset_hours <= t1:
            return p0 + (p1 - p0) * (offset_hours - t0) / (t1 - t0)
    return ANCHORS[-1][1]


def slow_points() -> list[tuple[float, float]]:
    """The fixture's (offset_hours, price) snapshots: irregular grid +
    all anchors + the decision-point hours, minus the week-2 gap."""
    offsets = {0.0}
    t, i = 0.0, 0
    while t < END_HOURS:
        t += _INTERVAL_PATTERN[i % len(_INTERVAL_PATTERN)]
        i += 1
        if t <= END_HOURS:
            offsets.add(t)
    offsets |= {ts for ts, _ in ANCHORS}
    offsets |= {DAY10_HOURS, LATE_HOURS}
    offsets = {ts for ts in offsets if not (GAP_OPEN < ts < GAP_CLOSE)}
    return sorted((ts, _price_at(ts)) for ts in offsets)


POINTS = slow_points()
SNAPSHOT_COUNT = len(POINTS)


def _seed_slow(session):
    """Seed the SLOW fixture asset + snapshots + the three decision
    points (features at 0h, 240h and 612h)."""
    chain, source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address="AddrSLOWFX1111111111111111111111111111111111",
        symbol="SLOWFX",
        name="SLOWFX",
        first_seen_at=T0,
    )
    quote = upsert_asset(
        session,
        chain_id=chain.id,
        address="QuoteSLOWFX11111111111111111111111111111111",
        symbol="USDC",
        name="USD Coin",
        first_seen_at=T0 - timedelta(days=365),
    )
    _pool, pair = upsert_pool_and_pair(
        session,
        chain_id=chain.id,
        dex_id="raydium",
        pair_address="PairSLOWFX1111111111111111111111111111111111",
        base_asset_id=asset.id,
        quote_asset_id=quote.id,
        created_at_source=T0,
    )
    for offset_hours, price in POINTS:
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
    for offset_hours in (0.0, DAY10_HOURS, LATE_HOURS):
        upsert_feature(
            session,
            asset_id=asset.id,
            decision_ts=T0 + timedelta(hours=offset_hours),
            feature_name="liquidity_depth",
            feature_value=200_000.0,
            source_count=1,
            freshness_score=1.0,
            missing_flag=False,
        )
    session.commit()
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


def _generate(session):
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=END_HOURS))
    session.commit()
    return counts


def test_fixture_shape_irregular_cadence_gap_and_count(session):
    asset = _seed_slow(session)
    stamps = sorted(
        session.scalars(
            select(models.MarketSnapshot.ts)
            .join(models.Pair, models.Pair.id == models.MarketSnapshot.pair_id)
            .where(models.Pair.base_asset_id == asset.id)
        ).all()
    )
    # 300 snapshots over ~26 days — sparse next to an hourly grid,
    # dense next to the daily rows of the regular three-week case.
    assert len(stamps) == SNAPSHOT_COUNT == 300
    intervals = [(b - a).total_seconds() / 3600.0 for a, b in zip(stamps, stamps[1:], strict=False)]
    # Irregular cadence: more than one distinct sampling interval,
    # all short (1-3h) outside the designed gap.
    regular = [iv for iv in intervals if iv < 30.0]
    assert set(regular) == {1.0, 2.0, 3.0}
    # Exactly one large hole: the week-2 total gap, >= 30h, with no
    # snapshot strictly inside it.
    gaps = [(iv, a) for iv, a in zip(intervals, stamps, strict=False) if iv >= 30.0]
    assert len(gaps) == 1
    gap_hours, gap_start = gaps[0]
    assert gap_hours == pytest.approx(35.0)
    assert timedelta(hours=168) <= gap_start - T0 < timedelta(hours=336)  # week 2
    assert not any(GAP_OPEN < (ts - T0).total_seconds() / 3600.0 < GAP_CLOSE for ts in stamps)


def test_day0_slow_event_completes(session):
    asset = _seed_slow(session)
    counts = _generate(session)
    assert counts["completed_events"] == 2
    assert counts["completed_no_events"] == 0
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None
    # Peak 3.10 at 552h = 23 days after entry (± 1 day band), gain
    # 3.10 / 1.00 - 1 = 2.10 (± band).
    hours_to_peak = float(_label_value(session, asset.id, T0, LABEL_EVENT_HOURS_TO_PEAK))
    assert hours_to_peak == pytest.approx(PEAK_HOURS, abs=24.0)
    peak_gain = float(_label_value(session, asset.id, T0, LABEL_EVENT_PEAK_GAIN))
    assert peak_gain == pytest.approx(2.10, abs=0.15)
    # Post-peak: 55% fall to 1.395, first reached at 600h.
    assert float(
        _label_value(session, asset.id, T0, LABEL_EVENT_POST_PEAK_DRAWDOWN)
    ) == pytest.approx(-0.55, abs=0.01)
    assert float(_label_value(session, asset.id, T0, LABEL_EVENT_HOURS_TO_TROUGH)) == pytest.approx(
        600.0, abs=1.0
    )
    # event_forward_max_drawdown_pct, pinned as the implementation
    # computes it: min(0.0, min(forward price) / entry - 1). NEITHER
    # candidate region breaches the day-0 entry of 1.00 — the mid dip
    # bottoms at 1.125 and the post-peak trough at 1.395, and the
    # grind's own first prints are the forward minimum (~1.005) — so
    # the raw ratio is positive and the value clamps to exactly 0.0.
    assert float(
        _label_value(session, asset.id, T0, LABEL_EVENT_FORWARD_MAX_DRAWDOWN)
    ) == pytest.approx(0.0)


def test_day10_mid_plateau_completes_with_later_peak(session):
    asset = _seed_slow(session)
    _generate(session)
    t10 = T0 + timedelta(hours=DAY10_HOURS)
    assert _label_value(session, asset.id, t10, LABEL_EVENT_OCCURRED) == "1"
    assert _label_value(session, asset.id, t10, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, t10, LABEL_EVENT_CENSORED) is None
    # Entry is the plateau-B price 1.50; the SAME final peak (552h)
    # completes this point too: 312h later (± 1 day band), gain
    # 3.10 / 1.50 - 1 = 1.0667 (± band).
    hours_to_peak = float(_label_value(session, asset.id, t10, LABEL_EVENT_HOURS_TO_PEAK))
    assert hours_to_peak == pytest.approx(PEAK_HOURS - DAY10_HOURS, abs=24.0)
    peak_gain = float(_label_value(session, asset.id, t10, LABEL_EVENT_PEAK_GAIN))
    assert peak_gain == pytest.approx(3.10 / 1.50 - 1.0, abs=0.10)
    assert float(
        _label_value(session, asset.id, t10, LABEL_EVENT_POST_PEAK_DRAWDOWN)
    ) == pytest.approx(-0.55, abs=0.01)
    # From THIS entry the mid-build dip IS the deepest forward point:
    # 1.125 / 1.50 - 1 = -0.25, deeper than the post-peak trough
    # measured from entry (1.395 / 1.50 - 1 = -0.07). So here the
    # forward max drawdown reflects the mid dip, not the fall region.
    assert float(
        _label_value(session, asset.id, t10, LABEL_EVENT_FORWARD_MAX_DRAWDOWN)
    ) == pytest.approx(-0.25, abs=0.02)


def test_mid_build_dip_does_not_confirm_a_peak(session):
    settings = get_settings()
    # RE-DERIVED 2026-12-07 for gain-relative confirmation
    # (amendment 3). Everything up to the end of the 3-week grind
    # (504h) — the full dip, its recovery, plateau C and the rise to
    # 1.85: the prefix still confirms nothing, but the reason is the
    # GLOBAL-peak semantics, not the dip's depth: the prefix's
    # maximum is its final print (1.85 at 504h), and no fall from
    # that peak exists inside the prefix.
    prefix = [(T0 + timedelta(hours=ts), price) for ts, price in POINTS if ts <= 504.0]
    assert event_peak_confirmed(prefix, settings=settings, entry_price=1.0) is None
    # The dip segment in isolation now CONFIRMS the plateau peak —
    # the flipped expectation, derived not assumed: the segment's
    # global peak is 1.50 (first printed at 216h); on the day-0 entry
    # of 1.00 the gain-relative cross line is 1.00 + 0.5 * 0.50 =
    # 1.25, the dip bottoms at 1.125 (a 75% give-back), and no print
    # within 4h of the crossing reaches the gain-relative recovery
    # line (1.00 + 0.8 * 0.50 = 1.40) — the price is still falling
    # toward 1.125 through the whole window. Under the retired
    # price-based rule (cross line 0.75) this segment confirmed
    # nothing. The day-0 EVENT is unchanged either way: the labeler
    # judges the full forward series, whose global peak is the final
    # 3.10 (asserted below and by the day-0 label tests).
    dip_segment = [
        (T0 + timedelta(hours=ts), price) for ts, price in POINTS if 216.0 <= ts <= 324.0
    ]
    # (The helper normalizes to tz-aware UTC; the fixture's T0 is
    # naive for SQLite, so the expected peak stamp is made aware.)
    assert event_peak_confirmed(dip_segment, settings=settings, entry_price=1.0) == (
        (T0 + timedelta(hours=216.0)).replace(tzinfo=UTC),
        1.50,
    )
    # And the completed day-0 event's peak is the FINAL 3.10 peak at
    # 552h, not the pre-dip 1.50 plateau — the dip did not terminate
    # the event early.
    asset = _seed_slow(session)
    _generate(session)
    assert float(_label_value(session, asset.id, T0, LABEL_EVENT_HOURS_TO_PEAK)) == pytest.approx(
        PEAK_HOURS
    )


def test_late_point_is_censored_cap_not_elapsed(session):
    asset = _seed_slow(session)
    counts = _generate(session)
    assert counts["censored"] == 1
    t_late = T0 + timedelta(hours=LATE_HOURS)
    # 12h before the fixture's end, price flat at 1.395, cap nowhere
    # near elapsed (612h + 1008h > 624h generation time): censored
    # ONLY — no occurred / complete claim.
    assert _label_value(session, asset.id, t_late, LABEL_EVENT_CENSORED) == "1"
    assert _label_value(session, asset.id, t_late, LABEL_EVENT_OCCURRED) is None
    assert _label_value(session, asset.id, t_late, LABEL_EVENT_COMPLETE) is None
    assert _label_value(session, asset.id, t_late, LABEL_EVENT_HOURS_TO_PEAK) is None


def test_gap_breaks_density_over_observed_horizon(session):
    asset = _seed_slow(session)
    stamps = sorted(
        session.scalars(
            select(models.MarketSnapshot.ts)
            .join(models.Pair, models.Pair.id == models.MarketSnapshot.pair_id)
            .where(models.Pair.base_asset_id == asset.id)
        ).all()
    )
    # S05 span+cadence semantics (adopted at integration): the 35h
    # week-2 gap is a hole at the path's own ~2-3h cadence (>3x the
    # cadence on BOTH sides), so over the observed horizon the
    # density rule FAILS despite the 299 forward stamps — the
    # retired count/final-quartile rule passed this span; the flip
    # is the redesign's point (a 35h unobserved stretch on a 2-3h
    # cadence path can hide an entire sub-day event).
    assert not forward_evidence_sufficient(stamps, start=T0, window=timedelta(hours=END_HOURS))
    # Over the pre-gap span the same path earns the claim: cadence
    # demonstrated, coverage complete to the span's end (the last
    # stamp before the hole).
    intervals = [
        (later - earlier).total_seconds() / 3600.0
        for earlier, later in zip(stamps, stamps[1:], strict=False)
    ]
    gap_start = stamps[intervals.index(max(intervals))]
    assert forward_evidence_sufficient(stamps, start=T0, window=gap_start - T0)
    # Over the full 1008h cap the rule also fails: the data ends at
    # 624h, far from the claimed end. Pinned as the design-relevant
    # interaction: these failures would block a completed NO-event
    # at day 0, but completed events are not density-gated — the
    # day-0 and day-10 points still complete in the tests above,
    # gap and all.
    assert not forward_evidence_sufficient(stamps, start=T0, window=timedelta(hours=CAP_HOURS))
