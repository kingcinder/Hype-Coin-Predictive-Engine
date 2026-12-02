"""Evidence-density predicate for EVENT no-event claims.

``event_evidence_sufficient`` judges a no-event claim against the
span the claim covers and the cadence the path itself demonstrates
(S05 redesign, adopted at integration — it supersedes the
foundation's fixed-24h-gap form of this predicate; the scenarios
below were re-verified verdict-by-verdict under the new semantics
and none flipped: holes and edge failures fail under both rules,
and the uniform-24h-cadence case passes under the new rule by
cadence-relativity rather than by the old absolute ceiling).
"""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import select

from forecast.labels import (
    LABEL_EVENT_CENSORED,
    LABEL_EVENT_COMPLETE,
    LABEL_EVENT_OCCURRED,
    event_evidence_sufficient,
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


def _stamps(offsets_hours: list[float]) -> list[datetime]:
    return [T0 + timedelta(hours=h) for h in offsets_hours]


# ── Pure helper ──────────────────────────────────────────────────────


def test_dense_6h_cadence_over_full_cap_is_sufficient():
    offsets = [float(h) for h in range(6, CAP_HOURS + 1, 6)]
    assert event_evidence_sufficient(
        _stamps(offsets), start=T0, end=T0 + timedelta(hours=CAP_HOURS)
    )


def test_single_30h_gap_mid_span_is_insufficient():
    offsets = [float(h) for h in range(6, 499, 6)]
    offsets += [float(h) for h in range(528, CAP_HOURS + 1, 6)]  # 498 -> 528: 30h gap
    assert not event_evidence_sufficient(
        _stamps(offsets), start=T0, end=T0 + timedelta(hours=CAP_HOURS)
    )


def test_gap_of_exactly_24h_is_sufficient():
    offsets = [float(h) for h in range(24, CAP_HOURS + 1, 24)]
    assert event_evidence_sufficient(
        _stamps(offsets), start=T0, end=T0 + timedelta(hours=CAP_HOURS)
    )


def test_coverage_ending_30h_before_cap_end_is_insufficient():
    offsets = [float(h) for h in range(6, CAP_HOURS - 30 + 1, 6)]  # last at cap - 30h
    assert offsets[-1] == CAP_HOURS - 30
    assert not event_evidence_sufficient(
        _stamps(offsets), start=T0, end=T0 + timedelta(hours=CAP_HOURS)
    )


def test_first_snapshot_at_start_plus_25h_is_insufficient():
    offsets = [float(h) for h in range(25, CAP_HOURS + 1, 6)]
    assert not event_evidence_sufficient(
        _stamps(offsets), start=T0, end=T0 + timedelta(hours=CAP_HOURS)
    )


def test_empty_is_insufficient():
    assert not event_evidence_sufficient([], start=T0, end=T0 + timedelta(hours=CAP_HOURS))


# ── Integration via generate_event_labels ────────────────────────────


def _seed_asset(session, *, symbol: str, points: list[tuple[float, float]]):
    """Seed one asset + pair + snapshots at (offset_hours, price) from T0,
    plus a feature at T0 so T0 is a decision point. Same seeding
    pattern as tests/test_event_labels.py."""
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


def test_flat_with_30h_hole_mid_cap_is_censored_not_no_event(session):
    # Flat price, snapshots every 6h except a 30h hole mid-cap
    # (498h -> 528h): a +20% rise could have happened and reversed
    # unobserved inside that hole, so the point is CENSORED.
    hole = {504.0, 510.0, 516.0, 522.0}
    points = [(float(h), 1.0) for h in range(0, CAP_HOURS + 1, 6) if float(h) not in hole]
    asset = _seed_asset(session, symbol="HOLE", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=CAP_HOURS))
    session.commit()
    assert counts["censored"] == 1
    assert counts["completed_no_events"] == 0
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) is None
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) is None


def test_flat_with_hole_filled_is_completed_no_event(session):
    # Same fixture with the hole filled (dense 6h throughout) -> the
    # no-event claim is earned.
    points = [(float(h), 1.0) for h in range(0, CAP_HOURS + 1, 6)]
    asset = _seed_asset(session, symbol="FILLED", points=points)
    session.commit()
    counts = generate_event_labels(session, decision_ts=T0 + timedelta(hours=CAP_HOURS))
    session.commit()
    assert counts["completed_no_events"] == 1
    assert counts["censored"] == 0
    assert _label_value(session, asset.id, T0, LABEL_EVENT_OCCURRED) == "0"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_COMPLETE) == "1"
    assert _label_value(session, asset.id, T0, LABEL_EVENT_CENSORED) is None
