"""Event labels are horizon-independent (design 2026-12-02 §1/§2).

Pins the retirement of the fixed 24h window from the event path:
`generate_event_labels` must produce IDENTICAL event_* labels and
outcome counts no matter what `forecast_forward_hours` is set to.
The event layer is governed by `forecast_event_cap_hours` (the
censoring boundary) only; `forecast_forward_hours` belongs to the
legacy 24h label layer beside it.

Settings override follows the repo's existing pattern
(tests/test_copy.py, tests/test_candidates.py):
``monkeypatch.setattr(get_settings(), <field>, <value>)`` on the
lru-cached settings singleton that `generate_event_labels` reads
via `get_settings()` at call time.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import delete, select

from common.config import get_settings
from forecast.labels import (
    LABEL_EVENT_COMPLETE,
    LABEL_EVENT_OCCURRED,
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
DECISION_TS = T0 + timedelta(hours=48)

# A completable event, seeded exactly as in
# tests/test_event_labels.py::test_forty_five_minute_ignition_completes:
# entry 1.0 at T0, peak 1.5 at +0.75h (+50%, above the ignition
# threshold), then a >50% fall from the peak at +1h that does not
# recover to within 20% of the peak within 4h -> peak confirmed.
POINTS: list[tuple[float, float]] = [
    (0, 1.0),
    (0.5, 1.1),
    (0.75, 1.5),
    (1, 0.7),
    (2, 0.7),
    (3, 0.7),
    (5, 0.7),
]


def _seed_asset(session, *, symbol: str, points: list[tuple[float, float]]):
    """Seed one asset + pair + snapshots at (offset_hours, price) from T0,
    plus a feature at T0 so T0 is a decision point (test_event_labels pattern)."""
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


def _clear_event_labels(session, asset_id: int) -> None:
    session.execute(
        delete(models.Label).where(
            models.Label.asset_id == asset_id,
            models.Label.label_type.like("event_%"),
        )
    )
    session.commit()


def _snapshot_event_labels(session, asset_id: int) -> dict[str, tuple[str, str]]:
    """All event_* labels at the decision point: label_type -> (value type, value)."""
    rows = session.scalars(
        select(models.Label)
        .where(
            models.Label.asset_id == asset_id,
            models.Label.ts == T0,
            models.Label.label_type.like("event_%"),
        )
        .order_by(models.Label.label_type)
    ).all()
    return {row.label_type: (type(row.label_value).__name__, row.label_value) for row in rows}


def _run_under_horizon(session, monkeypatch, asset_id: int, forward_hours: int):
    """Clear event labels, re-run under one forecast_forward_hours, snapshot."""
    monkeypatch.setattr(get_settings(), "forecast_forward_hours", forward_hours)
    assert get_settings().forecast_forward_hours == forward_hours
    _clear_event_labels(session, asset_id)
    counts = generate_event_labels(session, decision_ts=DECISION_TS)
    session.commit()
    return counts, _snapshot_event_labels(session, asset_id)


def test_event_labels_identical_across_forecast_forward_hours(session, monkeypatch):
    asset = _seed_asset(session, symbol="HORZ", points=POINTS)
    session.commit()

    counts_24, snapshot_24 = _run_under_horizon(session, monkeypatch, asset.id, 24)

    # Baseline sanity: the fixture really completes an event under the
    # stock horizon, so the equality below is not vacuous (e.g. three
    # identical empty/censored snapshots would prove nothing).
    assert counts_24 == {
        "completed_events": 1,
        "completed_no_events": 0,
        "censored": 0,
        "skipped_existing_complete": 0,
        # The censoring-cause breakdown (S06 taxonomy, adopted at
        # integration): all zero — nothing was censored.
        "censored_cap_not_reached": 0,
        "censored_history_ended": 0,
        "censored_thin_evidence": 0,
        "censored_unconfirmed_peak": 0,
    }
    assert snapshot_24[LABEL_EVENT_OCCURRED] == ("str", "1")
    assert snapshot_24[LABEL_EVENT_COMPLETE] == ("str", "1")
    # The full completed-event label set: the 7 core rows plus the
    # peak-bracket pair (event_peak_bracket_hours,
    # event_peak_interval_censored) the emitter writes for events.
    assert len(snapshot_24) == 9

    # An absurd 1h window would destroy any logic still coupled to
    # forecast_forward_hours; the event labels must not move at all.
    counts_1, snapshot_1 = _run_under_horizon(session, monkeypatch, asset.id, 1)
    assert counts_1 == counts_24
    assert snapshot_1 == snapshot_24

    # Nor may a horizon as long as the event cap itself move them.
    counts_1008, snapshot_1008 = _run_under_horizon(session, monkeypatch, asset.id, 1008)
    assert counts_1008 == counts_24
    assert snapshot_1008 == snapshot_24
