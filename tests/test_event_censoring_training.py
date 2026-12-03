"""Track B — censoring-honest training (tiered-span negatives).

Pins the honesty contract:
(a) a 72h-observed no-event point mints a negative denominated at 72h;
(b) a 2h-observed point does NOT mint a full (or any tier) negative;
(c) the forecaster trains (no single_class_event_target) on positives
    + denominated negatives and writes v2 forecasts denominated at
    the training horizon;
(d) positives are unchanged (a completed event keeps its labels and,
    at a shorter training horizon, re-denominates by its own peak
    time — never fabricated);
(e) the v1 (24h) path is untouched — covered by asserting this module
    writes only the v2 model version and by the existing v1 suites.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from forecast.event_engine import EventForecastEngine, span_tier_hours
from storage import models
from storage.repository import upsert_asset, upsert_feature
from tests.conftest import seed_reference

T0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
DECISION_TS = T0 + timedelta(days=200)
EVENT_VERSION = "gbm-hist-v2-event"


def _asset(session, symbol: str) -> models.Asset:
    chain, _source = seed_reference(session)
    return upsert_asset(
        session,
        chain_id=chain.id,
        address=f"Addr{symbol}11111111111111111111111111111111111",
        symbol=symbol,
        name=symbol,
        first_seen_at=T0,
    )


def _features(session, asset: models.Asset, ts: datetime, *, signal: float) -> None:
    values = {
        "volume_acceleration": signal,
        "liquidity_depth": 200_000.0,
        "volatility": 5.0,
        "rpc_pool_health": 1.0,
    }
    for name, value in values.items():
        upsert_feature(
            session,
            asset_id=asset.id,
            decision_ts=ts,
            feature_name=name,
            feature_value=value,
            source_count=1,
            freshness_score=1.0,
            missing_flag=False,
        )


def _label(session, asset, ts, label_type, label_value, *, observed_at=None) -> None:
    session.add(
        models.Label(
            asset_id=asset.id,
            ts=ts,
            observed_at=observed_at or ts,
            label_type=label_type,
            label_value=label_value,
            label_source=f"event-labels:{EVENT_VERSION}",
        )
    )


def _completed_event(session, asset, ts, *, hours_to_peak=12.0, drawdown=-0.2) -> None:
    _label(session, asset, ts, "event_occurred", "1")
    _label(session, asset, ts, "event_hours_to_peak", f"{hours_to_peak:.6f}")
    _label(session, asset, ts, "event_peak_gain_pct", "0.600000")
    _label(session, asset, ts, "event_hours_to_trough", f"{hours_to_peak + 6.0:.6f}")
    _label(session, asset, ts, "event_forward_max_drawdown_pct", f"{drawdown:.6f}")
    _label(session, asset, ts, "event_complete", "1")


def _censored(session, asset, ts, *, cause, span_hours, observed_at=None) -> None:
    _label(session, asset, ts, "event_censored", "1", observed_at=observed_at)
    _label(session, asset, ts, "event_censoring_cause", cause)
    if span_hours is not None:
        _label(session, asset, ts, "event_observed_span_hours", f"{span_hours:.6f}")


def test_span_tier_ladder() -> None:
    assert span_tier_hours(2.0, 1008.0) is None
    assert span_tier_hours(24.0, 1008.0) == 24.0
    assert span_tier_hours(72.0, 1008.0) == 72.0
    assert span_tier_hours(100.0, 1008.0) == 72.0
    assert span_tier_hours(5000.0, 1008.0) == 1008.0


def test_72h_observed_no_event_mints_negative_denominated_at_72h(session) -> None:
    asset = _asset(session, "TB72")
    _features(session, asset, T0, signal=0.5)
    _censored(
        session,
        asset,
        T0,
        cause="censored_cap_not_reached",
        span_hours=72.0,
    )
    session.flush()

    assembly = EventForecastEngine()._collect_event_samples(session, DECISION_TS)

    assert assembly.censored == 0
    assert assembly.denominated_negatives == 1
    assert len(assembly.samples) == 1
    sample = assembly.samples[0]
    assert sample.denominated_negative is True
    assert sample.occurred == 0
    assert sample.observed_span_hours == 72.0
    assert sample.negative_tier_hours == 72.0
    # Denominated at its tier, and at no longer horizon.
    assert sample.occurred_at(72.0, 1008.0) == 0
    assert sample.occurred_at(168.0, 1008.0) is None
    assert sample.resolution_hours(1008.0) == 72.0


def test_2h_observed_point_does_not_mint_a_negative(session) -> None:
    asset = _asset(session, "TB02")
    _features(session, asset, T0, signal=0.5)
    _censored(session, asset, T0, cause="censored_cap_not_reached", span_hours=2.0)
    session.flush()

    assembly = EventForecastEngine()._collect_event_samples(session, DECISION_TS)

    assert assembly.samples == []
    assert assembly.denominated_negatives == 0
    assert assembly.censored == 1
    assert assembly.censored_by_cause == {"censored_cap_not_reached": 1}


def test_thin_and_unconfirmed_points_never_mint(session) -> None:
    thin = _asset(session, "TBTHIN")
    _features(session, thin, T0, signal=0.5)
    _censored(session, thin, T0, cause="censored_thin_evidence", span_hours=500.0)
    unconfirmed = _asset(session, "TBUNC")
    _features(session, unconfirmed, T0, signal=0.5)
    _censored(session, unconfirmed, T0, cause="censored_unconfirmed_peak", span_hours=500.0)
    session.flush()

    assembly = EventForecastEngine()._collect_event_samples(session, DECISION_TS)

    assert assembly.samples == []
    assert assembly.censored == 2


def test_cap_not_reached_fallback_span_from_label_observed_at(session) -> None:
    # Pre-Track-B live rows carry no span row; cap_not_reached certifies
    # prints reached the generation hour (the censored row's
    # observed_at), so that span is derivable honestly. 72h here.
    asset = _asset(session, "TBFALL")
    _features(session, asset, T0, signal=0.5)
    _censored(
        session,
        asset,
        T0,
        cause="censored_cap_not_reached",
        span_hours=None,
        observed_at=T0 + timedelta(hours=72),
    )
    session.flush()

    assembly = EventForecastEngine()._collect_event_samples(session, DECISION_TS)

    assert assembly.denominated_negatives == 1
    assert assembly.samples[0].negative_tier_hours == 72.0


def test_history_ended_without_span_row_does_not_mint(session) -> None:
    # history_ended means prints stopped at an unknown time; without a
    # span row there is no honest span to denominate at.
    asset = _asset(session, "TBHIST")
    _features(session, asset, T0, signal=0.5)
    _censored(
        session,
        asset,
        T0,
        cause="censored_history_ended",
        span_hours=None,
        observed_at=T0 + timedelta(hours=500),
    )
    session.flush()

    assembly = EventForecastEngine()._collect_event_samples(session, DECISION_TS)

    assert assembly.samples == []
    assert assembly.censored == 1


def test_forecaster_trains_on_positives_plus_denominated_negatives(session) -> None:
    # 40 single-asset points: 20 completed events (peak at 12h, inside
    # every tier) and 20 censored points observed 72h with no event.
    # No completed no-events at all — the live-data shape that used to
    # return single_class_event_target.
    for index in range(40):
        asset = _asset(session, f"T{index:02d}")
        ts = T0 + timedelta(hours=index)
        if index % 2 == 0:
            _features(session, asset, ts, signal=3.0)
            _completed_event(
                session,
                asset,
                ts,
                hours_to_peak=12.0,
                drawdown=-0.85 if index % 5 == 0 else -0.15,
            )
        else:
            _features(session, asset, ts, signal=0.1)
            _censored(
                session,
                asset,
                ts,
                cause="censored_cap_not_reached",
                span_hours=72.0,
            )
    session.flush()

    result = EventForecastEngine().run(session, decision_ts=DECISION_TS)

    assert result["status"] == "ok"
    assert result.get("reason") != "single_class_event_target"
    assert result["training_horizon_hours"] == 72.0
    assert result["training_denominated_negatives"] == 20
    assert result["events"] == 20
    assert result["forecasts"] > 0
    rows = session.scalars(
        select(models.Forecast).where(models.Forecast.model_version == EVENT_VERSION)
    ).all()
    assert rows
    for row in rows:
        assert row.p_event is not None
        # Denomination is the 72h training horizon, never the cap.
        assert row.event_cap_hours == 72.0
        assert row.details["training_horizon_hours"] == 72.0
        assert row.details["cap_hours"] == 1008
    # (e) v1 untouched: no v1-version rows were written by this run.
    v1_rows = session.scalars(
        select(models.Forecast).where(models.Forecast.model_version == "gbm-hist-v1")
    ).all()
    assert v1_rows == []


def test_positives_unchanged_and_redenominate_by_peak_time(session) -> None:
    asset = _asset(session, "TBPOS")
    _features(session, asset, T0, signal=3.0)
    _completed_event(session, asset, T0, hours_to_peak=12.0)
    session.flush()

    assembly = EventForecastEngine()._collect_event_samples(session, DECISION_TS)
    assert len(assembly.samples) == 1
    sample = assembly.samples[0]
    # (d) the completed positive enters the pool exactly as labelled.
    assert sample.occurred == 1
    assert sample.denominated_negative is False
    assert sample.hours_to_peak == 12.0
    assert sample.peak_gain_pct == 0.6
    # Re-denomination at shorter horizons is by its own peak time:
    # an event peaking at 12h is a positive at 24h, and a slow event
    # (peak 500h) is a true negative at 72h and a positive at the cap.
    assert sample.occurred_at(24.0, 1008.0) == 1
    slow = _asset(session, "TBSLOW")
    _features(session, slow, T0, signal=3.0)
    _completed_event(session, slow, T0, hours_to_peak=500.0)
    session.flush()
    assembly = EventForecastEngine()._collect_event_samples(session, DECISION_TS)
    slow_sample = next(s for s in assembly.samples if s.asset_id == slow.id)
    assert slow_sample.occurred_at(72.0, 1008.0) == 0
    assert slow_sample.occurred_at(1008.0, 1008.0) == 1
