"""Event-based forecaster (forecast/event_engine.py) tests.

Synthetic label/feature seeding only: event labels are written directly
in the settled contract shape (source ``event-labels:{version}``), so
these tests pin the forecaster's side of the contract — sample assembly
(censored points excluded), forecast row schema, and the
insufficient-data gate — independent of the label generator.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from forecast.event_engine import EventForecastEngine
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


def _label(
    session,
    asset: models.Asset,
    ts: datetime,
    label_type: str,
    label_value: str,
) -> None:
    session.add(
        models.Label(
            asset_id=asset.id,
            ts=ts,
            observed_at=ts,
            label_type=label_type,
            label_value=label_value,
            label_source=f"event-labels:{EVENT_VERSION}",
        )
    )


def _completed_point(
    session,
    asset: models.Asset,
    ts: datetime,
    *,
    occurred: bool,
    hours_to_peak: float = 12.0,
    peak_gain_pct: float = 0.6,
    forward_max_drawdown_pct: float = -0.2,
) -> None:
    _label(session, asset, ts, "event_occurred", "1" if occurred else "0")
    if occurred:
        _label(session, asset, ts, "event_hours_to_peak", f"{hours_to_peak:.6f}")
        _label(session, asset, ts, "event_peak_gain_pct", f"{peak_gain_pct:.6f}")
        _label(
            session, asset, ts, "event_hours_to_trough", f"{hours_to_peak + 6.0:.6f}"
        )
    _label(
        session,
        asset,
        ts,
        "event_forward_max_drawdown_pct",
        f"{forward_max_drawdown_pct:.6f}",
    )
    _label(session, asset, ts, "event_complete", "1")


def _censored_point(session, asset: models.Asset, ts: datetime) -> None:
    _label(session, asset, ts, "event_censored", "1")


def test_sample_assembly_excludes_censored_points(session) -> None:
    engine = EventForecastEngine()
    asset_a = _asset(session, "EVA")
    asset_b = _asset(session, "EVB")
    for hour in range(4):
        ts = T0 + timedelta(hours=hour)
        _features(session, asset_a, ts, signal=1.0)
        _completed_point(session, asset_a, ts, occurred=hour % 2 == 0)
    for hour in range(3):
        ts = T0 + timedelta(hours=hour)
        _features(session, asset_b, ts, signal=0.5)
        _censored_point(session, asset_b, ts)
    session.flush()

    assembly = engine._collect_event_samples(session, DECISION_TS)
    samples = assembly.samples

    assert assembly.censored == 3
    assert assembly.censored_by_cause == {"cause_unrecorded": 3}
    assert assembly.resolved_missing_labels == 0
    assert assembly.completed_missing_features == 0
    assert len(samples) == 4
    assert all(sample.asset_id == asset_a.id for sample in samples)
    assert sum(sample.occurred for sample in samples) == 2
    event_sample = next(sample for sample in samples if sample.occurred == 1)
    assert event_sample.hours_to_peak == 12.0
    assert event_sample.peak_gain_pct == 0.6


def test_sample_assembly_census_counts_every_exclusion(session) -> None:
    """S10 census discipline, harvested into the event engine: every
    bookkept point is accounted for exactly once — samples, censored by
    cause, resolved-but-missing-labels, completed-but-missing-features.
    """
    engine = EventForecastEngine()
    ts = T0

    sampled = _asset(session, "CEN1")
    _features(session, sampled, ts, signal=1.0)
    _completed_point(session, sampled, ts, occurred=True)

    caused = _asset(session, "CEN2")
    _censored_point(session, caused, ts)
    _label(session, caused, ts, "event_censoring_cause", "censored_cap_not_reached")

    uncaused = _asset(session, "CEN3")
    _censored_point(session, uncaused, ts)

    missing_labels = _asset(session, "CEN4")
    _features(session, missing_labels, ts, signal=0.5)
    _label(session, missing_labels, ts, "event_forward_max_drawdown_pct", "-0.200000")
    _label(session, missing_labels, ts, "event_complete", "1")

    missing_features = _asset(session, "CEN5")
    _completed_point(session, missing_features, ts, occurred=False)
    session.flush()

    assembly = engine._collect_event_samples(session, DECISION_TS)

    assert len(assembly.samples) == 1
    assert assembly.censored == 2
    assert assembly.censored_by_cause == {
        "cause_unrecorded": 1,
        "censored_cap_not_reached": 1,
    }
    assert assembly.resolved_missing_labels == 1
    assert assembly.completed_missing_features == 1
    accounted = (
        len(assembly.samples)
        + assembly.censored
        + assembly.resolved_missing_labels
        + assembly.completed_missing_features
    )
    assert accounted == 5

    result = engine.run(session, decision_ts=DECISION_TS)
    assert result["status"] == "insufficient_data"
    assert result["censored"] == 2
    assert result["censored_by_cause"] == {
        "cause_unrecorded": 1,
        "censored_cap_not_reached": 1,
    }
    assert result["resolved_missing_labels"] == 1
    assert result["completed_missing_features"] == 1


def test_event_forecast_rows_schema(session) -> None:
    # 40 single-point assets, hourly spacing, alternating outcomes: the
    # chronological 70/30 split puts distinct assets in train/test, so
    # the per-sample purge keeps the whole test set.
    for index in range(40):
        asset = _asset(session, f"E{index:02d}")
        ts = T0 + timedelta(hours=index)
        occurred = index % 2 == 0
        _features(session, asset, ts, signal=3.0 if occurred else 0.1)
        _completed_point(
            session,
            asset,
            ts,
            occurred=occurred,
            hours_to_peak=6.0 + index,
            peak_gain_pct=0.3 + 0.02 * index,
            forward_max_drawdown_pct=-0.85 if index % 5 == 0 else -0.15,
        )
    session.flush()

    result = EventForecastEngine().run(session, decision_ts=DECISION_TS)

    assert result["status"] == "ok"
    assert result["samples"] == 40
    assert result["events"] == 20
    assert result["forecasts"] > 0
    rows = session.scalars(
        select(models.Forecast).where(models.Forecast.model_version == EVENT_VERSION)
    ).all()
    assert rows
    for row in rows:
        assert row.p_event is not None
        assert 0.0 <= row.p_event <= 1.0
        # Legacy NOT-NULL columns carry the documented v2 semantics.
        assert row.p_ignition_24h == row.p_event
        assert row.p_collapse_24h is not None
        assert row.expected_hours_to_peak is not None
        assert row.expected_hours_to_peak >= 0.0
        assert row.expected_peak_gain_pct is not None
        assert row.details["event_based"] is True
        assert row.details["cap_hours"] == 1008
        assert row.details["p_event"] == row.p_event
        assert "expected_peak_gain_pct" in row.details
        assert "research_priority" in row.details
        assert "source_features_ts" in row.details
    metrics = {
        result_row.metric_name
        for result_row in session.scalars(select(models.BacktestResult)).all()
    }
    assert "event.precision_at_10" in metrics
    assert "event.hours_to_peak_mae_hours" in metrics
    assert "event.peak_gain_mae" in metrics
    run_versions = {
        run.model_version for run in session.scalars(select(models.BacktestRun)).all()
    }
    assert EVENT_VERSION in run_versions
    health = session.scalars(
        select(models.SystemHealth).where(
            models.SystemHealth.component == "forecast_event"
        )
    ).all()
    assert health and health[-1].state == "ok"


def test_insufficient_data_gate_writes_no_forecasts(session) -> None:
    asset = _asset(session, "FEW")
    for hour in range(5):
        ts = T0 + timedelta(hours=hour)
        _features(session, asset, ts, signal=1.0)
        _completed_point(session, asset, ts, occurred=hour % 2 == 0)
    session.flush()

    result = EventForecastEngine().run(session, decision_ts=DECISION_TS)

    assert result["status"] == "insufficient_data"
    assert result["samples"] == 5
    assert result["forecasts"] == 0
    rows = session.scalars(
        select(models.Forecast).where(models.Forecast.model_version == EVENT_VERSION)
    ).all()
    assert rows == []
    health = session.scalars(
        select(models.SystemHealth).where(
            models.SystemHealth.component == "forecast_event"
        )
    ).all()
    assert health and health[-1].state == "yellow"
