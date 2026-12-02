"""Event-form research_priority wiring (integration, 2026-12-02).

The delegation in ``compute_scores`` (design doc 2026-12-02 §3) fires
only when the feature dict carries ``p_event`` AND
``expected_peak_gain_pct`` — the S13 wiring contract. This suite proves
the keys actually flow: the factory publishes them from the latest
usable forecast row when, and only when, that row is event-denominated
(v2), so an asset with a v2 forecast is ranked by the event form
(real predicted peak gain, log-scale lead over the cap) while every
other asset's v1 priority is byte-identical to before.

It also pins the two guards that keep the wiring honest: the keys are
forecast OUTPUTS and stay out of the forecast training matrix
(``FORECAST_FEATURE_NAMES``), and a red forecast calibration masks
them along with the collapse features, so an uncalibrated forecast
cannot drive the delegation.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy.orm import Session

from common.forecast_denomination import view_forecast
from features.factory import FeatureFactory
from forecast.engine import FORECAST_FEATURE_NAMES
from scoring.formulas import compute_scores, research_priority_event
from storage import models
from storage.repository import upsert_asset
from tests.conftest import seed_reference

T0 = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)

EVENT_KEYS = ("p_event", "expected_peak_gain_pct", "expected_hours_to_peak")


def _seed_forecast(
    session: Session,
    *,
    symbol: str,
    model_version: str,
    p_event: float | None = None,
    expected_peak_gain_pct: float | None = None,
    expected_hours_to_peak: float | None = None,
) -> models.Asset:
    chain, _source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address=f"Addr{symbol}11111111111111111111111111111111111",
        symbol=symbol,
        name=symbol,
        first_seen_at=T0,
    )
    row = models.Forecast(
        asset_id=asset.id,
        decision_ts=T0,
        observed_at=T0,
        p_ignition_24h=0.30,
        p_collapse_24h=0.50,
        p_event=p_event,
        expected_peak_gain_pct=expected_peak_gain_pct,
        expected_hours_to_peak=expected_hours_to_peak,
        expected_hours_to_collapse=16.0,
        calibration_bucket="60-70%",
        calibrated=False,
        details={},
        model_version=model_version,
    )
    session.add(row)
    session.flush()
    return asset


def _seed_event_asset(session: Session) -> models.Asset:
    return _seed_forecast(
        session,
        symbol="EVT",
        model_version="gbm-hist-v2-event",
        p_event=0.42,
        expected_peak_gain_pct=0.80,
        expected_hours_to_peak=30.0,
    )


def _seed_v1_asset(session: Session) -> models.Asset:
    # A v1 row DOES carry a stored expected_hours_to_peak (a 24h
    # phase-mean, 8.0) — the wiring must not surface it under the
    # event key names.
    return _seed_forecast(
        session,
        symbol="LEG",
        model_version="gbm-hist-v1",
        expected_hours_to_peak=8.0,
    )


# ----------------------------------------------------------------------
# Denomination view: the gain is readable
# ----------------------------------------------------------------------


def test_view_carries_expected_peak_gain_pct() -> None:
    row = SimpleNamespace(
        model_version="gbm-hist-v2-event",
        p_event=0.42,
        p_ignition_24h=0.42,
        p_collapse_24h=0.50,
        expected_peak_gain_pct=0.80,
        expected_hours_to_peak=30.0,
        expected_hours_to_collapse=None,
        details={},
    )
    view = view_forecast(row)
    assert view is not None
    assert view.is_event
    assert view.expected_peak_gain_pct == pytest.approx(0.80)


def test_view_expected_peak_gain_pct_details_fallback_and_legacy_none() -> None:
    row = SimpleNamespace(
        model_version="gbm-hist-v2-event",
        p_event=0.42,
        p_ignition_24h=0.42,
        p_collapse_24h=0.50,
        expected_hours_to_peak=30.0,
        expected_hours_to_collapse=None,
        details={"expected_peak_gain_pct": 0.65},
    )
    view = view_forecast(row)
    assert view is not None
    assert view.expected_peak_gain_pct == pytest.approx(0.65)

    legacy = SimpleNamespace(
        model_version="gbm-hist-v1",
        p_ignition_24h=0.30,
        p_collapse_24h=0.50,
        expected_hours_to_peak=8.0,
        expected_hours_to_collapse=16.0,
        details={},
    )
    legacy_view = view_forecast(legacy)
    assert legacy_view is not None
    assert legacy_view.expected_peak_gain_pct is None


# ----------------------------------------------------------------------
# Factory: the keys are published for event rows only
# ----------------------------------------------------------------------


def test_factory_event_inputs_from_v2_row(session: Session) -> None:
    asset = _seed_event_asset(session)
    p_event, gain, hours = FeatureFactory()._forecast_event_inputs(
        session, asset.id, T0 + timedelta(hours=1)
    )
    assert p_event == pytest.approx(0.42)
    assert gain == pytest.approx(0.80)
    assert hours == pytest.approx(30.0)


def test_factory_event_inputs_none_for_v1_row(session: Session) -> None:
    asset = _seed_v1_asset(session)
    assert FeatureFactory()._forecast_event_inputs(session, asset.id, T0 + timedelta(hours=1)) == (
        None,
        None,
        None,
    )


def test_build_publishes_event_keys_only_for_event_rows(session: Session) -> None:
    event_asset = _seed_event_asset(session)
    v1_asset = _seed_v1_asset(session)
    factory = FeatureFactory()
    at = T0 + timedelta(hours=1)

    event_values = {v.name: v for v in factory.build_for_asset(session, event_asset, at)}
    for key, expected in (
        ("p_event", 0.42),
        ("expected_peak_gain_pct", 0.80),
        ("expected_hours_to_peak", 30.0),
    ):
        assert not event_values[key].missing
        assert event_values[key].value == pytest.approx(expected)

    v1_values = {v.name: v for v in factory.build_for_asset(session, v1_asset, at)}
    for key in EVENT_KEYS:
        assert v1_values[key].missing, f"{key} must stay unpublished for v1 rows"


# ----------------------------------------------------------------------
# Scoring: the delegation actually fires on factory output
# ----------------------------------------------------------------------


def test_compute_scores_delegates_on_factory_event_keys(session: Session) -> None:
    asset = _seed_event_asset(session)
    values = FeatureFactory().build_for_asset(session, asset, T0 + timedelta(hours=1))
    raw = {v.name: v.value for v in values if not v.missing}
    missing = [v.name for v in values if v.missing]
    assert raw["p_event"] == pytest.approx(0.42)
    assert raw["expected_peak_gain_pct"] == pytest.approx(0.80)

    result = compute_scores(raw, missing)
    assert result.research_priority == pytest.approx(research_priority_event(0.42, 0.80, 30.0))

    # Without the event keys the same dict takes the v1 path and lands
    # on a different number — the delegation, not the inputs, moved it.
    stripped = {k: v for k, v in raw.items() if k not in EVENT_KEYS}
    v1_result = compute_scores(stripped, missing + list(EVENT_KEYS))
    assert v1_result.research_priority != pytest.approx(result.research_priority)


# ----------------------------------------------------------------------
# Guards: training-matrix exclusion + calibration mask
# ----------------------------------------------------------------------


def test_event_keys_excluded_from_forecast_training_matrix() -> None:
    for key in EVENT_KEYS:
        assert key not in FORECAST_FEATURE_NAMES


def test_mask_unreliable_forecast_pops_event_keys(session: Session) -> None:
    from risk_engine.rules import mask_unreliable_forecast

    session.add(
        models.SystemHealth(component="forecast_calibration", state="red", message="biased", ts=T0)
    )
    session.flush()
    features = {
        "p_event": 0.42,
        "expected_peak_gain_pct": 0.80,
        "expected_hours_to_peak": 30.0,
        "momentum": 1.0,
    }
    masked, was_masked = mask_unreliable_forecast(session, features)
    assert was_masked is True
    for key in EVENT_KEYS:
        assert key not in masked
    assert masked["momentum"] == 1.0
