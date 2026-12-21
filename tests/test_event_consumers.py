"""S19 — downstream consumers read event-denominated forecasts correctly.

The forecasts table mixes legacy v1 rows (``gbm-hist-v1``: probabilities
and expected hours denominated over a fixed 24h window; 48,627 such rows
live in the production DB) with event-based v2 rows (probabilities over
the event span, ``p_event``, expected hours up to the 1008h cap). Every
consumer subsystem — features, scoring, risk, LLM, ops, API, UI — must
read each row in its own denomination: never crash on a v1 row, never
present a v2 row's numbers as 24h quantities.

One consumer per subsystem is exercised here against both a v2 row and
a v1 row. The v2 row is simulated at the pre-S11 schema by setting the
``p_event`` attribute on the ORM instance (same-session identity map),
which is exactly the surface ``common.forecast_denomination`` reads.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from common.enums import RiskBand
from common.forecast_denomination import (
    collapse_feature_value,
    denomination_of,
    view_forecast,
)
from features.definitions import FEATURE_LABELS, FEATURE_NAMES
from features.factory import FeatureFactory
from storage import models
from storage.repository import upsert_asset
from tests.conftest import seed_reference

T0 = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)


# ----------------------------------------------------------------------
# The denomination contract itself
# ----------------------------------------------------------------------


def _v1_namespace(**overrides: Any) -> SimpleNamespace:
    row = SimpleNamespace(
        model_version="gbm-hist-v1",
        p_ignition_24h=0.30,
        p_collapse_24h=0.60,
        expected_hours_to_peak=8.0,
        expected_hours_to_collapse=16.0,
        details={},
    )
    for key, value in overrides.items():
        setattr(row, key, value)
    return row


def _v2_namespace(**overrides: Any) -> SimpleNamespace:
    row = SimpleNamespace(
        model_version="gbm-hist-v2-event",
        p_event=0.42,
        # The legacy NOT NULL columns still hold values on a v2 row; the
        # contract is that consumers take ignition from p_event and read
        # every quantity under the row's event denomination.
        p_ignition_24h=0.0,
        p_collapse_24h=0.70,
        expected_hours_to_peak=300.0,
        expected_hours_to_collapse=500.0,
        details={},
    )
    for key, value in overrides.items():
        setattr(row, key, value)
    return row


def test_view_legacy_v1_row_is_24h_denominated() -> None:
    view = view_forecast(_v1_namespace())
    assert view is not None
    assert view.denomination == "24h"
    assert view.p_event is None
    assert view.p_ignition == pytest.approx(0.30)
    assert view.p_collapse == pytest.approx(0.60)
    assert view.expected_hours_to_peak == pytest.approx(8.0)
    assert view.collapse_within_phrase == "within 24h"
    assert view.hours_basis_label == "24h window"


def test_view_event_v2_row_is_event_denominated() -> None:
    view = view_forecast(_v2_namespace())
    assert view is not None
    assert view.denomination == "event"
    assert view.p_event == pytest.approx(0.42)
    # Ignition comes from p_event, NOT from the legacy column.
    assert view.p_ignition == pytest.approx(0.42)
    assert view.p_collapse == pytest.approx(0.70)
    # 300h to peak is a valid event-span value, beyond any 24h window.
    assert view.expected_hours_to_peak == pytest.approx(300.0)
    assert view.collapse_within_phrase == "over the event horizon"
    assert "event span" in view.hours_basis_label


def test_view_event_denomination_from_p_event_attribute_alone() -> None:
    # No "event" marker in the version string: the resolvable p_event
    # attribute by itself denominates the row.
    row = _v2_namespace()
    row.model_version = "gbm-hist-v2"
    assert denomination_of(row) == "event"
    view = view_forecast(row)
    assert view is not None
    assert view.p_event == pytest.approx(0.42)


def test_view_v2_row_with_details_carried_p_event() -> None:
    row = _v2_namespace()
    del row.p_event
    row.details = {"p_event": 0.42}
    assert denomination_of(row) == "event"
    view = view_forecast(row)
    assert view is not None
    assert view.p_event == pytest.approx(0.42)


def test_collapse_feature_value_prefers_event_then_24h() -> None:
    assert collapse_feature_value({"collapse_probability_event": 0.7}) == (0.7, "event")
    assert collapse_feature_value({"collapse_probability_24h": 0.6}) == (0.6, "24h")
    assert collapse_feature_value(
        {"collapse_probability_event": 0.7, "collapse_probability_24h": 0.6}
    ) == (0.7, "event")
    # A None event value counts as absent and falls back to the 24h key.
    assert collapse_feature_value(
        {"collapse_probability_event": None, "collapse_probability_24h": 0.6}
    ) == (0.6, "24h")
    assert collapse_feature_value({}) == (None, None)


# ----------------------------------------------------------------------
# Features subsystem: FeatureFactory._forecast_probability + registry
# ----------------------------------------------------------------------


def _seed_forecast(
    session: Session,
    *,
    symbol: str,
    model_version: str,
    p_collapse: float,
    p_event: float | None = None,
) -> tuple[models.Asset, models.Forecast]:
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
        p_collapse_24h=p_collapse,
        expected_hours_to_peak=8.0,
        expected_hours_to_collapse=16.0,
        calibration_bucket="60-70%",
        calibrated=False,
        details={},
        model_version=model_version,
    )
    session.add(row)
    session.flush()
    if p_event is not None:
        # Pre-S11 simulation of the event schema: the attribute the
        # denomination contract reads, on the identity-mapped instance.
        # Callers must keep the returned row referenced: the identity
        # map holds instances weakly, so an unreferenced row is
        # re-instantiated from the DB without the simulated attribute.
        row.p_event = p_event  # type: ignore[attr-defined]
    return asset, row


def test_factory_reads_v1_forecast_as_24h(session: Session) -> None:
    asset, _row = _seed_forecast(
        session, symbol="V1C", model_version="gbm-hist-v1", p_collapse=0.60
    )
    value, denomination = FeatureFactory()._forecast_probability(
        session, asset.id, T0 + timedelta(hours=1)
    )
    assert value == pytest.approx(0.60)
    assert denomination == "24h"


def test_factory_reads_v2_forecast_as_event(session: Session) -> None:
    asset, _row = _seed_forecast(
        session, symbol="V2C", model_version="gbm-hist-v2-event", p_collapse=0.70, p_event=0.42
    )
    value, denomination = FeatureFactory()._forecast_probability(
        session, asset.id, T0 + timedelta(hours=1)
    )
    assert value == pytest.approx(0.70)
    assert denomination == "event"


def test_feature_registry_carries_event_feature() -> None:
    assert "collapse_probability_event" in FEATURE_NAMES
    assert FEATURE_LABELS["collapse_probability_event"] == (
        "Modeled event-horizon collapse probability"
    )
    # The legacy feature stays: v1-sourced rows still publish under it.
    assert "collapse_probability_24h" in FEATURE_NAMES


# ----------------------------------------------------------------------
# Scoring subsystem: compute_scores band floor + exit_risk + drivers
# ----------------------------------------------------------------------


def _full_features(**overrides: float) -> dict[str, float]:
    features: dict[str, float] = {
        "five_min_return": 2.0,
        "one_hour_return": 5.0,
        "volume_acceleration": 1.5,
        "liquidity_depth": 250_000.0,
        "liquidity_change": 10.0,
        "buy_sell_ratio": 1.2,
        "unique_buyers_estimate": 400.0,
        "pair_age_minutes": 5_000.0,
        "holder_count": 3_000.0,
        "holder_growth": 2.0,
        "top_holder_concentration": 0.15,
        "spread_estimate": 2.0,
        "volatility": 12.0,
        "venue_agreement": 95.0,
        "drawdown_from_24h_peak": 0.05,
        "mention_velocity": 20.0,
        "website_presence": 1.0,
        "github_presence_public": 1.0,
        "suspicious_contract_flags": 0.0,
        "deployer_history_available": 1.0,
        "narrative_acceleration": 2.0,
        "ignition_signal": 0.0,
        "liquidity_withdrawal_signal": 0.0,
        "lp_removal_signal": 0.0,
        "recidivism_score": 0.0,
        "prelaunch_priority": 0.0,
        "catalyst_proximity_hours": 72.0,
        "narrative_cluster_growth_7d": 1.0,
        "shill_channel_diversity": 5.0,
        "prelaunch_narrative_velocity": 0.0,
        "kol_velocity": 3.0,
        "github_star_velocity": 1.0,
        "hf_download_velocity": 10.0,
        "rpc_pool_health": 1.0,
        "collapse_probability_24h": 0.02,
        "lifecycle_phase": 1.0,
        "solana_mint_authority_active": 0.0,
        "solana_freeze_authority_active": 0.0,
        "solana_supply": 1_000_000.0,
        "solana_decimals": 6.0,
        "solana_transfer_fee_enabled": 0.0,
        "solana_permanent_delegate_enabled": 0.0,
        "solana_non_transferable_enabled": 0.0,
        "solana_default_account_frozen": 0.0,
        "solana_lp_unlocked": 0.0,
    }
    features.update(overrides)
    return features


def _event_features(probability: float) -> dict[str, float]:
    features = _full_features()
    del features["collapse_probability_24h"]
    features["collapse_probability_event"] = probability
    return features


def test_compute_scores_event_feature_floors_band() -> None:
    from scoring.formulas import compute_scores

    result = compute_scores(_event_features(0.60), [])
    assert result.risk_band is RiskBand.RED
    assert any("floored" in reason and "event horizon" in reason for reason in result.risk_reasons)
    # The exit-risk component is reported under its true denomination.
    assert result.drivers["collapse_probability_event"] == pytest.approx(60.0)
    assert "collapse_probability_24h" not in result.drivers


def test_compute_scores_24h_feature_behaves_as_before() -> None:
    from scoring.formulas import compute_scores

    result = compute_scores(_full_features(collapse_probability_24h=0.60), [])
    assert result.risk_band is RiskBand.RED
    assert any("floored" in reason for reason in result.risk_reasons)
    assert result.drivers["collapse_probability_24h"] == pytest.approx(60.0)
    assert "collapse_probability_event" not in result.drivers


def test_compute_scores_event_and_24h_inputs_agree() -> None:
    from scoring.formulas import compute_scores

    legacy = compute_scores(_full_features(collapse_probability_24h=0.60), [])
    event = compute_scores(_event_features(0.60), [])
    assert event.exit_risk == legacy.exit_risk
    assert event.risk == legacy.risk


# ----------------------------------------------------------------------
# Risk subsystem: assess_risk reason text + calibration masking
# ----------------------------------------------------------------------


def test_assess_risk_event_reason_names_event_horizon() -> None:
    from risk_engine.rules import assess_risk

    result = assess_risk(
        {"collapse_probability_event": 0.9, "liquidity_depth": 250_000.0},
    )
    assert any("collapse probability over the event horizon" in r for r in result.reasons)
    assert not any("collapse probability within 24h" in r for r in result.reasons)
    assert "collapse_probability_event" not in result.missing_features


def test_assess_risk_24h_reason_names_24h() -> None:
    from risk_engine.rules import assess_risk

    result = assess_risk(
        {"collapse_probability_24h": 0.9, "liquidity_depth": 250_000.0},
    )
    assert any("collapse probability within 24h" in r for r in result.reasons)


def test_mask_unreliable_forecast_pops_both_denominations(session: Session) -> None:
    from risk_engine.rules import mask_unreliable_forecast

    session.add(
        models.SystemHealth(component="forecast_calibration", state="red", message="biased", ts=T0)
    )
    session.flush()
    features = {
        "collapse_probability_24h": 0.5,
        "collapse_probability_event": 0.6,
        "momentum": 1.0,
    }
    masked, was_masked = mask_unreliable_forecast(session, features)
    assert was_masked is True
    assert "collapse_probability_24h" not in masked
    assert "collapse_probability_event" not in masked
    assert masked["momentum"] == 1.0


def test_mask_unreliable_forecast_keeps_features_when_calibration_ok(
    session: Session,
) -> None:
    from risk_engine.rules import mask_unreliable_forecast

    features = {"collapse_probability_event": 0.6}
    masked, was_masked = mask_unreliable_forecast(session, features)
    assert was_masked is False
    assert masked == features


# ----------------------------------------------------------------------
# LLM subsystem: prompt labels carry the denomination
# ----------------------------------------------------------------------


def _capturing_engine(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict[str, str]]:
    from llm.engine import LLMPredictionEngine

    engine = LLMPredictionEngine()
    captured: dict[str, str] = {}

    def fake_call(prompt: str, max_tokens: int = 0) -> str:
        captured["prompt"] = prompt
        return (
            '{"narrative": "A sufficiently long narrative sentence.", '
            '"risk_assessment": "A sufficiently long risk sentence."}'
        )

    monkeypatch.setattr(engine, "_call_provider", fake_call)
    return engine, captured


def test_llm_narrative_labels_event_collapse(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, captured = _capturing_engine(monkeypatch)
    narrative, _risk = engine.narrative_and_risk("TEST", {"collapse_probability_event": 0.5})
    assert "Collapse probability (event horizon): 0.5000" in captured["prompt"]
    assert narrative


def test_llm_narrative_labels_24h_collapse(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, captured = _capturing_engine(monkeypatch)
    engine.narrative_and_risk("TEST", {"collapse_probability_24h": 0.5})
    assert "Collapse probability (24h): 0.5000" in captured["prompt"]


def test_llm_build_prompt_labels_event_collapse(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _captured = _capturing_engine(monkeypatch)
    prompt = engine._build_prompt("TEST", {"collapse_probability_event": 0.5}, 10.0, 20.0, 30.0)
    assert "Collapse probability (event horizon): 0.5000" in prompt


# ----------------------------------------------------------------------
# Ops subsystem: score-drift probe masking + ML read
# ----------------------------------------------------------------------


def test_engine_score_masked_drops_event_feature(session: Session) -> None:
    from ops.score_drift import engine_score

    features = {"collapse_probability_event": 0.9}
    masked = engine_score(session, features, [], masked=True)
    absent = engine_score(session, {}, [], masked=True)
    # Masking the event feature reproduces the no-forecast score exactly.
    assert masked.risk == absent.risk
    assert masked.hype == absent.hype
    unmasked = engine_score(session, features, [], masked=False)
    # Unmasked, the ML blend actually consumes the event probability.
    assert (unmasked.risk, unmasked.hype) != (masked.risk, masked.hype)


def test_forecast_masked_detects_red_calibration(session: Session) -> None:
    from common.time import utc_now
    from ops.score_drift import forecast_masked

    assert forecast_masked(session) is False
    session.add(
        models.SystemHealth(
            component="forecast_calibration", state="red", message="biased", ts=utc_now()
        )
    )
    session.flush()
    assert forecast_masked(session) is True


# ----------------------------------------------------------------------
# API subsystem: ForecastRow serialization carries the denomination
# ----------------------------------------------------------------------


def test_api_forecast_row_v1_is_24h(session: Session) -> None:
    from api.main import _forecast_row

    asset, _row = _seed_forecast(
        session, symbol="APV1", model_version="gbm-hist-v1", p_collapse=0.60
    )
    forecast = session.scalars(
        select(models.Forecast).where(models.Forecast.asset_id == asset.id)
    ).one()
    out = _forecast_row(session, forecast)
    assert out.denomination == "24h"
    assert out.p_event is None
    assert out.p_ignition_24h == pytest.approx(0.30)
    assert out.p_collapse_24h == pytest.approx(0.60)


def test_api_forecast_row_v2_is_event(session: Session) -> None:
    from api.main import _forecast_row

    asset, _row = _seed_forecast(
        session, symbol="APV2", model_version="gbm-hist-v2-event", p_collapse=0.70, p_event=0.42
    )
    forecast = session.scalars(
        select(models.Forecast).where(models.Forecast.asset_id == asset.id)
    ).one()
    out = _forecast_row(session, forecast)
    assert out.denomination == "event"
    assert out.p_event == pytest.approx(0.42)
    assert out.model_version == "gbm-hist-v2-event"


# ----------------------------------------------------------------------
# UI subsystem: caption + option labels carry the denomination
# ----------------------------------------------------------------------


def test_ui_caption_24h_only() -> None:
    from ui.app import _forecasts_caption

    caption = _forecasts_caption([{"denomination": "24h"}, {"denomination": "24h"}])
    assert "24h" in caption
    assert "event" not in caption


def test_ui_caption_event_only() -> None:
    from ui.app import _forecasts_caption

    caption = _forecasts_caption([{"denomination": "event"}])
    assert "event-horizon" in caption


def test_ui_caption_mixed() -> None:
    from ui.app import _forecasts_caption

    caption = _forecasts_caption([{"denomination": "event"}, {"denomination": "24h"}])
    assert "mixed denominations" in caption


def test_ui_caption_legacy_payload_without_denomination() -> None:
    from ui.app import _forecast_denominations, _forecasts_caption

    # Payloads from before the API carried the field read as legacy 24h.
    assert _forecast_denominations([{"symbol": "OLD"}]) == {"24h"}
    assert "24h" in _forecasts_caption([{"symbol": "OLD"}])


def test_ui_option_label_carries_denomination() -> None:
    from ui.app import _forecast_option_label

    base_row = {"symbol": "ABC", "chain": "solana", "p_collapse_24h": 0.5, "id": 7}
    event_label = _forecast_option_label({**base_row, "denomination": "event"})
    assert event_label == "ABC | solana | collapse=50.0% (event) | id=7"
    legacy_label = _forecast_option_label({**base_row, "denomination": "24h"})
    assert legacy_label == "ABC | solana | collapse=50.0% (24h) | id=7"
