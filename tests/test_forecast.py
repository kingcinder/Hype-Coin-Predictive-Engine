from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression
from sqlalchemy import func, select

from common.config import Settings
from forecast.engine import (
    CALIBRATION_GAP_HEALTH_COMPONENT,
    FORECAST_FEATURE_NAMES,
    ForecastEngine,
    Sample,
    _widen_probability,
    check_calibration_gap,
    forecast_due,
)
from forecast.hazard import DiscreteHazardModel
from storage import models
from storage.repository import (
    insert_liquidity_snapshot_once,
    insert_market_snapshot_once,
    record_health,
    upsert_asset,
    upsert_feature,
    upsert_pool_and_pair,
)
from tests.conftest import seed_reference

T0 = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
FORWARD_HOURS = 24


def _seed_arc(session, *, symbol: str, prices: list[float]) -> models.Asset:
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
    pool, pair = upsert_pool_and_pair(
        session,
        chain_id=chain.id,
        dex_id="raydium",
        pair_address=f"Pair{symbol}1111111111111111111111111111111111",
        base_asset_id=asset.id,
        quote_asset_id=quote.id,
        created_at_source=T0,
    )
    for hour, price in enumerate(prices):
        ts = T0 + timedelta(hours=hour)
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
        insert_liquidity_snapshot_once(
            session,
            pool_id=pool.id,
            source_id=source.id,
            ts=ts,
            observed_at=ts,
            reserve_usd=200_000,
        )
    return asset


def _seed_features(session, asset: models.Asset, hour: int, *, crash: bool = False) -> None:
    ts = T0 + timedelta(hours=hour)
    values = {
        "liquidity_depth": 1_000.0 if crash and hour >= 16 else 200_000.0,
        "one_hour_return": 0.0,
        "five_min_return": 0.0,
        "volume_acceleration": 1.0,
        "top_holder_concentration": 0.1,
        "volatility": 5.0,
        "spread_estimate": 1.0,
    }
    if crash:
        # Liquidity starts draining 20h before the collapse and LP is pulled at 16h.
        values["liquidity_change"] = -40.0
        if hour >= 16:
            values["liquidity_withdrawal_signal"] = 1.0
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


def test_hazard_model_estimates_time_to_collapse() -> None:
    model = DiscreteHazardModel(FORWARD_HOURS)
    fit = model.fit(
        times_hours=[10.0, 20.0, 24.0, 24.0, 24.0],
        events=[True, True, True, False, False],
    )
    assert fit.event_count == 3
    assert fit.at_risk_count == 5
    assert fit.mean_time_to_collapse is not None
    assert 0 < fit.mean_time_to_collapse <= FORWARD_HOURS
    assert len(fit.curve) == FORWARD_HOURS + 1


EVENT_CAP_HOURS = 72


def _event_engine(cap_hours: int = EVENT_CAP_HOURS) -> ForecastEngine:
    engine = ForecastEngine()
    engine.settings = engine.settings.model_copy(update={"forecast_event_cap_hours": cap_hours})
    return engine


def test_event_cap_hazard_fits_use_event_times_beyond_legacy_window(session) -> None:
    """S08: the hazard fits are parameterized by the event cap (1008h in
    production; 72h here), not by the retired 24h forward window. A peak at
    hour 30 and a trough at hour 41 — both invisible inside 24h — must be
    measured at their true times, censored samples must be censored at the
    cap, and the survival curves must span the full cap (on S07's tiered
    bins: 33 edges at a 72h cap — hourly to 24h, then 6-hourly)."""
    peak_prices = [1.0] * 73
    peak_prices[30] = 3.0
    crash_prices = [1.0] * 41 + [0.2] * 32
    peak = _seed_arc(session, symbol="EVPEAK", prices=peak_prices)
    crash = _seed_arc(session, symbol="EVCRASH", prices=crash_prices)
    flat = _seed_arc(session, symbol="EVFLAT", prices=[1.0] * 73)
    session.commit()

    engine = _event_engine()
    samples = [
        Sample(asset_id=peak.id, ts=T0, features={}, y_ignition=1, y_collapse=0),
        Sample(asset_id=crash.id, ts=T0, features={}, y_ignition=0, y_collapse=1),
        Sample(asset_id=flat.id, ts=T0, features={}, y_ignition=0, y_collapse=0),
    ]

    assert engine._peak_hours(session, peak.id, T0) == 30.0
    assert engine._trough_hours(session, crash.id, T0) == 41.0

    peak_fit = engine._fit_peak_hazard(session, samples)
    assert peak_fit.event_count == 1
    assert peak_fit.at_risk_count == 3
    # S07 tiered binning at a 72h cap: 25 hourly edges (0-24h) + 8
    # six-hourly edges (30-72h) = 33 curve points spanning the cap.
    assert len(peak_fit.curve) == len(peak_fit.bin_edges) == 33
    assert peak_fit.bin_edges[-1] == EVENT_CAP_HOURS
    # 1 event in 3 at risk at hour 30: KM survival 1.0 to the 30h edge,
    # then 2/3; restricted mean (trapezoidal) = 24 + 5 + 28 = 57.0.
    assert peak_fit.mean_time_to_peak == pytest.approx(57.0, abs=0.01)

    collapse_fit = engine._fit_hazard(session, samples)
    assert collapse_fit.event_count == 1
    assert collapse_fit.at_risk_count == 3
    assert len(collapse_fit.curve) == len(collapse_fit.bin_edges) == 33
    assert collapse_fit.bin_edges[-1] == EVENT_CAP_HOURS
    # Event at hour 41 lands in the [36, 42) bin: survival 1.0 to the
    # 42h edge, then 2/3; restricted mean = 36 + 5 + 20 = 61.0.
    assert collapse_fit.mean_time_to_collapse == pytest.approx(61.0, abs=0.01)


def test_event_cap_phase_conditioned_peak_hazards_preserved(session) -> None:
    """S08: phase-conditioned fits survive the re-parameterization — each
    lifecycle-phase bucket gets its own cap-length curve, with the fast
    phase's mean time-to-peak far below the slow phase's."""
    fast_prices = [1.0, 1.0, 3.0] + [1.2] * 70
    slow_prices = [1.0] * 60 + [3.0] + [1.2] * 12
    fast = _seed_arc(session, symbol="EVFAST", prices=fast_prices)
    slow = _seed_arc(session, symbol="EVSLOW", prices=slow_prices)
    session.commit()

    engine = _event_engine()
    samples = [
        Sample(
            asset_id=fast.id,
            ts=T0,
            features={"lifecycle_phase": 1.0},
            y_ignition=1,
            y_collapse=0,
        ),
        Sample(
            asset_id=slow.id,
            ts=T0,
            features={"lifecycle_phase": 0.0},
            y_ignition=1,
            y_collapse=0,
        ),
    ]

    fits = engine._fit_phase_peak_hazards(session, samples)
    assert set(fits) == {"ignition", "seeding"}
    for fit in fits.values():
        assert fit.event_count == 1
        # S07 tiered bins at a 72h cap: 33 edges (see the fits test above).
        assert len(fit.curve) == len(fit.bin_edges) == 33
    # Single-sample buckets under S07's restricted-mean (trapezoidal)
    # estimator: the ignition event at hour 2 drops survival at the 2h
    # edge (mean 1.5); the seeding event at hour 60 drops it at the 60h
    # edge of a 6h-wide bin (mean 54 + 3 = 57.0).
    assert fits["ignition"].mean_time_to_peak == pytest.approx(1.5)
    assert fits["seeding"].mean_time_to_peak == pytest.approx(57.0)

    collapse_fits = engine._fit_phase_hazards(session, samples)
    assert set(collapse_fits) == {"ignition", "seeding"}
    for fit in collapse_fits.values():
        assert len(fit.curve) == 0 or len(fit.curve) == len(fit.bin_edges) == 33


def test_forecast_engine_trains_and_predicts_collapse(session) -> None:
    # 97 hourly feature/label points: the honest 24h purge keeps only test rows
    # at ts >= train[-1].ts + 24h, which needs a history spanning ~80h. Two
    # crash/pump events each keep the train positive rate high enough for
    # train-only calibration to clear 0.5 honestly; the price sits elevated
    # for 24h before each event so the full pre-event window labels positive.
    prices_flat = [1.0] * 121
    prices_crash = [1.0] * 30 + [0.2] * 15 + [1.0] * 20 + [0.2] * 56
    prices_pump = [1.0] * 30 + [2.0] * 35 + [4.0] * 56
    flat = _seed_arc(session, symbol="FLAT", prices=prices_flat)
    drop_a = _seed_arc(session, symbol="DROP", prices=prices_crash)
    drop_b = _seed_arc(session, symbol="DROP2", prices=prices_crash)
    late = _seed_arc(session, symbol="LATE", prices=prices_pump)

    for asset in (flat, drop_a, drop_b, late):
        for hour in range(0, 97):
            _seed_features(
                session,
                asset,
                hour,
                crash=asset.symbol in ("DROP", "DROP2"),
            )
            if asset.symbol == "LATE":
                # Real ignition signal: dev-activity velocity separates the
                # pump asset from FLAT (the old test-fit calibration overfit
                # this distinction, so the fixture must carry it honestly).
                _seed_velocity_features(session, asset, hour, kol=2.0, stars=20.0, downloads=500.0)
    session.commit()

    engine = ForecastEngine()
    engine.settings.forecast_min_samples = 5
    decision = T0 + timedelta(hours=120)
    result = engine.run(session, decision_ts=decision)
    session.commit()
    assert result["status"] == "ok"
    assert result["samples"] >= 5
    assert result["forecasts"] == 4

    forecasts = {row.asset_id: row for row in session.scalars(select(models.Forecast)).all()}
    assert set(forecasts.keys()) == {flat.id, drop_a.id, drop_b.id, late.id}
    assert forecasts[drop_a.id].p_collapse_24h > forecasts[flat.id].p_collapse_24h
    assert forecasts[drop_b.id].p_collapse_24h > forecasts[flat.id].p_collapse_24h
    assert forecasts[drop_a.id].calibrated is True
    assert forecasts[drop_a.id].calibration_bucket is not None
    assert forecasts[drop_a.id].expected_hours_to_collapse is not None
    assert any(row.expected_hours_to_peak is not None for row in forecasts.values()), (
        "expected_hours_to_peak should populate for ignition-prone assets"
    )

    metrics = session.scalars(
        select(models.BacktestResult).where(
            models.BacktestResult.metric_name == "forecast.precision_at_10"
        )
    ).all()
    assert metrics
    drift_rows = session.scalars(
        select(models.BacktestResult).where(
            models.BacktestResult.metric_name == "forecast.drift.status"
        )
    ).all()
    assert drift_rows
    drift_health = session.scalar(
        select(models.SystemHealth)
        .where(models.SystemHealth.component == "forecast_drift")
        .order_by(models.SystemHealth.ts.desc())
    )
    assert drift_health is not None
    assert drift_health.state in {"ok", "yellow"}
    health = session.scalar(
        select(models.SystemHealth)
        .where(models.SystemHealth.component == "forecast")
        .order_by(models.SystemHealth.ts.desc())
    )
    assert health is not None
    assert health.state == "ok"


def _drift_sample(asset_id: int, ts: datetime) -> Sample:
    return Sample(asset_id=asset_id, ts=ts, features={}, y_ignition=0, y_collapse=0)


def _cadence_step(engine: ForecastEngine) -> timedelta:
    """One retrain cadence, from the engine's own settings.

    Drift fixtures space baseline samples one cadence apart; the
    spacing follows ``forecast_train_frequency_hours`` instead of a
    hardcoded 24h so the fixtures keep their meaning when the cadence
    changes (S20 horizon sweep).
    """
    return timedelta(hours=engine.settings.forecast_train_frequency_hours)


def _drift_engine() -> ForecastEngine:
    engine = ForecastEngine()
    engine.settings.forecast_drift_min_samples = 5
    return engine


def _drift_health(session):
    return session.scalar(
        select(models.SystemHealth)
        .where(models.SystemHealth.component == "forecast_drift")
        .order_by(models.SystemHealth.ts.desc())
    )


def test_drift_ok_when_performance_holds(session) -> None:
    engine = _drift_engine()
    decision = datetime(2026, 5, 10, 0, tzinfo=UTC)
    cutoff = decision - timedelta(hours=168)
    probs = [0.95, 0.92, 0.9, 0.88] + [0.1] * 8
    labels = [1, 1, 1, 1] + [0] * 8
    baseline = [
        _drift_sample(1, cutoff - timedelta(hours=1) - _cadence_step(engine) * index)
        for index in range(12)
    ]
    trailing = [_drift_sample(2, decision - timedelta(hours=12 * index)) for index in range(12)]
    result = engine._assess_drift(
        session,
        samples=baseline + trailing,
        probs=np.array(probs + probs),
        labels=np.array(labels + labels),
        decision_ts=decision,
    )
    assert result["status"] == "ok"
    assert _drift_health(session).state == "ok"


def test_drift_detects_trailing_performance_loss(session) -> None:
    engine = _drift_engine()
    decision = datetime(2026, 5, 10, 0, tzinfo=UTC)
    cutoff = decision - timedelta(hours=168)
    baseline_probs = [0.95, 0.92, 0.9, 0.88] + [0.1] * 8
    trailing_probs = [0.9, 0.85, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.08, 0.07]
    trailing_labels = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    baseline = [
        _drift_sample(1, cutoff - timedelta(hours=1) - _cadence_step(engine) * index)
        for index in range(12)
    ]
    trailing = [_drift_sample(2, decision - timedelta(hours=12 * index)) for index in range(12)]
    result = engine._assess_drift(
        session,
        samples=baseline + trailing,
        probs=np.array(baseline_probs + trailing_probs),
        labels=np.array([1, 1, 1, 1] + [0] * 8 + trailing_labels),
        decision_ts=decision,
    )
    assert result["status"] == "drift"
    assert result["measures"]["trailing_precision_at_10"] < 0.25
    assert result["measures"]["baseline_precision_at_10"] == 0.4
    assert "reasons" in result["measures"]
    assert _drift_health(session).state == "yellow"


def test_drift_insufficient_trailing_samples(session) -> None:
    engine = _drift_engine()
    decision = datetime(2026, 5, 10, 0, tzinfo=UTC)
    cutoff = decision - timedelta(hours=168)
    baseline = [
        _drift_sample(1, cutoff - timedelta(hours=1) - _cadence_step(engine)) for _ in range(12)
    ]
    trailing = [_drift_sample(2, decision - timedelta(hours=1)) for _ in range(3)]
    result = engine._assess_drift(
        session,
        samples=baseline + trailing,
        probs=np.array([0.1] * 15),
        labels=np.array([0] * 15),
        decision_ts=decision,
    )
    assert result["status"] == "insufficient_trailing"
    assert _drift_health(session).state == "yellow"


def test_drift_persists_metrics_with_run(session) -> None:
    seed = _drift_engine()
    decision = datetime(2026, 5, 10, 0, tzinfo=UTC)
    cutoff = decision - timedelta(hours=168)
    baseline = [
        _drift_sample(1, cutoff - timedelta(hours=1) - _cadence_step(seed) * index)
        for index in range(12)
    ]
    trailing = [_drift_sample(2, decision - timedelta(hours=12 * index)) for index in range(12)]
    samples = baseline + trailing
    metrics: dict[str, float] = {"samples": float(len(samples))}
    seed._persist_metrics(session, samples=samples, decision_ts=decision, metrics=metrics)
    session.commit()
    rows = session.scalars(
        select(models.BacktestResult).where(models.BacktestResult.metric_name == "forecast.samples")
    ).all()
    assert len(rows) == 1
    assert rows[0].metric_value == 24.0


def test_forecast_training_cadence_uses_persisted_run(session) -> None:
    # The cadence is a named test parameter, and the run's age is
    # derived from it (one hour short of the cadence), so the test's
    # meaning — not yet due, then due one hour later — does not
    # hardcode a 23h/24h pair (S20 horizon sweep).
    frequency_hours = 24
    settings = Settings(
        forecast_enabled=True,
        forecast_train_frequency_hours=frequency_hours,
        forecast_model_version="cadence-test-v1",
    )
    now = datetime(2026, 5, 10, 12, 0, tzinfo=UTC)
    assert forecast_due(session, now=now, settings=settings) is True

    session.add(
        models.BacktestRun(
            started_at=now - timedelta(hours=frequency_hours - 1),
            cutoff_start=now - timedelta(days=2),
            cutoff_end=now - timedelta(hours=frequency_hours - 1),
            config_json={},
            model_version="cadence-test-v1",
            status="completed",
        )
    )
    session.commit()
    assert forecast_due(session, now=now, settings=settings) is False
    assert forecast_due(session, now=now + timedelta(hours=1), settings=settings) is True


def test_forecast_feature_set_includes_velocity_and_rpc_health() -> None:
    names = set(FORECAST_FEATURE_NAMES)
    assert {
        "kol_velocity",
        "github_star_velocity",
        "hf_download_velocity",
        "rpc_pool_health",
    } <= names
    assert _widen_probability(0.9, 0.5) == 0.7
    assert _widen_probability(0.9, 0.0) == 0.5
    assert len(FORECAST_FEATURE_NAMES) == len(set(FORECAST_FEATURE_NAMES))


def test_forecast_feature_set_includes_lifecycle_phase() -> None:
    names = set(FORECAST_FEATURE_NAMES)
    assert "lifecycle_phase" in names
    assert len(FORECAST_FEATURE_NAMES) == len(set(FORECAST_FEATURE_NAMES))


def _seed_velocity_features(
    session,
    asset: models.Asset,
    hour: int,
    *,
    kol: float = 0.0,
    stars: float = 0.0,
    downloads: float = 0.0,
) -> None:
    ts = T0 + timedelta(hours=hour)
    present = kol > 0 or stars > 0 or downloads > 0
    for name, value in (
        ("kol_velocity", kol),
        ("github_star_velocity", stars),
        ("hf_download_velocity", downloads),
    ):
        upsert_feature(
            session,
            asset_id=asset.id,
            decision_ts=ts,
            feature_name=name,
            feature_value=value,
            source_count=1 if present else 0,
            freshness_score=1.0 if present else 0.0,
            missing_flag=not present,
        )


def test_forecast_matrix_carries_velocity_values_and_drift_baseline(session) -> None:
    """The dev-activity proxies reach the training matrix and the drift baseline
    re-persists when they are populated — the forecast feature-set contract."""
    # 97 hourly feature/label points so the honest 24h purge leaves test rows
    # (see test_forecast_engine_trains_and_predicts_collapse).
    prices_flat = [1.0] * 121
    prices_crash = [1.0] * 30 + [0.2] * 15 + [1.0] * 20 + [0.2] * 56
    prices_pump = [1.0] * 30 + [2.0] * 35 + [4.0] * 56
    flat = _seed_arc(session, symbol="FLAT", prices=prices_flat)
    drop_a = _seed_arc(session, symbol="DROP", prices=prices_crash)
    drop_b = _seed_arc(session, symbol="DROP2", prices=prices_crash)
    late = _seed_arc(session, symbol="LATE", prices=prices_pump)

    for asset in (flat, drop_a, drop_b, late):
        for hour in range(0, 97):
            _seed_features(session, asset, hour, crash=asset.symbol in ("DROP", "DROP2"))
            if asset.symbol in ("DROP", "DROP2"):
                # KOL shill + fast-growing repo/model: the dev-activity evidence
                # that should make the hype-mechanics more separable.
                _seed_velocity_features(session, asset, hour, kol=2.0, stars=20.0, downloads=500.0)
    session.commit()

    engine = ForecastEngine()
    engine.settings.forecast_min_samples = 5
    decision = T0 + timedelta(hours=120)

    # Labels must exist before samples can be collected (as run() does).
    from forecast.labels import LabelEngine

    LabelEngine().generate(session, decision_ts=decision)
    session.commit()

    # The collected samples' rows must carry the velocity values at the columns
    # the forecast feature set declares.
    samples = engine._collect_samples(session, decision)
    matrix = engine._matrix(samples)
    columns = list(FORECAST_FEATURE_NAMES)
    kol_idx = columns.index("kol_velocity")
    stars_idx = columns.index("github_star_velocity")
    downloads_idx = columns.index("hf_download_velocity")
    ids = {asset.id: asset.symbol for asset in (flat, drop_a, drop_b, late)}
    drop_rows = [
        index for index, sample in enumerate(samples) if ids[sample.asset_id] in ("DROP", "DROP2")
    ]
    assert drop_rows, "crash assets must produce labeled samples"
    for index in drop_rows:
        assert matrix[index][stars_idx] == 20.0
        assert matrix[index][kol_idx] == 2.0
        assert matrix[index][downloads_idx] == 500.0
    flat_rows = [index for index, sample in enumerate(samples) if ids[sample.asset_id] == "FLAT"]
    assert flat_rows
    for index in flat_rows:
        assert matrix[index][stars_idx] == 0.0  # missing -> honest zero

    ab_result = engine.run_velocity_ab_experiment(session, decision_ts=decision)
    session.commit()
    assert ab_result["status"] == "ok"
    assert ab_result["samples"] == len(samples)
    # The honest 24h purge drops the embargoed rows: they are collected but in
    # neither train nor test (H21: no silent fallback to unpurged test rows).
    split = engine._training_split(samples)
    assert split is not None
    train, test = split
    assert ab_result["train_samples"] == len(train)
    assert ab_result["test_samples"] == len(test)
    assert ab_result["train_samples"] + ab_result["test_samples"] < ab_result["samples"]
    assert set(ab_result["full"]) == {
        "precision_at_10",
        "calibration_error",
        "median_lead_time_hours",
    }
    assert set(ab_result["velocity_masked"]) == set(ab_result["full"])
    assert set(ab_result["delta"]) == set(ab_result["full"])
    assert ab_result["masked_features"] == [
        "kol_velocity",
        "github_star_velocity",
        "hf_download_velocity",
    ]
    assert session.scalar(select(func.count()).select_from(models.Forecast)) == 0
    ab_metrics = session.scalars(
        select(models.BacktestResult).where(models.BacktestResult.run_id == ab_result["run_id"])
    ).all()
    assert any(row.metric_name == "forecast_ab.full.precision_at_10" for row in ab_metrics)
    assert any(
        row.metric_name == "forecast_ab.velocity_masked.calibration_error" for row in ab_metrics
    )
    assert any(row.metric_name == "forecast_ab.delta.median_lead_time_hours" for row in ab_metrics)

    result = engine.run(session, decision_ts=decision)
    session.commit()
    assert result["status"] == "ok"
    forecast_rows = session.scalars(select(models.Forecast)).all()
    assert forecast_rows
    contribution = forecast_rows[0].details["feature_contributions"]
    for name in ("kol_velocity", "github_star_velocity", "hf_download_velocity"):
        assert name in contribution
        assert {
            "value",
            "baseline",
            "missing",
            "p_ignition_delta",
            "p_collapse_delta",
        } <= set(contribution[name])
    drift_rows = session.scalars(
        select(models.BacktestResult).where(
            models.BacktestResult.metric_name == "forecast.drift.status"
        )
    ).all()
    assert drift_rows, "drift baseline must persist on the re-run"
    drift_health = session.scalar(
        select(models.SystemHealth)
        .where(models.SystemHealth.component == "forecast_drift")
        .order_by(models.SystemHealth.ts.desc())
    )
    assert drift_health is not None
    assert drift_health.state in {"ok", "yellow"}


def test_phase_conditioned_hazards(session) -> None:
    """The survival model learns phase-dependent hazards: time-to-collapse is
    conditioned on the lifecycle phase at the label's decision time, the phase
    fit is selected at predict time with a global fallback, and per-phase
    survival curves are persisted as metrics."""
    # FAST crashes 12h in (the ignition bucket decays fast); SLOW crashes at
    # hour 65 (mostly censored from a 24h forward window, so the seeding curve
    # stays long). Both are kept crash-side so the ordering is driven by the
    # phase prior, not by label imbalance. The 97-hour history is required so
    # the honest 24h purge leaves test rows (see
    # test_forecast_engine_trains_and_predicts_collapse).
    fast = _seed_arc(session, symbol="FAST", prices=[1.0] * 12 + [0.2] * 109)
    slow = _seed_arc(session, symbol="SLOW", prices=[1.0] * 65 + [0.2] * 56)
    pump = _seed_arc(session, symbol="PUMP", prices=[1.0] * 30 + [2.0] * 91)
    flat = _seed_arc(session, symbol="FLAT", prices=[1.0] * 121)
    phases = {"FAST": 1.0, "SLOW": 0.0, "PUMP": 2.0, "FLAT": 0.0}

    for asset in (fast, slow, pump, flat):
        for hour in range(0, 97):
            _seed_features(session, asset, hour)
            ts = T0 + timedelta(hours=hour)
            upsert_feature(
                session,
                asset_id=asset.id,
                decision_ts=ts,
                feature_name="lifecycle_phase",
                feature_value=phases[asset.symbol],
                source_count=1,
                freshness_score=1.0,
                missing_flag=False,
            )
    session.commit()

    engine = ForecastEngine()
    engine.settings.forecast_min_samples = 5
    decision = T0 + timedelta(hours=120)
    from forecast.labels import LabelEngine

    LabelEngine().generate(session, decision_ts=decision)
    session.commit()

    samples = engine._collect_samples(session, decision)
    assert samples
    ids = {asset.id: asset.symbol for asset in (fast, slow, pump, flat)}
    # The lifecycle_phase feature must reach the training matrix at the declared
    # column with each asset's phase value.
    phase_idx = list(FORECAST_FEATURE_NAMES).index("lifecycle_phase")
    for sample in samples:
        matrix_row = engine._matrix([sample])[0]
        assert matrix_row[phase_idx] == phases[ids[sample.asset_id]]

    model = engine._train(session, samples, decision)
    assert model is not None
    # FAST collapsed hours after ignition; SLOW collapsed ~a day later from
    # seeding — the ignition survival curve must decay faster than seeding's.
    ignition_fit = model.hazards_by_phase["ignition"]
    seeding_fit = model.hazards_by_phase["seeding"]
    assert ignition_fit.mean_time_to_collapse is not None
    assert seeding_fit.mean_time_to_collapse is not None
    assert ignition_fit.mean_time_to_collapse < seeding_fit.mean_time_to_collapse
    # PUMP samples were all censored (never collapse) -> no learnable curve,
    # so predict must fall back to the global aggregate fit.
    assert model.hazards_by_phase["parabolic"].mean_time_to_collapse is None
    assert model.hazard.mean_time_to_collapse is not None
    assert model.peak_hazards_by_phase["ignition"].mean_time_to_collapse is None, (
        "FAST never pumped -> no time-to-peak curve for the ignition bucket"
    )

    session.commit()
    predicted = engine._predict(session, model, decision)
    session.commit()
    by_symbol = {ids[row.asset_id]: row for row in predicted}
    assert set(by_symbol) == {"FAST", "SLOW", "PUMP", "FLAT"}
    assert by_symbol["FAST"].details["hazard_phase"] == "ignition"
    assert by_symbol["SLOW"].details["hazard_phase"] == "seeding"
    assert by_symbol["PUMP"].details["hazard_phase"] == "parabolic"
    # Same p-level implies different expected hours purely from the phase prior.
    assert DiscreteHazardModel.expected_hours(ignition_fit, 0.9) is not None
    assert DiscreteHazardModel.expected_hours(
        ignition_fit, 0.9
    ) < DiscreteHazardModel.expected_hours(seeding_fit, 0.9)
    fast_expected = by_symbol["FAST"].expected_hours_to_collapse
    slow_expected = by_symbol["SLOW"].expected_hours_to_collapse
    if fast_expected is not None and slow_expected is not None:
        assert fast_expected < slow_expected

    # Per-phase survival curves persist as backtest metrics.
    rows = {
        row.metric_name: row.metric_value
        for row in session.scalars(select(models.BacktestResult)).all()
    }
    assert rows.get("forecast.hazard.ignition.mean_hours_to_collapse") is not None
    assert rows.get("forecast.hazard.seeding.mean_hours_to_collapse") is not None
    assert rows.get("forecast.hazard.phases_fit") == 3.0


def test_forecast_engine_degrades_with_insufficient_data(session) -> None:
    asset = _seed_arc(session, symbol="ONLY", prices=[1.0] * 49)
    _seed_features(session, asset, 0)
    session.commit()
    engine = ForecastEngine()
    engine.settings.forecast_min_samples = 1000
    result = engine.run(session, decision_ts=T0 + timedelta(hours=48))
    session.commit()
    assert result["status"] == "insufficient_data"
    assert session.scalar(select(func.count()).select_from(models.Forecast)) == 0


def _split_samples(hours: int) -> list[Sample]:
    return [
        Sample(
            asset_id=1,
            ts=T0 + timedelta(hours=hour),
            features={},
            y_ignition=hour % 2,
            y_collapse=0,
        )
        for hour in range(hours)
    ]


def test_training_split_purge_has_no_fallback() -> None:
    """H21: when the forward-horizon purge removes every test row,
    _training_split returns None instead of silently restoring the
    unpurged (leaking) test rows."""
    engine = ForecastEngine()
    # 25 hourly samples: train ends at hour 17, and the embargo (one
    # forward horizon past the last train row) pushes the first
    # survivable test ts beyond the end of the series.
    assert engine._training_split(_split_samples(25)) is None


def test_training_split_keeps_purged_test_rows() -> None:
    """With a long enough history the purge keeps the decontaminated tail."""
    engine = ForecastEngine()
    split = engine._training_split(_split_samples(100))
    assert split is not None
    train, test = split
    assert len(train) == 70
    # Every kept test row sits a full forward horizon past the last
    # train row. The span comes from the engine's settings, never a
    # hardcoded denomination: under event-based labels the embargo
    # becomes each train sample's actual event span (audit §3) and
    # this assertion must be re-derived with it — what it must never
    # do is pin a window the production split no longer uses.
    forward = timedelta(hours=engine.settings.forecast_forward_hours)
    assert all(s.ts >= train[-1].ts + forward for s in test)
    assert test
    # And the embargoed rows are genuinely excluded from both sides.
    assert len(train) + len(test) < 100


def _spanned_sample(
    asset_id: int,
    *,
    at: timedelta,
    span: timedelta | None,
    y_ignition: int = 1,
    y_collapse: int = 0,
) -> Sample:
    """A sample whose event span ends ``span`` after its decision point.

    ``span=None`` leaves ``event_end`` unset: the split must fall back to
    the legacy fixed-window embargo for such samples.
    """
    ts = T0 + at
    return Sample(
        asset_id=asset_id,
        ts=ts,
        features={},
        y_ignition=y_ignition,
        y_collapse=y_collapse,
        event_end=ts + span if span is not None else None,
    )


def _slow_embargo_samples(*, spanned: bool) -> list[Sample]:
    """Asset 1's train side holds one event that takes 3 weeks to resolve.

    Layout (18 samples, 70% cut at 12): asset 2 fills hours 0-9, asset 1's
    slow sample sits at hour 10 with fast samples at hours 11-14, and the
    probes are asset 1 at hours 100 / 400 / 600. Under the legacy 24h
    embargo every probe survives (the newest asset-1 train row is hour
    11); under the span-derived embargo the hour-10 sample's span ends at
    hour 514, so only the hour-600 probe is decontaminated.
    """
    samples = [_spanned_sample(2, at=timedelta(hours=hour), span=None) for hour in range(10)]
    samples.append(
        _spanned_sample(
            1,
            at=timedelta(hours=10),
            span=timedelta(hours=504) if spanned else None,
        )
    )
    samples.extend(
        _spanned_sample(
            1,
            at=timedelta(hours=hour),
            span=timedelta(hours=1) if spanned else None,
        )
        for hour in (11, 12, 13, 14)
    )
    samples.extend(
        _spanned_sample(1, at=timedelta(hours=hour), span=None) for hour in (100, 400, 600)
    )
    return samples


def test_training_split_slow_train_span_embargoes_for_its_full_span() -> None:
    """A slow-event train sample embargoes until its event resolves —
    3 weeks, not the flat 24h window."""
    engine = ForecastEngine()
    split = engine._training_split(_slow_embargo_samples(spanned=True))
    assert split is not None
    train, test = split
    assert any(s.ts == T0 + timedelta(hours=10) for s in train)
    # Only the probe past the slow span's end (hour 514) survives.
    assert [s.ts for s in test] == [T0 + timedelta(hours=600)]
    # Contrast: strip the spans and the SAME layout leaks — the hour-100
    # and hour-400 probes sit inside the slow event's resolution span yet
    # the legacy 24h embargo keeps them. The span, not the clock, did it.
    legacy = engine._training_split(_slow_embargo_samples(spanned=False))
    assert legacy is not None
    _, legacy_test = legacy
    assert T0 + timedelta(hours=100) in [s.ts for s in legacy_test]
    assert T0 + timedelta(hours=400) in [s.ts for s in legacy_test]


def test_training_split_fast_train_span_does_not_purge_weeks() -> None:
    """A 45-minute train event embargoes for 45 minutes: a same-asset
    test sample 2h later survives, where any flat window (24h or the
    1008h cap) would purge it."""
    engine = ForecastEngine()

    def build(*, spanned: bool) -> list[Sample]:
        samples = [
            _spanned_sample(
                1,
                at=timedelta(minutes=0),
                span=timedelta(minutes=45) if spanned else None,
            )
        ]
        samples.extend(
            _spanned_sample(2, at=timedelta(minutes=minute), span=None) for minute in range(1, 70)
        )
        samples.append(_spanned_sample(1, at=timedelta(minutes=120), span=None))
        samples.extend(
            _spanned_sample(3, at=timedelta(minutes=minute), span=None)
            for minute in range(121, 150)
        )
        return samples

    split = engine._training_split(build(spanned=True))
    assert split is not None
    _, test = split
    # The probe 2h after the fast event survives, alongside every
    # never-trained asset-3 row: nothing was over-purged.
    assert len(test) == 30
    assert T0 + timedelta(minutes=120) in [s.ts for s in test]
    # Contrast: without the span, the flat 24h fallback purges the probe.
    legacy = engine._training_split(build(spanned=False))
    assert legacy is not None
    _, legacy_test = legacy
    assert len(legacy_test) == 29
    assert T0 + timedelta(minutes=120) not in [s.ts for s in legacy_test]


def test_training_split_fast_span_still_embargoes_inside_the_span() -> None:
    """Short span, real embargo: a test sample 30 minutes after a
    45-minute train event is still inside its span and is purged."""
    engine = ForecastEngine()
    samples = [_spanned_sample(1, at=timedelta(minutes=0), span=timedelta(minutes=45))]
    samples.extend(
        _spanned_sample(2, at=timedelta(minutes=minute), span=None) for minute in range(1, 30)
    )
    samples.append(_spanned_sample(1, at=timedelta(minutes=30), span=None))
    samples.extend(
        _spanned_sample(3, at=timedelta(minutes=minute), span=None) for minute in range(31, 42)
    )
    split = engine._training_split(samples)
    assert split is not None
    _, test = split
    assert T0 + timedelta(minutes=30) not in [s.ts for s in test]
    assert len(test) == 11
    assert all(s.asset_id == 3 for s in test)


def _sample_span(sample: Sample) -> tuple[datetime, datetime]:
    """Independent span reconstruction for the leakage property check."""
    end = (
        sample.event_end
        if sample.event_end is not None
        else sample.ts + timedelta(hours=FORWARD_HOURS)
    )
    return sample.ts, end


def test_training_split_mixed_spans_no_overlap_leakage() -> None:
    """Mixed synthetic set — slow, fast, and legacy (span-less) train
    samples across assets: no surviving test sample's span overlaps any
    same-asset train span, and each probe's fate matches its own asset's
    train span, not a global constant."""
    engine = ForecastEngine()
    samples = [
        _spanned_sample(1, at=timedelta(hours=0), span=timedelta(hours=504)),
        _spanned_sample(2, at=timedelta(hours=0), span=timedelta(minutes=45)),
        _spanned_sample(3, at=timedelta(hours=0), span=None),
    ]
    samples.extend(_spanned_sample(4, at=timedelta(hours=hour), span=None) for hour in range(60))
    samples.extend(
        [
            _spanned_sample(1, at=timedelta(hours=100), span=None),
            _spanned_sample(1, at=timedelta(hours=600), span=None),
            _spanned_sample(2, at=timedelta(hours=100), span=None),
            _spanned_sample(3, at=timedelta(hours=100), span=None),
        ]
    )
    split = engine._training_split(samples)
    assert split is not None
    train, test = split
    # Per-probe fates: inside the slow span -> purged; past the slow,
    # fast, and legacy spans respectively -> kept.
    assert {(s.asset_id, s.ts) for s in test if s.asset_id in (1, 2, 3)} == {
        (1, T0 + timedelta(hours=600)),
        (2, T0 + timedelta(hours=100)),
        (3, T0 + timedelta(hours=100)),
    }
    # The property itself, checked independently of the split's internals:
    # no test span overlaps any same-asset train span.
    for train_sample in train:
        train_start, train_end = _sample_span(train_sample)
        for test_sample in test:
            if test_sample.asset_id != train_sample.asset_id:
                continue
            test_start, test_end = _sample_span(test_sample)
            assert not (train_start < test_end and test_start < train_end), (
                f"span leakage: train {train_sample} overlaps test {test_sample}"
            )


def _seed_collection_labels(session, asset: models.Asset, *, ignition: str, collapse: str) -> None:
    """One decision point at T0 with its binary + resolution labels."""
    rows = [
        ("ignition", ignition),
        ("collapse", collapse),
        ("hours_to_peak", "300.000000"),
        ("hours_to_trough", "504.000000"),
    ]
    for label_type, label_value in rows:
        session.add(
            models.Label(
                asset_id=asset.id,
                ts=T0,
                observed_at=T0 + timedelta(hours=1),
                label_type=label_type,
                label_value=label_value,
                label_source="forecast:test",
            )
        )
    session.commit()


def _seed_collection_asset(session) -> models.Asset:
    chain, _source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address="AddrSpan111111111111111111111111111111111111",
        symbol="SPAN",
        name="SPAN",
        first_seen_at=T0,
    )
    upsert_feature(
        session,
        asset_id=asset.id,
        decision_ts=T0,
        feature_name="volatility",
        feature_value=1.0,
        source_count=1,
        freshness_score=1.0,
        missing_flag=False,
    )
    session.commit()
    return asset


def test_collect_samples_event_end_from_resolution_labels(session) -> None:
    """A fired event's span ends at the later of peak / trough resolution
    (here the trough, 504h — three weeks past the decision point)."""
    asset = _seed_collection_asset(session)
    _seed_collection_labels(session, asset, ignition="1", collapse="1")
    engine = ForecastEngine()
    samples = engine._collect_samples(session, decision_ts=T0 + timedelta(hours=600))
    assert len(samples) == 1
    assert samples[0].event_end == T0 + timedelta(hours=504)


def test_collect_samples_negative_event_end_is_censoring_time(session) -> None:
    """A negative sample is NOT resolved at its (early) peak/trough
    extremes: 'nothing happened' is only determined when observation
    ends, so its span runs to the full forward window."""
    asset = _seed_collection_asset(session)
    _seed_collection_labels(session, asset, ignition="0", collapse="0")
    engine = ForecastEngine()
    samples = engine._collect_samples(session, decision_ts=T0 + timedelta(hours=600))
    assert len(samples) == 1
    assert samples[0].event_end == T0 + timedelta(hours=FORWARD_HOURS)


def _multi_asset_samples(spec: dict[int, list[int]]) -> list[Sample]:
    """Samples for several assets: ``{asset_id: [hour offsets from T0]}``."""
    samples: list[Sample] = []
    for asset_id, hours in spec.items():
        for hour in hours:
            samples.append(
                Sample(
                    asset_id=asset_id,
                    ts=T0 + timedelta(hours=hour),
                    features={},
                    y_ignition=asset_id % 2,
                    y_collapse=1 if asset_id % 5 == 0 else 0,
                )
            )
    return samples


def _label_windows_overlap(first: datetime, second: datetime) -> bool:
    """Independent overlap check for ``[ts, ts + 24h)`` label windows."""
    return first < second + timedelta(hours=FORWARD_HOURS) and second < first + timedelta(
        hours=FORWARD_HOURS
    )


def _clustered_live_shape_samples() -> list[Sample]:
    """The live failure shape: 101 samples clustered on 5 days, newest
    sample 14h past the 70% cut — the old global purge empties the test set.
    Assets 1-5 span hours 0/24/48, assets 6-30 sit at hour 72, assets 31-60
    at hour 96, assets 61-90 at hour 110; asset 31 also has an hour-110
    sample, which its own hour-96 train window must embargo."""
    spec: dict[int, list[int]] = {asset: [0, 24, 48] for asset in range(1, 6)}
    spec.update({asset: [72] for asset in range(6, 31)})
    spec.update({asset: [96] for asset in range(31, 61)})
    spec.update({asset: [110] for asset in range(61, 91)})
    spec[31] = [96, 110]
    return _multi_asset_samples(spec)


def test_training_split_per_asset_embargo_trains_clustered_shape() -> None:
    """Live shape (2026-11-20): samples on 5 days, newest < 24h past the
    70% cut. The old global purge returns None; the per-asset embargo
    trains on 70 rows and keeps a 30-row test set."""
    engine = ForecastEngine()
    samples = _clustered_live_shape_samples()
    assert len(samples) == 101

    ordered = sorted(samples, key=lambda sample: sample.ts)
    train_raw, test_raw = ordered[:70], ordered[70:]
    assert train_raw[-1].ts == T0 + timedelta(hours=96)
    assert test_raw[-1].ts == T0 + timedelta(hours=110)
    # The fixture really is the failing shape: the old global cutoff
    # (train[-1].ts + 24h = hour 120) purges every test row.
    assert not [
        sample
        for sample in test_raw
        if sample.ts >= train_raw[-1].ts + timedelta(hours=FORWARD_HOURS)
    ]

    split = engine._training_split(samples)
    assert split is not None
    train, test = split
    assert len(train) == 70
    assert len(test) == 30
    # The embargoed row (asset 31, hour 110, 14h after its hour-96 train
    # sample) is dropped; the 30 kept rows are assets unseen in train, so
    # this test set is asset-held-out as well as embargoed.
    assert {sample.asset_id for sample in test} == set(range(61, 91))
    assert all(sample.ts == T0 + timedelta(hours=110) for sample in test)
    assert sum(sample.y_collapse for sample in test) == 6  # both classes present
    assert sum(sample.y_ignition for sample in test) == 15
    # No-leakage property, checked brute-force against every train row.
    for test_sample in test:
        for train_sample in train:
            if train_sample.asset_id == test_sample.asset_id:
                assert not _label_windows_overlap(test_sample.ts, train_sample.ts)


def test_training_split_per_asset_embargo_still_returns_none_when_all_overlap() -> None:
    """H21 survives the fix: when every test row's label window overlaps a
    same-asset train window, _training_split still returns None instead of
    silently restoring embargoed rows."""
    engine = ForecastEngine()
    samples = _multi_asset_samples({asset: list(range(25)) for asset in range(1, 6)})
    assert len(samples) == 125
    assert engine._training_split(samples) is None


def test_training_split_no_label_window_overlap() -> None:
    """Property test: over seeded multi-asset corpora (uniform and
    clustered hours), the kept test set is exactly the test rows whose label
    window overlaps no same-asset train window — no leaks, no unjustified
    drops. Single-asset input still matches the old global rule exactly."""
    engine = ForecastEngine()
    rng = random.Random(42)
    corpora = [
        _multi_asset_samples({asset: sorted(rng.sample(range(200), 15)) for asset in range(1, 21)}),
        _multi_asset_samples(
            {
                asset: sorted(rng.choice([0, 24, 72, 96, 110]) for _ in range(12))
                for asset in range(1, 31)
            }
        ),
    ]
    for samples in corpora:
        ordered = sorted(samples, key=lambda sample: sample.ts)
        cut = max(1, int(len(ordered) * 0.7))
        train_raw, test_raw = ordered[:cut], ordered[cut:]
        split = engine._training_split(samples)
        train_by_asset: dict[int, list[Sample]] = {}
        for sample in train_raw:
            train_by_asset.setdefault(sample.asset_id, []).append(sample)
        expected_kept = [
            sample
            for sample in test_raw
            if not any(
                _label_windows_overlap(sample.ts, train_sample.ts)
                for train_sample in train_by_asset.get(sample.asset_id, [])
            )
        ]
        if not expected_kept:
            assert split is None
            continue
        assert split is not None
        train, test = split
        assert train == train_raw
        assert test == expected_kept
        # Brute-force no-overlap proof, independent of the implementation.
        for test_sample in test:
            for train_sample in train:
                if train_sample.asset_id == test_sample.asset_id:
                    assert not _label_windows_overlap(test_sample.ts, train_sample.ts)
        # And every dropped raw test row genuinely overlapped a train window.
        for dropped in (sample for sample in test_raw if sample not in test):
            assert any(
                _label_windows_overlap(dropped.ts, train_sample.ts)
                for train_sample in train_by_asset.get(dropped.asset_id, [])
            )

    # Single-asset data: the per-asset rule IS the old global rule.
    single = _split_samples(100)
    split = engine._training_split(single)
    assert split is not None
    train, test = split
    assert len(train) == 70 and len(test) == 7
    assert test == [
        sample
        for sample in single[70:]
        if sample.ts >= train[-1].ts + timedelta(hours=FORWARD_HOURS)
    ]


def test_calibration_fits_on_train_labels_only() -> None:
    """H20: the isotonic calibrator is fit on the training (probs, labels)
    pair and only *transforms* the untouched test probabilities — the test
    labels must not influence the fitted mapping."""
    fit_probs = np.array([0.1, 0.2, 0.8, 0.9])
    fit_labels = np.array([0, 0, 1, 1])
    transform_probs = np.array([0.15, 0.85])

    calibrator, calibrated = ForecastEngine._calibrate(fit_probs, fit_labels, transform_probs)
    # The returned values are the transform inputs mapped through the fit...
    assert calibrated.shape == transform_probs.shape
    assert np.allclose(calibrated, calibrator.predict(transform_probs))
    # ...and the fit genuinely used the *training* labels: flipping them
    # flips the mapping even though the transform inputs are unchanged.
    _, flipped = ForecastEngine._calibrate(fit_probs, 1 - fit_labels, transform_probs)
    assert flipped[0] > calibrated[0]
    assert flipped[1] < calibrated[1]


def test_cross_fitted_probabilities_hold_out_each_fold() -> None:
    """Each fold's out-of-fold probs come from a model that never saw that fold."""
    rng = np.random.default_rng(7)
    n = 40
    x = rng.normal(size=(n, 4))
    # A learnable-but-noisy signal: label follows the first feature.
    y = (x[:, 0] + rng.normal(scale=0.5, size=n) > 0.5).astype(int)
    assert len(np.unique(y)) == 2
    oof = ForecastEngine._cross_fitted_probabilities(x, y, n_folds=4)
    assert oof.shape == (n,)
    assert np.all((oof >= 0.0) & (oof <= 1.0))
    # Recompute each fold independently and compare exactly.
    edges = np.linspace(0, n, 5).astype(int)
    for fold in range(4):
        lo, hi = int(edges[fold]), int(edges[fold + 1])
        mask = np.ones(n, dtype=bool)
        mask[lo:hi] = False
        model = ForecastEngine._fit_classifier(x[mask], y[mask])
        assert model is not None
        expected = model.predict_proba(x[lo:hi])[:, 1]
        assert np.allclose(oof[lo:hi], expected)
    # And the OOF probs differ from the in-sample fit: the fold models did
    # not memorize their own rows.
    in_sample = ForecastEngine._fit_classifier(x, y).predict_proba(x)[:, 1]
    assert not np.allclose(oof, in_sample)


def test_calibrate_preserves_raw_ranking_within_isotonic_steps() -> None:
    """Isotonic's flat steps must not scramble the classifier's own ranking:
    the epsilon tie-break orders equal calibrated values by raw probability."""
    # Every fit label is 0, so isotonic maps all transform inputs to 0.0.
    fit_probs = np.array([0.0, 0.5])
    fit_labels = np.array([0, 0])
    transform_probs = np.array([0.1, 0.2, 0.3])
    calibrator, calibrated = ForecastEngine._calibrate(fit_probs, fit_labels, transform_probs)
    assert np.all(calibrator.predict(transform_probs) == 0.0)
    assert np.all(np.diff(calibrated) > 0)  # strictly increasing in raw order
    assert calibrated.max() < 1e-6  # calibration itself is untouched


def test_train_calibrator_is_fit_on_cross_fitted_probs(session) -> None:
    """_train must fit the isotonic calibrator on out-of-fold training
    predictions, not the classifier's in-sample predictions."""
    rng = np.random.default_rng(11)
    samples: list[Sample] = []
    for index in range(60):
        collapse = 1 if index % 3 == 0 else 0
        features = {name: float(rng.normal()) for name in FORECAST_FEATURE_NAMES}
        features["volatility"] = 10.0 if collapse else 1.0
        samples.append(
            Sample(
                asset_id=index + 1,
                ts=T0 + timedelta(hours=index),
                features=features,
                y_ignition=1 if index % 2 == 0 else 0,
                y_collapse=collapse,
                label_source="",
            )
        )
    engine = ForecastEngine()
    decision = T0 + timedelta(hours=120)
    model = engine._train(session, samples, decision)
    assert model is not None
    split = engine._training_split(samples)
    assert split is not None
    train, _test = split
    train_x = engine._matrix(train)
    train_y = np.array([s.y_collapse for s in train])
    oof = engine._cross_fitted_probabilities(train_x, train_y)
    # The stored calibrator is exactly the isotonic fit on the OOF
    # probabilities: refit it independently and compare the PAV blocks.
    # (X_thresholds_ are the pooled-block starts, not the raw unique fit
    # values, so a direct unique(oof) comparison would be wrong.)
    refit = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    refit.fit(oof, train_y)
    assert np.allclose(model.collapse_calibrator.X_thresholds_, refit.X_thresholds_)
    assert np.allclose(model.collapse_calibrator.y_thresholds_, refit.y_thresholds_)
    # And it is NOT the fit on the classifier's in-sample probabilities.
    in_sample = engine._fit_classifier(train_x, train_y).predict_proba(train_x)[:, 1]
    refit_in_sample = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    refit_in_sample.fit(in_sample, train_y)
    assert set(model.collapse_calibrator.X_thresholds_.tolist()) != set(
        refit_in_sample.X_thresholds_.tolist()
    )


# ── calibration-gap guard ─────────────────────────────────────────────────


def _gap_settings(**overrides: object) -> Settings:
    return Settings(
        forecast_cal_gap_min_samples=1,
        forecast_cal_gap_threshold=0.10,
        forecast_cal_gap_cooldown_hours=24,
        **overrides,
    )


def _latest_gap_row(session) -> models.SystemHealth | None:
    return session.scalar(
        select(models.SystemHealth)
        .where(models.SystemHealth.component == CALIBRATION_GAP_HEALTH_COMPONENT)
        .order_by(models.SystemHealth.ts.desc())
        .limit(1)
    )


def test_calibration_gap_warns_when_over_threshold(session, monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    def fake_notify(gap, blended, real, samples, *, threshold, settings=None):
        calls.append({"gap": gap, "blended": blended, "real": real, "threshold": threshold})
        return True

    monkeypatch.setattr("ops.notifier.notify_calibration_bias", fake_notify)
    result = check_calibration_gap(
        session,
        blended_cal=0.2,
        real_cal=0.4,
        real_test_samples=20,
        settings=_gap_settings(),
    )
    session.commit()
    assert result["status"] == "red"
    assert result["pushed"] is True
    assert result["gap"] == pytest.approx(0.2)
    assert len(calls) == 1
    assert calls[0]["threshold"] == 0.10
    row = _latest_gap_row(session)
    assert row is not None and row.state == "red"


def test_calibration_gap_quiet_within_threshold(session, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        "ops.notifier.notify_calibration_bias",
        lambda *a, **k: calls.append(1) or True,
    )
    result = check_calibration_gap(
        session,
        blended_cal=0.2,
        real_cal=0.25,
        real_test_samples=20,
        settings=_gap_settings(),
    )
    session.commit()
    assert result["status"] == "ok"
    assert result["gap"] == pytest.approx(0.05)
    assert calls == []
    row = _latest_gap_row(session)
    assert row is not None and row.state == "ok"


def test_calibration_gap_skips_on_few_real_samples(session, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        "ops.notifier.notify_calibration_bias",
        lambda *a, **k: calls.append(1) or True,
    )
    result = check_calibration_gap(
        session,
        blended_cal=0.2,
        real_cal=0.9,
        real_test_samples=0,
        settings=Settings(forecast_cal_gap_min_samples=5),
    )
    session.commit()
    assert result["status"] == "skipped"
    assert result["reason"] == "insufficient_real_samples"
    assert calls == []
    row = _latest_gap_row(session)
    assert row is not None and row.state == "ok"


def test_calibration_gap_cooldown_suppresses_repeat(session, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        "ops.notifier.notify_calibration_bias",
        lambda *a, **k: calls.append(1) or True,
    )
    settings = _gap_settings()
    # An old red row (older than the cooldown) so the first check is due.
    record_health(
        session,
        component=CALIBRATION_GAP_HEALTH_COMPONENT,
        state="red",
        message="old",
        ts=datetime.now(UTC) - timedelta(hours=48),
    )
    session.commit()
    first = check_calibration_gap(
        session,
        blended_cal=0.2,
        real_cal=0.4,
        real_test_samples=20,
        settings=settings,
    )
    assert first["status"] == "red"
    assert first["pushed"] is True
    assert first["cooldown"] is False
    # The fresh red row just written suppresses the repeat within the window.
    second = check_calibration_gap(
        session,
        blended_cal=0.2,
        real_cal=0.4,
        real_test_samples=20,
        settings=settings,
    )
    session.commit()
    assert second["status"] == "red"
    assert second["pushed"] is False
    assert second["cooldown"] is True
    assert len(calls) == 1


# ── real-only usage gate ──────────────────────────────────────────────────


def test_real_metrics_gate_disabled_by_default() -> None:
    engine = ForecastEngine()
    engine._last_metrics = {"real_test_samples": 0.0, "calibration_error_real": 0.0}
    assert engine._real_metrics_untrustworthy() is False


def test_real_metrics_gate_detects_untrustworthy_readout() -> None:
    engine = ForecastEngine()
    engine.settings.forecast_gate_on_real_metrics = True
    # Too few real observed test samples trips the gate.
    engine._last_metrics = {"real_test_samples": 0.0, "calibration_error_real": 0.0}
    assert engine._real_metrics_untrustworthy() is True
    # Real-only calibration error above the cap trips the gate even with
    # enough samples.
    engine._last_metrics = {
        "real_test_samples": 20.0,
        "calibration_error_real": 0.6,
    }
    assert engine._real_metrics_untrustworthy() is True
    # Plenty of samples and a healthy real-only calibration -> trusted.
    engine._last_metrics = {
        "real_test_samples": 20.0,
        "calibration_error_real": 0.1,
    }
    assert engine._real_metrics_untrustworthy() is False


def test_forecast_run_gates_when_real_metrics_untrustworthy(session, monkeypatch) -> None:
    """When the gate is enabled and the real-only readout is untrustworthy, the
    engine emits no forecasts and degrades to yellow health instead."""
    # Extended 97-hour history so the honest 24h purge leaves test rows and
    # training succeeds before the gate trips (see
    # test_forecast_engine_trains_and_predicts_collapse).
    for symbol, prices in {
        "FLAT": [1.0] * 121,
        "DROP": [1.0] * 30 + [0.2] * 15 + [1.0] * 20 + [0.2] * 56,
        "DROP2": [1.0] * 30 + [0.2] * 15 + [1.0] * 20 + [0.2] * 56,
        "LATE": [1.0] * 30 + [2.0] * 35 + [4.0] * 56,
    }.items():
        asset = _seed_arc(session, symbol=symbol, prices=prices)
        for hour in range(0, 97):
            _seed_features(session, asset, hour, crash=symbol in ("DROP", "DROP2"))
    session.commit()

    engine = ForecastEngine()
    engine.settings.forecast_min_samples = 5
    engine.settings.forecast_gate_on_real_metrics = True
    monkeypatch.setattr(engine, "_real_metrics_untrustworthy", lambda: True)
    result = engine.run(session, decision_ts=T0 + timedelta(hours=120))
    session.commit()
    assert result["status"] == "gated"
    assert {
        "real_test_samples",
        "calibration_error",
        "calibration_error_real",
        "precision_at_10_real",
    } <= set(result["gate"])
    assert session.scalar(select(func.count()).select_from(models.Forecast)) == 0
    health = session.scalar(
        select(models.SystemHealth)
        .where(models.SystemHealth.component == "forecast")
        .order_by(models.SystemHealth.ts.desc())
    )
    assert health is not None and health.state == "yellow"
