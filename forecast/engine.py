from __future__ import annotations

import subprocess
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from time import monotonic
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from common.config import Settings, get_settings
from common.logging import get_logger
from common.time import ensure_utc, utc_now
from features.definitions import FEATURE_NAMES
from forecast.hazard import DiscreteHazardModel, HazardFit
from forecast.labels import (
    LABEL_COLLAPSE,
    LABEL_HOURS_TO_PEAK,
    LABEL_HOURS_TO_TROUGH,
    LABEL_IGNITION,
    LabelEngine,
    seed_labels_at_feature_timestamps,
)
from storage import models
from storage.repository import record_health, upsert_forecast

log = get_logger(__name__)

# The forecast model trains on the persisted point-in-time feature set —
# EXCEPT collapse_probability_24h, which is the model's OWN prior output
# (features/factory.py::_forecast_probability reads the latest Forecast row
# and persists it as a feature).  Feeding it back into training would let the
# model learn "my last collapse call" — a feedback loop that hides the real
# signal and is a textbook target leak.  It stays in the scoring feature set
# (the ensemble legitimately consumes it as the ML layer signal) but must
# never enter the training matrix.
#
# The remaining names include the narrative dev-activity proxies that feed the
# hype and catalyst scores: kol_velocity (distinct KOL channels mentioning the
# token in the trailing 24h), github_star_velocity, and hf_download_velocity
# (per-day star/download growth from the raw-evidence crawl history). It also
# includes rpc_pool_health, the effective health of the asset's chain RPC pool
# from persisted point-in-time snapshots, so degraded data access pulls
# probabilities toward an honest 50/50 baseline.  lifecycle_phase
# (0=seeding..4=collapse, 5=terminal) — the asset's position in the
# hype-lifecycle state machine at the label's decision time — which the
# survival layer conditions on so hazards are phase-dependent. Missing
# features at a label's decision time enter the matrix as 0.0 — never
# fabricated.
_LEAKAGE_FEATURES: frozenset[str] = frozenset(
    {
        "collapse_probability_24h",
        # The event-form scoring inputs are forecast OUTPUTS (the v2
        # forecaster's own p_event / gain / peak-time predictions),
        # published as features only so compute_scores can delegate to
        # the event priority form. A forecaster must never train on its
        # own predictions, so they stay out of the training matrix —
        # the same exclusion collapse_probability_24h has always had.
        "p_event",
        "expected_peak_gain_pct",
        "expected_hours_to_peak",
    }
)
FORECAST_FEATURE_NAMES: tuple[str, ...] = tuple(
    name for name in FEATURE_NAMES if name not in _LEAKAGE_FEATURES
)
VELOCITY_FEATURE_NAMES: tuple[str, ...] = (
    "kol_velocity",
    "github_star_velocity",
    "hf_download_velocity",
)

# Bounded write batch for the prediction loops. A forecast pass writes one
# Forecast row per asset; committing every batch keeps each write
# transaction short so the write-queue / ingestion writers interleave
# between batches instead of starving at the busy timeout for the whole
# pass (the write-lock monopoly diagnosed 2026-12-07: one session held a
# single write transaction from the first label flush to the final commit,
# across all training compute, and every other writer timed out for the
# pass's full duration).
_FORECAST_WRITE_BATCH_SIZE = 500

# A batch count alone does not bound the lock hold when a single unit
# is slow (live 2026-12-07: ~2 s per prediction for the feature-
# contribution explanations, so 500 predictions held the write lock
# ~17 min and system_health starved again). Prediction and label
# loops therefore ALSO commit whenever this much wall time has passed
# since the last commit, keeping every write transaction an order of
# magnitude inside the 30 s busy timeout other writers run with.
_FORECAST_WRITE_MAX_HOLD_SECONDS = 10.0

# Chunk size for the streamed label scans in the sample collectors
# (``_collect_samples`` here, ``_collect_event_samples`` in
# forecast/event_engine.py). The collectors aggregate label rows as
# bare column tuples in bounded chunks instead of materializing ORM
# entities: the legacy ``session.scalars(select(Label)...).all()``
# built the full entity list first — 9,947,779 Label entities on the
# merged DB, ~7.5M of them event-bookkeeping rows the v1 collector
# never reads — and that list (plus its identity-map weight) was the
# memory wall that OOM-killed the 2026-12-07 merged-DB forecast pass
# at ~9.7 GB anon RSS. The qualifying sample sets are small (140,230
# v1 points, ~126k event points on the merged DB); only the scan was
# unbounded.
_LABEL_STREAM_CHUNK_SIZE = 5000

# Numeric lifecycle_phase feature value -> phase slug for hazard conditioning.
# Rank 5 covers the terminal exits (DEAD / RUGGED / SURVIVOR), which share the
# same rank in the feature factory; a missing value means the asset had no
# lifecycle events yet, i.e. SEEDING by the state machine's own definition.
_PHASE_SLUGS: dict[int, str] = {
    0: "seeding",
    1: "ignition",
    2: "parabolic",
    3: "saturation",
    4: "collapse",
}


def _feature_default(name: str) -> float:
    """Use a neutral default for live data-layer health when history is absent."""
    return 1.0 if name == "rpc_pool_health" else 0.0


def _widen_probability(probability: float, rpc_pool_health: float) -> float:
    """Shrink a forecast toward 0.5 as the chain data layer degrades."""
    health = max(0.0, min(1.0, float(rpc_pool_health)))
    return 0.5 + (float(probability) - 0.5) * health


def _phase_slug(phase_value: float | None) -> str:
    if phase_value is None:
        return "seeding"
    rank = int(round(phase_value))
    return _PHASE_SLUGS.get(rank, "terminal")


def _is_dense_label_source(label_source: str) -> bool:
    """True when a sample's labels came from ``generate_dense_labels`` —
    linearly interpolated between observed market snapshots — rather than
    observed at a real snapshot time."""
    return label_source.startswith("dense-labels:")


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:  # noqa: BLE001 - not a git checkout; None is honest.
        return None


def _latest_training_run(session: Session, settings: Settings) -> models.BacktestRun | None:
    """Return the latest completed run owned by the forecast trainer."""
    return session.scalar(
        select(models.BacktestRun)
        .where(
            models.BacktestRun.model_version == settings.forecast_model_version,
            models.BacktestRun.status == "completed",
        )
        .order_by(models.BacktestRun.started_at.desc())
        .limit(1)
    )


def forecast_due(
    session: Session,
    *,
    now: datetime | None = None,
    settings: Settings | None = None,
) -> bool:
    """Return whether the forecast model should be retrained now.

    The first training pass is due immediately. Subsequent passes use the
    persisted completed training run rather than process-local state, so the
    APScheduler process and a separate worker agree on the cadence.
    """
    settings = settings or get_settings()
    if not settings.forecast_enabled:
        return False
    now = ensure_utc(now or utc_now())
    latest = _latest_training_run(session, settings)
    if latest is None:
        return True
    return now - ensure_utc(latest.started_at) >= timedelta(
        hours=settings.forecast_train_frequency_hours
    )


def run_forecast_if_due(
    session: Session,
    *,
    decision_ts: datetime | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Train once when the persisted forecast cadence has elapsed."""
    settings = settings or get_settings()
    if not forecast_due(session, settings=settings):
        return {"status": "skipped", "reason": "not_due"}
    result = ForecastEngine().run(session, decision_ts=decision_ts)
    result["scheduled"] = True
    return result


def run_forecast_inference(
    session: Session,
    *,
    decision_ts: datetime | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Inference-only pass: refresh Forecast rows from the persisted model.

    Ticket 1 step 4 (M2): Forecast rows used to be written only inside the
    training run, so between 24h-cadence retrains the scoring path served a
    frozen probability computed from the then-latest features. The persisted
    model passed the real-metrics gate when it was saved (the gate runs
    before persistence in ForecastEngine.run), so reusing it for inference
    on the scan cadence is consistent with the training path's own trust
    decision.
    """
    settings = settings or get_settings()
    if not settings.forecast_enabled:
        return {"status": "disabled"}
    from forecast.persistence import load_model

    model = load_model()
    if model is None:
        return {"status": "no_model", "forecasts": 0}
    decision_ts = ensure_utc(decision_ts or utc_now())
    predicted = ForecastEngine()._predict(session, model, decision_ts)
    return {"status": "ok", "forecasts": len(predicted), "inference_only": True}


def run_forecast_cycle(
    session: Session,
    *,
    decision_ts: datetime | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Scan-cadence entry point: train when due, otherwise infer.

    Training still runs on its persisted cadence (and predicts as part of
    the run); every other scan refreshes Forecast rows from the persisted
    model so probabilities track current features instead of freezing at
    the last training run.
    """
    settings = settings or get_settings()
    if forecast_due(session, settings=settings):
        result = ForecastEngine().run(session, decision_ts=decision_ts)
        result["scheduled"] = True
        return result
    return run_forecast_inference(session, decision_ts=decision_ts, settings=settings)


def maybe_run_forecast() -> dict[str, Any]:
    """Cadence-gated forecast pass for worker loops and APScheduler."""
    from storage.database import SessionLocal

    with SessionLocal() as session:
        if not forecast_due(session):
            return {"status": "skipped", "reason": "not_due"}
        try:
            result = ForecastEngine().run(session)
            session.commit()
            result["scheduled"] = True
            return result
        except Exception as exc:  # noqa: BLE001 - scheduled jobs must not kill the worker.
            session.rollback()
            with session.begin():
                record_health(
                    session,
                    component="forecast",
                    state="red",
                    message=str(exc),
                    error_count=1,
                )
            log.exception("forecast_training_failed", error=str(exc))
            return {"status": "error", "error": str(exc)}


# Health component used both as the run marker for the calibration-gap check
# and as the alert-cooldown marker (the last red row).
CALIBRATION_GAP_HEALTH_COMPONENT = "forecast_calibration"


def _cal_gap_push_due(session: Session, now: datetime, cooldown_hours: float) -> bool:
    """True when the last red calibration-gap row is older than the cooldown
    (or there is none), so a persistently biased model cannot spam the same
    warning every training pass."""
    last_red = session.scalar(
        select(models.SystemHealth)
        .where(
            models.SystemHealth.component == CALIBRATION_GAP_HEALTH_COMPONENT,
            models.SystemHealth.state == "red",
        )
        .order_by(models.SystemHealth.ts.desc())
        .limit(1)
    )
    if last_red is None or last_red.ts is None:
        return True
    return now - ensure_utc(last_red.ts) >= timedelta(hours=cooldown_hours)


def check_calibration_gap(
    session: Session,
    *,
    blended_cal: float,
    real_cal: float,
    real_test_samples: float,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compare real-only vs blended test calibration error and warn on bias.

    The gap is ``real_cal - blended_cal``: a positive value past the threshold
    means interpolated (dense) labels in the test set look better calibrated
    than the model actually is on observed outcomes — the sign of growing
    label-interpolation bias. Records a ``component:forecast_calibration``
    health row every pass (``ok`` green or ``red`` when over the threshold) so
    Feed Health surfaces the state, and pushes a ntfy warning at most once per
    cooldown window (deduped against the last red row, evaluated *before* this
    pass writes its own row). Called from the training path after metrics are
    computed, so every driving loop (scheduler, worker, ``python -m engine``)
    gets the check for free.
    """
    settings = settings or get_settings()
    gap = real_cal - blended_cal
    if real_test_samples < settings.forecast_cal_gap_min_samples:
        record_health(
            session,
            component=CALIBRATION_GAP_HEALTH_COMPONENT,
            state="ok",
            message=(
                f"calibration gap n/a: {real_test_samples:.0f} real test samples "
                f"< min {settings.forecast_cal_gap_min_samples:.0f}"
            ),
        )
        return {"status": "skipped", "reason": "insufficient_real_samples", "gap": gap}
    over = gap >= settings.forecast_cal_gap_threshold
    state = "red" if over else "ok"
    # Evaluate the cooldown gate BEFORE writing this pass's health row, or the
    # just-written red row would suppress its own push (the parity bug).
    push_due = over and _cal_gap_push_due(
        session, utc_now(), settings.forecast_cal_gap_cooldown_hours
    )
    record_health(
        session,
        component=CALIBRATION_GAP_HEALTH_COMPONENT,
        state=state,
        message=(
            f"gap={gap:.3f} (real-only cal {real_cal:.3f} vs blended "
            f"{blended_cal:.3f}, threshold {settings.forecast_cal_gap_threshold:.3f})"
        ),
        error_count=1 if over else 0,
    )
    if not over:
        return {"status": "ok", "gap": gap}
    pushed = False
    if push_due:
        from ops.notifier import notify_calibration_bias

        pushed = notify_calibration_bias(
            gap,
            blended_cal,
            real_cal,
            real_test_samples,
            threshold=settings.forecast_cal_gap_threshold,
            settings=settings,
        )
    return {"status": "red", "gap": gap, "pushed": pushed, "cooldown": not push_due}


@dataclass(frozen=True)
class Sample:
    asset_id: int
    ts: datetime
    features: dict[str, float]
    y_ignition: int
    y_collapse: int
    # Where the labels at this (asset, ts) came from: "forecast:{version}"
    # (observed at real market snapshot times), "feature-aligned:{version}"
    # (real prices aligned to feature timestamps), or "dense-labels:{version}"
    # (linearly interpolated between snapshots). Used to report TEST metrics on
    # real-only samples; dense labels stay in TRAINING either way.
    label_source: str = ""
    # When this sample's label outcome became fully determined: the event's
    # resolution time (decision ts + the later of hours-to-peak /
    # hours-to-trough) when the event fired, or the censoring time when it
    # did not. The training split derives its embargo from this span, not
    # from a global window constant. None = span unknown (samples built
    # outside _collect_samples); the split then falls back to
    # ts + the configured forward window, the legacy rule.
    event_end: datetime | None = None


@dataclass(frozen=True)
class ForecastModel:
    ignition: HistGradientBoostingClassifier | None
    collapse: HistGradientBoostingClassifier | None
    ignition_calibrator: IsotonicRegression | None
    collapse_calibrator: IsotonicRegression | None
    hazard: HazardFit
    peak_hazard: HazardFit
    # Phase-conditioned survival fits: time-to-collapse / time-to-peak learned
    # separately for samples observed in each lifecycle phase, so an asset in
    # COLLAPSE gets a fast-collapse curve while a SEEDING asset gets the
    # long-tailed one. Predict falls back to the global fits for phases with no
    # training data.
    hazards_by_phase: dict[str, HazardFit]
    peak_hazards_by_phase: dict[str, HazardFit]
    calibrated: bool


class ForecastEngine:
    """Phase-3 prediction layer.

    Labels outcomes from market history, trains gradient-boosting classifiers on
    persisted point-in-time features with a purged time split, calibrates
    probabilities with isotonic regression, fits a hand-built discrete hazard
    model, and writes per-asset Forecast rows. Degrades honestly: with too few
    labeled samples it trains nothing and says so.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        # Test-set metrics from the most recent _train call (blended + the
        # real-only readout), surfaced in run()'s response.
        self._last_metrics: dict[str, float] = {}

    def run(self, session: Session, *, decision_ts: datetime | None = None) -> dict[str, Any]:
        decision_ts = ensure_utc(decision_ts or utc_now())
        if not self.settings.forecast_enabled:
            return {"status": "disabled"}
        label_counts = LabelEngine().generate(session, decision_ts=decision_ts)
        # Transaction discipline for the whole pass (2026-12-07 stall fix):
        # each label sub-pass commits as its own short transaction, and the
        # assembly / training compute below never sits inside an open write
        # transaction. Previously every sub-pass only flushed, so the write
        # transaction opened at the first flush stayed open across all
        # compute until the caller's single final commit — monopolizing the
        # SQLite write lock for the pass's full duration while every other
        # writer (write queue, ingestion) starved at the busy timeout.
        # Committed content is unchanged: the same rows the final commit
        # used to land, landed at these boundaries instead.
        session.commit()
        # Bootstrap labels at feature timestamps to bridge the gap between
        # when features are generated and when labels exist.  This is the
        # critical fix that unblocks ML training.
        try:
            bootstrap = seed_labels_at_feature_timestamps(session, decision_ts=decision_ts)
            label_counts["bootstrap_ignition"] = bootstrap.get("ignition", 0)
            label_counts["bootstrap_collapse"] = bootstrap.get("collapse", 0)
            label_counts["bootstrap_decision_points"] = bootstrap.get("decision_points", 0)
        except Exception:  # noqa: BLE001 - bootstrap labels are additive, never block training.
            pass
        session.commit()
        # Also generate dense labels from interpolated market snapshots to
        # accelerate training data accumulation (unblocks the ML model faster).
        try:
            from data_lake.labels import generate_dense_labels

            dense_counts = generate_dense_labels(session, decision_ts=decision_ts)
            label_counts["dense_ignition"] = dense_counts.get("ignition", 0)
            label_counts["dense_collapse"] = dense_counts.get("collapse", 0)
            label_counts["total_decision_points"] = dense_counts.get("total_decision_points", 0)
        except Exception:  # noqa: BLE001 - dense labels are additive, never block training.
            pass
        session.commit()
        # Event-based labels (additive, version-separated): decision points
        # resolved over the variable event horizon instead of the fixed 24h
        # window. Failure-isolated like the passes above; the generator is
        # imported lazily so its absence can never break v1 training.
        event_label_counts: dict[str, Any] | None = None
        try:
            from forecast.labels import generate_event_labels

            event_label_counts = generate_event_labels(session, decision_ts=decision_ts)
        except Exception:  # noqa: BLE001 - event labels are additive, never block training.
            pass
        session.commit()
        samples = self._collect_samples(session, decision_ts)
        # Assembly is read-only and the samples are plain dataclasses:
        # committing here closes the read snapshot so the training compute
        # below runs outside any transaction this session holds (WAL
        # readers never block writers, and no write is pending).
        session.commit()
        if len(samples) < self.settings.forecast_min_samples:
            record_health(
                session,
                component="forecast",
                state="yellow",
                message=(
                    f"{len(samples)} labeled samples < min "
                    f"{self.settings.forecast_min_samples}; model not trained"
                ),
            )
            return {
                "status": "insufficient_data",
                "samples": len(samples),
                "labels": label_counts,
                **({"event_labels": event_label_counts} if event_label_counts is not None else {}),
            }
        model = self._train(session, samples, decision_ts)
        # _train's only writes are its closing metrics rows
        # (_persist_metrics); commit them now so the prediction phase does
        # not extend that write transaction across its whole loop.
        session.commit()
        if model is None:
            record_health(
                session,
                component="forecast",
                state="yellow",
                message="train/test split too small; model not trained",
            )
            return {"status": "insufficient_data", "samples": len(samples)}
        # Real-only readout gate: when enabled, don't trust the *blended*
        # metrics (which dense-label interpolation can inflate) and instead
        # refuse to emit production forecasts unless the model is trustworthy
        # on real observed samples. Degrades to yellow health so the operator
        # sees the reason, and skips prediction entirely.
        if self._real_metrics_untrustworthy():
            readout = self._real_metrics_readout()
            record_health(
                session,
                component="forecast",
                state="yellow",
                message=(
                    f"forecast gated on real-only metrics: "
                    f"real_test_samples={readout['real_test_samples']:.0f} (< min "
                    f"{self.settings.forecast_gate_min_real_samples:.0f}) or "
                    f"real-only cal {readout['calibration_error_real']:.3f} > cap "
                    f"{self.settings.forecast_gate_max_real_cal_error:.3f}"
                ),
            )
            return {
                "status": "gated",
                "samples": len(samples),
                "labels": label_counts,
                "metrics": dict(self._last_metrics),
                "gate": readout,
            }
        predicted = self._predict(session, model, decision_ts)

        # Model persistence: save trained model to disk and compare with
        # previous version.  If the new model is significantly worse, log
        # a warning (rollback is operator-initiated to avoid accidental data
        # loss from automated flip-flopping).
        try:
            from forecast.persistence import (
                compare_models,
                get_model_versions,
                save_model,
            )

            save_model(
                model,
                version=self.settings.forecast_model_version,
                metrics=self._last_metrics,
            )
            # Compare with the previous version's metrics
            prev_versions = get_model_versions()
            if len(prev_versions) >= 2:
                prev_metrics = prev_versions[1].get("metrics", {})
                if prev_metrics:
                    comparison = compare_models(self._last_metrics, prev_metrics)
                    if comparison["verdict"] == "rollback":
                        log.warning(
                            "forecast_model_regression",
                            reasons=comparison["reasons"],
                            regressions=comparison["regressions"],
                        )
                        record_health(
                            session,
                            component="forecast",
                            state="yellow",
                            message=(
                                f"model regression detected: {'; '.join(comparison['reasons'])}"
                            ),
                        )
                    else:
                        log.info(
                            "forecast_model_version_compared",
                            verdict=comparison["verdict"],
                            improvements=comparison["improvements"],
                        )
        except Exception:  # noqa: BLE001
            pass  # persistence is best-effort, never blocks training

        record_health(
            session,
            component="forecast",
            state="ok",
            message=f"{len(predicted)} forecasts, {len(samples)} labeled samples",
        )
        # Calibration-bias guard: compare the real-only vs blended test
        # calibration error and warn (via health + ntfy) when dense-label
        # interpolation is widening the gap past the threshold.
        cal_gap = check_calibration_gap(
            session,
            blended_cal=float(self._last_metrics.get("calibration_error", 0.0)),
            real_cal=float(self._last_metrics.get("calibration_error_real", 0.0)),
            real_test_samples=float(self._last_metrics.get("real_test_samples", 0.0)),
            settings=self.settings,
        )
        result: dict[str, Any] = {
            "status": "ok",
            "samples": len(samples),
            "forecasts": len(predicted),
            "labels": label_counts,
            "metrics": dict(self._last_metrics),
            "calibration_gap": cal_gap,
        }
        if event_label_counts is not None:
            result["event_labels"] = event_label_counts
        # Close out this pass's own health writes before the event pass:
        # its assembly + training compute must not sit inside the write
        # transaction these record_health calls opened.
        session.commit()
        # Event-based forecaster (additive, failure-isolated): trains on the
        # completed event labels generated above and writes v2-versioned
        # Forecast rows alongside the v1 rows from this run.
        try:
            from forecast.event_engine import EventForecastEngine

            result["event_forecast"] = EventForecastEngine().run(session, decision_ts=decision_ts)
        except Exception:  # noqa: BLE001 - event forecasts never block v1.
            pass
        return result

    # ------------------------------------------------------------------ dataset

    def _collect_samples(self, session: Session, decision_ts: datetime) -> list[Sample]:
        forward = timedelta(hours=self.settings.forecast_forward_hours)
        targets: dict[tuple[int, datetime], dict[str, int]] = defaultdict(dict)
        sources: dict[tuple[int, datetime], str] = {}
        # The event span of each decision point: the later of its persisted
        # hours-to-peak / hours-to-trough. The label pair is only fully
        # determined once both extremes of the forward path are observed,
        # so this is when the sample's outcome actually resolves.
        event_hours: dict[tuple[int, datetime], float] = {}
        # Streamed, column-only scan (2026-12-08 memory-wall fix; see
        # _LABEL_STREAM_CHUNK_SIZE). Only the four label types aggregated
        # here are selected — the legacy scan loaded every label row as
        # an ORM entity and skipped the rest — and the rows arrive as
        # bare tuples in bounded chunks, so no entity list and no
        # identity-map population is ever built. ORDER BY id pins the
        # scan to the legacy rowid order, so the three dicts (whose
        # insertion order the sample sequence inherits) are populated
        # exactly as the entity scan populated them.
        with session.execute(
            select(
                models.Label.asset_id,
                models.Label.ts,
                models.Label.label_type,
                models.Label.label_value,
                models.Label.label_source,
            )
            .where(
                models.Label.observed_at <= decision_ts,
                models.Label.label_type.in_(
                    (
                        LABEL_IGNITION,
                        LABEL_COLLAPSE,
                        LABEL_HOURS_TO_PEAK,
                        LABEL_HOURS_TO_TROUGH,
                    )
                ),
            )
            .order_by(models.Label.id)
            .execution_options(stream_results=True, yield_per=_LABEL_STREAM_CHUNK_SIZE)
        ) as label_rows:
            for asset_id, raw_ts, label_type, label_value, label_source in label_rows:
                key = (asset_id, ensure_utc(raw_ts))
                if label_type in (LABEL_HOURS_TO_PEAK, LABEL_HOURS_TO_TROUGH):
                    try:
                        hours = float(label_value)
                    except (TypeError, ValueError):
                        continue
                    event_hours[key] = max(event_hours.get(key, 0.0), hours)
                    continue
                if label_type not in (LABEL_IGNITION, LABEL_COLLAPSE):
                    continue
                targets[key][label_type] = 1 if label_value == "1" else 0
                if label_source:
                    sources[key] = label_source
        samples: list[Sample] = []
        for (asset_id, ts), values in targets.items():
            if ts + forward > decision_ts:
                continue
            if LABEL_IGNITION not in values or LABEL_COLLAPSE not in values:
                continue
            features = self._features_at(session, asset_id, ts)
            if not features:
                continue
            fired = values[LABEL_IGNITION] == 1 or values[LABEL_COLLAPSE] == 1
            span_hours = event_hours.get((asset_id, ts))
            if fired and span_hours is not None:
                event_end = ts + timedelta(hours=span_hours)
            else:
                # A negative (or uninstrumented) sample's outcome is only
                # determined when observation ends — its censoring time,
                # which under the current label generation is the full
                # forward window (the gate above has already required that
                # window to elapse by decision_ts).
                event_end = ts + forward
            samples.append(
                Sample(
                    asset_id=asset_id,
                    ts=ts,
                    features=features,
                    y_ignition=values[LABEL_IGNITION],
                    y_collapse=values[LABEL_COLLAPSE],
                    label_source=sources.get((asset_id, ts), ""),
                    event_end=event_end,
                )
            )
        return samples

    def _features_at(self, session: Session, asset_id: int, ts: datetime) -> dict[str, float]:
        rows = session.scalars(
            select(models.Feature).where(
                models.Feature.asset_id == asset_id,
                models.Feature.decision_ts == ts,
                models.Feature.missing_flag.is_(False),
            )
        ).all()
        return {row.feature_name: float(row.feature_value) for row in rows}

    # ------------------------------------------------------------------- train

    def _training_split(self, samples: list[Sample]) -> tuple[list[Sample], list[Sample]] | None:
        """Chronological 70/30 split with a per-asset, per-sample embargo.

        A sample's label is the asset's outcome over its event span
        ``[ts, event_end)`` — from the decision point to the moment the
        outcome is fully determined (the event's peak/trough resolution,
        or the censoring time for negatives) — so a test label leaks iff
        its span overlaps a train span *for the same asset*: labels are
        computed from each asset's own price history, and features are
        point-in-time at ``ts``, so overlapping spans across *different*
        assets share no price data and are not leakage.

        The embargo is derived from each train sample's ACTUAL span, not
        from a global constant. ``event_end`` is populated at collection
        from the persisted hours-to-peak / hours-to-trough labels; samples
        without span information fall back to ``ts + forward``, which makes
        the rule byte-for-byte the old fixed-window embargo for legacy
        samples. A flat 24h embargo would leak for a train sample whose
        event took three weeks to resolve; a flat 1008h embargo would
        purge test rows behind train events that resolved in 45 minutes.

        Because the split is chronological (every train ``ts`` is ``<=``
        every test ``ts``) and decision points are unique per asset, a
        test span ``[t, e_t)`` overlaps a same-asset train span
        ``[s, e_s)`` iff ``t < e_s`` — the ``s < e_t`` half of the overlap
        condition is automatic since ``s <= t < e_t`` for any positive
        test span, and a zero-length test span at ``t`` can only share
        data with a train span starting at ``t`` itself, which uniqueness
        rules out. The check therefore reduces exactly to ``t >=`` the
        maximum train span end for that asset — no approximation. If the
        embargo still empties the test set, the honest answer stays
        ``None``: there is no fallback that restores embargoed rows.
        """
        samples = sorted(samples, key=lambda sample: sample.ts)
        split = max(1, int(len(samples) * 0.7))
        train, test = samples[:split], samples[split:]
        if len(train) < 5 or not test:
            return None
        forward = timedelta(hours=self.settings.forecast_forward_hours)

        def span_end(sample: Sample) -> datetime:
            return sample.event_end if sample.event_end is not None else sample.ts + forward

        embargo_end: dict[int, datetime] = {}
        for sample in train:
            end = span_end(sample)
            embargo_end[sample.asset_id] = max(embargo_end.get(sample.asset_id, end), end)
        purged = [
            sample
            for sample in test
            if sample.asset_id not in embargo_end or sample.ts >= embargo_end[sample.asset_id]
        ]
        if not purged:
            # No test samples survive the embargo: the honest answer is "no
            # test set", NOT silently restoring the unpurged (leaking) rows.
            return None
        return train, purged

    def _train(
        self, session: Session, samples: list[Sample], decision_ts: datetime
    ) -> ForecastModel | None:
        split = self._training_split(samples)
        if split is None:
            return None
        train, test = split

        train_x = self._matrix(train)
        test_x = self._matrix(test)
        train_ignition = np.array([sample.y_ignition for sample in train])
        train_collapse = np.array([sample.y_collapse for sample in train])
        test_collapse = np.array([sample.y_collapse for sample in test])

        ignition_model = self._fit_classifier(train_x, train_ignition)
        collapse_model = self._fit_classifier(train_x, train_collapse)
        if ignition_model is None or collapse_model is None:
            return None

        ignition_probs = ignition_model.predict_proba(test_x)[:, 1]
        collapse_probs = collapse_model.predict_proba(test_x)[:, 1]
        # Calibration is fit on CROSS-FITTED training predictions/labels only;
        # the untouched test predictions are transformed for metric evaluation
        # (H20). Fitting on the classifier's own in-sample training
        # predictions is optimistic (it saw those labels) and the learned
        # mapping does not transfer out-of-sample: on the Nov 20 run it made
        # test calibration WORSE than the raw probabilities (0.343 vs 0.314).
        train_ignition_oof = self._cross_fitted_probabilities(train_x, train_ignition)
        train_collapse_oof = self._cross_fitted_probabilities(train_x, train_collapse)
        ignition_calibrator, calibrated_ignition = self._calibrate(
            train_ignition_oof, train_ignition, ignition_probs
        )
        collapse_calibrator, calibrated_collapse = self._calibrate(
            train_collapse_oof, train_collapse, collapse_probs
        )

        hazard = self._fit_hazard(session, samples)
        peak_hazard = self._fit_peak_hazard(session, samples)
        hazards_by_phase = self._fit_phase_hazards(session, samples)
        peak_hazards_by_phase = self._fit_phase_peak_hazards(session, samples)
        # Real-only readout: the same precision/calibration computed on TEST
        # samples whose labels were observed at real market snapshots (the
        # dense-labels source is the interpolated one). Dense labels stay in
        # TRAINING — this is purely a test-set quality check, so interpolated
        # samples can't mask whether the model works on observed outcomes.
        real_idx = [
            index
            for index, sample in enumerate(test)
            if not _is_dense_label_source(sample.label_source)
        ]
        real_probs = calibrated_collapse[real_idx]
        real_labels = test_collapse[real_idx]
        metrics = {
            "precision_at_10": self._precision_at_k(calibrated_collapse, test_collapse, 10),
            "calibration_error": self._calibration_error(calibrated_collapse, test_collapse),
            "precision_at_10_real": (
                self._precision_at_k(real_probs, real_labels, 10) if real_idx else 0.0
            ),
            "calibration_error_real": (
                self._calibration_error(real_probs, real_labels) if real_idx else 1.0
            ),
            "real_test_samples": float(len(real_idx)),
            "collapse_rate_test": float(test_collapse.mean()) if len(test_collapse) else 0.0,
            "median_lead_time_hours": self._median_lead_time(
                session, samples=test, probs=calibrated_collapse, labels=test_collapse
            ),
            "samples": float(len(samples)),
            "test_samples": float(len(test)),
            "hazard.phases_fit": float(len(hazards_by_phase)),
        }
        # Persist the phase-conditioned survival curves so the Backtest & Drift
        # UI can show how expected time-to-collapse / time-to-peak differs by
        # lifecycle phase.
        for slug, fit in sorted(hazards_by_phase.items()):
            if fit.mean_time_to_collapse is not None:
                metrics[f"hazard.{slug}.mean_hours_to_collapse"] = fit.mean_time_to_collapse
        for slug, fit in sorted(peak_hazards_by_phase.items()):
            if fit.mean_time_to_peak is not None:
                metrics[f"hazard.{slug}.mean_hours_to_peak"] = fit.mean_time_to_peak
        drift = self._assess_drift(
            session,
            samples=test,
            probs=calibrated_collapse,
            labels=test_collapse,
            decision_ts=decision_ts,
        )
        for key, value in drift["measures"].items():
            if isinstance(value, int | float):
                metrics[f"drift.{key}"] = float(value)
        metrics["drift.status"] = {
            "insufficient_trailing": -1.0,
            "ok": 0.0,
            "drift": 1.0,
            "severe_drift": 2.0,
        }[drift["status"]]
        self._last_metrics = dict(metrics)
        self._persist_metrics(session, samples=samples, decision_ts=decision_ts, metrics=metrics)

        return ForecastModel(
            ignition=ignition_model,
            collapse=collapse_model,
            ignition_calibrator=ignition_calibrator,
            collapse_calibrator=collapse_calibrator,
            hazard=hazard,
            peak_hazard=peak_hazard,
            hazards_by_phase=hazards_by_phase,
            peak_hazards_by_phase=peak_hazards_by_phase,
            calibrated=True,
        )

    def _evaluate_ab_variant(
        self,
        session: Session,
        *,
        train: list[Sample],
        test: list[Sample],
        masked_features: set[str] | frozenset[str],
    ) -> dict[str, float] | None:
        """Fit one A/B classifier variant on an identical purged split."""
        train_x = self._matrix(train, masked_features=masked_features)
        test_x = self._matrix(test, masked_features=masked_features)
        train_labels = np.array([sample.y_collapse for sample in train])
        test_labels = np.array([sample.y_collapse for sample in test])
        ignition_classifier = self._fit_classifier(
            train_x, np.array([sample.y_ignition for sample in train])
        )
        classifier = self._fit_classifier(train_x, train_labels)
        if ignition_classifier is None or classifier is None:
            return None
        probabilities = classifier.predict_proba(test_x)[:, 1]
        # Same train-only calibration discipline as _train: fit on
        # cross-fitted training predictions/labels, transform the untouched
        # test predictions.
        train_probabilities = self._cross_fitted_probabilities(train_x, train_labels)
        _, calibrated = self._calibrate(train_probabilities, train_labels, probabilities)
        return {
            "precision_at_10": self._precision_at_k(
                calibrated, test_labels, min(10, len(test_labels))
            ),
            "calibration_error": self._calibration_error(calibrated, test_labels),
            "median_lead_time_hours": self._median_lead_time(
                session, samples=test, probs=calibrated, labels=test_labels
            ),
        }

    def _persist_velocity_ab_metrics(
        self,
        session: Session,
        *,
        samples: list[Sample],
        decision_ts: datetime,
        variants: dict[str, dict[str, float]],
        delta: dict[str, float],
    ) -> int:
        model_version = f"{self.settings.forecast_model_version}-velocity-ab"
        run = models.BacktestRun(
            cutoff_start=min(sample.ts for sample in samples),
            cutoff_end=decision_ts,
            config_json={
                "experiment": "velocity_features_ab",
                "masked_features": list(VELOCITY_FEATURE_NAMES),
                "forward_hours": self.settings.forecast_forward_hours,
            },
            git_sha=_git_sha(),
            model_version=model_version,
            status="completed",
        )
        session.add(run)
        session.flush()
        for variant, metrics in variants.items():
            for name, value in metrics.items():
                session.add(
                    models.BacktestResult(
                        run_id=run.id,
                        metric_name=f"forecast_ab.{variant}.{name}",
                        metric_value=float(value),
                        chain_slug=None,
                        details_json={},
                    )
                )
        for name, value in delta.items():
            session.add(
                models.BacktestResult(
                    run_id=run.id,
                    metric_name=f"forecast_ab.delta.{name}",
                    metric_value=float(value),
                    chain_slug=None,
                    details_json={"direction": "velocity_masked_minus_full"},
                )
            )
        session.flush()
        return run.id

    def run_velocity_ab_experiment(
        self, session: Session, *, decision_ts: datetime | None = None
    ) -> dict[str, Any]:
        """Compare full versus velocity-masked training on one labeled corpus.

        Both variants use the same point-in-time samples, chronological split,
        purge window, classifier settings, calibration procedure, and metrics.
        The experiment never changes production Forecast rows; it persists an
        auditable ``forecast_ab`` BacktestRun and metric set instead.
        """
        decision_ts = ensure_utc(decision_ts or utc_now())
        if not self.settings.forecast_enabled:
            return {"status": "disabled"}
        label_counts = LabelEngine().generate(session, decision_ts=decision_ts)
        samples = self._collect_samples(session, decision_ts)
        if len(samples) < self.settings.forecast_min_samples:
            return {
                "status": "insufficient_data",
                "samples": len(samples),
                "labels": label_counts,
            }
        split = self._training_split(samples)
        if split is None:
            return {"status": "insufficient_data", "samples": len(samples)}
        train, test = split
        variants = {
            "full": self._evaluate_ab_variant(
                session, train=train, test=test, masked_features=frozenset()
            ),
            "velocity_masked": self._evaluate_ab_variant(
                session,
                train=train,
                test=test,
                masked_features=frozenset(VELOCITY_FEATURE_NAMES),
            ),
        }
        if variants["full"] is None or variants["velocity_masked"] is None:
            return {
                "status": "insufficient_data",
                "samples": len(samples),
                "test_samples": len(test),
            }
        full = variants["full"]
        masked = variants["velocity_masked"]
        delta = {name: masked[name] - full[name] for name in full}
        run_id = self._persist_velocity_ab_metrics(
            session,
            samples=samples,
            decision_ts=decision_ts,
            variants={"full": full, "velocity_masked": masked},
            delta=delta,
        )
        return {
            "status": "ok",
            "run_id": run_id,
            "samples": len(samples),
            "train_samples": len(train),
            "test_samples": len(test),
            "masked_features": list(VELOCITY_FEATURE_NAMES),
            "full": full,
            "velocity_masked": masked,
            "delta": delta,
        }

    @staticmethod
    def _fit_classifier(x: np.ndarray, y: np.ndarray) -> HistGradientBoostingClassifier | None:
        if len(np.unique(y)) < 2:
            return None
        model = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.08, max_depth=3, random_state=42
        )
        model.fit(x, y)
        return model

    @staticmethod
    def _cross_fitted_probabilities(
        x: np.ndarray, y: np.ndarray, *, n_folds: int = 5
    ) -> np.ndarray:
        """Out-of-fold predicted probabilities for TRAIN rows.

        Contiguous chronological folds: the training matrix is already in
        decision-time order, so each fold's model trains on the other folds
        and predicts the held-out block. Five folds, selected on train-only
        nested calibration error over 5 vs 10 (collapse tied, ignition
        clearly 5; the test-set gap between the two is inside this metric's
        noise at n=335, so the train-only signal governs).
        """
        n = len(y)
        if n < n_folds:
            model = ForecastEngine._fit_classifier(x, y)
            return model.predict_proba(x)[:, 1] if model is not None else np.zeros(n)
        edges = np.linspace(0, n, n_folds + 1).astype(int)
        oof = np.zeros(n)
        for fold in range(n_folds):
            lo, hi = int(edges[fold]), int(edges[fold + 1])
            mask = np.ones(n, dtype=bool)
            mask[lo:hi] = False
            model = ForecastEngine._fit_classifier(x[mask], y[mask])
            if model is None:
                # Single-class complement: fall back to its base rate.
                oof[lo:hi] = float(y[mask].mean()) if mask.any() else 0.0
            else:
                oof[lo:hi] = model.predict_proba(x[lo:hi])[:, 1]
        return oof

    @staticmethod
    def _calibrate(
        fit_probs: np.ndarray, fit_labels: np.ndarray, transform_probs: np.ndarray
    ) -> tuple[IsotonicRegression, np.ndarray]:
        """Fit isotonic calibration on TRAIN predictions only, apply to TEST.

        The calibrator must never be fit on test labels: fitting on the same
        (probs, labels) pair that the metrics are computed over is
        self-calibration and drives calibration_error toward zero by
        construction. Callers pass CROSS-FITTED training predictions (see
        :meth:`_cross_fitted_probabilities`): in-sample training predictions
        are optimistic (the classifier saw those labels) and the mapping they
        produce does not transfer out-of-sample.
        """
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(fit_probs, fit_labels)
        calibrated = calibrator.predict(transform_probs)
        # Isotonic outputs a step function: many distinct raw probabilities
        # collapse onto one calibrated level, and _precision_at_k then breaks
        # those ties arbitrarily (np.argsort is not stable), so the top-10 can
        # change even though isotonic is monotone. A negligible epsilon
        # ordered by the raw probability restores the classifier's own
        # ranking inside each step without moving any bin mean (<= 1e-9).
        # NOTE: _model_probability applies the stored calibrator directly at
        # predict time, so this only affects the in-training metric readout;
        # stored probabilities are the plain isotonic values.
        return calibrator, np.clip(
            calibrated + 1e-9 * np.asarray(transform_probs, dtype=float), 0.0, 1.0
        )

    def _matrix(
        self,
        samples: list[Sample],
        *,
        masked_features: set[str] | frozenset[str] = frozenset(),
    ) -> np.ndarray:
        return np.array(
            [
                [
                    _feature_default(name)
                    if name in masked_features
                    else sample.features.get(name, _feature_default(name))
                    for name in FORECAST_FEATURE_NAMES
                ]
                for sample in samples
            ],
            dtype=float,
        )

    def _event_cap_hours(self) -> float:
        """The event censoring cap in hours (``forecast_event_cap_hours``,
        1008h = 6 weeks). The hazard fits are parameterized by this cap —
        a censoring boundary, not a prediction window: event times are
        measured at their true elapsed times up to the cap, and non-events
        are censored at the cap. Falls back to 1008 when the setting is
        absent (pre-merge branches without the S01 config field)."""
        cap = getattr(self.settings, "forecast_event_cap_hours", 1008)
        return max(1.0, float(cap or 1008))

    def _fit_hazard(self, session: Session, samples: list[Sample]) -> HazardFit:
        cap_hours = self._event_cap_hours()
        times: list[float] = []
        events: list[bool] = []
        for sample in samples:
            events.append(sample.y_collapse == 1)
            if sample.y_collapse == 1:
                trough_hours = self._trough_hours(session, sample.asset_id, sample.ts)
                times.append(trough_hours if trough_hours is not None else cap_hours)
            else:
                times.append(cap_hours)
        return DiscreteHazardModel(int(cap_hours)).fit(times, events)

    def _fit_phase_hazards(self, session: Session, samples: list[Sample]) -> dict[str, HazardFit]:
        """One time-to-collapse survival fit per lifecycle phase.

        Samples are bucketed by the asset's lifecycle phase at the label's
        decision time (``lifecycle_phase`` feature; missing = SEEDING), so each
        phase learns its own empirical hazard curve: a token already in COLLAPSE
        decays on a fast curve, a SEEDING token on the long tail.
        """
        buckets: dict[str, list[Sample]] = defaultdict(list)
        for sample in samples:
            buckets[_phase_slug(sample.features.get("lifecycle_phase"))].append(sample)
        return {slug: self._fit_hazard(session, bucket) for slug, bucket in buckets.items()}

    def _fit_phase_peak_hazards(
        self, session: Session, samples: list[Sample]
    ) -> dict[str, HazardFit]:
        """Same phase conditioning for the time-to-peak survival fit."""
        buckets: dict[str, list[Sample]] = defaultdict(list)
        for sample in samples:
            buckets[_phase_slug(sample.features.get("lifecycle_phase"))].append(sample)
        return {slug: self._fit_peak_hazard(session, bucket) for slug, bucket in buckets.items()}

    def _peak_hours(self, session: Session, asset_id: int, ts: datetime) -> float | None:
        cap = timedelta(hours=self._event_cap_hours())
        from backtest.runner import point_in_time_market_rows

        rows = [
            row
            for row in point_in_time_market_rows(session, asset_id=asset_id, decision_ts=ts + cap)
            if row.price_usd is not None
            and ensure_utc(row.ts) > ts
            and ensure_utc(row.ts) <= ts + cap
        ]
        if not rows:
            return None
        peak = max(rows, key=lambda row: float(row.price_usd or 0.0))
        return max(0.0, (ensure_utc(peak.ts) - ts).total_seconds() / 3600.0)

    def _fit_peak_hazard(self, session: Session, samples: list[Sample]) -> HazardFit:
        """Time-to-peak survival fit: when the pump peaks, measured at its
        true elapsed time up to the event cap; non-ignitions are censored
        at the cap."""
        cap_hours = self._event_cap_hours()
        times: list[float] = []
        events: list[bool] = []
        for sample in samples:
            events.append(sample.y_ignition == 1)
            if sample.y_ignition == 1:
                peak_hours = self._peak_hours(session, sample.asset_id, sample.ts)
                times.append(peak_hours if peak_hours is not None else cap_hours)
            else:
                times.append(cap_hours)
        return DiscreteHazardModel(int(cap_hours)).fit(times, events)

    def _trough_hours(self, session: Session, asset_id: int, ts: datetime) -> float | None:
        cap = timedelta(hours=self._event_cap_hours())
        from backtest.runner import point_in_time_market_rows

        rows = [
            row
            for row in point_in_time_market_rows(session, asset_id=asset_id, decision_ts=ts + cap)
            if row.price_usd is not None
            and ensure_utc(row.ts) > ts
            and ensure_utc(row.ts) <= ts + cap
        ]
        if not rows:
            return None
        trough = min(rows, key=lambda row: float(row.price_usd or 0.0))
        return max(0.0, (ensure_utc(trough.ts) - ts).total_seconds() / 3600.0)

    @staticmethod
    def _precision_at_k(probs: np.ndarray, labels: np.ndarray, k: int) -> float:
        if len(labels) == 0:
            return 0.0
        order = np.argsort(probs)[::-1][: min(k, len(probs))]
        return float(labels[order].mean()) if len(order) else 0.0

    @staticmethod
    def _calibration_error(probs: np.ndarray, labels: np.ndarray) -> float:
        if len(labels) == 0:
            return 1.0
        buckets = np.linspace(0.0, 1.0, 11)
        errors: list[float] = []
        for index in range(len(buckets) - 1):
            mask = (probs >= buckets[index]) & (probs < buckets[index + 1])
            if not mask.any():
                continue
            mean_pred = float(probs[mask].mean())
            fraction = float(labels[mask].mean())
            errors.append(abs(mean_pred - fraction))
        return float(np.mean(errors)) if errors else 1.0

    def _median_lead_time(
        self,
        session: Session,
        *,
        samples: list[Sample],
        probs: np.ndarray,
        labels: np.ndarray,
    ) -> float:
        lead_times: list[float] = []
        for sample, prob, label in zip(samples, probs, labels, strict=True):
            if prob >= 0.5 and label == 1:
                trough = self._trough_hours(session, sample.asset_id, sample.ts)
                if trough is not None:
                    lead_times.append(trough)
        if not lead_times:
            return 0.0
        return float(np.median(lead_times))

    # ------------------------------------------------------------------- drift

    def _assess_drift(
        self,
        session: Session,
        *,
        samples: list[Sample],
        probs: np.ndarray,
        labels: np.ndarray,
        decision_ts: datetime,
    ) -> dict[str, Any]:
        """Compare trailing-window performance against the baseline and history.

        The market's hype mechanics shift when the model's recent test performance
        degrades relative to (a) older test samples in the same run and (b) the
        persisted historical metrics. Emits a ``forecast_drift`` health warning
        (yellow for drift, red when trailing precision collapses).
        """
        cutoff = decision_ts - timedelta(hours=self.settings.forecast_drift_trailing_hours)
        trailing_idx = [index for index, sample in enumerate(samples) if sample.ts >= cutoff]
        baseline_idx = [index for index, sample in enumerate(samples) if sample.ts < cutoff]
        measures: dict[str, Any] = {}
        if len(trailing_idx) < self.settings.forecast_drift_min_samples:
            self._record_drift_health(session, "insufficient_trailing", measures, decision_ts)
            return {"status": "insufficient_trailing", "measures": measures}

        trailing = np.array(trailing_idx)
        trailing_precision = self._precision_at_k(
            probs[trailing], labels[trailing], min(10, len(trailing_idx))
        )
        trailing_cal = self._calibration_error(probs[trailing], labels[trailing])
        measures["trailing_samples"] = float(len(trailing_idx))
        measures["trailing_precision_at_10"] = round(trailing_precision, 4)
        measures["trailing_calibration_error"] = round(trailing_cal, 4)

        baseline_precision: float | None = None
        baseline_cal: float | None = None
        if baseline_idx:
            baseline = np.array(baseline_idx)
            baseline_precision = self._precision_at_k(
                probs[baseline], labels[baseline], min(10, len(baseline_idx))
            )
            baseline_cal = self._calibration_error(probs[baseline], labels[baseline])
            measures["baseline_samples"] = float(len(baseline_idx))
            measures["baseline_precision_at_10"] = round(baseline_precision, 4)
            measures["baseline_calibration_error"] = round(baseline_cal, 4)

        history_precision = self._latest_metric(session, "forecast.precision_at_10")
        history_cal = self._latest_metric(session, "forecast.calibration_error")
        measures["historical_precision_at_10"] = (
            round(history_precision, 4) if history_precision is not None else None
        )
        measures["historical_calibration_error"] = (
            round(history_cal, 4) if history_cal is not None else None
        )

        reasons: list[str] = []
        if baseline_precision is not None and (
            trailing_precision < baseline_precision - self.settings.forecast_drift_precision_margin
            and trailing_precision < self.settings.forecast_drift_min_precision
        ):
            reasons.append("trailing precision collapsed vs baseline")
        if (
            history_precision is not None
            and trailing_precision
            < history_precision * self.settings.forecast_drift_precision_fraction
        ):
            reasons.append("trailing precision below historical performance")
        if baseline_cal is not None and (
            trailing_cal > baseline_cal + self.settings.forecast_drift_cal_margin
            and trailing_cal > self.settings.forecast_drift_max_cal_error
        ):
            reasons.append("trailing calibration error above baseline")
        if (
            history_cal is not None
            and trailing_cal > history_cal + self.settings.forecast_drift_cal_margin
        ):
            reasons.append("trailing calibration error above historical")

        if not reasons:
            status = "ok"
        elif trailing_precision < self.settings.forecast_drift_severe_precision:
            status = "severe_drift"
            measures["reasons"] = reasons
        else:
            status = "drift"
            measures["reasons"] = reasons
        self._record_drift_health(session, status, measures, decision_ts)
        return {"status": status, "measures": measures}

    def _record_drift_health(
        self,
        session: Session,
        status: str,
        measures: dict[str, Any],
        decision_ts: datetime,
    ) -> None:
        state = {
            "ok": "ok",
            "insufficient_trailing": "yellow",
            "drift": "yellow",
            "severe_drift": "red",
        }[status]
        message = f"drift={status}"
        for key in (
            "trailing_precision_at_10",
            "baseline_precision_at_10",
            "historical_precision_at_10",
            "trailing_calibration_error",
            "baseline_calibration_error",
        ):
            if measures.get(key) is not None:
                message += f"; {key}={measures[key]}"
        if measures.get("reasons"):
            message += "; reasons=" + ",".join(measures["reasons"])
        record_health(
            session,
            component="forecast_drift",
            state=state,
            message=message,
        )

    def _latest_metric(self, session: Session, metric_name: str) -> float | None:
        value = session.scalar(
            select(models.BacktestResult.metric_value)
            .join(models.BacktestRun, models.BacktestRun.id == models.BacktestResult.run_id)
            .where(
                models.BacktestResult.metric_name == metric_name,
                models.BacktestRun.model_version == self.settings.forecast_model_version,
            )
            .order_by(models.BacktestRun.started_at.desc())
            .limit(1)
        )
        return float(value) if value is not None else None

    def _persist_metrics(
        self,
        session: Session,
        *,
        samples: list[Sample],
        decision_ts: datetime,
        metrics: dict[str, float],
    ) -> None:
        run = models.BacktestRun(
            cutoff_start=min(sample.ts for sample in samples),
            cutoff_end=decision_ts,
            config_json={
                "forward_hours": self.settings.forecast_forward_hours,
                "ignition_threshold": self.settings.forecast_ignition_threshold,
                "collapse_threshold": self.settings.forecast_collapse_threshold,
            },
            git_sha=_git_sha(),
            model_version=self.settings.forecast_model_version,
            status="completed",
        )
        session.add(run)
        session.flush()
        for name, value in metrics.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            session.add(
                models.BacktestResult(
                    run_id=run.id,
                    metric_name=f"forecast.{name}",
                    metric_value=numeric,
                    chain_slug=None,
                    details_json={},
                )
            )

    def _real_metrics_readout(self) -> dict[str, float]:
        """Real-only (and blended) values from the most recent training run."""
        return {
            "real_test_samples": float(self._last_metrics.get("real_test_samples", 0.0)),
            "calibration_error": float(self._last_metrics.get("calibration_error", 0.0)),
            "calibration_error_real": float(self._last_metrics.get("calibration_error_real", 0.0)),
            "precision_at_10_real": float(self._last_metrics.get("precision_at_10_real", 0.0)),
        }

    def _real_metrics_untrustworthy(self) -> bool:
        """True when the trained model should not be trusted to emit forecasts.

        Uses the real-only test readout (observed labels), never the blended
        one — dense-label interpolation can make the blended calibration look
        better than the model actually is on real outcomes. Empty when the
        gate is disabled, or when there are too few real observed test samples,
        or when the real-only calibration error exceeds the configured cap.
        """
        if not self.settings.forecast_gate_on_real_metrics:
            return False
        readout = self._real_metrics_readout()
        if readout["real_test_samples"] < self.settings.forecast_gate_min_real_samples:
            return True
        return readout["calibration_error_real"] > self.settings.forecast_gate_max_real_cal_error

    # ---------------------------------------------------------------- predict

    @staticmethod
    def _model_probability(model: ForecastModel, row: np.ndarray, *, target: str) -> float:
        classifier = model.ignition if target == "ignition" else model.collapse
        calibrator = (
            model.ignition_calibrator if target == "ignition" else model.collapse_calibrator
        )
        if classifier is None or calibrator is None:
            probability = 0.0
        else:
            probability = float(calibrator.predict(classifier.predict_proba(row)[:, 1])[0])
        rpc_index = FORECAST_FEATURE_NAMES.index("rpc_pool_health")
        return _widen_probability(probability, float(row[0, rpc_index]))

    def _feature_contributions(
        self,
        model: ForecastModel,
        row: np.ndarray,
        features: dict[str, float],
    ) -> dict[str, dict[str, float | bool]]:
        """Estimate local feature impact by replacing each value with neutral.

        These are prediction deltas, not global model importances: each row says
        how much the current value moved the two probabilities versus the
        model's neutral/missing baseline. This keeps the explanation honest for
        nonlinear interactions and makes missing velocity evidence explicit.
        """
        current_ignition = self._model_probability(model, row, target="ignition")
        current_collapse = self._model_probability(model, row, target="collapse")
        contributions: dict[str, dict[str, float | bool]] = {}
        for index, name in enumerate(FORECAST_FEATURE_NAMES):
            neutral_row = row.copy()
            neutral_row[0, index] = _feature_default(name)
            neutral_ignition = self._model_probability(model, neutral_row, target="ignition")
            neutral_collapse = self._model_probability(model, neutral_row, target="collapse")
            contributions[name] = {
                "value": float(row[0, index]),
                "baseline": _feature_default(name),
                "missing": name not in features,
                "p_ignition_delta": round(current_ignition - neutral_ignition, 6),
                "p_collapse_delta": round(current_collapse - neutral_collapse, 6),
            }
        return contributions

    def _predict(
        self, session: Session, model: ForecastModel, decision_ts: datetime
    ) -> list[models.Forecast]:
        latest_rows = session.execute(
            select(
                models.Feature.asset_id,
                func.max(models.Feature.decision_ts).label("latest_ts"),
            )
            .where(models.Feature.decision_ts <= decision_ts)
            .group_by(models.Feature.asset_id)
        ).all()
        output: list[models.Forecast] = []
        pending = 0
        last_commit = monotonic()
        for asset_id, latest_ts in latest_rows:
            if pending and monotonic() - last_commit >= _FORECAST_WRITE_MAX_HOLD_SECONDS:
                # Time-bounded batch (see _FORECAST_WRITE_MAX_HOLD_SECONDS).
                session.commit()
                pending = 0
                last_commit = monotonic()
            features = self._features_at(session, int(asset_id), latest_ts)
            if not features:
                continue
            # NOTE: rpc_pool_health is deliberately NOT refreshed from the live
            # pool here. The model was trained on the persisted point-in-time
            # snapshot, and overwriting it with the live in-process pool state
            # would create train/serve skew (the serving value would come from
            # a different distribution than the training values).
            row = np.array(
                [[features.get(name, _feature_default(name)) for name in FORECAST_FEATURE_NAMES]],
                dtype=float,
            )
            p_ignition = self._model_probability(model, row, target="ignition")
            p_collapse = self._model_probability(model, row, target="collapse")
            feature_contributions = self._feature_contributions(model, row, features)
            # Time-to-collapse / time-to-peak conditioned on the asset's current
            # lifecycle phase: the survival model learned a separate hazard curve
            # per phase, and the phase-specific fit takes priority. A phase with
            # no usable fit (no training samples, or samples but no collapse
            # events to learn a curve from) falls back to the global aggregate.
            phase_slug = _phase_slug(features.get("lifecycle_phase"))
            phase_hazard = model.hazards_by_phase.get(phase_slug)
            hazard = (
                phase_hazard
                if phase_hazard is not None and phase_hazard.mean_time_to_collapse is not None
                else model.hazard
            )
            phase_peak = model.peak_hazards_by_phase.get(phase_slug)
            peak_hazard = (
                phase_peak
                if phase_peak is not None and phase_peak.mean_time_to_peak is not None
                else model.peak_hazard
            )
            expected_collapse = DiscreteHazardModel.expected_hours(hazard, p_collapse)
            expected_peak = DiscreteHazardModel.expected_hours(peak_hazard, p_ignition)
            bucket = f"{int(p_collapse * 10) * 10}-{int(p_collapse * 10) * 10 + 10}%"
            forecast = upsert_forecast(
                session,
                asset_id=int(asset_id),
                decision_ts=decision_ts,
                p_ignition_24h=round(p_ignition, 4),
                p_collapse_24h=round(p_collapse, 4),
                expected_hours_to_peak=(
                    round(expected_peak, 2) if expected_peak is not None else None
                ),
                expected_hours_to_collapse=(
                    round(expected_collapse, 2) if expected_collapse is not None else None
                ),
                calibration_bucket=bucket,
                calibrated=model.calibrated,
                details={
                    "source_features_ts": latest_ts.isoformat(),
                    "hazard_phase": phase_slug,
                    "feature_contributions": feature_contributions,
                },
                model_version=self.settings.forecast_model_version,
            )
            output.append(forecast)
            pending += 1
            if pending >= _FORECAST_WRITE_BATCH_SIZE:
                # Bounded write batch: release the write lock mid-loop so
                # other writers interleave instead of starving until the
                # caller commits the whole prediction phase.
                session.commit()
                pending = 0
                last_commit = monotonic()
        return output
