"""Event-based forecaster (v2) — time-to-peak, no fixed window.

Implements section 3 of ``docs/event-based-forecasting-2026-12-02.md``.
The 24h forecaster (:class:`forecast.engine.ForecastEngine`) is untouched;
this layer is additive and version-separated under
``forecast_event_model_version`` (``gbm-hist-v2-event``).

Design choices where the doc left freedom:

- **Reuse of v1 internals:** this engine instantiates one
  :class:`ForecastEngine` and reuses its ``_features_at`` (point-in-time
  feature lookup) plus the static helpers ``_fit_classifier``,
  ``_cross_fitted_probabilities``, ``_calibrate`` and ``_precision_at_k``
  so the estimator family, hyper-parameters and the cross-fitted OOF
  isotonic calibration pattern are byte-identical to v1. The feature
  matrix is built locally (mirroring ``ForecastEngine._matrix``) because
  v1's ``_matrix`` is typed on its own ``Sample`` dataclass.
- **Missing sub-models:** ``p_ignition_24h`` / ``p_collapse_24h`` are
  NOT-NULL legacy columns. If the ``p_event`` or the ``p_collapse_cap``
  classifier is ``None`` (single-class target), the asset's row is
  skipped entirely rather than fabricating a number. Nullable outputs
  (``expected_hours_to_peak``, ``expected_peak_gain_pct``) are written
  as ``None`` when their regressor is ``None``.
- **Censoring-honest training (Track B):** a censored point observed
  for span S with no event is a negative for the span actually
  observed, not an unknown until the cap. Eligible censored points
  (dense-span causes only) mint denominated negatives at span tiers
  (``SPAN_TIERS_HOURS``); training denominates at the largest tier
  where both classes honestly exist (cap first), positives are
  re-denominated at that same tier, and forecast rows are stamped
  with the training horizon as their denomination. See
  ``docs/track-b-censoring-design.md`` / the Track B design note.
- **Writer:** rows are written through
  ``storage.repository.upsert_event_forecast`` (S11, adopted at
  integration), which fills the event columns (0044 + 0045) directly,
  mirrors the event probabilities into the NOT NULL legacy columns,
  and stamps details with the row's denomination.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from time import monotonic
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from common.config import Settings, get_settings
from common.logging import get_logger
from common.time import ensure_utc, utc_now
from forecast.engine import (
    _FORECAST_WRITE_BATCH_SIZE,
    _FORECAST_WRITE_MAX_HOLD_SECONDS,
    _LABEL_STREAM_CHUNK_SIZE,
    FORECAST_FEATURE_NAMES,
    ForecastEngine,
    _feature_default,
    _git_sha,
    _widen_probability,
)
from storage import models
from storage.repository import record_health, upsert_event_forecast

log = get_logger(__name__)

LABEL_EVENT_OCCURRED = "event_occurred"
LABEL_EVENT_HOURS_TO_PEAK = "event_hours_to_peak"
LABEL_EVENT_PEAK_GAIN_PCT = "event_peak_gain_pct"
LABEL_EVENT_HOURS_TO_TROUGH = "event_hours_to_trough"
LABEL_EVENT_FORWARD_MAX_DRAWDOWN_PCT = "event_forward_max_drawdown_pct"
LABEL_EVENT_COMPLETE = "event_complete"
LABEL_EVENT_CENSORED = "event_censored"
LABEL_EVENT_CENSORING_CAUSE = "event_censoring_cause"
LABEL_EVENT_OBSERVED_SPAN_HOURS = "event_observed_span_hours"

_EVENT_LABEL_TYPES = (
    LABEL_EVENT_OCCURRED,
    LABEL_EVENT_HOURS_TO_PEAK,
    LABEL_EVENT_PEAK_GAIN_PCT,
    LABEL_EVENT_HOURS_TO_TROUGH,
    LABEL_EVENT_FORWARD_MAX_DRAWDOWN_PCT,
    LABEL_EVENT_COMPLETE,
    LABEL_EVENT_CENSORED,
    LABEL_EVENT_CENSORING_CAUSE,
    LABEL_EVENT_OBSERVED_SPAN_HOURS,
)

#: Span tiers (hours) for denominated negatives (Track B). A censored
#: point observed for span S is a negative denominated at the largest
#: tier <= S — never at a span it was not observed over. The ladder
#: mirrors the hazard model's widening bins (hourly days, then
#: 6-hourly weeks) coarsened to training denominations, and ends at
#: the cap: a cap-complete pool denominates at the cap exactly as the
#: pre-Track-B engine did.
SPAN_TIERS_HOURS: tuple[float, ...] = (24.0, 72.0, 168.0, 336.0, 672.0, 1008.0)

#: Censoring causes whose points may mint denominated negatives. Both
#: certify (per ``forecast.labels._event_censoring_cause``) that the
#: observed span was dense enough to rule an event in or out over
#: that span and that no qualifying rise was observed.
#: ``censored_thin_evidence`` points failed that density judgement and
#: ``censored_unconfirmed_peak`` points DID see a qualifying rise —
#: neither may claim a negative at any span.
DENOMINATED_NEGATIVE_CAUSES = frozenset({"censored_cap_not_reached", "censored_history_ended"})


def span_tier_hours(observed_span_hours: float, cap_hours: float) -> float | None:
    """The denomination tier a span earns: largest tier <= span, or
    ``None`` when the span does not reach the smallest tier (24h)."""
    tier: float | None = None
    for candidate in SPAN_TIERS_HOURS:
        if candidate <= observed_span_hours and candidate <= cap_hours:
            tier = candidate
    return tier


#: Census bucket for a censored point whose emitter row carries no
#: ``event_censoring_cause`` (pre-adoption labels, or a cause the
#: emitter could not name). The count is reported, never hidden.
CAUSE_UNRECORDED = "cause_unrecorded"

HEALTH_COMPONENT = "forecast_event"


def _event_cap_hours(settings: Settings) -> float:
    return float(getattr(settings, "forecast_event_cap_hours", 1008))


def _event_model_version(settings: Settings) -> str:
    return str(getattr(settings, "forecast_event_model_version", "gbm-hist-v2-event"))


def _event_min_samples(settings: Settings) -> int:
    return int(getattr(settings, "forecast_event_min_samples", 30))


def _falsification_gate() -> dict[str, Any] | None:
    """The event mission's falsification-gate state, or ``None``.

    Reads the newest validation report's F1–F6 block via
    ``validation.status.event_validation_status`` (amendment
    2026-12-07: the bars are status gates). Lazy import and a broad
    guard, by design: the gate is a reporting-layer read of report
    files, and a reporting failure must degrade the gate to "not
    read" — never break a forecast run. ``None`` means the gate could
    not be read at all; a dict with state ``unreported`` means it was
    read and no gated report exists yet. Only the ``falsified``
    state changes a run's status.
    """
    try:
        from validation.status import event_validation_status

        return event_validation_status()
    except Exception:  # noqa: BLE001 - the gate degrades, never crashes the run
        return None


def _research_priority_event(
    p_event: float,
    expected_peak_gain_pct: float | None,
    expected_hours_to_peak: float | None,
) -> float | None:
    """Guarded import: a parallel stream adds ``research_priority_event``
    to ``scoring/formulas.py``; until it lands the priority is ``None``,
    never a locally re-derived number."""
    try:
        from scoring.formulas import research_priority_event
    except ImportError:
        return None
    return float(research_priority_event(p_event, expected_peak_gain_pct, expected_hours_to_peak))


@dataclass(frozen=True)
class EventSample:
    asset_id: int
    ts: datetime
    features: dict[str, float]
    occurred: int
    hours_to_peak: float | None
    peak_gain_pct: float | None
    hours_to_trough: float | None
    forward_max_drawdown_pct: float | None
    #: Hours the point was actually observed over (censored points
    #: only; ``None`` on completed points, whose span is the cap or
    #: their event resolution by definition).
    observed_span_hours: float | None = None
    #: True when this sample is a censored point minted as a negative
    #: denominated at ``negative_tier_hours`` (Track B).
    denominated_negative: bool = False
    #: The span tier this denominated negative is denominated at.
    negative_tier_hours: float | None = None
    #: The training horizon this sample was re-denominated at during
    #: horizon selection (set via ``dataclasses.replace`` in ``run``).
    horizon_hours: float | None = None

    def resolution_hours(self, cap_hours: float) -> float:
        """Hours from ``ts`` until this sample's outcome was fully known.

        For a completed event the outcome is known once the later of the
        peak / trough timestamps has passed; when either is missing the
        conservative answer is the full span to the cap. A completed
        no-event point is only known at the cap by definition. A
        denominated negative's outcome (no event through its observed
        span) was known when that span ended — its own span, not the
        cap, is its resolution time.
        """
        if self.denominated_negative and self.observed_span_hours is not None:
            return self.observed_span_hours
        if self.occurred == 1:
            spans = [
                value for value in (self.hours_to_peak, self.hours_to_trough) if value is not None
            ]
            if spans:
                return max(spans)
        return cap_hours

    def occurred_at(self, horizon_hours: float, cap_hours: float) -> int | None:
        """This sample's binary target denominated at ``horizon_hours``,
        or ``None`` when the sample cannot honestly be denominated there.

        - denominated negative: 0 at any horizon <= its tier;
        - completed no-event: 0 at every horizon <= the cap;
        - completed event: 1 iff its peak arrived by the horizon, else
          0 (the event had genuinely not occurred yet at the horizon);
          an event without a peak time can only denominate at the cap.
        """
        if self.denominated_negative:
            tier = self.negative_tier_hours
            return 0 if tier is not None and horizon_hours <= tier else None
        if self.occurred == 0:
            return 0
        if self.hours_to_peak is None:
            return 1 if horizon_hours >= cap_hours else None
        return 1 if self.hours_to_peak <= horizon_hours else 0


@dataclass(frozen=True)
class EventAssembly:
    """One ``_collect_event_samples`` pass: the samples plus the census.

    Every bookkept decision point is accounted for exactly once:
    ``len(samples) + censored + resolved_missing_labels +
    completed_missing_features`` equals the number of points the pass
    partitioned (points carrying neither bookkeeping row are outside
    the event universe entirely and are not counted).
    """

    samples: list[EventSample]
    censored: int
    censored_by_cause: dict[str, int]
    resolved_missing_labels: int
    completed_missing_features: int
    #: Censored points minted as denominated negatives (Track B).
    #: These points are IN ``samples`` and NOT in ``censored`` — the
    #: accounting identity above is preserved exactly.
    denominated_negatives: int = 0


@dataclass(frozen=True)
class EventModel:
    event_classifier: Any | None
    event_calibrator: IsotonicRegression | None
    collapse_classifier: Any | None
    collapse_calibrator: IsotonicRegression | None
    hours_regressor: HistGradientBoostingRegressor | None
    gain_regressor: HistGradientBoostingRegressor | None
    calibrated: bool


class EventForecastEngine:
    """Event-based prediction layer (see module docstring)."""

    def __init__(self) -> None:
        self.settings = get_settings()
        # v1 engine instance purely as a helper provider (feature lookup +
        # static fit/calibration helpers); no v1 state is mutated.
        self._v1 = ForecastEngine()
        self._last_metrics: dict[str, float] = {}
        self._training_horizon_hours: float | None = None

    def _select_training(
        self, pool: list[EventSample], min_samples: int
    ) -> tuple[float, list[EventSample], tuple[list[EventSample], list[EventSample]]] | None:
        """Pick the training denomination (Track B tiered-span design).

        Tries span tiers from the cap downward: at each tier, every
        pooled sample is re-denominated via ``occurred_at`` (samples
        that cannot honestly denominate there drop out), and the tier
        wins when the re-denominated set clears ``min_samples``, its
        chronological split survives the purge, and the TRAIN side
        carries both classes. The cap is tried first, so a
        cap-complete pool trains exactly as the pre-Track-B engine
        did; on live data whose spans are still short, the largest
        honestly-supported shorter tier wins instead of no model.
        """
        cap = _event_cap_hours(self.settings)
        tiers = sorted({tier for tier in SPAN_TIERS_HOURS if tier <= cap} | {cap}, reverse=True)
        for horizon in tiers:
            samples: list[EventSample] = []
            for sample in pool:
                occurred = sample.occurred_at(horizon, cap)
                if occurred is None:
                    continue
                samples.append(replace(sample, occurred=occurred, horizon_hours=horizon))
            if len(samples) < min_samples:
                continue
            if len({sample.occurred for sample in samples}) < 2:
                continue
            split = self._training_split(samples)
            if split is None:
                continue
            train, _test = split
            if len({sample.occurred for sample in train}) < 2:
                continue
            return horizon, samples, split
        return None

    # ------------------------------------------------------------------- run

    def run(self, session: Session, *, decision_ts: datetime | None = None) -> dict[str, Any]:
        decision_ts = ensure_utc(decision_ts or utc_now())
        if not self.settings.forecast_enabled:
            return {"status": "disabled"}
        assembly = self._collect_event_samples(session, decision_ts)
        # Same transaction discipline as the v1 pass (2026-12-07 stall
        # fix): assembly is read-only and the samples are plain
        # dataclasses, so committing here closes the read snapshot and
        # the selection / training compute below never sits inside an
        # open write transaction.
        session.commit()
        pool = assembly.samples
        censored = assembly.censored
        census = {
            "censored_by_cause": assembly.censored_by_cause,
            "resolved_missing_labels": assembly.resolved_missing_labels,
            "completed_missing_features": assembly.completed_missing_features,
            "denominated_negatives": assembly.denominated_negatives,
        }
        min_samples = _event_min_samples(self.settings)
        selection = self._select_training(pool, min_samples)
        if selection is None:
            events = sum(sample.occurred for sample in pool)
            record_health(
                session,
                component=HEALTH_COMPONENT,
                state="yellow",
                message=(
                    f"no span tier yields a trainable two-class event "
                    f"sample set ({len(pool)} pooled samples, "
                    f"{censored} censored points excluded)"
                ),
            )
            # Preserve the historical verdict shape: a pool at/over the
            # sample floor whose every denomination is single-class is
            # the single-class refusal; below the floor it is plain
            # insufficient data.
            result: dict[str, Any] = {
                "status": "insufficient_data",
                "samples": len(pool),
                "events": events,
                "censored": censored,
                **census,
                "forecasts": 0,
            }
            if len(pool) >= min_samples:
                result["reason"] = "single_class_event_target"
            return result
        horizon, samples, split = selection
        self._training_horizon_hours = horizon
        events = sum(sample.occurred for sample in samples)
        train, test = split
        model = self._train(session, train, test, samples, decision_ts, censored)
        # _train's only writes are its closing metrics rows
        # (_persist_metrics); commit them now so the prediction phase
        # does not extend that write transaction across its whole loop.
        session.commit()
        if model.event_classifier is None:
            record_health(
                session,
                component=HEALTH_COMPONENT,
                state="yellow",
                message="event_occurred target is single-class; no p_event model trained",
            )
            return {
                "status": "insufficient_data",
                "reason": "single_class_event_target",
                "samples": len(samples),
                "events": events,
                "censored": censored,
                **census,
                "forecasts": 0,
            }
        predicted = self._predict(session, model, decision_ts)
        try:
            from forecast.persistence import save_model

            save_model(
                model,
                version=_event_model_version(self.settings),
                metrics=self._last_metrics,
            )
        except Exception:  # noqa: BLE001 - persistence is best-effort, as in v1.
            pass
        # Falsification gate (validation-spec §6; amendment 2026-12-07):
        # when the newest gated validation report FALSIFIES the event
        # model — any F1–F6 bar failed at its verdict floor — this run
        # reports "falsified" instead of silently publishing as "ok",
        # and the health record goes red naming the failed bars. The
        # forecasts themselves are still written: they are data, and
        # the next validation run grades them like any other; the gate
        # governs the model's reported status, not the data pipeline.
        # No gated report (or an unreadable gate) leaves the run's
        # status untouched — unreported is not a pass, but it is also
        # not a falsification.
        gate = _falsification_gate()
        falsified = gate is not None and gate.get("event_validation_state") == "falsified"
        if falsified:
            assert gate is not None  # narrowed by the falsified check above
            failed_bars = [
                str(bar.get("bar") or "?")
                for bar in gate.get("event_falsification") or []
                if isinstance(bar, dict) and bar.get("status") == "failed"
            ]
            record_health(
                session,
                component=HEALTH_COMPONENT,
                state="red",
                message=(
                    f"event model FALSIFIED by {', '.join(failed_bars) or 'an F1-F6 bar'} "
                    f"({gate.get('event_validation_report')}): "
                    f"{len(predicted)} event forecasts still written, "
                    f"{len(samples)} samples denominated at {horizon:g}h"
                ),
            )
        else:
            record_health(
                session,
                component=HEALTH_COMPONENT,
                state="ok",
                message=(
                    f"{len(predicted)} event forecasts, {len(samples)} samples "
                    f"denominated at {horizon:g}h ({events} events, "
                    f"{censored} censored excluded)"
                ),
            )
        result = {
            "status": "falsified" if falsified else "ok",
            "samples": len(samples),
            "events": events,
            "censored": censored,
            **census,
            "training_horizon_hours": horizon,
            "training_denominated_negatives": sum(
                1 for sample in samples if sample.denominated_negative
            ),
            "forecasts": len(predicted),
            "metrics": dict(self._last_metrics),
        }
        if gate is not None:
            result["validation"] = {
                "state": gate.get("event_validation_state"),
                "report": gate.get("event_validation_report"),
                "reason": gate.get("event_validation_reason"),
            }
            if falsified:
                result["falsification"] = gate.get("event_falsification") or []
        return result

    # ---------------------------------------------------------------- dataset

    def _collect_event_samples(self, session: Session, decision_ts: datetime) -> EventAssembly:
        """Training pool (completed points + denominated negatives),
        with a full census.

        A completed point becomes a sample iff it carries
        ``event_complete="1"`` and an ``event_occurred`` value. A
        censored point becomes a sample only as a Track B denominated
        negative: eligible cause, known observed span reaching a span
        tier, and usable features (see the minting block below) — it
        enters the pool denominated at its tier and is NOT counted as
        censored. Every other censored point is excluded. Nothing is
        dropped silently:
        censored points are counted BY CAUSE (the emitter's
        ``event_censoring_cause`` row is authoritative; a censored point
        without one lands in ``cause_unrecorded``), a completed point
        missing its ``event_occurred`` outcome is counted as
        ``resolved_missing_labels`` (a generator contract violation,
        never half-trained), and a completed point without usable
        features is counted as ``completed_missing_features``. The
        census discipline is S10's, harvested at its not-merged ruling:
        ``len(samples) + censored + resolved_missing_labels +
        completed_missing_features`` accounts for every bookkept point.
        """

        def _float(values: dict[str, str], name: str) -> float | None:
            raw = values.get(name)
            return float(raw) if raw is not None else None

        cap = _event_cap_hours(self.settings)
        samples: list[EventSample] = []
        censored = 0
        censored_by_cause: dict[str, int] = defaultdict(int)
        resolved_missing_labels = 0
        completed_missing_features = 0
        denominated_negatives = 0

        def absorb(
            asset_id: int,
            ts: datetime,
            values: dict[str, str],
            censored_at: datetime | None,
        ) -> None:
            """Adjudicate ONE decision point (the legacy per-point body,
            verbatim): mint it as a denominated negative, count it as
            censored / resolved-missing-labels / completed-missing-
            features, or append its EventSample."""
            nonlocal censored, resolved_missing_labels
            nonlocal completed_missing_features, denominated_negatives
            if values.get(LABEL_EVENT_CENSORED) == "1":
                cause = values.get(LABEL_EVENT_CENSORING_CAUSE) or CAUSE_UNRECORDED
                # Track B minting: an eligible censored point (dense
                # observed span, no qualifying rise — see
                # DENOMINATED_NEGATIVE_CAUSES) with a known observed
                # span reaching a span tier becomes a negative
                # denominated at that tier. Span source, in order:
                # the emitter's event_observed_span_hours row; else,
                # for cap_not_reached only, the censored row's
                # observed_at (that cause certifies prints reached
                # the generation hour, so generation time minus ts IS
                # the observed span). Any other point — thin evidence,
                # unconfirmed peak, unknown cause, unknown span, span
                # below the smallest tier, or no usable features —
                # stays censored and is counted here, never minted.
                span = _float(values, LABEL_EVENT_OBSERVED_SPAN_HOURS)
                if span is None and cause == "censored_cap_not_reached":
                    generated_at = censored_at
                    if generated_at is not None:
                        span = (generated_at - ts).total_seconds() / 3600.0
                tier = (
                    span_tier_hours(min(span, cap), cap)
                    if span is not None and cause in DENOMINATED_NEGATIVE_CAUSES
                    else None
                )
                features = self._v1._features_at(session, asset_id, ts) if tier else None
                if tier is None or not features or span is None:
                    censored += 1
                    censored_by_cause[cause] += 1
                    return
                denominated_negatives += 1
                samples.append(
                    EventSample(
                        asset_id=asset_id,
                        ts=ts,
                        features=features,
                        occurred=0,
                        hours_to_peak=None,
                        peak_gain_pct=None,
                        hours_to_trough=None,
                        forward_max_drawdown_pct=None,
                        observed_span_hours=min(span, cap),
                        denominated_negative=True,
                        negative_tier_hours=tier,
                    )
                )
                return
            if values.get(LABEL_EVENT_COMPLETE) != "1":
                return
            if LABEL_EVENT_OCCURRED not in values:
                resolved_missing_labels += 1
                return
            features = self._v1._features_at(session, asset_id, ts)
            if not features:
                completed_missing_features += 1
                return
            samples.append(
                EventSample(
                    asset_id=asset_id,
                    ts=ts,
                    features=features,
                    occurred=1 if values[LABEL_EVENT_OCCURRED] == "1" else 0,
                    hours_to_peak=_float(values, LABEL_EVENT_HOURS_TO_PEAK),
                    peak_gain_pct=_float(values, LABEL_EVENT_PEAK_GAIN_PCT),
                    hours_to_trough=_float(values, LABEL_EVENT_HOURS_TO_TROUGH),
                    forward_max_drawdown_pct=_float(values, LABEL_EVENT_FORWARD_MAX_DRAWDOWN_PCT),
                )
            )

        # Streamed, ordered scan (2026-12-08 memory-wall fix; see
        # _LABEL_STREAM_CHUNK_SIZE in forecast/engine.py). The legacy
        # pass materialized every event label as an ORM entity
        # (~7.66M rows on the merged DB) and then a dict-of-dicts over
        # all ~2.54M bookkept points before adjudicating any of them.
        # This scan streams bare column tuples ordered by
        # (asset_id, ts) — the exact order the legacy pass adjudicated
        # points in, sorted(values_by_key) — and absorbs each point the
        # moment its rows end, so peak assembly memory is the sample
        # pool itself (~126k points on the merged DB), never the label
        # set or the point dicts.
        current_key: tuple[int, datetime] | None = None
        current_values: dict[str, str] = {}
        current_censored_at: datetime | None = None
        with session.execute(
            select(
                models.Label.asset_id,
                models.Label.ts,
                models.Label.label_type,
                models.Label.label_value,
                models.Label.observed_at,
            )
            .where(
                models.Label.observed_at <= decision_ts,
                models.Label.label_type.in_(_EVENT_LABEL_TYPES),
            )
            .order_by(models.Label.asset_id, models.Label.ts, models.Label.id)
            .execution_options(stream_results=True, yield_per=_LABEL_STREAM_CHUNK_SIZE)
        ) as label_rows:
            for asset_id, raw_ts, label_type, label_value, raw_observed_at in label_rows:
                key = (asset_id, ensure_utc(raw_ts))
                if current_key is not None and key != current_key:
                    absorb(current_key[0], current_key[1], current_values, current_censored_at)
                    current_values = {}
                    current_censored_at = None
                current_key = key
                current_values[label_type] = label_value
                if label_type == LABEL_EVENT_CENSORED:
                    current_censored_at = ensure_utc(raw_observed_at)
        if current_key is not None:
            absorb(current_key[0], current_key[1], current_values, current_censored_at)
        return EventAssembly(
            samples=samples,
            censored=censored,
            censored_by_cause=dict(sorted(censored_by_cause.items())),
            resolved_missing_labels=resolved_missing_labels,
            completed_missing_features=completed_missing_features,
            denominated_negatives=denominated_negatives,
        )

    @staticmethod
    def _matrix(samples: list[EventSample]) -> np.ndarray:
        """Feature matrix in ``FORECAST_FEATURE_NAMES`` order (mirrors
        ``ForecastEngine._matrix``; missing features take v1 defaults)."""
        return np.array(
            [
                [
                    sample.features.get(name, _feature_default(name))
                    for name in FORECAST_FEATURE_NAMES
                ]
                for sample in samples
            ],
            dtype=float,
        )

    def _training_split(
        self, samples: list[EventSample]
    ) -> tuple[list[EventSample], list[EventSample]] | None:
        """Chronological 70/30 split with a per-sample resolution purge.

        A test sample is dropped when any same-asset train sample's
        resolution time (``train ts + resolution_hours``) is after the
        test sample's ``ts`` — the embargo is the sample's own event
        span, not a fixed window. As in v1, an emptied test set is an
        honest ``None``, never a silent restore of purged rows.
        """
        ordered = sorted(samples, key=lambda sample: sample.ts)
        split = max(1, int(len(ordered) * 0.7))
        train, test = ordered[:split], ordered[split:]
        if len(train) < 5 or not test:
            return None
        cap = _event_cap_hours(self.settings)
        last_resolution: dict[int, datetime] = {}
        for sample in train:
            resolved_at = sample.ts + timedelta(hours=sample.resolution_hours(cap))
            last_resolution[sample.asset_id] = max(
                last_resolution.get(sample.asset_id, resolved_at), resolved_at
            )
        purged = [
            sample
            for sample in test
            if sample.asset_id not in last_resolution
            or sample.ts >= last_resolution[sample.asset_id]
        ]
        if not purged:
            return None
        return train, purged

    # ------------------------------------------------------------------ train

    @staticmethod
    def _fit_regressor(x: np.ndarray, y: np.ndarray) -> HistGradientBoostingRegressor | None:
        if len(y) < 2:
            return None
        model = HistGradientBoostingRegressor(
            max_iter=120, learning_rate=0.08, max_depth=3, random_state=42
        )
        model.fit(x, y)
        return model

    def _train_classifier_calibrated(
        self, train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray
    ) -> tuple[Any | None, IsotonicRegression | None, np.ndarray | None]:
        """v1 pattern: fit, cross-fitted OOF probabilities, isotonic
        calibration fit on train only and applied to the test rows."""
        classifier = ForecastEngine._fit_classifier(train_x, train_y)
        if classifier is None:
            return None, None, None
        raw_test = classifier.predict_proba(test_x)[:, 1]
        oof = ForecastEngine._cross_fitted_probabilities(train_x, train_y)
        calibrator, calibrated_test = ForecastEngine._calibrate(oof, train_y, raw_test)
        return classifier, calibrator, calibrated_test

    def _train(
        self,
        session: Session,
        train: list[EventSample],
        test: list[EventSample],
        samples: list[EventSample],
        decision_ts: datetime,
        censored: int,
    ) -> EventModel:
        train_x = self._matrix(train)
        test_x = self._matrix(test)
        train_occurred = np.array([sample.occurred for sample in train])
        test_occurred = np.array([sample.occurred for sample in test])

        event_classifier, event_calibrator, calibrated_event_test = (
            self._train_classifier_calibrated(train_x, train_occurred, test_x)
        )

        # Collapse-within-cap target: a -70%-from-entry forward drawdown
        # anywhere in the cap span. Samples lacking the drawdown label do
        # not vote on this target.
        collapse_idx = [
            index
            for index, sample in enumerate(train)
            if sample.forward_max_drawdown_pct is not None
        ]
        collapse_classifier: Any | None = None
        collapse_calibrator: IsotonicRegression | None = None
        if collapse_idx:
            threshold = float(self.settings.forecast_collapse_threshold)
            collapse_y = np.array(
                [
                    1 if (train[i].forward_max_drawdown_pct or 0.0) <= threshold else 0
                    for i in collapse_idx
                ]
            )
            collapse_classifier, collapse_calibrator, _ = self._train_classifier_calibrated(
                train_x[collapse_idx], collapse_y, test_x
            )

        # Regressors train on completed events only.
        event_idx = [
            index
            for index, sample in enumerate(train)
            if sample.occurred == 1 and sample.hours_to_peak is not None
        ]
        hours_regressor = self._fit_regressor(
            train_x[event_idx],
            np.array([np.log1p(train[i].hours_to_peak or 0.0) for i in event_idx]),
        )
        gain_idx = [
            index
            for index, sample in enumerate(train)
            if sample.occurred == 1 and sample.peak_gain_pct is not None
        ]
        gain_regressor = self._fit_regressor(
            train_x[gain_idx],
            np.array([train[i].peak_gain_pct or 0.0 for i in gain_idx]),
        )

        metrics: dict[str, float] = {
            "samples": float(len(samples)),
            "train_samples": float(len(train)),
            "test_samples": float(len(test)),
            "events": float(sum(sample.occurred for sample in samples)),
            "training_horizon_hours": float(
                self._training_horizon_hours or _event_cap_hours(self.settings)
            ),
            "denominated_negatives": float(
                sum(1 for sample in samples if sample.denominated_negative)
            ),
            "censored_samples": float(censored),
            "censored_share": float(censored / (censored + len(samples)))
            if (censored + len(samples))
            else 0.0,
        }
        if calibrated_event_test is not None:
            metrics["precision_at_10"] = ForecastEngine._precision_at_k(
                calibrated_event_test, test_occurred, 10
            )
        test_event_idx = [
            index
            for index, sample in enumerate(test)
            if sample.occurred == 1 and sample.hours_to_peak is not None
        ]
        if hours_regressor is not None and test_event_idx:
            predicted = np.expm1(hours_regressor.predict(test_x[test_event_idx]))
            actual = np.array([test[i].hours_to_peak or 0.0 for i in test_event_idx])
            metrics["hours_to_peak_mae_hours"] = float(
                np.mean(np.abs(np.maximum(predicted, 0.0) - actual))
            )
        test_gain_idx = [
            index
            for index, sample in enumerate(test)
            if sample.occurred == 1 and sample.peak_gain_pct is not None
        ]
        if gain_regressor is not None and test_gain_idx:
            predicted_gain = gain_regressor.predict(test_x[test_gain_idx])
            actual_gain = np.array([test[i].peak_gain_pct or 0.0 for i in test_gain_idx])
            metrics["peak_gain_mae"] = float(np.mean(np.abs(predicted_gain - actual_gain)))
        self._last_metrics = dict(metrics)
        self._persist_metrics(session, samples=samples, decision_ts=decision_ts, metrics=metrics)
        return EventModel(
            event_classifier=event_classifier,
            event_calibrator=event_calibrator,
            collapse_classifier=collapse_classifier,
            collapse_calibrator=collapse_calibrator,
            hours_regressor=hours_regressor,
            gain_regressor=gain_regressor,
            calibrated=event_calibrator is not None,
        )

    def _persist_metrics(
        self,
        session: Session,
        *,
        samples: list[EventSample],
        decision_ts: datetime,
        metrics: dict[str, float],
    ) -> None:
        """Mirror of v1 ``_persist_metrics`` under the v2 version string,
        with ``event.`` metric names (separate history from v1)."""
        run = models.BacktestRun(
            cutoff_start=min(sample.ts for sample in samples),
            cutoff_end=decision_ts,
            config_json={
                "cap_hours": _event_cap_hours(self.settings),
                "collapse_threshold": self.settings.forecast_collapse_threshold,
            },
            git_sha=_git_sha(),
            model_version=_event_model_version(self.settings),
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
                    metric_name=f"event.{name}",
                    metric_value=numeric,
                    chain_slug=None,
                    details_json={},
                )
            )

    # ---------------------------------------------------------------- predict

    @staticmethod
    def _probability(
        classifier: Any | None,
        calibrator: IsotonicRegression | None,
        row: np.ndarray,
    ) -> float | None:
        if classifier is None:
            return None
        raw = classifier.predict_proba(row)[:, 1]
        probability = float(calibrator.predict(raw)[0]) if calibrator is not None else float(raw[0])
        rpc_index = FORECAST_FEATURE_NAMES.index("rpc_pool_health")
        return _widen_probability(probability, float(row[0, rpc_index]))

    def _predict(
        self, session: Session, model: EventModel, decision_ts: datetime
    ) -> list[models.Forecast]:
        """One v2 Forecast row per asset at its latest decision point.

        Assets are skipped entirely when a NOT-NULL legacy column cannot
        be filled honestly (``p_event`` or ``p_collapse_cap`` model is
        ``None``) — see the module docstring.
        """
        latest_rows = session.execute(
            select(
                models.Feature.asset_id,
                func.max(models.Feature.decision_ts).label("latest_ts"),
            )
            .where(models.Feature.decision_ts <= decision_ts)
            .group_by(models.Feature.asset_id)
        ).all()
        cap = _event_cap_hours(self.settings)
        # The row's denomination is the horizon the model actually
        # trained at (Track B): p_event is P(event within that
        # horizon), stamped via event_cap_hours + details so no
        # consumer can read a 72h-trained probability as a 1008h one.
        # At the cap this is exactly the pre-Track-B denomination.
        horizon = self._training_horizon_hours or cap
        version = _event_model_version(self.settings)
        output: list[models.Forecast] = []
        pending = 0
        last_commit = monotonic()
        for asset_id, latest_ts in latest_rows:
            if pending and monotonic() - last_commit >= _FORECAST_WRITE_MAX_HOLD_SECONDS:
                # Time-bounded batch (see forecast.engine).
                session.commit()
                pending = 0
                last_commit = monotonic()
            features = self._v1._features_at(session, int(asset_id), latest_ts)
            if not features:
                continue
            row = np.array(
                [[features.get(name, _feature_default(name)) for name in FORECAST_FEATURE_NAMES]],
                dtype=float,
            )
            p_event = self._probability(model.event_classifier, model.event_calibrator, row)
            p_collapse_cap = self._probability(
                model.collapse_classifier, model.collapse_calibrator, row
            )
            if p_event is None or p_collapse_cap is None:
                continue
            expected_hours = (
                max(0.0, float(np.expm1(model.hours_regressor.predict(row))[0]))
                if model.hours_regressor is not None
                else None
            )
            expected_gain = (
                float(model.gain_regressor.predict(row)[0])
                if model.gain_regressor is not None
                else None
            )
            bucket = f"{int(p_collapse_cap * 10) * 10}-{int(p_collapse_cap * 10) * 10 + 10}%"
            forecast = upsert_event_forecast(
                session,
                asset_id=int(asset_id),
                decision_ts=decision_ts,
                p_event=round(p_event, 4),
                p_collapse_event=round(p_collapse_cap, 4),
                expected_hours_to_peak=(
                    round(expected_hours, 2) if expected_hours is not None else None
                ),
                expected_hours_to_collapse=None,
                expected_peak_gain_pct=(
                    round(expected_gain, 6) if expected_gain is not None else None
                ),
                event_cap_hours=horizon,
                calibration_bucket=bucket,
                calibrated=model.calibrated,
                details={
                    "event_based": True,
                    "cap_hours": cap,
                    "training_horizon_hours": horizon,
                    "denomination_hours": horizon,
                    "p_event": round(p_event, 4),
                    "expected_peak_gain_pct": (
                        round(expected_gain, 6) if expected_gain is not None else None
                    ),
                    "research_priority": _research_priority_event(
                        p_event, expected_gain, expected_hours
                    ),
                    "source_features_ts": latest_ts.isoformat(),
                },
                model_version=version,
            )
            output.append(forecast)
            pending += 1
            if pending >= _FORECAST_WRITE_BATCH_SIZE:
                # Bounded write batch: release the write lock mid-loop
                # so other writers interleave instead of starving until
                # the caller commits the whole prediction phase.
                session.commit()
                pending = 0
                last_commit = monotonic()
        session.flush()
        return output
