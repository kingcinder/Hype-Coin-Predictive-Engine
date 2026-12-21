"""Cohort-conditional second-stage exit model (Task 17, spec §5/§8).

The forecast engine's phase-conditioned peak hazards are fit on every
labeled decision point, so their curves are dominated by the
pre-ignition mass: rows from assets that never pumped teach the
"peak hazard" what unignited coins do. The exit stack's second stage
refits the same machinery on the IGNITED cohort only — decision
points at or after the asset's IGNITION transition, read off the
sample's own ``lifecycle_phase`` feature (the state machine's record
of where the asset stood at decision time; a missing value is SEEDING
by the state machine's own definition, and terminal exits are not
live post-ignition phases — an asset can jump SEEDING -> DEAD without
ever igniting). Post-ignition rows are the only rows whose time-to-
peak distribution describes a position the exit policy actually holds.

Consumption: :func:`harvest_window_closing_hazard` reads one phase's
survival curve as the discrete hazard that the position's peak lands
in the next hour — the structural-confirmation (completion) vote the
exit policy weighs alongside failed-retest structure at
``Settings.cohort_hazard_complete_threshold``. A phase with no cohort
fit scores 0.0: no second-stage evidence, no vote — and the vote
never fires an exit alone.

Event re-base (event redesign): :func:`predicted_peak_exit_signal`
is the exit stack's recommendation signal. It keys off the EVENT
forecast — the forecast's predicted ``expected_hours_to_peak`` (and
its predicted peak gain, carried through for the price-trigger
reading) — not any fixed horizon: an event predicted to peak at
500h produces a recommendation timed at 500h, a 45-minute event one
timed at 0.75h. The cohort fit's own mean time-to-peak is the
fallback when the forecast carries no prediction. The signal is a
computation, not an enablement: ``exit_pacing_enabled`` stays False
(falsification-gated) and nothing here arms, sizes, or fires an exit.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from common.config import Settings
from common.time import utc_now
from forecast.engine import ForecastEngine, _phase_slug
from forecast.hazard import HazardFit

# Lifecycle phases at or beyond IGNITION, excluding the terminal
# exits: live phases a held position can actually be in.
_COHORT_PHASE_SLUGS = frozenset({"ignition", "parabolic", "saturation", "collapse"})


def fit_cohort_peak_hazards(session: Session, *, settings: Settings) -> dict[str, HazardFit]:
    """Phase-conditioned peak hazards refit on the IGNITED cohort
    only (decision points at/after the asset's IGNITION transition),
    reusing forecast.hazard.DiscreteHazardModel and the phase
    buckets of forecast.engine._fit_phase_peak_hazards. Fitting on
    the full population is the defect this stage exists to remove:
    pre-ignition rows teach the hazard what unignited coins do."""
    engine = ForecastEngine()
    engine.settings = settings
    samples = engine._collect_samples(session, utc_now())
    cohort = [
        sample
        for sample in samples
        if _phase_slug(sample.features.get("lifecycle_phase")) in _COHORT_PHASE_SLUGS
    ]
    return engine._fit_phase_peak_hazards(session, cohort)


def harvest_window_closing_hazard(
    model: dict[str, HazardFit], *, phase: str, hours_in_position: float
) -> float:
    """Discrete closing hazard for ``phase`` at ``hours_in_position``:
    ``(S(h) - S(h+1)) / S(h)`` off the cohort fit's survival curve —
    the probability the position's peak lands in the next hour, given
    it has not landed yet. The curve is read at its own scale (one bin
    = one hour): with event-based fits the curve spans the censoring
    cap (1009 bins), so a position 500h in reads bin 500 — its true
    curve point, not a 24h tail. Hours beyond the fitted horizon read
    the last fitted bin; :func:`predicted_peak_exit_signal` never
    queries beyond the cap, so that rule now only guards legacy
    24h-scale fits handed in by older callers. A phase with no cohort
    fit (seeding, terminal, or a post-ignition phase with no cohort
    samples) and a fit with no learnable curve both score 0.0: no
    second-stage score. Survival already exhausted means the peak has
    certainly passed: 1.0."""
    fit = model.get(phase)
    if fit is None or len(fit.curve) < 2:
        return 0.0
    curve = fit.curve
    hour = min(max(int(hours_in_position), 0), len(curve) - 2)
    survival = curve[hour]
    if survival <= 0.0:
        return 1.0
    return min(1.0, max(0.0, (survival - curve[hour + 1]) / survival))


@dataclass(frozen=True)
class PeakExitSignal:
    """The exit stack's event-based recommendation for one position.

    ``exit_at_hours`` is measured from the position's decision/entry
    point on the EVENT clock: it is the predicted peak time, whenever
    the event completes — 0.75h for a 45-minute ignition, 500h for a
    three-week build — never a fixed horizon. ``None`` means no
    evidence (no forecast prediction and no cohort fit): no signal,
    mirroring the closing hazard's 0.0 no-vote convention.
    ``basis`` records which evidence produced the timing.
    ``expected_peak_gain_pct`` is the forecast's predicted peak gain,
    carried through for the price-trigger reading (validation spec
    §4.1's informational variant); this signal's timing never depends
    on it. ``closing_hazard`` is the cohort closing hazard evaluated
    at the signal hour — the completion-vote reading at the moment
    the recommendation fires.
    """

    exit_at_hours: float | None
    basis: str  # "predicted_peak" | "cohort_mean" | "none"
    expected_peak_gain_pct: float | None
    closing_hazard: float


def predicted_peak_exit_signal(
    model: dict[str, HazardFit],
    *,
    phase: str,
    expected_hours_to_peak: float | None = None,
    expected_peak_gain_pct: float | None = None,
    settings: Settings,
) -> PeakExitSignal:
    """Exit recommendation timed to the predicted peak window.

    The EVENT forecast leads: when it carries an
    ``expected_hours_to_peak``, the recommendation is that hour,
    clamped to the censoring cap (``forecast_event_cap_hours``) — a
    prediction past the cap is a censored event, and the cap is where
    its episode resolves. Without a forecast prediction, the cohort
    fit's mean time-to-peak for the position's phase is the timing.
    With neither, there is no signal. This computes the
    recommendation only: it does not consult ``exit_pacing_enabled``
    and changes no position — enablement stays with the
    falsification-gated policy layers that consume the signal.
    """
    cap = float(settings.forecast_event_cap_hours)
    if expected_hours_to_peak is not None:
        exit_at = min(max(float(expected_hours_to_peak), 0.0), cap)
        basis = "predicted_peak"
    else:
        fit = model.get(phase)
        mean = fit.mean_time_to_peak if fit is not None else None
        if mean is None:
            return PeakExitSignal(None, "none", expected_peak_gain_pct, 0.0)
        exit_at = min(max(float(mean), 0.0), cap)
        basis = "cohort_mean"
    return PeakExitSignal(
        exit_at_hours=exit_at,
        basis=basis,
        expected_peak_gain_pct=expected_peak_gain_pct,
        closing_hazard=harvest_window_closing_hazard(model, phase=phase, hours_in_position=exit_at),
    )
