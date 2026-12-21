"""Event-resolution state machine for the event-based validation harness.

Spec: ``docs``/event validation grading spec §2 (resolution and censoring).
Each graded decision point resolves into exactly one state, determined by
the forward evidence, never by the forecast:

- ``resolved_event`` — a qualifying peak occurred and was confirmed at or
  before the event cap;
- ``resolved_no_event`` — the full cap of forward path was observed (or the
  asset reached a terminal lifecycle phase with its path observed) and no
  confirmed qualifying peak occurred;
- ``censored`` — everything else, with a named cause. Censored rows enter
  no metric — not as misses, not as negatives, not as zeroes — but they are
  always counted and reported, by cause, beside every grading block.

The cap (1008 h, six weeks) is a *censoring boundary*, not a prediction
window: it bounds how long grading waits for an outcome, never what the
model is allowed to predict. This module is pure: loaders in
``validation.harness`` assemble :class:`EventEvidence` from persisted rows
and grading cells consume the resulting :class:`Resolution` objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum

from validation.report import MetricCell

# The event cap: six weeks. A censoring boundary (spec §1/§2), replacing
# the retired 24 h forward window as the harness's outer time bound.
EVENT_CAP_HOURS = 1008.0

# Spec §2.4.3 (pre-registered guard): above this censored share of eligible
# decision points, every verdict in the block is insufficient_data.
CENSORING_GUARD_SHARE = 0.5


class ResolutionState(Enum):
    RESOLVED_EVENT = "resolved_event"
    RESOLVED_NO_EVENT = "resolved_no_event"
    CENSORED = "censored"


class CensoringCause(Enum):
    # decision_ts + cap is still in the future and no event has confirmed.
    CAP_NOT_REACHED = "censored_cap_not_reached"
    # Persisted snapshots end before the cap and before any resolution.
    HISTORY_ENDED = "censored_history_ended"
    # Snapshots exist but fail the evidence-sufficiency rule somewhere a
    # peak could hide.
    THIN_EVIDENCE = "censored_thin_evidence"
    # The path crossed the gain threshold but no confirming drawdown was
    # observed before the evidence ran out. Not an event: the peak's
    # height and time are both unknown until it turns.
    UNCONFIRMED_PEAK = "censored_unconfirmed_peak"
    # Exit grading only (spec §4): the event resolved for entry, but the
    # post-peak path is not observed to the trough or the cap.
    NO_AFTERMATH = "censored_no_aftermath"


@dataclass
class EventEvidence:
    """Forward evidence for one decision point, assembled by a loader.

    ``history_end_ts`` is the end of persisted forward evidence for the
    asset (last snapshot at or after ``decision_ts``). ``as_of`` is the
    grading time. ``peak_gain_pct`` / ``peak_hours`` describe the maximum
    forward gain observed on the persisted path and when it occurred;
    ``peak_confirmed`` is the label set's confirmation verdict (the
    drawdown that closes an exit window / opens the harvest label).
    ``evidence_sufficient`` is the label engine's density verdict over
    the observed path. ``terminal_no_event`` marks an asset that reached
    a terminal lifecycle phase (rugged / dead) with its path observed to
    that point — death is an observed outcome, not missing data (spec
    §2.2). ``aftermath_observed`` is the exit-grading analogue: the
    post-peak path is observed at least to the trough or the cap.
    """

    asset_id: int
    decision_ts: datetime
    as_of: datetime
    history_end_ts: datetime | None
    peak_gain_pct: float | None = None
    peak_hours: float | None = None
    peak_confirmed: bool = False
    evidence_sufficient: bool = True
    terminal_no_event: bool = False
    aftermath_observed: bool = True


@dataclass
class Resolution:
    """The grading state of one decision point."""

    asset_id: int
    decision_ts: datetime
    state: ResolutionState
    cause: CensoringCause | None = None
    # Hours of usable forward evidence after decision_ts (censored rows).
    censoring_hours: float = 0.0
    # Elapsed hours decision_ts -> confirmed peak (resolved_event only).
    # Ground truth exists only here; never imputed for other states.
    event_hours: float | None = None

    @property
    def resolved(self) -> bool:
        return self.state is not ResolutionState.CENSORED


def _hours_between(start: datetime, end: datetime) -> float:
    return max((end - start).total_seconds() / 3600.0, 0.0)


def classify_resolution(
    evidence: EventEvidence,
    *,
    cap_hours: float = EVENT_CAP_HOURS,
    gain_threshold: float = 1.0,
) -> Resolution:
    """Resolve one decision point per spec §2.1–§2.3.

    ``gain_threshold`` is the qualifying-peak bar (the harness's
    ENTRY_GAIN_THRESHOLD, +100%): the event model does not get a softer
    definition of success than the model it claims to replace.
    """
    ev = evidence
    observed_hours = (
        _hours_between(ev.decision_ts, ev.history_end_ts) if ev.history_end_ts is not None else 0.0
    )
    censoring_hours = min(observed_hours, cap_hours)

    # Thin evidence first: if the density rule fails somewhere a peak
    # could hide, no other verdict on this path is trustworthy — not
    # even an apparent peak, which may be an interpolation artefact.
    if not ev.evidence_sufficient:
        return Resolution(
            asset_id=ev.asset_id,
            decision_ts=ev.decision_ts,
            state=ResolutionState.CENSORED,
            cause=CensoringCause.THIN_EVIDENCE,
            censoring_hours=censoring_hours,
        )

    crossed = ev.peak_gain_pct is not None and ev.peak_gain_pct >= gain_threshold
    if crossed and ev.peak_confirmed:
        return Resolution(
            asset_id=ev.asset_id,
            decision_ts=ev.decision_ts,
            state=ResolutionState.RESOLVED_EVENT,
            event_hours=ev.peak_hours,
        )
    if crossed:
        # A threshold crossing without confirmation is not an event for
        # grading (spec §2.3), whatever else is true of the window.
        return Resolution(
            asset_id=ev.asset_id,
            decision_ts=ev.decision_ts,
            state=ResolutionState.CENSORED,
            cause=CensoringCause.UNCONFIRMED_PEAK,
            censoring_hours=censoring_hours,
        )

    full_cap_observed = observed_hours >= cap_hours
    if full_cap_observed or ev.terminal_no_event:
        return Resolution(
            asset_id=ev.asset_id,
            decision_ts=ev.decision_ts,
            state=ResolutionState.RESOLVED_NO_EVENT,
        )

    # Unresolved: name the cause. If evidence still reaches the grading
    # clock, the window is simply still accruing; if the persisted path
    # stopped short of both the cap and now, history ended under it.
    if ev.history_end_ts is not None and ev.history_end_ts >= ev.as_of:
        cause = CensoringCause.CAP_NOT_REACHED
    elif ev.history_end_ts is not None and ev.history_end_ts >= ev.decision_ts:
        cause = CensoringCause.HISTORY_ENDED
    else:
        cause = CensoringCause.CAP_NOT_REACHED
    return Resolution(
        asset_id=ev.asset_id,
        decision_ts=ev.decision_ts,
        state=ResolutionState.CENSORED,
        cause=cause,
        censoring_hours=censoring_hours,
    )


def classify_exit_resolution(
    entry: Resolution,
    *,
    aftermath_observed: bool,
) -> Resolution:
    """Exit-grading resolution for one decision point (spec §4 preamble).

    An event resolved for entry whose post-peak aftermath is unobserved
    is censored *for exit grading* (``censored_no_aftermath``) even
    though it stays resolved for entry — the two blocks keep separate
    denominators. Non-event resolutions carry over unchanged: a
    no-event or entry-censored row has no episode to grade.
    """
    if entry.state is ResolutionState.RESOLVED_EVENT and not aftermath_observed:
        return Resolution(
            asset_id=entry.asset_id,
            decision_ts=entry.decision_ts,
            state=ResolutionState.CENSORED,
            cause=CensoringCause.NO_AFTERMATH,
            censoring_hours=entry.censoring_hours,
            event_hours=entry.event_hours,
        )
    return entry


def resolved_only(resolutions: list[Resolution]) -> list[Resolution]:
    """The graded subset: resolved rows only (spec §2.4.1).

    Censored rows are withheld from every metric — the generalisation of
    the 24 h harness's unresolved-row rule to the event cap.
    """
    return [r for r in resolutions if r.resolved]


@dataclass
class ResolutionSummary:
    """Counts for one grading block: resolved split + censored by cause."""

    eligible: int = 0
    resolved_event: int = 0
    resolved_no_event: int = 0
    censored: int = 0
    censored_by_cause: dict[str, int] = field(default_factory=dict)

    @property
    def resolved(self) -> int:
        return self.resolved_event + self.resolved_no_event

    @property
    def censored_share(self) -> float:
        return self.censored / self.eligible if self.eligible else 0.0

    def guard_tripped(self, *, threshold: float = CENSORING_GUARD_SHARE) -> bool:
        """Spec §2.4.3: censored share strictly above the threshold."""
        return self.eligible > 0 and self.censored_share > threshold


def summarize_resolutions(resolutions: list[Resolution]) -> ResolutionSummary:
    summary = ResolutionSummary(eligible=len(resolutions))
    for r in resolutions:
        if r.state is ResolutionState.RESOLVED_EVENT:
            summary.resolved_event += 1
        elif r.state is ResolutionState.RESOLVED_NO_EVENT:
            summary.resolved_no_event += 1
        else:
            summary.censored += 1
            key = r.cause.value if r.cause is not None else "censored"
            summary.censored_by_cause[key] = summary.censored_by_cause.get(key, 0) + 1
    return summary


def apply_censoring_guard(
    cells: list[MetricCell],
    summary: ResolutionSummary,
    *,
    threshold: float = CENSORING_GUARD_SHARE,
) -> list[MetricCell]:
    """Force a block's verdicts to insufficient_data when the guard trips.

    Spec §2.4.3: a model graded only on the share of its calls that
    happened to resolve early is graded on a survivorship-flattered
    subset. Descriptive values and intervals are left untouched — only
    verdicts are withheld, and each cell's note names the guard and the
    censored share so the state is explicit in the report.
    """
    if not summary.guard_tripped(threshold=threshold):
        return cells
    note = (
        f"censoring-share guard: {summary.censored}/{summary.eligible} "
        f"eligible decision points censored "
        f"({summary.censored_share:.1%} > {threshold:.0%}); "
        "verdict withheld per spec §2.4.3"
    )
    guarded: list[MetricCell] = []
    for cell in cells:
        guarded.append(
            replace(
                cell,
                verdict="insufficient_data",
                note=f"{cell.note}; {note}" if cell.note else note,
            )
        )
    return guarded
