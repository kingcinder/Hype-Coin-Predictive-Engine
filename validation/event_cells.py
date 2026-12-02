"""Event-based grading cells — validation-spec §§3–6 (stream S16).

Grades the event forecaster (``gbm-hist-v2-event`` class: ``p_event``,
``expected_hours_to_peak``, ``expected_peak_gain_pct`` per decision point,
1008 h event cap as a censoring boundary) against realized forward paths,
and evaluates the pre-registered falsification bars F1–F6 against the 24 h
baseline (``gbm-hist-v1``, live entry grade 2026-12-01: precision@20 = 0.15
vs a 0.14 base rate — indistinguishable).

This module is the CELLS layer only. It consumes already-resolved rows:

* resolution / censoring state comes from the S15 state machine
  (validation-spec §2): each row arrives as ``resolved_event``,
  ``resolved_no_event`` or ``censored`` with a named cause. Censored rows
  enter NO metric («2.4.1) — they are counted, by cause, in the block
  summary, and a censored share > 50% forces every verdict in the block
  to ``insufficient_data`` («2.4.3).
* exit episodes arrive with the «4.1 predicted-peak policy already
  replayed (``policy_gain_pct`` net of the harness cost model, produced
  by the same replay machinery as ``validation.harness.ExitRow``).

Integration points for S15 (validation core / loaders):

* build :class:`EventEntryRow` / :class:`EventExitRow` from persisted
  forecasts + the event label set, keyed by
  ``Forecast.details["source_features_ts"]`` (spec «1.1);
* call :func:`evaluate_event_entry` (all rows and, separately, the live
  stratum), :func:`evaluate_event_lead_time`, :func:`evaluate_event_exit`;
* call :func:`grade_event_model` for the «6 falsification block and the
  ``event_entry_validated`` / ``event_exit_validated`` booleans that
  ``validation/status.py`` will surface beside the 24 h ones («6.2);
* report shape «8: the returned cells are plain ``MetricCell`` rows with
  outputs ``entry_event`` / ``exit_event``; the falsification rows are
  :class:`FalsificationBar` dataclasses with ``as_dict()``.

Verdict discipline (spec «5): denominators are printed on every cell;
n >= 30 reports a value, n >= 100 earns a verdict; below that the cell
reads ``insufficient_data``. Training-time metrics are never inputs
here — bars are graded only on persisted forecasts vs realized paths
(«6.4), and the paired same-decision-point comparison vs v1 is primary
evidence for F1 where it exists («6.3).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime

import numpy as np

from validation.baselines import (
    base_rate_proportion,
    base_rate_wilson_ci,
    random_topk_precision_ci,
)
from validation.harness import (
    ENTRY_GAIN_THRESHOLD,
    ENTRY_PRECISION_K,
    LIVE_PHASES,
    captured_fraction,
)
from validation.metrics import (
    CALIBRATION_TRUST_CEILING,
    WilsonCI,
    bootstrap_ci,
    bootstrap_ci_generic,
    bootstrap_rows_ci,
    brier_base_rate,
    brier_score,
    concordance_index,
    expected_calibration_error,
    harrell_c_index,
    reliability_table,
    verdict,
    wilson_ci,
)
from validation.report import MetricCell

__all__ = [
    "CENSORED",
    "EVENT_CAP_HOURS",
    "EventBlockSummary",
    "EventEntryRow",
    "EventExitRow",
    "EventGradingResult",
    "FalsificationBar",
    "RESOLVED_EVENT",
    "RESOLVED_NO_EVENT",
    "evaluate_event_entry",
    "evaluate_event_exit",
    "evaluate_event_lead_time",
    "grade_event_model",
]

# --- spec constants -------------------------------------------------------

EVENT_CAP_HOURS = 1008.0  # 6 weeks; a censoring boundary, not a window (§1)
REPORT_FLOOR = 30  # §5: a value may be printed
VERDICT_FLOOR = 100  # §5: a verdict may be issued
CENSORING_SHARE_LIMIT = 0.50  # §2.4.3 guard

RESOLVED_EVENT = "resolved_event"
RESOLVED_NO_EVENT = "resolved_no_event"
CENSORED = "censored"
# §2.3 named causes (+ §4's exit-only cause).
CENSOR_CAUSES = frozenset(
    {
        "censored_cap_not_reached",
        "censored_history_ended",
        "censored_thin_evidence",
        "censored_unconfirmed_peak",
        "censored_no_aftermath",
    }
)

# Falsification bars (§6.1), pre-registered in the spec — not adjustable here.
F1_V1_POINT = 0.15  # the 24 h model's measured precision@20 point value
F1_MIN_POINT = 0.25
F1_MIN_TOPK_EVENTS = 10  # §5 precision@K verdict floor addendum
F2_MIN_LIFT = 1.5
F3_MAX_BIN_ERROR = 0.15
F3_BIN_VERDICT_N = 30
F4_MAX_MEDIAN_ABS_LOG2 = 1.0
F4_MIN_C_INDEX = 0.60
F5_MAX_ABS_MEAN_SIGNED_REL_ERROR = 0.25
F5_SLOPE_LOW, F5_SLOPE_HIGH = 0.7, 1.3
F5_BIN_MIN_N = 30
GAIN_BIN_MIN_N = 30  # §3.4 decile merging floor

ENTRY_OUTPUT = "entry_event"
EXIT_OUTPUT = "exit_event"

# Actual-time bands for the stratified timing descriptives (§3.3).
_TIMING_BANDS: tuple[tuple[str, float, float], ...] = (
    ("le_6h", 0.0, 6.0),
    ("6_48h", 6.0, 48.0),
    ("48_336h", 48.0, 336.0),
    ("gt_336h", 336.0, math.inf),
)


# --- row contract (built by S15 loaders from persisted rows) ---------------


@dataclass
class EventEntryRow:
    """One event-model decision point with its S15 resolution state.

    Forecast fields are the persisted event-model outputs (spec §1.2);
    outcome fields are defined only where the resolution state makes
    them meaningful (§1.3, §2.4.5): ``actual_*`` timing/gain ground
    truth exists only for ``resolved_event`` rows. ``leakage_excluded``
    rows (§1.4 point-in-time rule) are removed from every denominator
    and counted separately — never silently dropped.
    """

    asset_id: int
    decision_ts: datetime | None = None
    p_event: float | None = None
    expected_hours_to_peak: float | None = None
    expected_peak_gain_pct: float | None = None
    research_priority: float | None = None
    # Same-row volume comparator for the F2 volume-only ranking (§3.1).
    volume_rank_value: float | None = None
    phase_at_score: str | None = None  # live stratum via LIVE_PHASES
    resolution: str = CENSORED
    censoring_cause: str | None = None
    censoring_hours: float | None = None
    actual_hours_to_peak: float | None = None
    actual_peak_gain_pct: float | None = None
    actual_max_gain_pct: float | None = None
    leakage_excluded: bool = False


@dataclass
class EventExitRow:
    """One resolved-event decision point as an exit-grading episode (§4).

    Gains mirror ``validation.harness.ExitRow`` (proceeds-relative, net
    of costs): ``policy_gain_pct`` is the §4.1 predicted-peak exit,
    ``pev_gain_pct`` the executable peak (``executable_peak_gain_s10``),
    ``clairvoyant_gain_pct`` the raw price peak. ``hold_gain_pct`` is
    the net gain of holding to the post-peak trough; ``None`` means the
    aftermath is unobserved and the episode is exit-censored with cause
    ``censored_no_aftermath`` (§4 preamble) even though it is resolved
    for entry grading.
    """

    asset_id: int
    decision_ts: datetime | None = None
    pev_gain_pct: float = 0.0
    clairvoyant_gain_pct: float = 0.0
    policy_gain_pct: float = 0.0
    ladder_gain_pct: float = 0.0
    horizon_gain_pct: float = 0.0
    hold_gain_pct: float | None = None


@dataclass
class EventBlockSummary:
    """Denominator accounting for one grading block (§2.4.2, §5.2)."""

    eligible: int = 0
    resolved: int = 0
    resolved_events: int = 0
    censored: int = 0
    censored_by_cause: dict[str, int] = field(default_factory=dict)
    censored_share: float = 0.0
    leakage_excluded: int = 0
    verdicts_blocked_by_censoring: bool = False

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class FalsificationBar:
    """One §6.1 bar: status, deciding values, denominator, shortfall."""

    bar: str  # F1..F6
    status: str  # cleared / failed / not_yet_falsifiable
    n: int = 0
    floor: int = VERDICT_FLOOR
    value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    shortfall: str = ""
    note: str = ""

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class EventGradingResult:
    cells: list[MetricCell]
    falsification: list[FalsificationBar]
    entry_summary: EventBlockSummary
    exit_summary: EventBlockSummary
    event_entry_validated: bool
    event_exit_validated: bool
    better_than_v1_baseline: bool
    declaration_note: str = ""


# --- shared helpers --------------------------------------------------------


def _insufficient(
    output: str, metric: str, regime: str, n: int, note: str = "insufficient samples"
) -> MetricCell:
    return MetricCell(
        output=output,
        metric=metric,
        regime=regime,
        n=n,
        value=float("nan"),
        ci_low=float("nan"),
        ci_high=float("nan"),
        baseline_value=float("nan"),
        baseline_ci_low=float("nan"),
        baseline_ci_high=float("nan"),
        verdict="insufficient_data",
        note=note,
    )


def _split_entry(
    rows: list[EventEntryRow],
) -> tuple[list[EventEntryRow], list[EventEntryRow], int]:
    """(resolved, censored, leakage_excluded) over the eligible universe."""
    resolved: list[EventEntryRow] = []
    censored: list[EventEntryRow] = []
    leakage = 0
    for r in rows:
        if r.leakage_excluded:
            leakage += 1
        elif r.resolution in (RESOLVED_EVENT, RESOLVED_NO_EVENT):
            resolved.append(r)
        else:
            censored.append(r)
    return resolved, censored, leakage


def _entry_summary(rows: list[EventEntryRow]) -> EventBlockSummary:
    resolved, censored, leakage = _split_entry(rows)
    eligible = len(resolved) + len(censored)
    by_cause: dict[str, int] = {}
    for r in censored:
        cause = r.censoring_cause or "censored_unspecified"
        by_cause[cause] = by_cause.get(cause, 0) + 1
    share = (len(censored) / eligible) if eligible else 0.0
    return EventBlockSummary(
        eligible=eligible,
        resolved=len(resolved),
        resolved_events=sum(1 for r in resolved if r.resolution == RESOLVED_EVENT),
        censored=len(censored),
        censored_by_cause=by_cause,
        censored_share=share,
        leakage_excluded=leakage,
        verdicts_blocked_by_censoring=share > CENSORING_SHARE_LIMIT,
    )


def _apply_censoring_guard(
    cells: list[MetricCell], summary: EventBlockSummary
) -> list[MetricCell]:
    """§2.4.3: censored share > 50% withholds every verdict in the block.

    Values and CIs stay printed (descriptive statistics are still
    reported, labelled with the censored share); only verdicts fall.
    """
    if not summary.verdicts_blocked_by_censoring:
        return cells
    for cell in cells:
        if cell.verdict != "insufficient_data":
            cell.verdict = "insufficient_data"
            cell.note = (
                f"{cell.note} | verdict withheld by the censoring-share guard "
                f"(§2.4.3): censored share {summary.censored_share:.2f} > "
                f"{CENSORING_SHARE_LIMIT:.2f}"
            ).strip(" |")
    return cells


def _ranked(
    rows: list[EventEntryRow], key: str
) -> list[EventEntryRow]:
    """Stable descending rank by a forecast field (None excluded)."""
    pairs = [(getattr(r, key), r) for r in rows if getattr(r, key) is not None]
    pairs.sort(key=lambda pair: pair[0], reverse=True)
    return [r for _v, r in pairs]


def _hits(rows: list[EventEntryRow]) -> np.ndarray:
    return np.array(
        [1.0 if r.resolution == RESOLVED_EVENT else 0.0 for r in rows], dtype=float
    )


def _gain_lift(priorities: np.ndarray, hits: np.ndarray) -> float:
    """Top-decile hit rate ÷ overall hit rate (mirrors harness._gain_lift)."""
    n = len(hits)
    if n == 0:
        return float("nan")
    base = float(np.mean(hits))
    if not np.isfinite(base) or base <= 0:
        return float("nan")
    order = np.argsort(-np.asarray(priorities, dtype=float), kind="stable")
    decile = max(1, math.ceil(n * 0.1))
    return float(np.mean(np.asarray(hits, dtype=float)[order][:decile]) / base)


def _precision_cell(
    *,
    output: str,
    metric: str,
    regime: str,
    ranked: list[EventEntryRow],
    k: int,
    note: str,
) -> MetricCell:
    """precision@K over an already-ranked resolved row list (§3.1)."""
    n = len(ranked)
    if n < REPORT_FLOOR:
        return _insufficient(output, metric, regime, n)
    hits = _hits(ranked)
    base = base_rate_proportion(hits)
    base_ci = base_rate_wilson_ci(hits)
    k_eff = min(k, n)
    hits_top = float(hits[:k_eff].sum())
    precision = hits_top / k_eff
    precision_ci = wilson_ci(hits_top, k_eff)
    return MetricCell(
        output=output,
        metric=metric,
        regime=regime,
        n=n,
        value=precision,
        ci_low=precision_ci.low,
        ci_high=precision_ci.high,
        baseline_value=base,
        baseline_ci_low=base_ci.low,
        baseline_ci_high=base_ci.high,
        verdict=verdict(
            precision,
            precision_ci,
            base,
            base_ci,
            higher_is_better=True,
            n=n,
            min_samples=VERDICT_FLOOR,
        ),
        note=note,
    )


# --- entry core statistics (shared by the cells and the bars) --------------


@dataclass
class _EntryCore:
    summary: EventBlockSummary
    resolved: list[EventEntryRow]
    # precision / ranking
    ranked: list[EventEntryRow] = field(  # resolved, by research_priority
        default_factory=list
    )
    precision_at_20: float = float("nan")
    precision_ci: WilsonCI = WilsonCI(float("nan"), float("nan"))
    base_rate: float = float("nan")
    base_ci: WilsonCI = WilsonCI(float("nan"), float("nan"))
    null_ci: WilsonCI = WilsonCI(float("nan"), float("nan"))
    precision_verdict: str = "insufficient_data"
    volume_precision_at_20: float = float("nan")
    lift: float = float("nan")
    lift_ci: tuple[float, float] = (float("nan"), float("nan"))
    # calibration
    brier: float = float("nan")
    brier_verdict: str = "insufficient_data"
    ece: float = float("nan")
    reliability: list[dict[str, float]] = field(default_factory=list)
    concordance: float = float("nan")
    # timing
    timing_actual: np.ndarray = field(default_factory=lambda: np.array([]))
    timing_predicted: np.ndarray = field(default_factory=lambda: np.array([]))
    median_abs_log2: float = float("nan")
    median_abs_log2_ci: tuple[float, float] = (float("nan"), float("nan"))
    within2_share: float = float("nan")
    within2_ci: WilsonCI = WilsonCI(float("nan"), float("nan"))
    const_median_abs_log2: float = float("nan")
    const_within2_share: float = float("nan")
    c_index: float = float("nan")
    c_index_ci: tuple[float, float] = (float("nan"), float("nan"))
    comparable_pairs: int = 0
    c_index_events: int = 0
    # gain calibration
    gain_pred: np.ndarray = field(default_factory=lambda: np.array([]))
    gain_actual: np.ndarray = field(default_factory=lambda: np.array([]))
    mean_signed_rel_error: float = float("nan")
    gain_slope: float = float("nan")
    gain_bins: list[dict[str, float]] = field(default_factory=list)


def _comparable_pairs(times: np.ndarray, events: np.ndarray) -> int:
    """Count Harrell-comparable pairs (the §5 timing-concordance floor)."""
    n = len(times)
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            e_i, e_j = events[i], events[j]
            t_i, t_j = times[i], times[j]
            if e_i and e_j:
                if t_i != t_j:
                    pairs += 1
            elif e_i and not e_j:
                if t_i < t_j:
                    pairs += 1
            elif e_j and not e_i:
                if t_j < t_i:
                    pairs += 1
    return pairs


def _gain_decile_bins(
    pred: np.ndarray, actual: np.ndarray
) -> list[dict[str, float]]:
    """Deciles of predicted gain, small bins merged toward the centre (§3.4).

    Merge rule: the smallest sub-floor bin merges with its SMALLER
    neighbour (ties break toward the centre), so two adjacent thin
    deciles combine with each other before either is absorbed into an
    already-fat bin — with 160 events this yields five bins of 32
    rather than four bins of 32/32/32/64.
    """
    if len(pred) == 0:
        return []
    order = np.argsort(pred, kind="stable")
    groups: list[list[int]] = [
        list(g) for g in np.array_split(order, 10) if len(g) > 0
    ]
    while len(groups) > 1 and any(len(g) < GAIN_BIN_MIN_N for g in groups):
        idx = min(range(len(groups)), key=lambda i: len(groups[i]))
        if len(groups[idx]) >= GAIN_BIN_MIN_N:
            break
        centre = (len(groups) - 1) / 2.0
        neighbours = [j for j in (idx - 1, idx + 1) if 0 <= j < len(groups)]
        j = min(
            neighbours,
            key=lambda j: (len(groups[j]), abs(j - centre)),
        )
        merged = groups[idx] + groups[j]
        lo, hi = min(idx, j), max(idx, j)
        groups = groups[:lo] + [merged] + groups[hi + 1 :]
    return [
        {
            "n": float(len(g)),
            "mean_pred": float(np.mean(pred[g])),
            "mean_actual": float(np.mean(actual[g])),
        }
        for g in groups
    ]


def _entry_core(rows: list[EventEntryRow]) -> _EntryCore:
    summary = _entry_summary(rows)
    resolved, _censored, _leak = _split_entry(rows)
    core = _EntryCore(summary=summary, resolved=resolved)
    ranked = _ranked(resolved, "research_priority")
    core.ranked = ranked

    # --- precision@20 + ranking (over ranked resolved rows) ---
    if len(ranked) >= REPORT_FLOOR:
        hits = _hits(ranked)
        core.base_rate = base_rate_proportion(hits)
        core.base_ci = base_rate_wilson_ci(hits)
        k_eff = min(ENTRY_PRECISION_K, len(ranked))
        hits_top = float(hits[:k_eff].sum())
        core.precision_at_20 = hits_top / k_eff
        core.precision_ci = wilson_ci(hits_top, k_eff)
        core.null_ci = random_topk_precision_ci(hits, k_eff)
        core.precision_verdict = verdict(
            core.precision_at_20,
            core.precision_ci,
            core.base_rate,
            core.base_ci,
            higher_is_better=True,
            n=len(ranked),
            min_samples=VERDICT_FLOOR,
        )
        priorities = np.array(
            [r.research_priority for r in ranked if r.research_priority is not None],
            dtype=float,
        )
        core.lift = _gain_lift(priorities, hits)
        core.lift_ci = bootstrap_rows_ci(priorities, hits, _gain_lift)
        both = [
            r
            for r in resolved
            if r.research_priority is not None and r.volume_rank_value is not None
        ]
        if len(both) >= REPORT_FLOOR:
            by_volume = _ranked(both, "volume_rank_value")
            vh = _hits(by_volume)
            core.volume_precision_at_20 = float(
                vh[: min(ENTRY_PRECISION_K, len(vh))].mean()
            )

    # --- p_event calibration (resolved rows with a probability) ---
    prob_rows = [r for r in resolved if r.p_event is not None]
    if len(prob_rows) >= REPORT_FLOOR:
        probs = np.array([r.p_event for r in prob_rows], dtype=float)
        labels = _hits(prob_rows)
        core.brier = brier_score(probs, labels)
        b = base_rate_proportion(labels)
        core.brier_verdict = verdict(
            core.brier,
            WilsonCI(*bootstrap_rows_ci(probs, labels, brier_score)),
            brier_base_rate(b),
            WilsonCI(
                *bootstrap_rows_ci(
                    np.full(len(labels), b), labels, brier_score
                )
            ),
            higher_is_better=False,
            n=len(prob_rows),
            min_samples=VERDICT_FLOOR,
        )
        core.ece = expected_calibration_error(probs, labels)
        core.reliability = reliability_table(probs, labels)
        core.concordance = concordance_index(probs, labels)

    # --- timing (resolved events with a usable prediction) ---
    timing_rows = [
        r
        for r in resolved
        if r.resolution == RESOLVED_EVENT
        and r.expected_hours_to_peak is not None
        and r.actual_hours_to_peak is not None
        and r.expected_hours_to_peak > 0
        and r.actual_hours_to_peak > 0
    ]
    if timing_rows:
        actual = np.array([r.actual_hours_to_peak for r in timing_rows], dtype=float)
        predicted = np.array(
            [r.expected_hours_to_peak for r in timing_rows], dtype=float
        )
        core.timing_actual, core.timing_predicted = actual, predicted
        abs_log2 = np.abs(np.log2(actual / predicted))
        core.median_abs_log2 = float(np.median(abs_log2))
        core.median_abs_log2_ci = bootstrap_rows_ci(
            actual, predicted, lambda a, p: float(np.median(np.abs(np.log2(a / p))))
        )
        within = float(np.mean(abs_log2 <= 1.0))
        core.within2_share = within
        core.within2_ci = wilson_ci(within * len(abs_log2), len(abs_log2))
        const_pred = np.full(len(actual), float(np.median(actual)))
        const_abs = np.abs(np.log2(actual / const_pred))
        core.const_median_abs_log2 = float(np.median(const_abs))
        core.const_within2_share = float(np.mean(const_abs <= 1.0))

    # --- timing concordance over ALL eligible rows (censored as censored) ---
    c_rows: list[tuple[float, float, float]] = []  # (risk, time, event)
    for r in rows:
        if r.leakage_excluded or r.expected_hours_to_peak is None:
            continue
        if r.resolution == RESOLVED_EVENT and r.actual_hours_to_peak is not None:
            c_rows.append((-r.expected_hours_to_peak, r.actual_hours_to_peak, 1.0))
        elif r.resolution == RESOLVED_NO_EVENT:
            c_rows.append((-r.expected_hours_to_peak, EVENT_CAP_HOURS, 0.0))
        elif r.censoring_hours is not None:
            c_rows.append((-r.expected_hours_to_peak, r.censoring_hours, 0.0))
    if len(c_rows) >= 2:
        risk = np.array([c[0] for c in c_rows], dtype=float)
        times = np.array([c[1] for c in c_rows], dtype=float)
        events = np.array([c[2] for c in c_rows], dtype=float)
        core.comparable_pairs = _comparable_pairs(times, events)
        core.c_index_events = int(events.sum())
        if core.comparable_pairs > 0:
            core.c_index = harrell_c_index(risk, times, events)
            core.c_index_ci = bootstrap_ci_generic(
                lambda rk, tm, ev: harrell_c_index(rk, tm, ev),
                risk,
                times,
                events,
                n_boot=100,
            )

    # --- gain calibration (resolved events with a gain prediction) ---
    gain_rows = [
        r
        for r in resolved
        if r.resolution == RESOLVED_EVENT
        and r.expected_peak_gain_pct is not None
        and r.actual_peak_gain_pct is not None
        and r.actual_peak_gain_pct > 0
    ]
    if gain_rows:
        pred = np.array([r.expected_peak_gain_pct for r in gain_rows], dtype=float)
        act = np.array([r.actual_peak_gain_pct for r in gain_rows], dtype=float)
        core.gain_pred, core.gain_actual = pred, act
        core.mean_signed_rel_error = float(np.mean((pred - act) / act))
        var = float(np.var(pred))
        core.gain_slope = (
            float(np.cov(pred, act, ddof=0)[0, 1] / var) if var > 0 else float("nan")
        )
        core.gain_bins = _gain_decile_bins(pred, act)
    return core


# --- entry cells ------------------------------------------------------------


def evaluate_event_entry(
    rows: list[EventEntryRow], *, regime: str = "unclassified"
) -> tuple[list[MetricCell], EventBlockSummary]:
    """All §3 entry cells over one row set (all rows, or one stratum).

    The caller filters strata (live stratum = ``phase_at_score`` in
    ``LIVE_PHASES``); denominators in the summary describe the rows
    actually passed in.
    """
    core = _entry_core(rows)
    cells = _entry_cells_from_core(core, regime=regime)
    return _apply_censoring_guard(cells, core.summary), core.summary


def _entry_cells_from_core(
    core: _EntryCore, *, regime: str = "unclassified"
) -> list[MetricCell]:
    """§3 cells from a precomputed entry core (no guard applied)."""
    resolved = core.resolved
    cells: list[MetricCell] = []
    out = ENTRY_OUTPUT

    ranked = core.ranked
    cells.append(
        _precision_cell(
            output=out,
            metric="precision_at_20",
            regime=regime,
            ranked=ranked,
            k=ENTRY_PRECISION_K,
            note=(
                "share of the top 20 by research_priority resolving as a "
                "confirmed event (hit = ENTRY_GAIN_THRESHOLD >= "
                f"{ENTRY_GAIN_THRESHOLD}); gate cell for F1"
            ),
        )
    )
    for k in (10, 50):
        cells.append(
            _precision_cell(
                output=out,
                metric=f"precision_at_{k}",
                regime=regime,
                ranked=ranked,
                k=k,
                note=f"secondary precision@{k} over the same ranked resolved rows",
            )
        )

    # Volume-only ranking on the same resolved rows (§3.1 baseline 3 / F2).
    vol_ranked = _ranked(resolved, "volume_rank_value")
    cells.append(
        _precision_cell(
            output=out,
            metric="volume_precision_at_20",
            regime=regime,
            ranked=vol_ranked,
            k=ENTRY_PRECISION_K,
            note="volume-only ranking precision@20 on the same resolved rows (F2 comparator)",
        )
    )

    # Gain lift (§3.5).
    n_ranked = len(ranked)
    if n_ranked < REPORT_FLOOR:
        cells.append(_insufficient(out, "gain_lift_top_decile", regime, n_ranked))
    else:
        cells.append(
            MetricCell(
                output=out,
                metric="gain_lift_top_decile",
                regime=regime,
                n=n_ranked,
                value=core.lift,
                ci_low=core.lift_ci[0],
                ci_high=core.lift_ci[1],
                baseline_value=1.0,
                baseline_ci_low=1.0,
                baseline_ci_high=1.0,
                verdict=verdict(
                    core.lift,
                    WilsonCI(*core.lift_ci),
                    1.0,
                    WilsonCI(1.0, 1.0),
                    higher_is_better=True,
                    n=n_ranked,
                    min_samples=VERDICT_FLOOR,
                ),
                note="top-decile hit rate / overall hit rate; gate cell for F2 (bar: >= 1.5x)",
            )
        )

    # Calibration block (§3.2).
    prob_rows = [r for r in resolved if r.p_event is not None]
    n_prob = len(prob_rows)
    if n_prob < REPORT_FLOOR:
        for metric in ("brier", "calibration_error", "concordance"):
            cells.append(_insufficient(out, metric, regime, n_prob))
    else:
        probs = np.array([r.p_event for r in prob_rows], dtype=float)
        labels = _hits(prob_rows)
        b = base_rate_proportion(labels)
        brier_ci = bootstrap_rows_ci(probs, labels, brier_score)
        brier_base_ci = bootstrap_rows_ci(np.full(n_prob, b), labels, brier_score)
        cells.append(
            MetricCell(
                output=out,
                metric="brier",
                regime=regime,
                n=n_prob,
                value=core.brier,
                ci_low=brier_ci[0],
                ci_high=brier_ci[1],
                baseline_value=brier_base_rate(b),
                baseline_ci_low=brier_base_ci[0],
                baseline_ci_high=brier_base_ci[1],
                verdict=core.brier_verdict,
                note="Brier of p_event vs event_occurred; baseline = base-rate Brier (F3)",
            )
        )
        ece_ci = bootstrap_rows_ci(probs, labels, expected_calibration_error)
        cells.append(
            MetricCell(
                output=out,
                metric="calibration_error",
                regime=regime,
                n=n_prob,
                value=core.ece,
                ci_low=ece_ci[0],
                ci_high=ece_ci[1],
                baseline_value=CALIBRATION_TRUST_CEILING,
                baseline_ci_low=CALIBRATION_TRUST_CEILING,
                baseline_ci_high=CALIBRATION_TRUST_CEILING,
                verdict=verdict(
                    core.ece,
                    WilsonCI(*ece_ci),
                    CALIBRATION_TRUST_CEILING,
                    WilsonCI(CALIBRATION_TRUST_CEILING, CALIBRATION_TRUST_CEILING),
                    higher_is_better=False,
                    n=n_prob,
                    min_samples=VERDICT_FLOOR,
                ),
                note=(
                    "ECE of p_event, 10 equal-width bins; baseline is the "
                    "methodology trust ceiling 0.10 (F3 gate: ECE <= 0.10)"
                ),
            )
        )
        conc_ci = bootstrap_rows_ci(probs, labels, concordance_index)
        cells.append(
            MetricCell(
                output=out,
                metric="concordance",
                regime=regime,
                n=n_prob,
                value=core.concordance,
                ci_low=conc_ci[0],
                ci_high=conc_ci[1],
                baseline_value=0.5,
                baseline_ci_low=0.5,
                baseline_ci_high=0.5,
                verdict=verdict(
                    core.concordance,
                    WilsonCI(*conc_ci),
                    0.5,
                    WilsonCI(0.5, 0.5),
                    higher_is_better=True,
                    n=n_prob,
                    min_samples=VERDICT_FLOOR,
                ),
                note="rank-AUC of p_event vs event_occurred",
            )
        )

    # Timing block (§3.3).
    n_timing = len(core.timing_actual)
    if n_timing < REPORT_FLOOR:
        for metric in (
            "median_abs_log2_error",
            "within_factor_2_share",
            "median_abs_error_hours",
            "p90_abs_error_hours",
        ):
            cells.append(_insufficient(out, metric, regime, n_timing))
    else:
        actual, predicted = core.timing_actual, core.timing_predicted
        log2_err = np.log2(actual / predicted)
        abs_err_hours = np.abs(actual - predicted)
        cells.append(
            MetricCell(
                output=out,
                metric="median_abs_log2_error",
                regime=regime,
                n=n_timing,
                value=core.median_abs_log2,
                ci_low=core.median_abs_log2_ci[0],
                ci_high=core.median_abs_log2_ci[1],
                baseline_value=core.const_median_abs_log2,
                baseline_ci_low=core.const_median_abs_log2,
                baseline_ci_high=core.const_median_abs_log2,
                verdict=verdict(
                    core.median_abs_log2,
                    WilsonCI(*core.median_abs_log2_ci),
                    core.const_median_abs_log2,
                    WilsonCI(core.const_median_abs_log2, core.const_median_abs_log2),
                    higher_is_better=False,
                    n=n_timing,
                    min_samples=VERDICT_FLOOR,
                ),
                note=(
                    f"median |log2(actual/predicted hours_to_peak)|; bias "
                    f"median log2 error = {float(np.median(log2_err)):+.3f}; "
                    "baseline = constant-median predictor; F4 gate: <= 1.0"
                ),
            )
        )
        const_w2_ci = wilson_ci(
            core.const_within2_share * n_timing, n_timing
        )
        cells.append(
            MetricCell(
                output=out,
                metric="within_factor_2_share",
                regime=regime,
                n=n_timing,
                value=core.within2_share,
                ci_low=core.within2_ci.low,
                ci_high=core.within2_ci.high,
                baseline_value=core.const_within2_share,
                baseline_ci_low=const_w2_ci.low,
                baseline_ci_high=const_w2_ci.high,
                verdict=verdict(
                    core.within2_share,
                    core.within2_ci,
                    core.const_within2_share,
                    const_w2_ci,
                    higher_is_better=True,
                    n=n_timing,
                    min_samples=VERDICT_FLOOR,
                ),
                note="share of resolved events with |log2 error| <= 1 (F4)",
            )
        )
        for metric, stat in (
            ("median_abs_error_hours", np.median),
            ("p90_abs_error_hours", lambda a: float(np.percentile(a, 90))),
        ):
            value = float(stat(abs_err_hours))
            ci = bootstrap_rows_ci(
                actual, predicted, lambda a, p, s=stat: float(s(np.abs(a - p)))
            )
            const_abs = np.abs(actual - float(np.median(actual)))
            const_value = float(stat(const_abs))
            cells.append(
                MetricCell(
                    output=out,
                    metric=metric,
                    regime=regime,
                    n=n_timing,
                    value=value,
                    ci_low=ci[0],
                    ci_high=ci[1],
                    baseline_value=const_value,
                    baseline_ci_low=const_value,
                    baseline_ci_high=const_value,
                    verdict=verdict(
                        value,
                        WilsonCI(*ci),
                        const_value,
                        WilsonCI(const_value, const_value),
                        higher_is_better=False,
                        n=n_timing,
                        min_samples=VERDICT_FLOOR,
                    ),
                    note=(
                        "descriptive absolute timing error in hours; "
                        "baseline = constant-median predictor"
                    ),
                )
            )
        for band, lo, hi in _TIMING_BANDS:
            mask = (actual >= lo) & (actual < hi)
            band_n = int(mask.sum())
            if band_n == 0:
                continue
            band_value = (
                float(np.median(np.abs(actual[mask] - predicted[mask])))
                if band_n >= REPORT_FLOOR
                else float("nan")
            )
            cells.append(
                MetricCell(
                    output=out,
                    metric=f"median_abs_error_hours_{band}",
                    regime=regime,
                    n=band_n,
                    value=band_value,
                    ci_low=float("nan"),
                    ci_high=float("nan"),
                    baseline_value=float("nan"),
                    baseline_ci_low=float("nan"),
                    baseline_ci_high=float("nan"),
                    verdict="insufficient_data",
                    note="descriptive band cell (§3.3 stratification); no verdict by design",
                )
            )

    # Timing concordance (§3.3) — the one cell that uses censored rows,
    # as censored, via comparable-pair rules.
    if core.comparable_pairs < REPORT_FLOOR:
        cells.append(
            _insufficient(
                out,
                "timing_c_index",
                regime,
                core.comparable_pairs,
                note="insufficient comparable pairs",
            )
        )
    else:
        cells.append(
            MetricCell(
                output=out,
                metric="timing_c_index",
                regime=regime,
                n=core.comparable_pairs,
                value=core.c_index,
                ci_low=core.c_index_ci[0],
                ci_high=core.c_index_ci[1],
                baseline_value=0.5,
                baseline_ci_low=0.5,
                baseline_ci_high=0.5,
                verdict=verdict(
                    core.c_index,
                    WilsonCI(*core.c_index_ci),
                    0.5,
                    WilsonCI(0.5, 0.5),
                    higher_is_better=True,
                    n=core.comparable_pairs,
                    min_samples=VERDICT_FLOOR,
                ),
                note=(
                    "Harrell C-index, risk = -expected_hours_to_peak, over "
                    "resolved events + censored rows at censoring_hours (F4)"
                ),
            )
        )

    # Gain calibration (§3.4).
    n_gain = len(core.gain_actual)
    if n_gain < REPORT_FLOOR:
        for metric in (
            "mean_signed_relative_error",
            "gain_calibration_slope",
            "unconditional_gain_mae",
        ):
            cells.append(_insufficient(out, metric, regime, n_gain))
    else:
        pred, act = core.gain_pred, core.gain_actual
        rel_ci = bootstrap_rows_ci(pred, act, lambda p, a: float(np.mean((p - a) / a)))
        cells.append(
            MetricCell(
                output=out,
                metric="mean_signed_relative_error",
                regime=regime,
                n=n_gain,
                value=abs(core.mean_signed_rel_error),
                ci_low=abs(rel_ci[0]) if rel_ci[0] * rel_ci[1] > 0 else 0.0,
                ci_high=max(abs(rel_ci[0]), abs(rel_ci[1])),
                baseline_value=F5_MAX_ABS_MEAN_SIGNED_REL_ERROR,
                baseline_ci_low=F5_MAX_ABS_MEAN_SIGNED_REL_ERROR,
                baseline_ci_high=F5_MAX_ABS_MEAN_SIGNED_REL_ERROR,
                verdict=verdict(
                    abs(core.mean_signed_rel_error),
                    WilsonCI(
                        abs(rel_ci[0]) if rel_ci[0] * rel_ci[1] > 0 else 0.0,
                        max(abs(rel_ci[0]), abs(rel_ci[1])),
                    ),
                    F5_MAX_ABS_MEAN_SIGNED_REL_ERROR,
                    WilsonCI(
                        F5_MAX_ABS_MEAN_SIGNED_REL_ERROR,
                        F5_MAX_ABS_MEAN_SIGNED_REL_ERROR,
                    ),
                    higher_is_better=False,
                    n=n_gain,
                    min_samples=VERDICT_FLOOR,
                ),
                note=(
                    f"|mean signed relative error| of expected_peak_gain_pct "
                    f"(signed value {core.mean_signed_rel_error:+.3f}); "
                    "baseline is the F5 bound 0.25"
                ),
            )
        )
        slope_dev = abs(core.gain_slope - 1.0) if np.isfinite(core.gain_slope) else float("nan")
        slope_ci = bootstrap_rows_ci(
            pred,
            act,
            lambda p, a: (
                float(np.cov(p, a, ddof=0)[0, 1] / np.var(p))
                if np.var(p) > 0
                else float("nan")
            ),
        )
        # CI of |slope - 1|: 0 when the slope CI covers 1.0, else the
        # nearer endpoint's deviation; the far endpoint bounds it above.
        dev_ci = (
            0.0
            if slope_ci[0] <= 1.0 <= slope_ci[1]
            else float(min(abs(slope_ci[0] - 1.0), abs(slope_ci[1] - 1.0))),
            float(max(abs(slope_ci[0] - 1.0), abs(slope_ci[1] - 1.0))),
        )
        cells.append(
            MetricCell(
                output=out,
                metric="gain_calibration_slope",
                regime=regime,
                n=n_gain,
                value=slope_dev,
                ci_low=min(dev_ci),
                ci_high=max(dev_ci),
                baseline_value=F5_SLOPE_HIGH - 1.0,
                baseline_ci_low=F5_SLOPE_HIGH - 1.0,
                baseline_ci_high=F5_SLOPE_HIGH - 1.0,
                verdict=verdict(
                    slope_dev,
                    WilsonCI(min(dev_ci), max(dev_ci)),
                    F5_SLOPE_HIGH - 1.0,
                    WilsonCI(F5_SLOPE_HIGH - 1.0, F5_SLOPE_HIGH - 1.0),
                    higher_is_better=False,
                    n=n_gain,
                    min_samples=VERDICT_FLOOR,
                ),
                note=(
                    f"|OLS slope of actual on predicted gain - 1| "
                    f"(slope = {core.gain_slope:.3f}); baseline is the F5 "
                    "deviation bound 0.3 (slope within [0.7, 1.3])"
                ),
            )
        )
        # Unconditional view (§3.4): p_event x expected gain vs realized
        # max gain over all resolved rows carrying both fields.
        unc_rows = [
            r
            for r in resolved
            if r.p_event is not None
            and r.expected_peak_gain_pct is not None
            and r.actual_max_gain_pct is not None
        ]
        if len(unc_rows) >= REPORT_FLOOR:
            unc_pred = np.array(
                [
                    r.p_event * r.expected_peak_gain_pct
                    for r in unc_rows
                    if r.p_event is not None and r.expected_peak_gain_pct is not None
                ],
                dtype=float,
            )
            unc_act = np.array([r.actual_max_gain_pct for r in unc_rows], dtype=float)
            mae = float(np.mean(np.abs(unc_pred - unc_act)))
            mae_ci = bootstrap_rows_ci(
                unc_pred, unc_act, lambda p, a: float(np.mean(np.abs(p - a)))
            )
            const_mae = float(np.mean(np.abs(unc_act - float(np.mean(unc_act)))))
            cells.append(
                MetricCell(
                    output=out,
                    metric="unconditional_gain_mae",
                    regime=regime,
                    n=len(unc_rows),
                    value=mae,
                    ci_low=mae_ci[0],
                    ci_high=mae_ci[1],
                    baseline_value=const_mae,
                    baseline_ci_low=const_mae,
                    baseline_ci_high=const_mae,
                    verdict=verdict(
                        mae,
                        WilsonCI(*mae_ci),
                        const_mae,
                        WilsonCI(const_mae, const_mae),
                        higher_is_better=False,
                        n=len(unc_rows),
                        min_samples=VERDICT_FLOOR,
                    ),
                    note=(
                        "MAE of p_event x expected_peak_gain_pct vs "
                        "actual_max_gain_pct (descriptive, §3.4)"
                    ),
                )
            )
        else:
            cells.append(
                _insufficient(out, "unconditional_gain_mae", regime, len(unc_rows))
            )

    return cells


def evaluate_event_lead_time(
    rows: list[EventEntryRow], *, regime: str = "unclassified"
) -> MetricCell:
    """§3.6 descriptive lead-time cell: live-stratum median hours-to-peak
    against the all-rows median over resolved events."""
    summary = _entry_summary(rows)
    all_hours = np.array(
        [
            r.actual_hours_to_peak
            for r in rows
            if not r.leakage_excluded
            and r.resolution == RESOLVED_EVENT
            and r.actual_hours_to_peak is not None
        ],
        dtype=float,
    )
    live_hours = np.array(
        [
            r.actual_hours_to_peak
            for r in rows
            if not r.leakage_excluded
            and r.resolution == RESOLVED_EVENT
            and r.actual_hours_to_peak is not None
            and r.phase_at_score in LIVE_PHASES
        ],
        dtype=float,
    )
    n = len(live_hours)
    if n < REPORT_FLOOR or len(all_hours) == 0:
        cell = _insufficient(
            ENTRY_OUTPUT,
            "median_hours_to_peak",
            regime,
            n,
            note="insufficient resolved events in the live stratum",
        )
        return _apply_censoring_guard([cell], summary)[0]
    value = float(np.median(live_hours))
    baseline = float(np.median(all_hours))
    ci = bootstrap_rows_ci(live_hours, live_hours, lambda a, _b: float(np.median(a)))
    cell = MetricCell(
        output=ENTRY_OUTPUT,
        metric="median_hours_to_peak",
        regime=regime,
        n=n,
        value=value,
        ci_low=ci[0],
        ci_high=ci[1],
        baseline_value=baseline,
        baseline_ci_low=baseline,
        baseline_ci_high=baseline,
        verdict=verdict(
            value,
            WilsonCI(*ci),
            baseline,
            WilsonCI(baseline, baseline),
            higher_is_better=False,
            n=n,
            min_samples=VERDICT_FLOOR,
        ),
        note=(
            "descriptive (§3.6): median realized hours_to_peak, live "
            "stratum vs all resolved events"
        ),
    )
    return _apply_censoring_guard([cell], summary)[0]


# --- exit cells --------------------------------------------------------------


@dataclass
class _ExitCore:
    summary: EventBlockSummary
    episodes: list[EventExitRow]  # exit-resolved only
    policy_cf: np.ndarray
    ladder_cf: np.ndarray
    horizon_cf: np.ndarray
    drawdown_avoided: np.ndarray
    ladder_drawdown_avoided: np.ndarray


def _exit_summary(rows: list[EventExitRow]) -> EventBlockSummary:
    episodes = [r for r in rows if r.hold_gain_pct is not None]
    no_aftermath = len(rows) - len(episodes)
    share = (no_aftermath / len(rows)) if rows else 0.0
    return EventBlockSummary(
        eligible=len(rows),
        resolved=len(episodes),
        resolved_events=len(episodes),
        censored=no_aftermath,
        censored_by_cause={"censored_no_aftermath": no_aftermath} if no_aftermath else {},
        censored_share=share,
        verdicts_blocked_by_censoring=share > CENSORING_SHARE_LIMIT,
    )


def _exit_core(rows: list[EventExitRow]) -> _ExitCore:
    summary = _exit_summary(rows)
    episodes = [r for r in rows if r.hold_gain_pct is not None]
    return _ExitCore(
        summary=summary,
        episodes=episodes,
        policy_cf=np.array(
            [captured_fraction(r.policy_gain_pct, r.pev_gain_pct) for r in episodes],
            dtype=float,
        ),
        ladder_cf=np.array(
            [captured_fraction(r.ladder_gain_pct, r.pev_gain_pct) for r in episodes],
            dtype=float,
        ),
        horizon_cf=np.array(
            [captured_fraction(r.horizon_gain_pct, r.pev_gain_pct) for r in episodes],
            dtype=float,
        ),
        drawdown_avoided=np.array(
            [
                r.policy_gain_pct - (r.hold_gain_pct or 0.0)
                for r in episodes
            ],
            dtype=float,
        ),
        ladder_drawdown_avoided=np.array(
            [
                r.ladder_gain_pct - (r.hold_gain_pct or 0.0)
                for r in episodes
            ],
            dtype=float,
        ),
    )


def _asset_groups(
    episodes: list[EventExitRow], values: np.ndarray
) -> list[list[float]]:
    groups: dict[int, list[float]] = {}
    for row, value in zip(episodes, values, strict=True):
        groups.setdefault(row.asset_id, []).append(float(value))
    return list(groups.values())


def evaluate_event_exit(
    rows: list[EventExitRow], *, regime: str = "unclassified"
) -> tuple[list[MetricCell], EventBlockSummary]:
    """All §4 exit cells over exit-resolved episodes.

    Rows whose aftermath is unobserved (``hold_gain_pct is None``) are
    exit-censored (§4 preamble): counted in the summary under
    ``censored_no_aftermath``, never in a cell denominator.
    """
    core = _exit_core(rows)
    summary = core.summary
    episodes = core.episodes
    n = len(episodes)
    out = EXIT_OUTPUT
    metrics = (
        "captured_fraction",
        "median_captured_fraction",
        "p25_captured_fraction",
        "horizon_captured_fraction",
        "mean_total_regret",
        "drawdown_avoided",
        "median_drawdown_avoided",
    )
    if n < REPORT_FLOOR:
        cells = [
            _insufficient(out, metric, regime, n, note="insufficient resolved episodes")
            for metric in metrics
        ]
        return _apply_censoring_guard(cells, summary), summary

    def cf_cell(metric: str, stat, policy: np.ndarray, ladder: np.ndarray, note: str):
        value = float(stat(policy))
        baseline = float(stat(ladder))
        ci = bootstrap_rows_ci(policy, ladder, lambda v, _b: float(stat(v)))
        base_ci = bootstrap_rows_ci(policy, ladder, lambda _v, b: float(stat(b)))
        return MetricCell(
            output=out,
            metric=metric,
            regime=regime,
            n=n,
            value=value,
            ci_low=ci[0],
            ci_high=ci[1],
            baseline_value=baseline,
            baseline_ci_low=base_ci[0],
            baseline_ci_high=base_ci[1],
            verdict=verdict(
                value,
                WilsonCI(*ci),
                baseline,
                WilsonCI(*base_ci),
                higher_is_better=True,
                n=n,
                min_samples=VERDICT_FLOOR,
            ),
            note=note,
        )

    cells = [
        cf_cell(
            "captured_fraction",
            np.mean,
            core.policy_cf,
            core.ladder_cf,
            "mean captured fraction, predicted-peak policy vs PEV; baseline = fixed ladder",
        ),
        cf_cell(
            "median_captured_fraction",
            np.median,
            core.policy_cf,
            core.ladder_cf,
            "median captured fraction vs PEV; baseline = fixed ladder (gate cell, F6)",
        ),
        cf_cell(
            "p25_captured_fraction",
            lambda a: float(np.percentile(a, 25)),
            core.policy_cf,
            core.ladder_cf,
            "p25 captured fraction vs PEV; baseline = fixed ladder (gate cell, F6)",
        ),
        cf_cell(
            "horizon_captured_fraction",
            np.mean,
            core.horizon_cf,
            core.ladder_cf,
            "fixed-horizon sell captured fraction (informational, §4.2)",
        ),
    ]

    policy_regret = np.array(
        [r.clairvoyant_gain_pct - r.policy_gain_pct for r in episodes], dtype=float
    )
    ladder_regret = np.array(
        [r.clairvoyant_gain_pct - r.ladder_gain_pct for r in episodes], dtype=float
    )
    regret_value = float(np.mean(policy_regret))
    regret_baseline = float(np.mean(ladder_regret))
    regret_ci = bootstrap_rows_ci(
        policy_regret, ladder_regret, lambda v, _b: float(np.mean(v))
    )
    regret_base_ci = bootstrap_rows_ci(
        policy_regret, ladder_regret, lambda _v, b: float(np.mean(b))
    )
    cells.append(
        MetricCell(
            output=out,
            metric="mean_total_regret",
            regime=regime,
            n=n,
            value=regret_value,
            ci_low=regret_ci[0],
            ci_high=regret_ci[1],
            baseline_value=regret_baseline,
            baseline_ci_low=regret_base_ci[0],
            baseline_ci_high=regret_base_ci[1],
            verdict=verdict(
                regret_value,
                WilsonCI(*regret_ci),
                regret_baseline,
                WilsonCI(*regret_base_ci),
                higher_is_better=False,
                n=n,
                min_samples=VERDICT_FLOOR,
            ),
            note="mean clairvoyant-minus-policy gain (net); baseline = ladder (§4.4)",
        )
    )

    # Drawdown avoided (§4.3): asset-level bootstrap CIs — episodes
    # cluster by asset, so whole assets are resampled.
    for metric, stat in (
        ("drawdown_avoided", np.mean),
        ("median_drawdown_avoided", np.median),
    ):
        value = float(stat(core.drawdown_avoided))
        baseline = float(stat(core.ladder_drawdown_avoided))
        def stat_fn(sample: list[float], _stat: Callable[..., float] = stat) -> float:
            return float(_stat(np.array(sample, dtype=float)))
        ci = bootstrap_ci(
            _asset_groups(episodes, core.drawdown_avoided),
            stat_fn,
            n_boot=500,
        )
        base_ci = bootstrap_ci(
            _asset_groups(episodes, core.ladder_drawdown_avoided),
            stat_fn,
            n_boot=500,
        )
        cells.append(
            MetricCell(
                output=out,
                metric=metric,
                regime=regime,
                n=n,
                value=value,
                ci_low=ci[0],
                ci_high=ci[1],
                baseline_value=baseline,
                baseline_ci_low=base_ci[0],
                baseline_ci_high=base_ci[1],
                verdict=verdict(
                    value,
                    WilsonCI(*ci),
                    baseline,
                    WilsonCI(*base_ci),
                    higher_is_better=True,
                    n=n,
                    min_samples=VERDICT_FLOOR,
                ),
                n_assets=len({r.asset_id for r in episodes}),
                note=(
                    "policy gain minus hold-to-trough gain; baseline = fixed "
                    "ladder's same statistic; asset-level bootstrap CI (§4.3)"
                ),
            )
        )
    return _apply_censoring_guard(cells, summary), summary


# --- falsification bars (§6) -------------------------------------------------


def _bar(
    bar: str,
    *,
    cleared: bool,
    n: int,
    floor: int = VERDICT_FLOOR,
    value: float | None = None,
    ci: tuple[float, float] | WilsonCI | None = None,
    shortfall: str = "",
    note: str = "",
    blocked: bool = False,
    not_yet: str = "",
) -> FalsificationBar:
    """Assemble one bar under the §6.2 status rule.

    Below the verdict floor — including composite floors (``not_yet``
    names the unmet component) or behind the censoring guard — a bar
    is ``not_yet_falsifiable`` with the numeric shortfall named; at the
    floor it is ``cleared`` iff every condition holds, else ``failed``.
    """
    if ci is None:
        ci_low = ci_high = None
    elif isinstance(ci, WilsonCI):
        ci_low, ci_high = ci.low, ci.high
    else:
        ci_low, ci_high = ci
    if blocked:
        status = "not_yet_falsifiable"
        shortfall = shortfall or "verdicts withheld by the censoring-share guard (§2.4.3)"
    elif not_yet:
        status = "not_yet_falsifiable"
        shortfall = not_yet
    elif n < floor:
        status = "not_yet_falsifiable"
        shortfall = shortfall or f"n = {n} vs floor {floor} (short {floor - n})"
    else:
        status = "cleared" if cleared else "failed"
    return FalsificationBar(
        bar=bar,
        status=status,
        n=n,
        floor=floor,
        value=value,
        ci_low=ci_low,
        ci_high=ci_high,
        shortfall=shortfall if status == "not_yet_falsifiable" else "",
        note=note,
    )


def _paired_precision(
    event_rows: list[EventEntryRow], v1_rows: list[EventEntryRow]
) -> tuple[int, float, float] | None:
    """Paired precision@20 on identical resolved decision points (§6.3).

    Returns (n, event_precision, v1_precision) or None when no paired
    resolved subset exists. Each model is ranked by its own
    research_priority on the SAME row set.
    """
    v1_by_key = {
        (r.asset_id, r.decision_ts): r
        for r in v1_rows
        if not r.leakage_excluded and r.resolution in (RESOLVED_EVENT, RESOLVED_NO_EVENT)
    }
    paired_event: list[EventEntryRow] = []
    paired_v1: list[EventEntryRow] = []
    for r in event_rows:
        if r.leakage_excluded or r.resolution not in (RESOLVED_EVENT, RESOLVED_NO_EVENT):
            continue
        match = v1_by_key.get((r.asset_id, r.decision_ts))
        if match is not None:
            paired_event.append(r)
            paired_v1.append(match)
    if not paired_event:
        return None
    k = min(ENTRY_PRECISION_K, len(paired_event))
    ev_ranked = _ranked(paired_event, "research_priority")
    v1_ranked = _ranked(paired_v1, "research_priority")
    if len(ev_ranked) < k or len(v1_ranked) < k:
        return None
    return (
        len(paired_event),
        float(_hits(ev_ranked)[:k].mean()),
        float(_hits(v1_ranked)[:k].mean()),
    )


def grade_event_model(
    entry_rows: list[EventEntryRow],
    exit_rows: list[EventExitRow],
    *,
    regime: str = "unclassified",
    paired_v1_rows: list[EventEntryRow] | None = None,
) -> EventGradingResult:
    """Full §3+§4 grading plus the §6 falsification block.

    ``paired_v1_rows`` are the SAME decision points carrying a
    ``gbm-hist-v1`` forecast, resolved identically; where they exist
    the paired comparison is primary evidence for F1 (§6.3). Only
    persisted forecasts vs realized paths enter here — training-time
    metrics cannot clear a bar (§6.4) and are not accepted as input.
    """
    core = _entry_core(entry_rows)
    entry_summary = core.summary
    entry_cells = _apply_censoring_guard(
        _entry_cells_from_core(core, regime=regime), entry_summary
    )
    lead_cell = evaluate_event_lead_time(entry_rows, regime=regime)
    exit_cells, exit_summary = evaluate_event_exit(exit_rows, regime=regime)
    cells = entry_cells + [lead_cell] + exit_cells

    xcore = _exit_core(exit_rows)
    entry_blocked = entry_summary.verdicts_blocked_by_censoring
    exit_blocked = exit_summary.verdicts_blocked_by_censoring
    bars: list[FalsificationBar] = []

    # --- F1: entry precision ---
    n_ranked = len(core.ranked)
    events_total = entry_summary.resolved_events
    paired = (
        _paired_precision(entry_rows, paired_v1_rows)
        if paired_v1_rows is not None
        else None
    )
    paired_note = ""
    paired_contradiction = False
    if paired is not None:
        pn, p_event_prec, p_v1_prec = paired
        paired_note = (
            f"paired same-decision-point comparison (n={pn}): event "
            f"precision@20 {p_event_prec:.3f} vs v1 {p_v1_prec:.3f}"
        )
        if pn >= VERDICT_FLOOR and p_event_prec <= p_v1_prec:
            paired_contradiction = True
    f1_conditions = [
        core.precision_verdict == "better_than_baseline",
        core.precision_at_20 > core.null_ci.high,  # outside random-ranking null
        core.precision_ci.low > F1_V1_POINT,
        core.precision_at_20 >= F1_MIN_POINT,
        not paired_contradiction,
    ]
    f1_floor_ok = n_ranked >= VERDICT_FLOOR and events_total >= F1_MIN_TOPK_EVENTS
    f1_shortfall = ""
    if not f1_floor_ok:
        f1_shortfall = (
            f"ranked resolved n = {n_ranked} vs floor {VERDICT_FLOOR}; "
            f"resolved events = {events_total} vs floor {F1_MIN_TOPK_EVENTS}"
        )
    f1_note = (
        f"verdict vs base rate: {core.precision_verdict}; Wilson CI "
        f"[{core.precision_ci.low:.3f}, {core.precision_ci.high:.3f}] vs "
        f"F1 bars (low > {F1_V1_POINT}, point >= {F1_MIN_POINT}); random "
        f"null band high {core.null_ci.high:.3f}. {paired_note}"
    ).strip()
    if paired_contradiction:
        f1_note += " PAIRED CONTRADICTION (§6.3): paired evidence overrides — bar cannot clear."
    bars.append(
        _bar(
            "F1",
            cleared=all(f1_conditions),
            n=n_ranked,
            value=core.precision_at_20 if n_ranked else None,
            ci=core.precision_ci if n_ranked else None,
            not_yet="" if f1_floor_ok else f1_shortfall,
            note=f1_note,
            blocked=entry_blocked,
        )
    )

    # --- F2: ranking lift over volume ---
    both = [
        r
        for r in core.resolved
        if r.research_priority is not None and r.volume_rank_value is not None
    ]
    f2_cleared = (
        np.isfinite(core.lift)
        and core.lift >= F2_MIN_LIFT
        and core.lift_ci[0] > 1.0
        and np.isfinite(core.volume_precision_at_20)
        and core.precision_at_20 > core.volume_precision_at_20
    )
    bars.append(
        _bar(
            "F2",
            cleared=f2_cleared,
            n=n_ranked,
            value=core.lift if n_ranked else None,
            ci=core.lift_ci if n_ranked else None,
            shortfall=(
                f"ranked resolved n = {n_ranked} vs floor {VERDICT_FLOOR}"
                if n_ranked < VERDICT_FLOOR
                else ""
            ),
            note=(
                f"gain lift {core.lift:.3f} (bar >= {F2_MIN_LIFT}, CI low "
                f"{core.lift_ci[0]:.3f} > 1.0); precision@20 "
                f"{core.precision_at_20:.3f} vs volume-only "
                f"{core.volume_precision_at_20:.3f} on {len(both)} rows "
                "carrying both rankings"
            ),
            blocked=entry_blocked,
        )
    )

    # --- F3: probability calibration ---
    n_prob = sum(1 for r in core.resolved if r.p_event is not None)
    small_bins = [b for b in core.reliability if b["n"] < 10]
    bad_bins = [
        b
        for b in core.reliability
        if b["n"] >= F3_BIN_VERDICT_N and b["abs_error"] > F3_MAX_BIN_ERROR
    ]
    f3_cleared = (
        np.isfinite(core.ece)
        and core.ece <= CALIBRATION_TRUST_CEILING
        and core.brier_verdict == "better_than_baseline"
        and not bad_bins
    )
    f3_not_yet = ""
    if n_prob < VERDICT_FLOOR:
        f3_not_yet = f"resolved n = {n_prob} vs floor {VERDICT_FLOOR}"
    elif small_bins:
        # §5 calibration verdict floor: every occupied bin used for the
        # ECE trust call needs n >= 10; a thin bin withholds the verdict.
        f3_not_yet = (
            f"{len(small_bins)} occupied reliability bin(s) below n = 10 "
            "(§5 calibration verdict floor)"
        )
    bars.append(
        _bar(
            "F3",
            cleared=f3_cleared,
            n=n_prob,
            value=core.ece if core.resolved else None,
            not_yet=f3_not_yet,
            note=(
                f"ECE {core.ece:.3f} (bar <= {CALIBRATION_TRUST_CEILING}); "
                f"Brier verdict: {core.brier_verdict}; bins over the "
                f"{F3_MAX_BIN_ERROR} error bound at n >= {F3_BIN_VERDICT_N}: "
                f"{len(bad_bins)}"
            ),
            blocked=entry_blocked,
        )
    )

    # --- F4: timing skill ---
    n_events = len(core.timing_actual)
    f4_floor_ok = (
        n_events >= VERDICT_FLOOR
        and core.comparable_pairs >= VERDICT_FLOOR
        and core.c_index_events >= REPORT_FLOOR
    )
    f4_cleared = (
        np.isfinite(core.median_abs_log2)
        and core.median_abs_log2 <= F4_MAX_MEDIAN_ABS_LOG2
        and core.within2_ci.low > core.const_within2_share
        and np.isfinite(core.c_index)
        and core.c_index >= F4_MIN_C_INDEX
        and core.c_index_ci[0] > 0.5
    )
    f4_shortfall = ""
    if not f4_floor_ok:
        f4_shortfall = (
            f"resolved events with timing = {n_events} vs floor "
            f"{VERDICT_FLOOR}; comparable pairs = {core.comparable_pairs} "
            f"vs floor {VERDICT_FLOOR}; resolved events among C-index "
            f"rows = {core.c_index_events} vs floor {REPORT_FLOOR}"
        )
    bars.append(
        _bar(
            "F4",
            cleared=f4_cleared,
            n=n_events,
            value=core.median_abs_log2 if n_events else None,
            ci=core.median_abs_log2_ci if n_events else None,
            not_yet="" if f4_floor_ok else f4_shortfall,
            note=(
                f"median |log2 error| {core.median_abs_log2:.3f} (bar <= "
                f"{F4_MAX_MEDIAN_ABS_LOG2}); within-factor-2 CI low "
                f"{core.within2_ci.low:.3f} vs constant predictor "
                f"{core.const_within2_share:.3f}; C-index {core.c_index:.3f} "
                f"(bar >= {F4_MIN_C_INDEX}, CI [{core.c_index_ci[0]:.3f}, "
                f"{core.c_index_ci[1]:.3f}] excluding 0.5)"
            ),
            blocked=entry_blocked,
        )
    )

    # --- F5: gain-magnitude calibration (reported gate) ---
    n_gain = len(core.gain_actual)
    fat_bins = [b for b in core.gain_bins if b["n"] >= F5_BIN_MIN_N]
    bad_gain_bins = [
        b
        for b in fat_bins
        if abs(b["mean_pred"] - b["mean_actual"]) > 0.5 * b["mean_actual"]
    ]
    f5_floor_ok = n_gain >= VERDICT_FLOOR and len(fat_bins) >= 5
    f5_cleared = (
        np.isfinite(core.mean_signed_rel_error)
        and abs(core.mean_signed_rel_error)
        <= F5_MAX_ABS_MEAN_SIGNED_REL_ERROR
        and np.isfinite(core.gain_slope)
        and F5_SLOPE_LOW <= core.gain_slope <= F5_SLOPE_HIGH
        and not bad_gain_bins
    )
    bars.append(
        _bar(
            "F5",
            cleared=f5_cleared,
            n=n_gain,
            value=core.gain_slope if n_gain else None,
            not_yet=(
                f"resolved events = {n_gain} vs floor {VERDICT_FLOOR}; "
                f"merged bins at n >= {F5_BIN_MIN_N} = {len(fat_bins)} vs floor 5"
                if not f5_floor_ok
                else ""
            ),
            note=(
                f"mean signed relative error {core.mean_signed_rel_error:+.3f} "
                f"(bar |x| <= {F5_MAX_ABS_MEAN_SIGNED_REL_ERROR}); slope "
                f"{core.gain_slope:.3f} (bar [{F5_SLOPE_LOW}, {F5_SLOPE_HIGH}]); "
                f"bins breaching the half-mean bound: {len(bad_gain_bins)}"
            ),
            blocked=entry_blocked,
        )
    )

    # --- F6: exit quality ---
    n_episodes = len(xcore.episodes)
    cell_by_metric = {c.metric: c for c in exit_cells}
    median_cf = cell_by_metric.get("median_captured_fraction")
    p25_cf = cell_by_metric.get("p25_captured_fraction")
    ladder_median_da = (
        float(np.median(xcore.ladder_drawdown_avoided)) if n_episodes else float("nan")
    )
    policy_median_da = (
        float(np.median(xcore.drawdown_avoided)) if n_episodes else float("nan")
    )
    da_ci = (
        bootstrap_ci(
            _asset_groups(xcore.episodes, xcore.drawdown_avoided),
            lambda sample: float(np.median(np.array(sample, dtype=float))),
            n_boot=500,
        )
        if n_episodes
        else (float("nan"), float("nan"))
    )
    f6_cleared = (
        median_cf is not None
        and median_cf.verdict == "better_than_baseline"
        and p25_cf is not None
        and p25_cf.verdict
        in ("better_than_baseline", "indistinguishable_from_baseline")
        and np.isfinite(policy_median_da)
        and policy_median_da > 0
        and da_ci[0] > 0
        and policy_median_da >= ladder_median_da
    )
    bars.append(
        _bar(
            "F6",
            cleared=f6_cleared,
            n=n_episodes,
            value=policy_median_da if n_episodes else None,
            ci=da_ci if n_episodes else None,
            shortfall=(
                f"resolved episodes = {n_episodes} vs floor {VERDICT_FLOOR}"
                if n_episodes < VERDICT_FLOOR
                else ""
            ),
            note=(
                f"median captured fraction verdict: "
                f"{median_cf.verdict if median_cf else 'missing'}; p25: "
                f"{p25_cf.verdict if p25_cf else 'missing'}; median "
                f"drawdown avoided {policy_median_da:.3f} (asset bootstrap "
                f"CI [{da_ci[0]:.3f}, {da_ci[1]:.3f}], must exclude 0) vs "
                f"ladder median {ladder_median_da:.3f}"
            ),
            blocked=exit_blocked,
        )
    )

    status = {b.bar: b.status for b in bars}
    event_entry_validated = all(status[b] == "cleared" for b in ("F1", "F2", "F3"))
    event_exit_validated = status["F6"] == "cleared"
    any_failed = any(s == "failed" for s in status.values())
    better = (
        event_entry_validated and event_exit_validated and not any_failed
    )
    declaration_note = ""
    if better:
        pending = [
            b for b in ("F4", "F5") if status[b] == "not_yet_falsifiable"
        ]
        declaration_note = (
            "better on entry and exit; timing/gain calibration not yet "
            f"demonstrated (pending: {', '.join(pending)})"
            if pending
            else "better than the 24 h baseline on all demonstrated axes"
        )
    return EventGradingResult(
        cells=cells,
        falsification=bars,
        entry_summary=entry_summary,
        exit_summary=exit_summary,
        event_entry_validated=event_entry_validated,
        event_exit_validated=event_exit_validated,
        better_than_v1_baseline=better,
        declaration_note=declaration_note,
    )
