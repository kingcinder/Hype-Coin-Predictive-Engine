"""Event-based grading cells (validation/event_cells.py) — spec §§3–6.

Per falsification bar F1–F6: one clearing case, one failing case, one
below-denominator case (``not_yet_falsifiable`` with the numeric
shortfall named). Plus the honesty machinery: censored rows are counted
but never graded, the >50% censoring-share guard withholds verdicts,
leakage-excluded rows leave every denominator, and the paired
same-decision-point comparison overrides F1 (§6.3).

All fixtures are synthetic persisted-row sets — they grade the GRADER,
never the model (spec §6.4).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from validation.event_cells import (
    CENSORED,
    RESOLVED_EVENT,
    RESOLVED_NO_EVENT,
    EventEntryRow,
    EventExitRow,
    evaluate_event_entry,
    evaluate_event_exit,
    evaluate_event_lead_time,
    grade_event_model,
)

BASE_TS = datetime(2026, 1, 1, tzinfo=UTC)


# --- fixture builders -------------------------------------------------------


def _entry_row(
    asset: int,
    *,
    event: bool,
    priority: float,
    p_event: float | None = None,
    exp_hours: float | None = None,
    act_hours: float | None = None,
    exp_gain: float | None = None,
    act_gain: float | None = None,
    volume: float | None = None,
) -> EventEntryRow:
    return EventEntryRow(
        asset_id=asset,
        decision_ts=BASE_TS + timedelta(hours=asset),
        p_event=p_event,
        expected_hours_to_peak=exp_hours,
        expected_peak_gain_pct=exp_gain,
        research_priority=priority,
        volume_rank_value=volume,
        phase_at_score="ignition",
        resolution=RESOLVED_EVENT if event else RESOLVED_NO_EVENT,
        actual_hours_to_peak=act_hours,
        actual_peak_gain_pct=act_gain,
        actual_max_gain_pct=act_gain if event else 0.4,
    )


def _calibrated_groups(
    groups: list[tuple[int, float, int]],
    *,
    event_hours: bool = True,
    gain_error: float = 0.06,
    priority_split: bool = True,
) -> list[EventEntryRow]:
    """Rows whose p_event groups are exactly calibrated (observed == p).

    ``groups`` = (count, p_event, n_events). Priorities rank every event
    above every non-event when ``priority_split``; volume is a hashed
    scramble so the volume-only ranking carries no signal.
    """
    total_events = sum(g[2] for g in groups)
    rows: list[EventEntryRow] = []
    asset = 0
    ev_idx = 0
    non_idx = 0
    n_non = sum(g[0] - g[2] for g in groups)
    for count, p, n_events in groups:
        for j in range(count):
            asset += 1
            is_event = j < n_events
            if is_event:
                frac = ev_idx / max(1, total_events - 1)
                priority = 0.55 + 0.45 * frac if priority_split else 0.5
                act_hours = (
                    0.75 * (1200.0**frac) if event_hours else None
                )
                exp_hours = (
                    act_hours * (1.0 + 0.25 * math.sin(ev_idx * 1.7))
                    if act_hours
                    else None
                )
                act_gain = 1.2 + 2.8 * frac
                exp_gain = act_gain * (1.0 + gain_error * math.sin(ev_idx * 2.3))
                ev_idx += 1
                rows.append(
                    _entry_row(
                        asset,
                        event=True,
                        priority=priority,
                        p_event=p,
                        exp_hours=exp_hours,
                        act_hours=act_hours,
                        exp_gain=exp_gain,
                        act_gain=act_gain,
                        volume=float((asset * 7919) % 997),
                    )
                )
            else:
                frac = non_idx / max(1, n_non - 1)
                priority = 0.45 * frac if priority_split else 0.5
                non_idx += 1
                rows.append(
                    _entry_row(
                        asset,
                        event=False,
                        priority=priority,
                        p_event=p,
                        exp_hours=100.0,
                        exp_gain=1.5,
                        volume=float((asset * 7919) % 997),
                    )
                )
    return rows


def _clearing_entry_rows() -> list[EventEntryRow]:
    # 320 resolved rows, base rate 0.5, 160 events; p_event exactly
    # calibrated in three groups; timing within a factor of ~1.25;
    # gains within ~6%.
    return _calibrated_groups([(110, 0.2, 22), (100, 0.5, 50), (110, 0.8, 88)])


def _exit_row(
    asset: int,
    *,
    policy: float,
    ladder: float,
    hold: float | None,
    pev: float = 2.0,
    clairvoyant: float = 2.6,
    horizon: float = 0.9,
) -> EventExitRow:
    return EventExitRow(
        asset_id=asset,
        decision_ts=BASE_TS + timedelta(hours=asset),
        pev_gain_pct=pev,
        clairvoyant_gain_pct=clairvoyant,
        policy_gain_pct=policy,
        ladder_gain_pct=ladder,
        horizon_gain_pct=horizon,
        hold_gain_pct=hold,
    )


def _clearing_exit_rows(n: int = 120) -> list[EventExitRow]:
    rows = []
    for i in range(n):
        wobble = 1.0 + 0.04 * math.sin(i * 1.3)
        rows.append(
            _exit_row(
                1000 + i,
                policy=1.7 * wobble,
                ladder=1.1 * (1.0 + 0.04 * math.cos(i)),
                hold=-0.8 + 0.05 * math.sin(i * 0.7),
            )
        )
    return rows


def _bars(result) -> dict[str, object]:
    return {b.bar: b for b in result.falsification}


# --- F1: entry precision -----------------------------------------------------


def test_f1_clears_on_strong_ranking() -> None:
    result = grade_event_model(_clearing_entry_rows(), _clearing_exit_rows())
    bar = _bars(result)["F1"]
    assert bar.status == "cleared"
    assert bar.value == pytest.approx(1.0)
    assert bar.ci_low > 0.15
    assert result.event_entry_validated is True


def test_f1_fails_on_anti_ranking() -> None:
    rows = _calibrated_groups(
        [(60, 0.2, 24), (50, 0.5, 25), (60, 0.8, 26)], priority_split=False
    )
    # Invert the ranking: non-events get the top priorities.
    for r in rows:
        r.research_priority = 1.0 if r.resolution == RESOLVED_NO_EVENT else 0.0
    result = grade_event_model(rows, _clearing_exit_rows())
    bar = _bars(result)["F1"]
    assert bar.status == "failed"
    assert bar.value == pytest.approx(0.0)


def test_f1_not_yet_below_denominator() -> None:
    rows = _calibrated_groups([(20, 0.2, 4), (15, 0.5, 7), (20, 0.8, 16)])
    result = grade_event_model(rows, _clearing_exit_rows())
    bar = _bars(result)["F1"]
    assert bar.status == "not_yet_falsifiable"
    assert "55" in bar.shortfall and "100" in bar.shortfall


def test_f1_paired_contradiction_blocks_clearing() -> None:
    event_rows = _calibrated_groups(
        [(60, 0.2, 12), (50, 0.5, 25), (60, 0.8, 48)], priority_split=False
    )
    # Event model ranks half-heartedly (priority constant -> stable
    # order); v1 ranks the same decision points perfectly.
    v1_rows = []
    for r in event_rows:
        v1_rows.append(
            _entry_row(
                r.asset_id,
                event=r.resolution == RESOLVED_EVENT,
                priority=1.0 if r.resolution == RESOLVED_EVENT else 0.0,
                p_event=r.p_event,
            )
        )
        v1_rows[-1].decision_ts = r.decision_ts
    result = grade_event_model(
        event_rows, _clearing_exit_rows(), paired_v1_rows=v1_rows
    )
    bar = _bars(result)["F1"]
    assert bar.status == "failed"
    assert "PAIRED CONTRADICTION" in bar.note


# --- F2: ranking lift over volume --------------------------------------------


def test_f2_clears_when_lift_beats_volume() -> None:
    result = grade_event_model(_clearing_entry_rows(), _clearing_exit_rows())
    bar = _bars(result)["F2"]
    assert bar.status == "cleared"
    assert bar.value >= 1.5
    assert bar.ci_low > 1.0


def test_f2_fails_when_ranking_ties_volume() -> None:
    rows = _calibrated_groups(
        [(60, 0.2, 24), (50, 0.5, 25), (60, 0.8, 26)], priority_split=False
    )
    # Priority IS volume, and hits are spread evenly across ranks:
    # interleave events and non-events along the ranking.
    ordered = sorted(rows, key=lambda r: r.asset_id)
    events = [r for r in ordered if r.resolution == RESOLVED_EVENT]
    non = [r for r in ordered if r.resolution == RESOLVED_NO_EVENT]
    mixed: list[EventEntryRow] = []
    for i in range(max(len(events), len(non))):
        if i < len(non):
            mixed.append(non[i])
        if i < len(events):
            mixed.append(events[i])
    for rank, r in enumerate(mixed):
        r.research_priority = float(len(mixed) - rank)
        r.volume_rank_value = float(len(mixed) - rank)
    result = grade_event_model(mixed, _clearing_exit_rows())
    bar = _bars(result)["F2"]
    assert bar.status == "failed"


def test_f2_not_yet_below_denominator() -> None:
    rows = _calibrated_groups([(20, 0.2, 4), (15, 0.5, 7), (20, 0.8, 16)])
    bar = _bars(grade_event_model(rows, _clearing_exit_rows()))["F2"]
    assert bar.status == "not_yet_falsifiable"
    assert bar.shortfall != ""


# --- F3: probability calibration ----------------------------------------------


def test_f3_clears_on_calibrated_probabilities() -> None:
    result = grade_event_model(_clearing_entry_rows(), _clearing_exit_rows())
    bar = _bars(result)["F3"]
    assert bar.status == "cleared"
    assert bar.value == pytest.approx(0.0, abs=0.02)


def test_f3_fails_on_overconfident_probabilities() -> None:
    rows = []
    for i in range(150):
        is_event = i % 10 < 3  # base rate 0.3, all predicted 0.95
        rows.append(
            _entry_row(
                5000 + i,
                event=is_event,
                priority=0.5,
                p_event=0.95,
                exp_hours=100.0,
                exp_gain=1.5,
            )
        )
    bar = _bars(grade_event_model(rows, _clearing_exit_rows()))["F3"]
    assert bar.status == "failed"
    assert bar.value > 0.10


def test_f3_not_yet_below_denominator() -> None:
    rows = _calibrated_groups([(20, 0.2, 4), (15, 0.5, 7), (20, 0.8, 16)])
    bar = _bars(grade_event_model(rows, _clearing_exit_rows()))["F3"]
    assert bar.status == "not_yet_falsifiable"
    assert "55" in bar.shortfall


# --- F4: timing skill -----------------------------------------------------------


def test_f4_clears_on_accurate_timing() -> None:
    result = grade_event_model(_clearing_entry_rows(), _clearing_exit_rows())
    bar = _bars(result)["F4"]
    assert bar.status == "cleared"
    assert bar.value <= 1.0


def test_f4_fails_on_constant_timing() -> None:
    rows = _calibrated_groups([(110, 0.2, 22), (100, 0.5, 50), (110, 0.8, 88)])
    for r in rows:
        if r.resolution == RESOLVED_EVENT:
            r.expected_hours_to_peak = 24.0  # the old window as a "prediction"
    bar = _bars(grade_event_model(rows, _clearing_exit_rows()))["F4"]
    assert bar.status == "failed"
    assert bar.value > 1.0


def test_f4_not_yet_with_too_few_events() -> None:
    # 120 resolved rows but only 60 events: the timing floor is unmet.
    rows = _calibrated_groups([(40, 0.2, 4), (40, 0.5, 20), (40, 0.9, 36)])
    bar = _bars(grade_event_model(rows, _clearing_exit_rows()))["F4"]
    assert bar.status == "not_yet_falsifiable"
    assert "60" in bar.shortfall


# --- F5: gain-magnitude calibration ----------------------------------------------


def test_f5_clears_on_calibrated_gains() -> None:
    result = grade_event_model(_clearing_entry_rows(), _clearing_exit_rows())
    bar = _bars(result)["F5"]
    assert bar.status == "cleared"
    assert bar.value == pytest.approx(1.0, abs=0.15)


def test_f5_fails_on_triple_gains() -> None:
    rows = _calibrated_groups([(110, 0.2, 22), (100, 0.5, 50), (110, 0.8, 88)])
    for r in rows:
        if r.resolution == RESOLVED_EVENT and r.actual_peak_gain_pct:
            r.expected_peak_gain_pct = 3.0 * r.actual_peak_gain_pct
    bar = _bars(grade_event_model(rows, _clearing_exit_rows()))["F5"]
    assert bar.status == "failed"


def test_f5_not_yet_with_too_few_events() -> None:
    rows = _calibrated_groups([(40, 0.2, 4), (40, 0.5, 20), (40, 0.9, 36)])
    bar = _bars(grade_event_model(rows, _clearing_exit_rows()))["F5"]
    assert bar.status == "not_yet_falsifiable"
    assert "60" in bar.shortfall


# --- F6: exit quality ---------------------------------------------------------------


def test_f6_clears_on_better_capture_and_drawdown() -> None:
    result = grade_event_model(_clearing_entry_rows(), _clearing_exit_rows())
    bar = _bars(result)["F6"]
    assert bar.status == "cleared"
    assert result.event_exit_validated is True
    assert result.better_than_v1_baseline is True


def test_f6_fails_on_worse_policy() -> None:
    rows = [
        _exit_row(
            3000 + i,
            policy=0.6 * (1.0 + 0.04 * math.sin(i)),
            ladder=1.7 * (1.0 + 0.04 * math.cos(i)),
            hold=0.9,
        )
        for i in range(120)
    ]
    bar = _bars(grade_event_model(_clearing_entry_rows(), rows))["F6"]
    assert bar.status == "failed"


def test_f6_not_yet_below_denominator() -> None:
    bar = _bars(grade_event_model(_clearing_entry_rows(), _clearing_exit_rows(60)))[
        "F6"
    ]
    assert bar.status == "not_yet_falsifiable"
    assert "60" in bar.shortfall and "100" in bar.shortfall


# --- honesty machinery ---------------------------------------------------------------


def test_censored_rows_counted_never_graded() -> None:
    rows = _clearing_entry_rows()
    censored = [
        EventEntryRow(
            asset_id=9000 + i,
            decision_ts=BASE_TS + timedelta(hours=i),
            p_event=0.99,
            research_priority=99.0,  # would poison the ranking if graded
            resolution=CENSORED,
            censoring_cause="censored_unconfirmed_peak",
            censoring_hours=500.0,
        )
        for i in range(50)
    ]
    cells, summary = evaluate_event_entry(rows + censored)
    precision = next(c for c in cells if c.metric == "precision_at_20")
    assert precision.value == pytest.approx(1.0)
    assert summary.censored == 50
    assert summary.censored_by_cause == {"censored_unconfirmed_peak": 50}
    assert summary.eligible == 370


def test_censoring_share_guard_withholds_verdicts() -> None:
    resolved = _calibrated_groups([(20, 0.2, 4), (15, 0.5, 7), (20, 0.8, 16)])
    censored = [
        EventEntryRow(
            asset_id=9500 + i,
            decision_ts=BASE_TS + timedelta(hours=i),
            resolution=CENSORED,
            censoring_cause="censored_cap_not_reached",
            censoring_hours=10.0,
        )
        for i in range(60)
    ]
    cells, summary = evaluate_event_entry(resolved + censored)
    assert summary.verdicts_blocked_by_censoring is True
    assert summary.censored_share > 0.5
    assert all(c.verdict == "insufficient_data" for c in cells)
    result = grade_event_model(resolved + censored, _clearing_exit_rows())
    assert _bars(result)["F1"].status == "not_yet_falsifiable"


def test_leakage_rows_leave_every_denominator() -> None:
    rows = _clearing_entry_rows()
    leaked = [
        EventEntryRow(
            asset_id=9800 + i,
            decision_ts=BASE_TS + timedelta(hours=i),
            p_event=0.99,
            research_priority=99.0,
            resolution=RESOLVED_EVENT,
            actual_hours_to_peak=5.0,
            actual_peak_gain_pct=3.0,
            leakage_excluded=True,
        )
        for i in range(10)
    ]
    cells, summary = evaluate_event_entry(rows + leaked)
    precision = next(c for c in cells if c.metric == "precision_at_20")
    assert precision.value == pytest.approx(1.0)
    assert precision.n == 320
    assert summary.leakage_excluded == 10
    assert summary.eligible == 320


def test_exit_censored_no_aftermath_counted_not_graded() -> None:
    episodes = _clearing_exit_rows(100)
    aftermath_missing = [
        _exit_row(7000 + i, policy=1.9, ladder=1.0, hold=None) for i in range(30)
    ]
    cells, summary = evaluate_event_exit(episodes + aftermath_missing)
    median_cf = next(c for c in cells if c.metric == "median_captured_fraction")
    assert median_cf.n == 100
    assert summary.censored_by_cause == {"censored_no_aftermath": 30}
    assert summary.censored == 30


def test_entry_cells_carry_denominators() -> None:
    cells, summary = evaluate_event_entry(_clearing_entry_rows())
    metrics = {c.metric for c in cells}
    assert {
        "precision_at_20",
        "precision_at_10",
        "precision_at_50",
        "volume_precision_at_20",
        "gain_lift_top_decile",
        "brier",
        "calibration_error",
        "concordance",
        "median_abs_log2_error",
        "within_factor_2_share",
        "timing_c_index",
        "mean_signed_relative_error",
        "gain_calibration_slope",
        "unconditional_gain_mae",
    } <= metrics
    precision = next(c for c in cells if c.metric == "precision_at_20")
    assert precision.n == 320 and precision.verdict == "better_than_baseline"
    ece = next(c for c in cells if c.metric == "calibration_error")
    assert ece.value == pytest.approx(0.0, abs=0.02)
    bands = [m for m in metrics if m.startswith("median_abs_error_hours_")]
    assert len(bands) >= 3  # stratified timing descriptives (§3.3)


def test_lead_time_cell_uses_live_stratum() -> None:
    cell = evaluate_event_lead_time(_clearing_entry_rows())
    assert cell.metric == "median_hours_to_peak"
    assert cell.n == 160  # every fixture event sits in the live stratum
    assert cell.value > 0


def test_exit_cells_below_report_floor() -> None:
    cells, summary = evaluate_event_exit(_clearing_exit_rows(20))
    assert all(c.verdict == "insufficient_data" for c in cells)
    assert summary.resolved == 20
