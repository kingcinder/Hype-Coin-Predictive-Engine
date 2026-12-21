"""Event-based forecasting (2026-12-02 §4): ``evaluate_event_outcomes``.

Pure-evaluator tests with fabricated EventRows, mirroring
test_entry_validation.py's factory pattern. The graded populations are
hand-built so every cell's value and baseline are known exactly; censored
rows (``event_occurred is None``) must never enter a denominator.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

from validation.harness import EventRow, evaluate_event_outcomes
from validation.report import MetricCell

T0 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)

ALL_METRICS = {
    "brier",
    "ece",
    "precision@10",
    "concordance",
    "time_to_peak_mae_hours",
    "peak_gain_mae",
    "peak_timing_hit_rate",
    "post_peak_drawdown_mean",
}


def _cell(cells: list[MetricCell], metric: str) -> MetricCell:
    return next(c for c in cells if c.output == "event_forecast" and c.metric == metric)


def _row(
    asset_id: int,
    *,
    p_event: float | None = None,
    exp_hours: float | None = None,
    exp_gain: float | None = None,
    occurred: int | None = None,
    hours: float | None = None,
    gain: float | None = None,
    drawdown: float | None = None,
    censored: bool = False,
    ts: datetime = T0,
) -> EventRow:
    return EventRow(
        asset_id=asset_id,
        decision_ts=ts,
        p_event=p_event,
        expected_hours_to_peak=exp_hours,
        expected_peak_gain_pct=exp_gain,
        event_occurred=occurred,
        hours_to_peak=hours,
        peak_gain_pct=gain,
        post_peak_drawdown_pct=drawdown,
        censored=censored,
    )


def _graded_rows() -> list[EventRow]:
    """50 completed points with hand-known cell values.

    - 30 graded events: actual hours 10 (x15) / 20 (x15), predicted
      actual x 1.2; actual gain 0.5, predicted 0.6; drawdown -0.4;
      p_event 0.9.
    - 10 more completed events with NO predictions except a realized
      drawdown of -0.2 (they widen only the drawdown baseline).
    - 10 completed no-events with p_event 0.1.
    """
    rows: list[EventRow] = []
    for i in range(30):
        actual_hours = 10.0 if i < 15 else 20.0
        rows.append(
            _row(
                100 + i,
                p_event=0.9,
                exp_hours=actual_hours * 1.2,
                exp_gain=0.6,
                occurred=1,
                hours=actual_hours,
                gain=0.5,
                drawdown=-0.4,
            )
        )
    for i in range(10):
        rows.append(_row(200 + i, occurred=1, drawdown=-0.2))
    for i in range(10):
        rows.append(_row(300 + i, p_event=0.1, occurred=0))
    return rows


# ── Graded population: numeric cells with expected values ───────────────────


def test_graded_population_values() -> None:
    cells = evaluate_event_outcomes(_graded_rows(), regime="live")
    assert {c.metric for c in cells} == ALL_METRICS
    assert all(c.output == "event_forecast" for c in cells)

    # p_event block: 40 completed rows carry p_event; top 10 are all events.
    precision = _cell(cells, "precision@10")
    assert precision.n == 40
    assert precision.value == pytest.approx(1.0)

    # Time-to-peak: predicted = actual * 1.2 -> errors 2 (x15) and 4 (x15),
    # median 3.0. Baseline: median actual 15, MAD = median(5, 5) = 5.0.
    time_cell = _cell(cells, "time_to_peak_mae_hours")
    assert time_cell.n == 30
    assert time_cell.value == pytest.approx(3.0)
    assert time_cell.baseline_value == pytest.approx(5.0)

    # Peak gain: |0.6 - 0.5| = 0.1 everywhere; baseline deviation from the
    # median gain (0.5) is 0.
    gain_cell = _cell(cells, "peak_gain_mae")
    assert gain_cell.n == 30
    assert gain_cell.value == pytest.approx(0.1)
    assert gain_cell.baseline_value == pytest.approx(0.0)

    # Timing: |ln(1.2)| <= ln(1.5) for every graded event.
    timing = _cell(cells, "peak_timing_hit_rate")
    assert timing.n == 30
    assert timing.value == pytest.approx(1.0)

    # Drawdown: graded (p_event-bearing) events all -0.4; baseline over
    # ALL completed events: (30 * -0.4 + 10 * -0.2) / 40 = -0.35.
    dd = _cell(cells, "post_peak_drawdown_mean")
    assert dd.n == 30
    assert dd.value == pytest.approx(-0.4)
    assert dd.baseline_value == pytest.approx(-0.35)
    assert "descriptive" in dd.note


# ── Insufficient data: structurally complete, NaN, no fake numbers ──────────


def test_insufficient_data_case() -> None:
    rows = [
        _row(
            i,
            p_event=0.9,
            exp_hours=12.0,
            exp_gain=0.6,
            occurred=1,
            hours=10.0,
            gain=0.5,
            drawdown=-0.4,
        )
        for i in range(5)
    ]
    cells = evaluate_event_outcomes(rows, regime="live")
    assert {c.metric for c in cells} == ALL_METRICS
    for cell in cells:
        assert cell.verdict == "insufficient_data"
        assert math.isnan(cell.value)


def test_zero_completed_events_case() -> None:
    rows = [_row(i, p_event=0.5, occurred=None, censored=True) for i in range(40)]
    cells = evaluate_event_outcomes(rows, regime="live")
    assert {c.metric for c in cells} == ALL_METRICS
    for cell in cells:
        assert cell.verdict == "insufficient_data"
        assert math.isnan(cell.value)
        assert cell.n == 0


def test_empty_rows_case() -> None:
    cells = evaluate_event_outcomes([], regime="live")
    assert {c.metric for c in cells} == ALL_METRICS
    assert all(c.verdict == "insufficient_data" for c in cells)


# ── Censored rows are excluded from every denominator ───────────────────────


def test_censored_rows_change_nothing() -> None:
    base = evaluate_event_outcomes(_graded_rows(), regime="live")
    censored = [
        _row(
            900 + i,
            p_event=0.99,
            exp_hours=1.0,
            exp_gain=9.0,
            occurred=None,
            hours=None,
            gain=None,
            drawdown=-0.99,
            censored=True,
        )
        for i in range(20)
    ]
    # Uncompleted-but-not-flagged rows are likewise never graded.
    pending = [_row(950 + i, p_event=0.99, occurred=None) for i in range(5)]
    with_censored = evaluate_event_outcomes(_graded_rows() + censored + pending, regime="live")
    assert len(with_censored) == len(base)
    for before, after in zip(base, with_censored, strict=True):
        assert after.metric == before.metric
        assert after.n == before.n
        assert after.value == pytest.approx(before.value)
        assert after.baseline_value == pytest.approx(before.baseline_value)
