"""Event-based forecasting (2026-12-02 §3): ``research_priority_event``.

The event form keeps the v1 weights (0.45/0.30/0.25) but replaces the
24h-window lead term with a log-scale map over the full event timescale
[0.75h, 1008h] and the placeholder gain (p_ignition standing in for gain)
with the real predicted peak gain. The v1 rule formula delegates to the
event form only when the feature dict carries BOTH event keys; without
them its result is unchanged.
"""

from __future__ import annotations

import math

import pytest

from common.config import get_settings
from scoring.formulas import clamp, compute_scores, research_priority_event

CAP = 1008.0
LEAD_MIN = 0.75


def _lead(h: float) -> float:
    h = min(CAP, max(LEAD_MIN, h))
    return 100.0 * (math.log(CAP) - math.log(h)) / (math.log(CAP) - math.log(LEAD_MIN))


# ── Log-map endpoints and shape ─────────────────────────────────────────────


def test_lead_map_endpoints() -> None:
    # p and gain zeroed: the score is exactly the lead contribution.
    assert research_priority_event(0.0, 0.0, LEAD_MIN) == pytest.approx(0.25 * 100.0)
    assert research_priority_event(0.0, 0.0, CAP) == pytest.approx(0.0)


def test_lead_map_monotonic_decrease_in_hours() -> None:
    hours = [0.75, 1.5, 6.0, 24.0, 168.0, 1008.0]
    scores = [research_priority_event(0.0, 0.0, h) for h in hours]
    assert scores == [pytest.approx(0.25 * _lead(h)) for h in hours]
    assert all(a > b for a, b in zip(scores, scores[1:], strict=False))


def test_hours_clamped_into_lead_window() -> None:
    # Below the floor reads as the floor; beyond the cap reads as the cap.
    assert research_priority_event(0.0, 0.0, 0.1) == pytest.approx(
        research_priority_event(0.0, 0.0, LEAD_MIN)
    )
    assert research_priority_event(0.0, 0.0, 5000.0) == pytest.approx(0.0)


def test_full_score_hand_computed() -> None:
    # p=0.8, gain=0.5, h=24: 0.45*80 + 0.30*50 + 0.25*lead(24).
    expected = 0.45 * 80.0 + 0.30 * 50.0 + 0.25 * _lead(24.0)
    assert research_priority_event(0.8, 0.5, 24.0) == pytest.approx(expected)
    assert expected == pytest.approx(63.9719, abs=1e-3)


def test_score_clamped_to_0_100() -> None:
    assert research_priority_event(1.0, 5.0, LEAD_MIN) == pytest.approx(100.0)
    assert research_priority_event(0.0, 0.0, CAP) == pytest.approx(0.0)


# ── None handling ───────────────────────────────────────────────────────────


def test_none_p_event_scores_zero() -> None:
    assert research_priority_event(None, 0.5, 24.0) == 0.0
    assert research_priority_event(None, None, None) == 0.0


def test_none_gain_contributes_zero_gain_term() -> None:
    expected = 0.45 * 80.0 + 0.25 * _lead(24.0)
    assert research_priority_event(0.8, None, 24.0) == pytest.approx(expected)


def test_none_hours_reads_as_cap_lead_zero() -> None:
    assert research_priority_event(1.0, 1.0, None) == pytest.approx(0.45 * 100.0 + 0.30 * 100.0)


# ── Delegation in the v1 rule formula ───────────────────────────────────────


def _v1_expected(p_ignition: float, hours: float) -> float:
    settings = get_settings()
    return clamp(
        0.45 * clamp(p_ignition * 100.0)
        + 0.30 * clamp(p_ignition * 100.0)
        + 0.25 * clamp(100.0 - hours * (100.0 / settings.forecast_forward_hours))
    )


def test_compute_scores_delegates_with_both_event_keys() -> None:
    features = {
        "p_ignition_24h": 0.1,
        "p_event": 0.8,
        "expected_peak_gain_pct": 0.5,
        "expected_hours_to_peak": 24.0,
    }
    result = compute_scores(features, [])
    assert result.research_priority == pytest.approx(
        round(research_priority_event(0.8, 0.5, 24.0), 4)
    )
    # And it is NOT the v1 expression for these inputs.
    assert result.research_priority != pytest.approx(_v1_expected(0.1, 24.0), abs=1e-3)


def test_compute_scores_v1_unchanged_without_event_keys() -> None:
    features = {"p_ignition_24h": 0.6, "expected_hours_to_peak": 6.0}
    result = compute_scores(features, [])
    assert result.research_priority == pytest.approx(round(_v1_expected(0.6, 6.0), 4))


def test_compute_scores_v1_unchanged_with_only_one_event_key() -> None:
    base = {"p_ignition_24h": 0.6, "expected_hours_to_peak": 6.0}
    expected = round(_v1_expected(0.6, 6.0), 4)
    assert compute_scores({**base, "p_event": 0.9}, []).research_priority == pytest.approx(expected)
    assert compute_scores(
        {**base, "expected_peak_gain_pct": 0.9}, []
    ).research_priority == pytest.approx(expected)
    # A None event value does not delegate either.
    assert compute_scores(
        {**base, "p_event": None, "expected_peak_gain_pct": 0.9},
        [],  # type: ignore[dict-item]
    ).research_priority == pytest.approx(expected)
