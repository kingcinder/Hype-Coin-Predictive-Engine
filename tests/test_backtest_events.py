"""Event-based backtest grading (S17): a backtested decision is graded by
the event that followed it — peak gain, time-to-peak, post-peak drawdown —
over the 1008h censoring cap. Unresolved cases are censored: counted, and
excluded from every rate's denominator, never graded as losses.

Paths follow ~/workspace/event-build/fixtures.md (fixtures 1–4): entry
1.0, piecewise-linear anchors, ignition threshold +20%, peak confirmation
= 50% give-back from the peak price with no recovery to 80% of peak
inside 4h, collapse = -70% vs entry.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

import backtest.runner as backtest_runner
from backtest.runner import ReplayCandidate, grade_event_outcome, run_backtest
from common.config import get_settings
from storage import models
from storage.repository import insert_market_snapshot_once
from tests.conftest import seed_market_asset

T0 = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
CAP_HOURS = 1008


def _path_rows(anchors: list[tuple[float, float]], *, step_minutes: int = 5, hours: float):
    """Sample the piecewise-linear anchor path on a regular grid."""
    rows = []
    steps = int(hours * 60 // step_minutes)
    for i in range(1, steps + 1):
        t = i * step_minutes / 60.0
        price = anchors[-1][1]
        for (t_a, p_a), (t_b, p_b) in zip(anchors, anchors[1:], strict=False):
            if t_a <= t <= t_b:
                price = p_a if t_b == t_a else p_a + (p_b - p_a) * (t - t_a) / (t_b - t_a)
                break
        rows.append((T0 + timedelta(hours=t), price))
    return rows


def _grade(rows, *, data_end_hours: float):
    return grade_event_outcome(
        rows,
        decision_ts=T0,
        entry=1.0,
        cap_end=T0 + timedelta(hours=CAP_HOURS),
        data_end=T0 + timedelta(hours=data_end_hours),
        settings=get_settings(),
        win_threshold_pct=20.0,
        collapse_threshold_pct=-70.0,
    )


def test_fixture2_three_week_slow_build_is_a_win() -> None:
    """Fixtures Fixture 2: +220% peak at 504h, collapse to -76%. The legacy
    24h window saw at most ~+10.5% in any slice and scored this 0."""
    rows = _path_rows([(0.0, 1.0), (504.0, 3.2), (552.0, 0.24), (600.0, 0.24)], hours=600.0)
    outcome = _grade(rows, data_end_hours=600.0)
    assert outcome.resolved
    assert outcome.censored_reason is None
    assert outcome.win
    assert outcome.peak_gain_pct == pytest.approx(220.0, abs=0.5)
    assert outcome.time_to_peak_hours == pytest.approx(504.0, abs=0.1)
    assert outcome.collapse
    assert outcome.post_peak_drawdown_pct == pytest.approx(-92.5, abs=0.5)


def test_fixture1_fast_event_resolves_by_confirmation_before_data_end() -> None:
    """Fixtures Fixture 1: 45-minute ignition, peak +160% at 0.75h,
    confirmed on the give-back — resolved long before the cap."""
    rows = _path_rows(
        [(0.0, 1.0), (0.75, 2.6), (50 / 60, 2.6), (8.0, 0.85), (24.0, 0.85)], hours=24.0
    )
    outcome = _grade(rows, data_end_hours=24.0)
    assert outcome.resolved
    assert outcome.win
    assert outcome.peak_gain_pct == pytest.approx(160.0, abs=0.5)
    assert outcome.time_to_peak_hours == pytest.approx(0.75, abs=0.01)
    assert not outcome.collapse
    assert outcome.post_peak_drawdown_pct == pytest.approx((0.85 / 2.6 - 1.0) * 100.0, abs=0.5)


def test_fixture3_still_rising_at_cap_is_censored_not_a_loss() -> None:
    """Fixtures Fixture 3: +45% and still rising at the 1008h cap — the
    episode is unresolved at the censoring boundary. No outcome numbers
    may be emitted."""
    rows = _path_rows([(0.0, 1.0), (1008.0, 1.45)], hours=1008.0)
    outcome = _grade(rows, data_end_hours=1008.0)
    assert not outcome.resolved
    assert outcome.censored_reason == "cap_unresolved"
    assert outcome.peak_gain_pct is None
    assert outcome.time_to_peak_hours is None
    assert outcome.post_peak_drawdown_pct is None
    assert not outcome.win


def test_fixture4b_truncated_flat_path_is_censored() -> None:
    """Fixtures Fixture 4B: a zero cannot be earned in 48h — the same flat
    path that resolves as no-event over the full cap is censored when the
    data ends early."""
    rows = []
    for i in range(1, 48 * 12 + 1):
        t = i * 5 / 60.0
        rows.append((T0 + timedelta(hours=t), 1.02 if (i * 5) % 60 < 30 else 0.98))
    outcome = _grade(rows, data_end_hours=48.0)
    assert not outcome.resolved
    assert outcome.censored_reason == "window_not_elapsed"


def test_fixture4_full_cap_flat_path_resolves_as_no_event() -> None:
    """Fixtures Fixture 4: the full cap elapses with dense evidence and no
    qualifying event — the one legitimate way to earn a zero."""
    rows = []
    for i in range(1, 1008 * 12 + 1):
        t = i * 5 / 60.0
        rows.append((T0 + timedelta(hours=t), 1.02 if (i * 5) % 60 < 30 else 0.98))
    outcome = _grade(rows, data_end_hours=1008.0)
    assert outcome.resolved
    assert not outcome.win
    assert not outcome.collapse
    assert outcome.peak_gain_pct == pytest.approx(2.0, abs=0.01)


def test_no_forward_rows_is_censored() -> None:
    outcome = _grade([], data_end_hours=1008.0)
    assert not outcome.resolved
    assert outcome.censored_reason == "no_forward_data"


# --- Runner integration: one forced candidate over synthetic DB paths ---

DECISION = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)  # seed snapshots end here; entry = 1.10


def _force_single_candidate(session, monkeypatch, asset_id: int) -> None:
    def _fake_features(
        session, *, decision_ts=None, asset_ids=None, feature_source="sql", pair_created_at=None
    ):
        return {asset_id: {}}

    def _fake_score(feature_map, *, decision_ts):
        return [
            ReplayCandidate(
                asset_id=asset_id,
                decision_ts=decision_ts,
                risk_band="GREEN",
                research_priority=1.0,
            )
        ]

    monkeypatch.setattr(backtest_runner, "build_replay_features", _fake_features)
    monkeypatch.setattr(backtest_runner, "_score_replay_candidates", _fake_score)


def _insert_path(session, *, pair_id: int, source_id: int, anchors, hours: int) -> None:
    """Hourly snapshots for the anchor path, prices relative to the 1.10 entry."""
    for h in range(1, hours + 1):
        rel = anchors[-1][1]
        for (t_a, p_a), (t_b, p_b) in zip(anchors, anchors[1:], strict=False):
            if t_a <= h <= t_b:
                rel = p_a + (p_b - p_a) * (h - t_a) / (t_b - t_a)
                break
        ts = DECISION + timedelta(hours=h)
        insert_market_snapshot_once(
            session,
            pair_id=pair_id,
            source_id=source_id,
            ts=ts,
            observed_at=ts,
            price_usd=1.10 * rel,
            volume_usd=50_000.0,
        )
    session.commit()


def _metrics(session, run) -> dict[str, float]:
    return {
        row.metric_name: row.metric_value
        for row in session.scalars(
            select(models.BacktestResult).where(models.BacktestResult.run_id == run.id)
        ).all()
    }


def test_runner_grades_three_week_event_as_win(session, monkeypatch) -> None:
    asset = seed_market_asset(session)
    pair = session.scalar(select(models.Pair).where(models.Pair.base_asset_id == asset.id))
    source = session.scalar(select(models.Source).where(models.Source.name == "dexscreener"))
    _insert_path(
        session,
        pair_id=pair.id,
        source_id=source.id,
        anchors=[(0, 1.0), (504, 3.2), (552, 0.24), (600, 0.24)],
        hours=600,
    )
    _force_single_candidate(session, monkeypatch, asset.id)

    run = run_backtest(session, start=DECISION, end=DECISION, top_k=10)
    session.commit()
    metrics = _metrics(session, run)

    assert run.config_json["grading"] == "event"
    assert run.config_json["event_cap_hours"] == CAP_HOURS
    assert metrics["selected_cases"] == 1.0
    assert metrics["censored_cases"] == 0.0
    assert metrics["alerts_evaluated"] == 1.0
    # The win the legacy 24h runner scored 0: in its window the path had
    # only reached 1.0 + 2.2 * 24/504 = +10.5% at the window's end.
    assert metrics["precision_at_10"] == 1.0
    assert metrics["median_peak_gain_pct"] == pytest.approx(220.0, abs=0.5)
    assert metrics["median_time_to_peak_hours"] == pytest.approx(504.0, abs=0.1)
    assert metrics["median_post_peak_drawdown_pct"] == pytest.approx(-92.5, abs=0.5)
    assert metrics["collapse_rate"] == 1.0


def test_runner_counts_censored_and_excludes_it_from_win_rate(session, monkeypatch) -> None:
    asset = seed_market_asset(session)
    pair = session.scalar(select(models.Pair).where(models.Pair.base_asset_id == asset.id))
    source = session.scalar(select(models.Source).where(models.Source.name == "dexscreener"))
    # Still rising at the cap (fixtures Fixture 3 shape, hourly): +45% over
    # the full 1008h, never peaked, never confirmed.
    _insert_path(
        session,
        pair_id=pair.id,
        source_id=source.id,
        anchors=[(0, 1.0), (1008, 1.45)],
        hours=1008,
    )
    _force_single_candidate(session, monkeypatch, asset.id)

    run = run_backtest(session, start=DECISION, end=DECISION, top_k=10)
    session.commit()
    metrics = _metrics(session, run)

    assert metrics["selected_cases"] == 1.0
    assert metrics["censored_cases"] == 1.0
    assert metrics["censored_rate"] == 1.0
    # Excluded from the win-rate denominator: zero resolved cases, and the
    # censored case is NOT booked as a loss anywhere.
    assert metrics["alerts_evaluated"] == 0.0
    assert metrics["precision_at_10"] == 0.0
    assert metrics["collapse_rate"] == 0.0
    assert metrics["false_alarm_rate"] == 0.0
