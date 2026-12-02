"""Event-resolution state machine + censoring guard (validation spec §2).

Covers the harness-core plumbing of the event-based redesign: the
resolution state machine over the 1008 h cap (a censored row is provably
excluded from the graded set AND counted, by cause), the pre-registered
>50% censoring-share guard, and the removal of the retired 24 h window
literals from the hazard plumbing (realized trough times are no longer
clamped to 24, non-events censor at their own observed span, and a null
expected-hours prediction enters at the cap, not at 24).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from storage import models
from storage.repository import insert_market_snapshot_once
from tests.conftest import seed_market_asset, seed_reference
from validation.harness import (
    ForecastRow,
    _hazard_series,
    load_event_resolutions,
    load_forecast_outcomes,
)
from validation.report import MetricCell
from validation.resolution import (
    EVENT_CAP_HOURS,
    CensoringCause,
    EventEvidence,
    Resolution,
    ResolutionState,
    ResolutionSummary,
    apply_censoring_guard,
    classify_exit_resolution,
    classify_resolution,
    resolved_only,
    summarize_resolutions,
)

T0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)


def _evidence(**overrides: object) -> EventEvidence:
    base: dict[str, object] = {
        "asset_id": 1,
        "decision_ts": T0,
        "as_of": T0 + timedelta(hours=2000),
        "history_end_ts": T0 + timedelta(hours=2000),
    }
    base.update(overrides)
    return EventEvidence(**base)  # type: ignore[arg-type]


# ── State machine ──────────────────────────────────────────────────────────


def test_confirmed_peak_resolves_event_with_real_peak_time() -> None:
    r = classify_resolution(_evidence(peak_gain_pct=1.6, peak_hours=0.75, peak_confirmed=True))
    assert r.state is ResolutionState.RESOLVED_EVENT
    assert r.event_hours == 0.75
    assert r.cause is None


def test_slow_build_is_censored_before_confirmation_never_a_miss() -> None:
    # Three-week build: threshold crossed at ~500 h, history still
    # accruing, no confirmation yet — censored, at every grading time
    # before confirmation, and never a resolved negative.
    r = classify_resolution(
        _evidence(
            as_of=T0 + timedelta(hours=600),
            history_end_ts=T0 + timedelta(hours=600),
            peak_gain_pct=2.2,
            peak_hours=504.0,
            peak_confirmed=False,
        )
    )
    assert r.state is ResolutionState.CENSORED
    assert r.cause is CensoringCause.UNCONFIRMED_PEAK
    # After confirmation lands, the same point resolves as an event.
    r2 = classify_resolution(_evidence(peak_gain_pct=2.2, peak_hours=504.0, peak_confirmed=True))
    assert r2.state is ResolutionState.RESOLVED_EVENT
    assert r2.event_hours == 504.0


def test_unconfirmed_peak_at_history_end_is_censored_not_an_event() -> None:
    r = classify_resolution(
        _evidence(
            as_of=T0 + timedelta(hours=5000),
            history_end_ts=T0 + timedelta(hours=100),
            peak_gain_pct=3.0,
            peak_hours=50.0,
            peak_confirmed=False,
        )
    )
    assert r.state is ResolutionState.CENSORED
    assert r.cause is CensoringCause.UNCONFIRMED_PEAK
    assert r.censoring_hours == 100.0


def test_full_cap_observed_without_peak_resolves_no_event() -> None:
    r = classify_resolution(_evidence(peak_gain_pct=0.4))
    assert r.state is ResolutionState.RESOLVED_NO_EVENT


def test_short_history_without_peak_is_censored_cap_not_reached() -> None:
    r = classify_resolution(
        _evidence(
            as_of=T0 + timedelta(hours=48),
            history_end_ts=T0 + timedelta(hours=48),
            peak_gain_pct=0.1,
        )
    )
    assert r.state is ResolutionState.CENSORED
    assert r.cause is CensoringCause.CAP_NOT_REACHED
    assert r.censoring_hours == 48.0


def test_thin_evidence_censors_even_an_apparent_peak() -> None:
    r = classify_resolution(
        _evidence(
            peak_gain_pct=2.0,
            peak_hours=10.0,
            peak_confirmed=True,
            evidence_sufficient=False,
        )
    )
    assert r.state is ResolutionState.CENSORED
    assert r.cause is CensoringCause.THIN_EVIDENCE


def test_terminal_phase_resolves_no_event_before_cap() -> None:
    r = classify_resolution(
        _evidence(
            history_end_ts=T0 + timedelta(hours=100),
            peak_gain_pct=0.2,
            terminal_no_event=True,
        )
    )
    assert r.state is ResolutionState.RESOLVED_NO_EVENT


def test_exit_resolution_censors_event_without_aftermath() -> None:
    entry = classify_resolution(_evidence(peak_gain_pct=1.6, peak_hours=0.75, peak_confirmed=True))
    exit_r = classify_exit_resolution(entry, aftermath_observed=False)
    assert exit_r.state is ResolutionState.CENSORED
    assert exit_r.cause is CensoringCause.NO_AFTERMATH
    # Entry resolution is untouched: separate denominators, per spec §4.
    assert entry.state is ResolutionState.RESOLVED_EVENT
    assert classify_exit_resolution(entry, aftermath_observed=True) is entry


# ── Excluded but counted ───────────────────────────────────────────────────


def test_censored_row_is_excluded_from_grading_and_counted() -> None:
    resolutions = [
        classify_resolution(
            _evidence(asset_id=1, peak_gain_pct=1.6, peak_hours=0.75, peak_confirmed=True)
        ),
        classify_resolution(_evidence(asset_id=2, peak_gain_pct=0.3)),
        classify_resolution(
            _evidence(
                asset_id=3,
                as_of=T0 + timedelta(hours=5000),
                history_end_ts=T0 + timedelta(hours=100),
                peak_gain_pct=3.0,
                peak_confirmed=False,
            )
        ),
    ]
    graded = resolved_only(resolutions)
    assert [r.asset_id for r in graded] == [1, 2]

    summary = summarize_resolutions(resolutions)
    assert summary.eligible == 3
    assert summary.resolved_event == 1
    assert summary.resolved_no_event == 1
    assert summary.censored == 1
    assert summary.censored_by_cause == {"censored_unconfirmed_peak": 1}
    assert summary.censored_share == 1 / 3


# ── Censoring-share guard ──────────────────────────────────────────────────


def _cell(verdict: str = "better_than_baseline") -> MetricCell:
    return MetricCell(
        output="entry_event",
        metric="precision@20",
        regime="mixed",
        n=120,
        value=0.3,
        ci_low=0.22,
        ci_high=0.39,
        baseline_value=0.14,
        baseline_ci_low=0.10,
        baseline_ci_high=0.19,
        verdict=verdict,
        note="synthetic",
    )


def _summary(*, eligible: int, censored: int) -> ResolutionSummary:
    resolutions = [
        Resolution(
            asset_id=i,
            decision_ts=T0,
            state=ResolutionState.CENSORED,
            cause=CensoringCause.CAP_NOT_REACHED,
        )
        for i in range(censored)
    ] + [
        Resolution(asset_id=1000 + i, decision_ts=T0, state=ResolutionState.RESOLVED_NO_EVENT)
        for i in range(eligible - censored)
    ]
    return summarize_resolutions(resolutions)


def test_guard_fires_when_censored_share_exceeds_half() -> None:
    summary = _summary(eligible=10, censored=6)  # 60% censored
    cells = apply_censoring_guard([_cell(), _cell("worse_than_baseline")], summary)
    assert all(c.verdict == "insufficient_data" for c in cells)
    assert all("censoring-share guard" in c.note for c in cells)
    # Descriptive values are reported untouched — only verdicts withheld.
    assert cells[0].value == 0.3
    assert cells[0].n == 120


def test_guard_quiet_at_exactly_half() -> None:
    summary = _summary(eligible=10, censored=5)  # exactly 50%: "exceed" is strict
    cells = [_cell()]
    assert apply_censoring_guard(cells, summary) is cells


# ── Hazard plumbing: no window literals ────────────────────────────────────


def _forecast(asset_id: int, expected: float | None) -> ForecastRow:
    return ForecastRow(
        asset_id=asset_id,
        decision_ts=T0,
        source_features_ts=T0,
        p_collapse_24h=0.9,
        p_ignition_24h=0.1,
        expected_hours_to_collapse=expected,
        expected_hours_to_peak=None,
    )


def test_hazard_series_uses_real_times_not_the_24h_window() -> None:
    from validation.harness import HazardOutcome

    forecasts = [_forecast(1, 400.0), _forecast(2, None), _forecast(3, 50.0)]
    outcomes = {
        (1, T0): HazardOutcome(collapsed=True, event_hours=500.0, censoring_hours=600.0),
        (2, T0): HazardOutcome(collapsed=False, event_hours=None, censoring_hours=100.0),
        (3, T0): HazardOutcome(collapsed=True, event_hours=None, censoring_hours=72.0),
    }
    risks, times, events, n_censored, matched = _hazard_series(forecasts, outcomes)
    assert matched == 3
    # Realized trough at 500 h stays 500 — the old code clamped it to 24.
    assert times[0] == 500.0
    # A non-event censors at its own observed span (100 h), not at 24.
    assert times[1] == 100.0
    assert events == [1.0, 0.0, 1.0]
    assert n_censored == 1
    # A null prediction enters at the cap (lowest risk), not at 24.
    assert risks[1] == EVENT_CAP_HOURS == 1008.0
    # A collapsed row without a persisted trough time enters at its span.
    assert times[2] == 72.0


# ── Loaders ────────────────────────────────────────────────────────────────


def _label(session, asset_id: int, ts: datetime, label_type: str, value: str) -> None:
    session.add(
        models.Label(
            asset_id=asset_id,
            ts=ts,
            observed_at=ts,
            label_type=label_type,
            label_value=value,
            label_source="test",
        )
    )


def _extend_history(session, asset, hours: float) -> None:
    _chain, source = seed_reference(session)
    pair = session.query(models.Pair).filter_by(base_asset_id=asset.id).first()
    ts = T0 + timedelta(hours=hours)
    insert_market_snapshot_once(
        session,
        pair_id=pair.id,
        source_id=source.id,
        ts=ts,
        observed_at=ts,
        price_usd=1.0,
        volume_usd=1_000.0,
        buys=1,
        sells=1,
        trades=2,
    )
    session.flush()


def test_load_forecast_outcomes_carries_real_trough_and_span(session) -> None:
    asset = seed_market_asset(session)
    _extend_history(session, asset, 600.0)
    _label(session, asset.id, T0, "collapse", "1")
    _label(session, asset.id, T0, "hours_to_trough", "500.0")
    session.flush()

    outcomes = load_forecast_outcomes(session)
    outcome = outcomes[(asset.id, T0)]
    assert outcome.collapsed is True
    assert outcome.event_hours == 500.0  # unclamped — the old loader returned 24.0 flat
    assert outcome.censoring_hours == 600.0


def test_load_event_resolutions_counts_censored_by_cause(session) -> None:
    asset_a = seed_market_asset(session)
    asset_b = seed_market_asset(
        session,
        address="Token222222222222222222222222222222222222",
        symbol="CENS",
        pair_address="Pair222222222222222222222222222222222222",
    )
    _extend_history(session, asset_a, 1200.0)
    _extend_history(session, asset_b, 10.0)
    # A: confirmed +160% peak at 0.75 h -> resolved_event.
    _label(session, asset_a.id, T0, "forward_max_gain_pct", "1.6")
    _label(session, asset_a.id, T0, "hours_to_peak", "0.75")
    _label(session, asset_a.id, T0, "collapse_confirmed", "1")
    # B: +200% crossed, never confirmed, history ends at +10 h -> censored.
    _label(session, asset_b.id, T0, "forward_max_gain_pct", "2.0")
    _label(session, asset_b.id, T0, "hours_to_peak", "5.0")
    session.flush()

    resolutions = load_event_resolutions(session, as_of=T0 + timedelta(days=60))
    by_asset = {r.asset_id: r for r in resolutions}
    assert by_asset[asset_a.id].state is ResolutionState.RESOLVED_EVENT
    assert by_asset[asset_a.id].event_hours == 0.75
    assert by_asset[asset_b.id].state is ResolutionState.CENSORED
    assert by_asset[asset_b.id].cause is CensoringCause.UNCONFIRMED_PEAK

    summary = summarize_resolutions(resolutions)
    assert summary.eligible == 2
    assert summary.censored == 1
    assert summary.censored_by_cause == {"censored_unconfirmed_peak": 1}
    assert [r.asset_id for r in resolved_only(resolutions)] == [asset_a.id]
