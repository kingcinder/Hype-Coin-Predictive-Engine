"""Event-validation integration: ``run_harness`` over a seeded DB.

Companion to test_event_validation.py (pure evaluator). Here the full
pipeline is exercised end to end: event labels (source
``event-labels:gbm-hist-v2-event``) and matching ``gbm-hist-v2-event``
Forecast rows are persisted, ``run_harness`` must emit
``output="event_forecast"`` cells, and the report must carry the
censored census note. Right-censored points are seeded with tempting
forecast values (p_event 0.99, 1h to peak, +900% gain) so any leak of a
censored point into a denominator or statistic moves an asserted n or
value.

Seeded population (one asset, six decision points):

- 3 completed events — realized hours-to-peak 8 / 12 / 20, each forecast
  EXACTLY right on hours (expected == actual), so the time-to-peak
  error is a controlled 0.0; gains and drawdowns vary.
- 1 completed no-event (event_occurred "0", p_event 0.1).
- 2 right-censored points (event_censored "1" only, never completed).

No RiskOutcome rows are seeded, so the walk-forward cutoff is None and
every event row is an evaluation row.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from validation.harness import load_event_label_census, load_event_rows, run_harness
from validation.report import MetricCell

T0 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
EVENT_MODEL_VERSION = "gbm-hist-v2-event"
EVENT_LABEL_SOURCE = "event-labels:gbm-hist-v2-event"

# Verdict vocabulary emitted by validation.metrics.verdict (both APIs).
VERDICTS = {
    "insufficient_data",
    "better_than_baseline",
    "worse_than_baseline",
    "indistinguishable_from_baseline",
    "beats_baseline",
    "indistinguishable",
}

EXPECTED_EVENT_METRICS = {
    "brier",
    "ece",
    "precision@10",
    "concordance",
    "time_to_peak_mae_hours",
    "peak_gain_mae",
    "peak_timing_hit_rate",
    "post_peak_drawdown_mean",
}

COMPLETED_COUNT = 4  # 3 completed events + 1 completed no-event
CENSORED_COUNT = 2


def _cell(cells: list[MetricCell], metric: str) -> MetricCell:
    return next(
        c for c in cells if c.output == "event_forecast" and c.metric == metric
    )


def _seed_label(session, asset_id: int, ts: datetime, label_type: str, value: str) -> None:
    from storage import models

    session.add(
        models.Label(
            asset_id=asset_id,
            ts=ts,
            observed_at=ts,
            label_type=label_type,
            label_value=value,
            label_source=EVENT_LABEL_SOURCE,
        )
    )


def _seed_forecast(
    session,
    asset_id: int,
    feature_ts: datetime,
    *,
    decision_ts: datetime,
    p_event: float | None,
    expected_hours: float | None,
    expected_gain: float | None,
) -> None:
    from storage import models

    session.add(
        models.Forecast(
            asset_id=asset_id,
            decision_ts=decision_ts,
            observed_at=decision_ts,
            p_ignition_24h=0.5,
            p_collapse_24h=0.2,
            expected_hours_to_peak=expected_hours,
            expected_hours_to_collapse=None,
            p_event=p_event,
            expected_peak_gain_pct=expected_gain,
            details={"source_features_ts": feature_ts.isoformat()},
            model_version=EVENT_MODEL_VERSION,
        )
    )


def _seed_event_population(session) -> int:
    """Seed the six-point population on ONE asset; return its asset_id."""
    from storage.repository import upsert_asset
    from tests.conftest import seed_reference

    chain, _source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address="EventInt11111111111111111111111111111111",
        symbol="EVTI",
        name="Event Integration Fixture",
        first_seen_at=T0,
    )
    # Fresh forecast decision timestamps (one per point, minutes apart)
    # so the v1 freshness precondition does not gate anything; the join
    # to labels is via details["source_features_ts"], not decision_ts.
    forecast_now = datetime.now(UTC) - timedelta(hours=1)

    # (offset_hours, actual_hours, actual_gain, drawdown, p_event,
    #  expected_gain) — expected hours always == actual hours.
    completed_events = [
        (0.0, 8.0, 0.5, -0.4, 0.9, 0.6),
        (1.0, 12.0, 0.8, -0.3, 0.8, 0.8),
        (2.0, 20.0, 1.2, -0.5, 0.7, 1.0),
    ]
    for idx, (offset, hours, gain, drawdown, p_event, exp_gain) in enumerate(
        completed_events
    ):
        ts = T0 + timedelta(hours=offset)
        _seed_label(session, asset.id, ts, "event_occurred", "1")
        _seed_label(session, asset.id, ts, "event_complete", "1")
        _seed_label(session, asset.id, ts, "event_hours_to_peak", f"{hours:.6f}")
        _seed_label(session, asset.id, ts, "event_peak_gain_pct", f"{gain:.6f}")
        _seed_label(
            session, asset.id, ts, "event_post_peak_drawdown_pct", f"{drawdown:.6f}"
        )
        _seed_forecast(
            session,
            asset.id,
            ts,
            decision_ts=forecast_now + timedelta(minutes=idx),
            p_event=p_event,
            expected_hours=hours,  # exactly right on time-to-peak
            expected_gain=exp_gain,
        )

    # One completed no-event.
    no_event_ts = T0 + timedelta(hours=3.0)
    _seed_label(session, asset.id, no_event_ts, "event_occurred", "0")
    _seed_label(session, asset.id, no_event_ts, "event_complete", "1")
    _seed_forecast(
        session,
        asset.id,
        no_event_ts,
        decision_ts=forecast_now + timedelta(minutes=3),
        p_event=0.1,
        expected_hours=None,
        expected_gain=None,
    )

    # Two right-censored points: censored label only, never completed,
    # with forecast values that would corrupt every cell if graded.
    for idx in range(CENSORED_COUNT):
        ts = T0 + timedelta(hours=4.0 + idx)
        _seed_label(session, asset.id, ts, "event_censored", "1")
        _seed_forecast(
            session,
            asset.id,
            ts,
            decision_ts=forecast_now + timedelta(minutes=4 + idx),
            p_event=0.99,
            expected_hours=1.0,
            expected_gain=9.0,
        )

    session.commit()
    return asset.id


def test_event_loaders_see_seeded_population(session) -> None:
    asset_id = _seed_event_population(session)

    census = load_event_label_census(session)
    assert census == {
        "completed_events": 3,
        "completed_no_events": 1,
        "censored": CENSORED_COUNT,
    }

    rows = load_event_rows(session)
    assert len(rows) == COMPLETED_COUNT + CENSORED_COUNT
    assert all(r.asset_id == asset_id for r in rows)
    completed = [r for r in rows if r.event_occurred is not None]
    censored = [r for r in rows if r.censored]
    assert len(completed) == COMPLETED_COUNT
    assert len(censored) == CENSORED_COUNT
    assert all(r.event_occurred is None for r in censored)


def test_run_harness_emits_event_forecast_cells_and_censored_note(session) -> None:
    _seed_event_population(session)

    report = run_harness(session, min_samples=1)

    # Event cells exist and are structurally complete.
    event_cells = [c for c in report.cells if c.output == "event_forecast"]
    assert event_cells, "run_harness emitted no event_forecast cells"
    assert {c.metric for c in event_cells} == EXPECTED_EVENT_METRICS
    for cell in event_cells:
        assert cell.verdict in VERDICTS

    # Precision / gain cells are present. The precision denominator is
    # the COMPLETED count (4): the 2 censored points — despite carrying
    # p_event forecasts — appear in NO denominator.
    precision = _cell(event_cells, "precision@10")
    assert precision.n == COMPLETED_COUNT
    assert precision.n != COMPLETED_COUNT + CENSORED_COUNT
    gain = _cell(event_cells, "peak_gain_mae")
    assert gain.n == 3  # graded events only

    # Time-to-peak: every seeded forecast is exactly right on hours, so
    # the median error is a controlled 0.0 over the 3 graded events.
    time_cell = _cell(event_cells, "time_to_peak_mae_hours")
    assert time_cell.n == 3
    assert time_cell.value == pytest.approx(0.0)

    # The censored census note: counts all three populations and names
    # the censored count "2".
    census_notes = [n for n in report.notes if n.startswith("event_forecast:")]
    assert census_notes, f"no event census note in report notes: {report.notes}"
    note = census_notes[0]
    assert "3 completed events" in note
    assert "1 completed no-events" in note
    assert f"{CENSORED_COUNT} censored" in note
