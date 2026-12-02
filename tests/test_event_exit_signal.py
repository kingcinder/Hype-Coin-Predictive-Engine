"""Exit-side consumption seam (trading/event_exit_signal.py) tests.

Pins the seam's contract only: v2 event forecasts become an
``EventExitSignal`` with proportional watch-window arithmetic, every
other row becomes ``None``, and the details-JSON fallback supplies
``expected_peak_gain_pct``/``p_event`` when the columns are empty.
Nothing here touches ``ExitPolicy`` or the ``exit_pacing_enabled``
gate — the seam is deliberately unwired.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from storage import models
from trading.event_exit_signal import EventExitSignal, event_exit_signal

T0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
EVENT_VERSION = "gbm-hist-v2-event"


def _forecast(**overrides) -> models.Forecast:
    fields = {
        "asset_id": 7,
        "decision_ts": T0,
        "observed_at": T0,
        "p_ignition_24h": 0.6,
        "p_collapse_24h": 0.2,
        "expected_hours_to_peak": 10.0,
        "expected_hours_to_collapse": None,
        "p_event": 0.6,
        "expected_peak_gain_pct": 0.85,
        "calibration_bucket": None,
        "calibrated": False,
        "details": {},
        "model_version": EVENT_VERSION,
    }
    fields.update(overrides)
    return models.Forecast(**fields)


def test_v2_row_produces_signal_with_correct_arithmetic() -> None:
    signal = event_exit_signal(_forecast())

    assert isinstance(signal, EventExitSignal)
    assert signal.asset_id == 7
    assert signal.decision_ts == T0
    # predicted peak = decision + 10h; window = peak ± 0.5 * 10h = ±5h.
    assert signal.predicted_peak_ts == T0 + timedelta(hours=10)
    assert signal.watch_start_ts == T0 + timedelta(hours=5)
    assert signal.watch_end_ts == T0 + timedelta(hours=15)
    assert signal.expected_peak_gain_pct == pytest.approx(0.85)
    assert signal.p_event == pytest.approx(0.6)


def test_v1_row_returns_none() -> None:
    assert event_exit_signal(_forecast(model_version="gbm-hist-v1")) is None


def test_v2_row_without_hours_to_peak_returns_none() -> None:
    assert event_exit_signal(_forecast(expected_hours_to_peak=None)) is None


def test_details_json_fallback_supplies_gain_and_p_event() -> None:
    row = _forecast(
        p_event=None,
        expected_peak_gain_pct=None,
        details={"p_event": 0.42, "expected_peak_gain_pct": 1.25},
    )

    signal = event_exit_signal(row)

    assert signal is not None
    assert signal.p_event == pytest.approx(0.42)
    assert signal.expected_peak_gain_pct == pytest.approx(1.25)


def test_columns_take_precedence_over_details() -> None:
    row = _forecast(details={"p_event": 0.01, "expected_peak_gain_pct": 0.01})

    signal = event_exit_signal(row)

    assert signal is not None
    assert signal.p_event == pytest.approx(0.6)
    assert signal.expected_peak_gain_pct == pytest.approx(0.85)


def test_mapping_row_accepted() -> None:
    row = {
        "asset_id": 3,
        "decision_ts": T0,
        "model_version": EVENT_VERSION,
        "expected_hours_to_peak": 4.0,
        "p_event": 0.5,
        "expected_peak_gain_pct": 0.3,
        "details": {},
    }

    signal = event_exit_signal(row)

    assert signal is not None
    assert signal.asset_id == 3
    assert signal.predicted_peak_ts == T0 + timedelta(hours=4)


@pytest.mark.parametrize(
    ("hours", "half_window"),
    [
        (0.75, timedelta(minutes=22.5)),  # 45-minute call -> ±22.5-minute watch
        (504.0, timedelta(weeks=1.5)),  # 3-week call -> ±1.5-week watch
    ],
)
def test_watch_window_symmetric_and_proportional(hours: float, half_window: timedelta) -> None:
    signal = event_exit_signal(_forecast(expected_hours_to_peak=hours))

    assert signal is not None
    assert signal.predicted_peak_ts - signal.watch_start_ts == half_window
    assert signal.watch_end_ts - signal.predicted_peak_ts == half_window


def test_custom_watch_fraction() -> None:
    signal = event_exit_signal(_forecast(expected_hours_to_peak=10.0), watch_fraction=0.25)

    assert signal is not None
    assert signal.watch_start_ts == T0 + timedelta(hours=7.5)
    assert signal.watch_end_ts == T0 + timedelta(hours=12.5)
