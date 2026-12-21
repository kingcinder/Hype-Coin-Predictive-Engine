"""Exit-side consumption seam for v2 event forecasts.

This module is the seam between the event forecaster
(``forecast.event_engine``, model version ``gbm-hist-v2-event``) and
the exit side. It is deliberately NOT wired into ``ExitPolicy``:
``exit_pacing_enabled`` stays ``False``, falsification-gated, and
flipping it is out of scope for this seam.

``event_exit_signal`` is a pure function — no DB access, no policy
decisions, no sells. It produces the signal object the exit side will
consume when the falsification gate is ever passed, and nothing more.
Until that gate is passed, nothing in the live exit path reads this
signal.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

_DEFAULT_EVENT_MODEL_VERSION = "gbm-hist-v2-event"


def _event_model_version() -> str:
    """The v2 event model version, from settings when available."""
    try:
        from common.config import get_settings

        return str(
            getattr(get_settings(), "forecast_event_model_version", _DEFAULT_EVENT_MODEL_VERSION)
        )
    except Exception:  # pragma: no cover - settings unavailable in isolation
        return _DEFAULT_EVENT_MODEL_VERSION


def _field(row: Any, name: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(name)
    return getattr(row, name, None)


def _details(row: Any) -> Mapping[str, Any]:
    details = _field(row, "details")
    if isinstance(details, Mapping):
        return details
    if isinstance(details, str):
        try:
            parsed = json.loads(details)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, Mapping) else {}
    return {}


def _value_with_details_fallback(row: Any, name: str) -> Any:
    """Column value first; fall back to the ``details`` JSON payload."""
    value = _field(row, name)
    if value is not None:
        return value
    return _details(row).get(name)


@dataclass(frozen=True)
class EventExitSignal:
    """An exit-watch signal derived from one v2 event forecast.

    ``watch_start_ts``/``watch_end_ts`` bracket the predicted peak:
    the window in which the exit side should be watching for the peak
    (and, once the falsification gate is passed, pacing an exit).
    """

    asset_id: int
    decision_ts: datetime
    predicted_peak_ts: datetime
    watch_start_ts: datetime
    watch_end_ts: datetime
    expected_peak_gain_pct: float | None
    p_event: float | None


def event_exit_signal(
    forecast_row: Any,
    *,
    watch_fraction: float = 0.5,
) -> EventExitSignal | None:
    """Turn a v2 event forecast row into an exit-watch signal.

    ``forecast_row`` is a ``storage.Forecast`` ORM object (or a mapping
    with the same fields). Returns ``None`` unless the row is a v2
    event forecast — ``model_version`` equal to the configured event
    model version (``gbm-hist-v2-event`` by default) — AND it carries
    an ``expected_hours_to_peak``. ``expected_peak_gain_pct`` and
    ``p_event`` are read from their columns, falling back to the
    ``details`` JSON payload when the column is ``None``.

    The watch window is proportional to the horizon:
    ``predicted_peak_ts ± watch_fraction * expected_hours_to_peak``.
    Timing uncertainty scales with horizon, so the window must too —
    a 45-minute call gets a ±22-minute watch at the default fraction,
    while a 3-week (504-hour) call gets a ±1.5-week watch. A fixed
    window would be uselessly wide for the short call and uselessly
    narrow for the long one.
    """
    if watch_fraction < 0:
        raise ValueError("watch_fraction must be non-negative")

    if _field(forecast_row, "model_version") != _event_model_version():
        return None

    expected_hours = _field(forecast_row, "expected_hours_to_peak")
    if expected_hours is None:
        return None
    expected_hours = float(expected_hours)

    decision_ts = _field(forecast_row, "decision_ts")
    horizon = timedelta(hours=expected_hours)
    predicted_peak_ts = decision_ts + horizon
    half_window = timedelta(hours=watch_fraction * expected_hours)

    expected_gain = _value_with_details_fallback(forecast_row, "expected_peak_gain_pct")
    p_event = _value_with_details_fallback(forecast_row, "p_event")

    return EventExitSignal(
        asset_id=int(_field(forecast_row, "asset_id")),
        decision_ts=decision_ts,
        predicted_peak_ts=predicted_peak_ts,
        watch_start_ts=predicted_peak_ts - half_window,
        watch_end_ts=predicted_peak_ts + half_window,
        expected_peak_gain_pct=None if expected_gain is None else float(expected_gain),
        p_event=None if p_event is None else float(p_event),
    )
