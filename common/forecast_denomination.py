"""Denomination contract for forecast consumers (event-based redesign, S19).

The forecasts table holds two denominations side by side:

* **Legacy v1 rows** (``model_version == "gbm-hist-v1"`` — 48,627 rows in
  the live DB at cut-over): ``p_ignition_24h`` / ``p_collapse_24h`` are
  probabilities over a fixed 24h forward window, and
  ``expected_hours_to_peak`` / ``expected_hours_to_collapse`` are hours
  inside that same 24h window.
* **Event-based v2 rows**: the model predicts the *event* — a qualifying
  rise whenever it happens (45 minutes to ~5 weeks). ``p_event`` is the
  probability that the event occurs at all inside the censoring cap
  (1008h), and the expected-hours fields are denominated over the event
  span, not a 24h window.

A consumer that reads a v2 row's numbers as if they were 24h numbers
misreads the denomination silently. Every downstream consumer of the
forecast outputs (features, scoring, risk, LLM, ops, API, UI) therefore
reads rows through this module instead of touching the raw columns.

Read contract (works before and after the S11 schema / S12 writer land):

* ``p_event`` is read from the ``p_event`` attribute when the schema
  provides one, else from ``details["p_event"]``.
* The event-denominated collapse probability is read from a
  ``p_collapse_event`` attribute / ``details["p_collapse_event"]`` when
  provided, else from the stored ``p_collapse_24h`` column — on an
  event-denominated row that column carries the model's collapse
  probability in the row's own denomination.
* A row is event-denominated when it carries a ``p_event`` value, when
  its ``details`` explicitly mark ``denomination == "event"``, or when
  its ``model_version`` names an event model (contains ``"event"``).
  Anything else is a legacy 24h row.

Feature-dict consumers use the parallel feature names:
``collapse_probability_event`` (event-denominated) supersedes
``collapse_probability_24h`` (legacy) — see :func:`collapse_feature_value`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

DENOMINATION_EVENT = "event"
DENOMINATION_24H = "24h"

#: The only 24h-denominated model version written before the redesign.
LEGACY_24H_MODEL_VERSION = "gbm-hist-v1"

#: Feature-dict keys for the model's collapse probability, by denomination.
COLLAPSE_FEATURE_24H = "collapse_probability_24h"
COLLAPSE_FEATURE_EVENT = "collapse_probability_event"
#: Preference order: the event-denominated feature wins when both exist.
COLLAPSE_FEATURE_KEYS: tuple[str, str] = (COLLAPSE_FEATURE_EVENT, COLLAPSE_FEATURE_24H)

_DEFAULT_EVENT_CAP_HOURS = 1008.0


def event_cap_hours() -> float:
    """Censoring cap for event-denominated rows, in hours.

    Reads ``forecast_event_cap_hours`` from settings when the config
    stream provides it; falls back to the redesign's 1008h (6 weeks).
    """
    try:
        from common.config import get_settings

        cap = getattr(get_settings(), "forecast_event_cap_hours", None)
        if cap:
            return float(cap)
    except Exception:  # noqa: BLE001 - label text must never break a consumer.
        pass
    return _DEFAULT_EVENT_CAP_HOURS


def _get(row: Any, name: str) -> Any:
    if row is None:
        return None
    if isinstance(row, Mapping):
        return row.get(name)
    return getattr(row, name, None)


def _details(row: Any) -> Mapping[str, Any]:
    details = _get(row, "details")
    return details if isinstance(details, Mapping) else {}


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_p_event(row: Any) -> float | None:
    """The event probability of a forecast row, or None for legacy rows."""
    value = _as_float(_get(row, "p_event"))
    if value is not None:
        return value
    return _as_float(_details(row).get("p_event"))


def extract_expected_peak_gain_pct(row: Any) -> float | None:
    """The predicted peak gain (a fraction) of an event-denominated row.

    Read from the ``expected_peak_gain_pct`` column (migration 0044),
    falling back to ``details["expected_peak_gain_pct"]`` — the same
    attribute-then-details pattern as :func:`extract_p_event`. Legacy
    24h rows carry neither and read as None.
    """
    value = _as_float(_get(row, "expected_peak_gain_pct"))
    if value is not None:
        return value
    return _as_float(_details(row).get("expected_peak_gain_pct"))


def extract_p_collapse(row: Any) -> float | None:
    """The collapse probability of a forecast row, in its own denomination."""
    value = _as_float(_get(row, "p_collapse_event"))
    if value is not None:
        return value
    value = _as_float(_details(row).get("p_collapse_event"))
    if value is not None:
        return value
    return _as_float(_get(row, "p_collapse_24h"))


def denomination_of(row: Any) -> str:
    """``"event"`` for event-denominated rows, ``"24h"`` for legacy rows."""
    if row is None:
        return DENOMINATION_24H
    if _details(row).get("denomination") == DENOMINATION_EVENT:
        return DENOMINATION_EVENT
    if extract_p_event(row) is not None:
        return DENOMINATION_EVENT
    model_version = _get(row, "model_version")
    if isinstance(model_version, str) and DENOMINATION_EVENT in model_version:
        return DENOMINATION_EVENT
    return DENOMINATION_24H


@dataclass(frozen=True)
class ForecastView:
    """A forecast row read through the denomination contract."""

    denomination: str
    model_version: str | None
    #: Event probability (event rows only; None on legacy 24h rows).
    p_event: float | None
    #: Ignition probability in the row's denomination: ``p_event`` on
    #: event rows, ``p_ignition_24h`` on legacy rows.
    p_ignition: float | None
    #: Collapse probability in the row's denomination.
    p_collapse: float | None
    #: Expected hours in the row's denomination (event span vs 24h window).
    expected_hours_to_peak: float | None
    expected_hours_to_collapse: float | None
    #: Predicted peak gain as a fraction (event rows only; the event
    #: forecaster's gain regressor output, None on legacy rows and on
    #: event rows whose gain model was not fitted).
    expected_peak_gain_pct: float | None = None

    @property
    def is_event(self) -> bool:
        return self.denomination == DENOMINATION_EVENT

    @property
    def probability_basis_label(self) -> str:
        """Short label for the probability denomination, for UI/LLM text."""
        return "event horizon" if self.is_event else "24h"

    @property
    def hours_basis_label(self) -> str:
        """Short label for the expected-hours denomination."""
        if self.is_event:
            return f"event span (≤{event_cap_hours():.0f}h cap)"
        return "24h window"

    @property
    def collapse_within_phrase(self) -> str:
        """Phrase completing "collapse probability ..." in user-facing text."""
        return "over the event horizon" if self.is_event else "within 24h"


def view_forecast(row: Any) -> ForecastView | None:
    """Build the denomination-aware view of a forecast row (None in, None out)."""
    if row is None:
        return None
    denomination = denomination_of(row)
    p_event = extract_p_event(row)
    if denomination == DENOMINATION_EVENT:
        p_ignition = p_event
    else:
        p_ignition = _as_float(_get(row, "p_ignition_24h"))
    model_version = _get(row, "model_version")
    return ForecastView(
        denomination=denomination,
        model_version=model_version if isinstance(model_version, str) else None,
        p_event=p_event,
        p_ignition=p_ignition,
        p_collapse=extract_p_collapse(row),
        expected_hours_to_peak=_as_float(_get(row, "expected_hours_to_peak")),
        expected_hours_to_collapse=_as_float(_get(row, "expected_hours_to_collapse")),
        expected_peak_gain_pct=extract_expected_peak_gain_pct(row),
    )


def collapse_feature_value(
    features: Mapping[str, Any],
) -> tuple[float | None, str | None]:
    """Collapse probability from a feature dict, denomination-aware.

    Prefers ``collapse_probability_event`` over ``collapse_probability_24h``;
    a key whose value is None counts as absent. Returns
    ``(value, denomination)`` — ``(None, None)`` when neither feature is
    usable.
    """
    for key, denomination in (
        (COLLAPSE_FEATURE_EVENT, DENOMINATION_EVENT),
        (COLLAPSE_FEATURE_24H, DENOMINATION_24H),
    ):
        value = _as_float(features.get(key))
        if value is not None:
            return value, denomination
    return None, None


def collapse_feature_key(denomination: str | None) -> str:
    """The feature-dict key that carries a collapse probability denomination."""
    return COLLAPSE_FEATURE_EVENT if denomination == DENOMINATION_EVENT else COLLAPSE_FEATURE_24H
