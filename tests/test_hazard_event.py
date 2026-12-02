"""Event-based hazard semantics: survival over the 1008h cap with proper
right-censoring.

The legacy construction kept every observation in the risk denominator for
the whole window and never used censoring times, so a censored-heavy sample
produced a biased mean. These tests pin the rebuilt behaviour:

* censored observations shrink the risk set as they leave and are never
  treated as events at the cap;
* a censored-heavy synthetic set recovers the true restricted mean;
* fast (sub-day) event sets recover sub-day means at the 1008h cap;
* binning is hourly for the first day, then widening (6h to a week, daily
  to the cap), while a 24h horizon keeps the legacy 25-point hourly curve;
* ``expected_hours`` keeps its p >= 0.5 gate.
"""

from __future__ import annotations

import numpy as np
import pytest

from forecast.hazard import DEFAULT_EVENT_CAP_HOURS, DiscreteHazardModel, HazardFit

CAP = DEFAULT_EVENT_CAP_HOURS


def test_binning_hourly_first_day_then_widening() -> None:
    model = DiscreteHazardModel(cap_hours=CAP)
    edges = model.bin_edges
    # Hourly through 24h.
    assert edges[:25] == tuple(float(h) for h in range(25))
    # 6-hourly through the first week.
    assert edges[25] == 30.0
    assert edges[48] == 168.0
    # Daily out to the cap: 25 + 24 + 35 edges, 83 bins.
    assert edges[-1] == float(CAP)
    assert len(edges) == 84


def test_binning_legacy_24h_horizon_unchanged() -> None:
    model = DiscreteHazardModel(24)
    assert model.bin_edges == tuple(float(h) for h in range(25))
    fit = model.fit(times_hours=[2.0, 3.0, 4.0, 24.0], events=[True, True, True, False])
    assert len(fit.curve) == 25
    assert fit.bin_edges == model.bin_edges


def test_censored_heavy_set_recovers_true_restricted_mean() -> None:
    rng = np.random.default_rng(20261202)
    n = 2000
    true_times = rng.lognormal(mean=5.5, sigma=1.0, size=n)  # median ~245h
    # Censoring is heavy early (70% leave within 72h) but has a long tail,
    # so the risk set thins drastically without vanishing before the cap.
    early = rng.uniform(0.0, 72.0, size=n)
    late = rng.uniform(0.0, 1400.0, size=n)
    censor_times = np.where(rng.random(n) < 0.7, early, late)
    observed = np.minimum(true_times, censor_times)
    is_event = true_times <= censor_times
    assert is_event.mean() < 0.45  # the set really is censored-heavy

    fit = DiscreteHazardModel(cap_hours=CAP).fit(observed.tolist(), is_event.tolist())
    truth_rmst = float(np.minimum(true_times, CAP).mean())  # RMST of the full sample
    assert fit.mean_time_to_collapse is not None
    km_error = abs(fit.mean_time_to_collapse - truth_rmst) / truth_rmst
    assert km_error < 0.12

    # Contrast: discarding the censored rows (the naive pre-rebuild habit)
    # biases the mean far more than the censored fit does.
    naive = DiscreteHazardModel(cap_hours=CAP).fit(
        true_times[is_event].tolist(), [True] * int(is_event.sum())
    )
    assert naive.mean_time_to_collapse is not None
    naive_error = abs(naive.mean_time_to_collapse - truth_rmst) / truth_rmst
    assert km_error < naive_error


def test_censored_observations_are_not_events_at_the_cap() -> None:
    # 90 subjects censored at 10h, 10 events at 5h. Nobody is observed past
    # 10h, so survival must stay flat at 0.9 from the 5h bin to the cap —
    # the censored mass must not collapse at the cap as if it evented there.
    times = [5.0] * 10 + [10.0] * 90
    events = [True] * 10 + [False] * 90
    fit = DiscreteHazardModel(cap_hours=CAP).fit(times, events)
    assert fit.event_count == 10
    assert fit.censored_count == 90
    assert fit.at_risk_count == 100
    assert fit.survival_at(6.0) == pytest.approx(0.9)
    assert fit.survival_at(float(CAP)) == pytest.approx(0.9)
    assert fit.curve[-1] == pytest.approx(0.9)


def test_fast_event_set_recovers_subday_mean() -> None:
    # Every subject events inside the first hour: survival hits 0 in the
    # first bin and the restricted mean is the first bin's trapezoid, 0.5h.
    times = np.linspace(0.25, 1.0, 100).tolist()
    fit = DiscreteHazardModel(cap_hours=CAP).fit(times, [True] * 100)
    assert fit.mean_time_to_collapse == pytest.approx(0.5)
    assert fit.mean_time_to_collapse < 24.0

    # 90% inside hour 1, 10% at hour 2: still a sub-day mean.
    times = [0.75] * 90 + [2.0] * 10
    fit = DiscreteHazardModel(cap_hours=CAP).fit(times, [True] * 100)
    assert fit.mean_time_to_collapse == pytest.approx(0.6)
    assert fit.mean_time_to_collapse < 24.0


def test_no_events_returns_none_mean_with_censoring_recorded() -> None:
    fit = DiscreteHazardModel(cap_hours=CAP).fit([3.0, 50.0, 900.0], [False] * 3)
    assert fit.mean_time_to_collapse is None
    assert fit.event_count == 0
    assert fit.at_risk_count == 3
    assert fit.censored_count == 3


def test_event_and_censoring_times_clamp_to_cap() -> None:
    fit = DiscreteHazardModel(cap_hours=CAP).fit(
        times_hours=[5000.0, 2000.0], events=[True, False]
    )
    # The beyond-cap event lands in the final bin; survival reaches 0.5
    # (the censored subject never events) and no further.
    assert fit.event_count == 1
    assert fit.curve[-1] == pytest.approx(0.5)
    assert fit.survival_at(float(CAP)) == pytest.approx(0.5)


def test_expected_hours_gate_preserved() -> None:
    fit = DiscreteHazardModel(cap_hours=CAP).fit([1.0, 2.0, 3.0], [True] * 3)
    assert fit.mean_time_to_collapse is not None
    assert DiscreteHazardModel.expected_hours(fit, 0.49) is None
    assert DiscreteHazardModel.expected_hours(fit, 0.5) == fit.mean_time_to_collapse
    empty = HazardFit(mean_time_to_collapse=None, event_count=0, at_risk_count=0)
    assert DiscreteHazardModel.expected_hours(empty, 0.99) is None


def test_survival_at_on_legacy_fit_without_bin_edges() -> None:
    # Fits pickled before the rebuild carry no bin_edges; they read hourly.
    legacy = HazardFit(
        mean_time_to_collapse=10.0,
        event_count=3,
        at_risk_count=4,
        curve=(1.0, 0.5, 0.25),
    )
    assert legacy.survival_at(-1.0) == 1.0
    assert legacy.survival_at(0.5) == 1.0
    assert legacy.survival_at(1.5) == 0.5
    assert legacy.survival_at(999.0) == 0.25
