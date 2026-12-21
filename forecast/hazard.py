from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field

#: Default event cap: 6 weeks. Event-based fits run survival out to this
#: horizon; observations not yet resolved by then are right-censored there.
DEFAULT_EVENT_CAP_HOURS = 1008

#: Binning scheme (see DiscreteHazardModel): hourly while events are dense,
#: then widening steps. Edges are built from these (step_hours, up_to_hours)
#: tiers and always terminate exactly at the horizon.
_BIN_TIERS: tuple[tuple[float, float], ...] = (
    (1.0, 24.0),  # hourly for the first day
    (6.0, 168.0),  # 6-hourly through the first week
    (24.0, float(DEFAULT_EVENT_CAP_HOURS)),  # daily out to the 6-week cap
)


def _default_bin_edges(horizon_hours: float) -> tuple[float, ...]:
    """Bin edges for ``horizon_hours`` under the tiered scheme.

    Horizons of a day or less stay purely hourly (the legacy 24h fits keep
    their exact 25-point curves). Longer horizons keep hourly bins for the
    first day, widen to 6-hourly through the first week, then daily out to
    the horizon: a 1008h fit has 83 bins instead of 1008, with full hourly
    resolution retained where fast events actually live.
    """
    horizon = float(horizon_hours)
    if horizon <= 24.0:
        return tuple(float(h) for h in range(int(horizon) + 1))
    edges: list[float] = [0.0]
    for step, tier_end in _BIN_TIERS:
        end = min(tier_end, horizon)
        while edges[-1] < end:
            edges.append(min(edges[-1] + step, end))
        if edges[-1] >= horizon:
            break
    if edges[-1] < horizon:
        edges.append(horizon)
    return tuple(edges)


@dataclass(frozen=True)
class HazardFit:
    mean_time_to_collapse: float | None
    event_count: int
    at_risk_count: int
    curve: tuple[float, ...] = field(default_factory=tuple)
    # Bin edges for ``curve``: curve[k] is the survival probability at
    # bin_edges[k] (curve[0] == 1.0 at t=0). Empty on fits pickled before
    # the event-based rebuild; those are read as hourly bins (see
    # ``effective_bin_edges``).
    bin_edges: tuple[float, ...] = field(default_factory=tuple)
    # Observations that left the risk set without an event (right-censored
    # at their observed span or at the cap). 0 on legacy pickled fits.
    censored_count: int = 0

    @property
    def mean_time_to_peak(self) -> float | None:
        """Peak reading of the fit's mean time-to-event.

        The fit is event-agnostic: peak-hazard fits store time-to-peak means
        in ``mean_time_to_collapse`` (the field name predates the peak fits).
        This alias lets peak call sites name what they are actually reading
        without renaming the persisted field or breaking the frozen
        dataclass's positional construction / pickled fits.
        """
        return self.mean_time_to_collapse

    @property
    def effective_bin_edges(self) -> tuple[float, ...]:
        """Bin edges for the curve, defaulting legacy fits to hourly bins."""
        if self.bin_edges:
            return self.bin_edges
        return tuple(float(h) for h in range(len(self.curve)))

    def survival_at(self, hours: float) -> float:
        """Survival probability at ``hours`` (step function over the bins).

        Reads the curve value at the last bin edge <= ``hours``; times
        beyond the fitted horizon read the final curve value, and times
        before t=0 read 1.0. This is the horizon-safe way to consume the
        curve now that bins are no longer uniformly one hour wide.
        """
        if not self.curve:
            return 1.0
        edges = self.effective_bin_edges
        idx = bisect_right(edges, float(hours)) - 1
        if idx < 0:
            return 1.0
        return self.curve[min(idx, len(self.curve) - 1)]


class DiscreteHazardModel:
    """Hand-built empirical survival model with proper right-censoring.

    No external survival-analysis dependency: the model buckets the horizon
    into discrete bins, computes the Kaplan-Meier style empirical hazard per
    bin (events / at-risk), and derives the restricted mean time-to-event
    (area under the survival curve, trapezoidal) out to the horizon.

    Censoring semantics (event-based rebuild): ``fit`` takes each
    observation's *observed span* — the event time for events, and the
    time-to-censoring (observed span, at most the cap) for non-events. A
    censored observation contributes to the risk set of every bin it was
    actually observed through and then leaves; it is NEVER treated as an
    event at the cap. The previous construction kept every observation in
    the denominator for the full window and clamped event times to the
    window, which biased the mean whenever censoring was heavy or uneven.

    Binning: hourly for the first day, 6-hourly through the first week,
    then daily out to the horizon (83 bins at the 1008h cap). Horizons of
    24h or less keep the legacy all-hourly binning, so 24h fits are
    unchanged in shape. Custom edges can be supplied via ``bin_edges``.
    """

    def __init__(
        self,
        forward_hours: int | None = None,
        *,
        cap_hours: int | None = None,
        bin_edges: Sequence[float] | None = None,
    ) -> None:
        if forward_hours is None and cap_hours is None:
            raise ValueError("DiscreteHazardModel needs a horizon (forward_hours or cap_hours)")
        horizon = float(cap_hours if cap_hours is not None else forward_hours)  # type: ignore[arg-type]
        if horizon <= 0:
            raise ValueError("hazard horizon must be positive")
        self.forward_hours = int(horizon)
        self.cap_hours = horizon
        if bin_edges is not None:
            edges = tuple(float(e) for e in bin_edges)
            if (
                len(edges) < 2
                or edges[0] != 0.0
                or any(b <= a for a, b in zip(edges, edges[1:], strict=False))
            ):
                raise ValueError("bin_edges must start at 0 and be strictly increasing")
            if edges[-1] < horizon:
                edges = (*edges, horizon)
            self.bin_edges = edges
        else:
            self.bin_edges = _default_bin_edges(horizon)

    def fit(self, times_hours: list[float], events: list[bool]) -> HazardFit:
        """``times_hours`` are hours from decision to the event for events,
        and hours from decision to censoring (the observed span) for
        censored (non-event) observations."""
        if len(times_hours) != len(events) or not times_hours:
            return HazardFit(None, 0, 0)
        cap = self.cap_hours
        observed = sorted(min(max(float(t), 0.0), cap) for t in times_hours)
        event_times = sorted(
            min(max(float(t), 0.0), cap)
            for t, event in zip(times_hours, events, strict=True)
            if event
        )
        if not event_times:
            return HazardFit(
                None,
                0,
                len(times_hours),
                bin_edges=self.bin_edges,
                censored_count=len(times_hours),
            )
        edges = self.bin_edges
        survival = 1.0
        curve: list[float] = [survival]
        for lo, hi in zip(edges, edges[1:], strict=False):
            # Risk set for (lo, hi]: observations whose span extends past lo
            # (an observation ending exactly at lo has already exited).
            at_risk = len(observed) - bisect_right(observed, lo)
            # Events in (lo, hi]; an event at exactly 0 falls in the first bin.
            in_bin = bisect_right(event_times, hi) - bisect_right(event_times, lo)
            if lo == 0.0:
                in_bin += bisect_right(event_times, 0.0)
            if at_risk > 0 and in_bin > 0:
                survival *= max(0.0, 1.0 - in_bin / at_risk)
            curve.append(round(survival, 6))
        # Restricted mean time-to-event: area under the survival curve out
        # to the cap, trapezoidal over the (possibly widening) bins.
        expected = sum(
            (edges[k + 1] - edges[k]) * (curve[k] + curve[k + 1]) / 2.0
            for k in range(len(edges) - 1)
        )
        return HazardFit(
            mean_time_to_collapse=round(expected, 3),
            event_count=len(event_times),
            at_risk_count=len(times_hours),
            curve=tuple(curve),
            bin_edges=edges,
            censored_count=len(times_hours) - len(event_times),
        )

    @staticmethod
    def expected_hours(fit: HazardFit, p_collapse: float) -> float | None:
        if fit.mean_time_to_collapse is None:
            return None
        return fit.mean_time_to_collapse if p_collapse >= 0.5 else None
