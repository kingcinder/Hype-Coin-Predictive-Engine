from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from time import monotonic

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backtest.runner import point_in_time_market_rows
from common.config import Settings, get_settings
from common.logging import get_logger
from common.time import ensure_utc, utc_now
from forecast.harvest import HarvestPath, exit_window_feasible, harvest_path
from storage import models
from storage.repository import record_health

log = get_logger(__name__)

# Label sub-passes commit every this-many processed units (decision
# points / rows) so no single label pass holds the SQLite write lock
# for its whole duration (2026-12-07 forecast-pass stall fix — the
# same internal batching generate_dense_labels already uses). Units
# are independent per point/asset, and the pre-fix flow committed
# partial label writes at the end of the forecast pass anyway, so
# batch commits change no outcomes — only lock hold times.
_LABEL_WRITE_BATCH_SIZE = 500

# Same time bound as the prediction loops (forecast.engine): a batch
# count alone does not cap the lock hold when a unit is slow.
_LABEL_WRITE_MAX_HOLD_SECONDS = 10.0

LABEL_IGNITION = "ignition"
LABEL_COLLAPSE = "collapse"
LABEL_FORWARD_MAX_GAIN = "forward_max_gain_pct"
LABEL_FORWARD_MAX_DRAWDOWN = "forward_max_drawdown_pct"
LABEL_HOURS_TO_PEAK = "hours_to_peak"
LABEL_HOURS_TO_TROUGH = "hours_to_trough"
LABEL_EXECUTABLE_PEAK_GAIN_S02 = "executable_peak_gain_s02"
LABEL_EXECUTABLE_PEAK_GAIN_S10 = "executable_peak_gain_s10"
LABEL_EXECUTABLE_PEAK_GAIN_S25 = "executable_peak_gain_s25"
LABEL_HARVEST_WINDOW_START = "harvest_window_start_hours"
LABEL_COLLAPSE_CONFIRMED = "collapse_confirmed"
LABEL_SECOND_LEG = "second_leg"
LABEL_EXIT_WINDOW_FEASIBLE_S02 = "exit_window_feasible_s02"
LABEL_EXIT_WINDOW_FEASIBLE_S10 = "exit_window_feasible_s10"
LABEL_EXIT_WINDOW_FEASIBLE_S25 = "exit_window_feasible_s25"

_FRACTION_LABELS: tuple[tuple[float, str], ...] = (
    (0.02, LABEL_EXECUTABLE_PEAK_GAIN_S02),
    (0.10, LABEL_EXECUTABLE_PEAK_GAIN_S10),
    (0.25, LABEL_EXECUTABLE_PEAK_GAIN_S25),
)

_EXIT_WINDOW_FRACTION_LABELS: tuple[tuple[float, str], ...] = (
    (0.02, LABEL_EXIT_WINDOW_FEASIBLE_S02),
    (0.10, LABEL_EXIT_WINDOW_FEASIBLE_S10),
    (0.25, LABEL_EXIT_WINDOW_FEASIBLE_S25),
)


# Evidence-sufficiency tuning for event semantics. The constants are
# properties of the claim a zero label makes, not of any window length:
# a cadence must be demonstrated before coverage can be judged against
# it, a hole is a gap out of proportion to the cadence around it, and a
# cadence that cannot divide the claimed span into a few cells is too
# coarse to support a claim about that span at all.
_EVIDENCE_MIN_STAMPS = 3  # fewer points demonstrate no cadence
_EVIDENCE_HOLE_FACTOR = 3.0  # an interior gap may exceed its local cadence by this
_EVIDENCE_EDGE_FACTOR = 1.5  # head/tail gaps: stricter — beyond an edge nothing is known
_EVIDENCE_LOCAL_GAPS = 2  # gaps either side that set a gap's local cadence
_EVIDENCE_MIN_SPAN_DIVISIONS = 4  # cadence must split the span this finely


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def event_evidence_sufficient(
    timestamps: Iterable[datetime],
    *,
    start: datetime,
    end: datetime,
) -> bool:
    """Whether forward snapshots earn a negative claim over an event span.

    A zero label (no ignition, no collapse) is a claim about the span
    from the decision point to the episode's resolution — the confirmed
    peak/trough, or the censoring point where observation gave out — so
    sufficiency is judged against that span and against the resolution
    the path actually carries, never against a fixed window or a count
    scaled to one. The path must first demonstrate a cadence (at least
    three distinct snapshots; its median gap must divide the claimed
    span into at least four cells, so a handful of coarse prints cannot
    earn a zero over weeks). Coverage is then hole-based: every gap
    must stay within a small factor of the cadence around it — the
    head and tail gaps held stricter, since beyond an edge the price
    is simply unknown — so an unobserved stretch long enough to hide
    the denied event, at the resolution the path itself set, fails the
    claim however many snapshots surround it. Mixed
    resolution is judged locally: an hourly lead-in does not poison a
    fast-lane segment, and a fast segment does not excuse an hourly
    blackout. Thin or holey evidence returns False and the point is
    censored; it never degrades into a fabricated zero. Positives are
    never gated by this predicate — the observed pump or crash is
    itself the evidence — so callers gate only the zero case.
    """
    start_utc = ensure_utc(start)
    end_utc = ensure_utc(end)
    if end_utc <= start_utc:
        return False
    stamps = sorted({ensure_utc(ts) for ts in timestamps if start_utc < ensure_utc(ts) <= end_utc})
    if len(stamps) < _EVIDENCE_MIN_STAMPS:
        return False
    span_seconds = (end_utc - start_utc).total_seconds()
    gaps = [
        (later - earlier).total_seconds()
        for earlier, later in zip(stamps, stamps[1:], strict=False)
    ]
    cadence = _median(gaps)
    if cadence <= 0:
        return False
    if cadence > span_seconds / _EVIDENCE_MIN_SPAN_DIVISIONS:
        return False

    def exceeds(gap: float, reference: float, factor: float = _EVIDENCE_HOLE_FACTOR) -> bool:
        return gap > factor * reference

    # The head and tail gaps are judged against the single gap of the
    # segment they border, and more strictly than interior gaps: an
    # interior hole is at least bounded by observed prices on both
    # sides, while beyond an edge the price is simply unknown. The tail
    # test is what replaces the old final-quartile rule — coverage must
    # reach the claimed end, at the cadence the path carries there.
    head_gap = (stamps[0] - start_utc).total_seconds()
    if exceeds(head_gap, gaps[0], _EVIDENCE_EDGE_FACTOR):
        return False
    tail_gap = (end_utc - stamps[-1]).total_seconds()
    if exceeds(tail_gap, gaps[-1], _EVIDENCE_EDGE_FACTOR):
        return False
    # An interior gap is a hole only when it is out of proportion to the
    # cadence on BOTH sides of it. Judging against each side separately
    # is what makes mixed resolution work: at a cadence boundary (an
    # hourly lead-in meeting a fast-lane segment) a gap is ordinary for
    # one of its sides, while a true blackout is anomalous for both.
    # The first and last gaps have only one interior side; their other
    # reference is the head/tail gap of the segment they belong to.
    for index, gap in enumerate(gaps):
        before = gaps[max(0, index - _EVIDENCE_LOCAL_GAPS) : index] if index > 0 else [head_gap]
        after = (
            gaps[index + 1 : index + 1 + _EVIDENCE_LOCAL_GAPS]
            if index < len(gaps) - 1
            else [tail_gap]
        )
        references = [_median(side) for side in (before, after) if side]
        if references and all(exceeds(gap, reference) for reference in references):
            return False
    return True


def forward_evidence_sufficient(
    timestamps: Iterable[datetime],
    *,
    start: datetime,
    window: timedelta,
) -> bool:
    """Whether forward snapshots earn a negative label over ``window``.

    Window form of :func:`event_evidence_sufficient`: the claimed span
    is ``(start, start + window]`` and sufficiency is judged on that
    span's own terms — cadence demonstrated by the path, coverage free
    of holes at that cadence — not by a snapshot count scaled to the
    window length. Event-based callers that know the episode's true
    resolution point should call :func:`event_evidence_sufficient`
    with that ``end`` instead of a nominal window.
    """
    if window <= timedelta(0):
        return False
    start_utc = ensure_utc(start)
    return event_evidence_sufficient(timestamps, start=start_utc, end=start_utc + window)


@dataclass(frozen=True)
class ForwardPath:
    max_gain_pct: float  # max(future)/entry - 1
    max_drawdown_pct: float  # min(future)/entry - 1 (<= 0)
    hours_to_peak: float  # hours from decision to argmax price
    hours_to_trough: float  # hours from decision to argmin price


def forward_path(
    entry_price: float,
    start: datetime,
    rows: list[tuple[datetime, float]],
) -> ForwardPath | None:
    """The full forward path from one decision point, in a single pass.

    Returns ``None`` when ``rows`` is empty. Peak/trough ties break to
    the earliest timestamp, so the timing fields name the first moment
    the extreme was reached.
    """
    if not rows:
        return None
    start_utc = ensure_utc(start)
    peak_ts, peak_price = ensure_utc(rows[0][0]), rows[0][1]
    trough_ts, trough_price = peak_ts, peak_price
    for raw_ts, price in rows[1:]:
        ts = ensure_utc(raw_ts)
        if price > peak_price or (price == peak_price and ts < peak_ts):
            peak_ts, peak_price = ts, price
        if price < trough_price or (price == trough_price and ts < trough_ts):
            trough_ts, trough_price = ts, price
    return ForwardPath(
        max_gain_pct=peak_price / entry_price - 1.0,
        max_drawdown_pct=trough_price / entry_price - 1.0,
        hours_to_peak=(peak_ts - start_utc).total_seconds() / 3600.0,
        hours_to_trough=(trough_ts - start_utc).total_seconds() / 3600.0,
    )


def forward_label_specs(path: ForwardPath) -> tuple[tuple[str, float, str], ...]:
    """The continuous labels a forward path persists: (type, value, count key)."""
    return (
        (LABEL_FORWARD_MAX_GAIN, path.max_gain_pct, "forward_max_gain"),
        (LABEL_FORWARD_MAX_DRAWDOWN, path.max_drawdown_pct, "forward_max_drawdown"),
        (LABEL_HOURS_TO_PEAK, path.hours_to_peak, "hours_to_peak"),
        (LABEL_HOURS_TO_TROUGH, path.hours_to_trough, "hours_to_trough"),
    )


def harvest_label_specs(path: HarvestPath) -> tuple[tuple[str, str], ...]:
    """The labels a harvest path persists: (type, preformatted value).

    Executable-peak gains are written at all three reference sizes so
    the exit evaluator never recomputes paths. The window-start label
    is absent when no row qualified — absence, not a zero. The two
    episode flags are binary ``"1"``/``"0"``.
    """
    specs: list[tuple[str, str]] = [
        (label_type, f"{path.executable_peak_gain_pct[fraction]:.6f}")
        for fraction, label_type in _FRACTION_LABELS
    ]
    if path.harvest_window_start_hours is not None:
        specs.append((LABEL_HARVEST_WINDOW_START, f"{path.harvest_window_start_hours:.6f}"))
    specs.append((LABEL_COLLAPSE_CONFIRMED, "1" if path.collapse_confirmed else "0"))
    specs.append((LABEL_SECOND_LEG, "1" if path.second_leg else "0"))
    return tuple(specs)


def exit_window_label_specs(feasible: dict[float, bool]) -> tuple[tuple[str, str], ...]:
    """The exit-window labels a feasibility verdict persists: one
    binary ``"1"``/``"0"`` per reference size — exit feasible for
    that size at its executable peak (depth, volume, and cost legs
    all holding there; see ``forecast.harvest.exit_window_feasible``).
    """
    return tuple(
        (label_type, "1" if feasible[fraction] else "0")
        for fraction, label_type in _EXIT_WINDOW_FRACTION_LABELS
    )


def point_in_time_depth_series(
    session: Session,
    *,
    asset_id: int,
    observed_by: datetime,
) -> list[tuple[datetime, float | None]]:
    """The asset's quote-depth (USD) series as known at ``observed_by``.

    Liquidity snapshots join through the asset's pairs to their pools,
    exactly as market snapshots join through pairs. The point-in-time
    gate is ``observed_at`` (and ``ts``): a depth print restated after
    the label-generation run cannot leak into a historical label. The
    depth value is ``reserve_usd`` — the USD-denominated depth series;
    ``reserve_quote`` is native quote units and would break the USD
    reference-notional math in ``forecast.harvest``.
    """
    pairs = list(session.scalars(select(models.Pair).where(models.Pair.base_asset_id == asset_id)))
    pool_ids = sorted({pair.pool_id for pair in pairs if pair.pool_id is not None})
    if not pool_ids:
        return []
    rows = session.scalars(
        select(models.LiquiditySnapshot)
        .where(
            models.LiquiditySnapshot.pool_id.in_(pool_ids),
            models.LiquiditySnapshot.ts <= observed_by,
            models.LiquiditySnapshot.observed_at <= observed_by,
        )
        .order_by(models.LiquiditySnapshot.ts, models.LiquiditySnapshot.id)
    ).all()
    return [(ensure_utc(row.ts), row.reserve_usd) for row in rows]


def aligned_harvest_rows(
    price_points: list[tuple[datetime, float]],
    depth_series: list[tuple[datetime, float | None]],
) -> list[tuple[datetime, float, float | None]]:
    """Align a price path to its depth path: each price row carries the
    last depth print at or before its ts (``None`` before the first
    print). Price points are sorted by ts — the harvest semantics
    (window intervals, drawdowns, legs) are sequence-dependent."""
    aligned: list[tuple[datetime, float, float | None]] = []
    index = 0
    current: float | None = None
    for ts, price in sorted(price_points):
        while index < len(depth_series) and depth_series[index][0] <= ts:
            current = depth_series[index][1]
            index += 1
        aligned.append((ts, price, current))
    return aligned


def aligned_exit_window_rows(
    price_volume_points: list[tuple[datetime, float, float | None]],
    depth_series: list[tuple[datetime, float | None]],
) -> list[tuple[datetime, float, float | None, float | None]]:
    """The exit-window row alignment: ``aligned_harvest_rows``' depth
    walk over price points that also carry their trailing volume, so
    each row is ``(ts, price, last depth at or before ts, the row's
    own trailing volume)`` — the exact rows
    ``forecast.harvest.exit_window_feasible`` judges."""
    aligned: list[tuple[datetime, float, float | None, float | None]] = []
    index = 0
    current: float | None = None
    for ts, price, volume in sorted(price_volume_points, key=lambda point: (point[0], point[1])):
        while index < len(depth_series) and depth_series[index][0] <= ts:
            current = depth_series[index][1]
            index += 1
        aligned.append((ts, price, current, volume))
    return aligned


class LabelEngine:
    """Generates point-in-time outcome labels from persisted market history.

    A label for decision time ``d`` is only written when the full forward window
    (``d + forecast_forward_hours``) is in the past relative to the generation
    time, so training data never leaks the future.
    """

    def __init__(self) -> None:
        self.settings = get_settings()

    def generate(self, session: Session, *, decision_ts: datetime | None = None) -> dict[str, int]:
        decision_ts = ensure_utc(decision_ts or utc_now())
        counts = {
            "ignition": 0,
            "collapse": 0,
            "forward_max_gain": 0,
            "forward_max_drawdown": 0,
            "hours_to_peak": 0,
            "hours_to_trough": 0,
            "harvest": 0,
            "exit_window": 0,
        }
        try:
            asset_ids = session.scalars(
                select(models.Asset.id)
                .join(models.Pair, models.Pair.base_asset_id == models.Asset.id)
                .distinct()
            ).all()
            window = timedelta(hours=self.settings.forecast_forward_hours)
            processed = 0
            last_commit = monotonic()
            for asset_id in asset_ids:
                rows = point_in_time_market_rows(
                    session, asset_id=asset_id, decision_ts=decision_ts
                )
                rows = [row for row in rows if row.price_usd is not None and row.price_usd > 0]
                depth_series = point_in_time_depth_series(
                    session, asset_id=asset_id, observed_by=decision_ts
                )
                for index, decision_row in enumerate(rows):
                    processed += 1
                    if (
                        processed % _LABEL_WRITE_BATCH_SIZE == 0
                        or monotonic() - last_commit >= _LABEL_WRITE_MAX_HOLD_SECONDS
                    ):
                        # Bounded write batches (see _LABEL_WRITE_BATCH_SIZE).
                        session.commit()
                        last_commit = monotonic()
                    decision = ensure_utc(decision_row.ts)
                    if decision + window > decision_ts:
                        continue
                    price = decision_row.price_usd
                    if price is None or price <= 0:
                        continue
                    future_rows = [
                        row
                        for row in rows[index + 1 :]
                        if row.price_usd is not None and ensure_utc(row.ts) <= decision + window
                    ]
                    entry = float(price)
                    future_points = [
                        (ensure_utc(row.ts), float(row.price_usd))
                        for row in future_rows
                        if row.price_usd is not None
                    ]
                    path = forward_path(entry, decision, future_points)
                    if path is None:
                        continue
                    peak_pct = path.max_gain_pct
                    trough_pct = path.max_drawdown_pct
                    if self._upsert_label(
                        session,
                        asset_id=asset_id,
                        ts=decision,
                        label_type=LABEL_IGNITION,
                        value=1.0 if peak_pct >= self.settings.forecast_ignition_threshold else 0.0,
                        decision_ts=decision_ts,
                        source=f"forecast:{self.settings.forecast_model_version}",
                    ):
                        counts["ignition"] += 1
                    # Continuous forward path, beside the binary labels. A
                    # gain below the ignition threshold is a "no pump" claim
                    # about the whole window, earned only by the same
                    # forward-evidence density that gates collapse=0 below;
                    # at or above the threshold the observed pump is itself
                    # the evidence, so positives are never gated. The
                    # sibling measurements (drawdown, hours to peak/trough)
                    # are written whenever the gain label is.
                    gain_claim_earned = (
                        peak_pct >= self.settings.forecast_ignition_threshold
                        or forward_evidence_sufficient(
                            [row.ts for row in future_rows],
                            start=decision,
                            window=window,
                        )
                    )
                    if gain_claim_earned:
                        for label_type, value, count_key in forward_label_specs(path):
                            if upsert_label(
                                session,
                                asset_id=asset_id,
                                ts=decision,
                                label_type=label_type,
                                label_value=f"{value:.6f}",
                                decision_ts=decision_ts,
                                source=f"forecast:{self.settings.forecast_model_version}",
                            ):
                                counts[count_key] += 1
                    # Harvest labels, beside the forward labels and BEFORE
                    # the collapse censoring below can skip the point: the
                    # executable episode is its own claim, gated only on a
                    # depth path existing (no depth path -> absence, not
                    # zeros). Written unconditionally of the forward
                    # density gate for the same reason positives are.
                    hpath = harvest_path(
                        entry,
                        decision,
                        aligned_harvest_rows(future_points, depth_series),
                        settings=self.settings,
                    )
                    if hpath is not None:
                        for label_type, label_value in harvest_label_specs(hpath):
                            if upsert_label(
                                session,
                                asset_id=asset_id,
                                ts=decision,
                                label_type=label_type,
                                label_value=label_value,
                                decision_ts=decision_ts,
                                source=f"forecast:{self.settings.forecast_model_version}",
                            ):
                                counts["harvest"] += 1
                    # Exit-window labels (Task 17), beside the harvest
                    # labels: per-size exit feasibility at each size's
                    # executable peak, judged on the same aligned
                    # episode plus each row's trailing volume. Absence
                    # when there is no depth/volume path, same rule as
                    # the harvest labels above.
                    ewin = exit_window_feasible(
                        aligned_exit_window_rows(
                            [
                                (ensure_utc(row.ts), float(row.price_usd), row.volume_usd)
                                for row in future_rows
                                if row.price_usd is not None
                            ],
                            depth_series,
                        ),
                        settings=self.settings,
                    )
                    if ewin is not None:
                        for label_type, label_value in exit_window_label_specs(ewin):
                            if upsert_label(
                                session,
                                asset_id=asset_id,
                                ts=decision,
                                label_type=label_type,
                                label_value=label_value,
                                decision_ts=decision_ts,
                                source=f"forecast:{self.settings.forecast_model_version}",
                            ):
                                counts["exit_window"] += 1
                    collapse_value = (
                        1.0 if trough_pct <= self.settings.forecast_collapse_threshold else 0.0
                    )
                    # A collapse=0 must be earned by forward-evidence density;
                    # with thin coverage the point is censored, not labelled
                    # a non-collapser. Positives are never gated.
                    if collapse_value == 0.0 and not forward_evidence_sufficient(
                        [row.ts for row in future_rows],
                        start=decision,
                        window=window,
                    ):
                        continue
                    if self._upsert_label(
                        session,
                        asset_id=asset_id,
                        ts=decision,
                        label_type=LABEL_COLLAPSE,
                        value=collapse_value,
                        decision_ts=decision_ts,
                        source=f"forecast:{self.settings.forecast_model_version}",
                    ):
                        counts["collapse"] += 1
            record_health(
                session,
                component="forecast_labels",
                state="ok",
                message=f"{counts} labels",
            )
        except Exception as exc:  # noqa: BLE001 - preserve exact label failure.
            log.exception("forecast_labels_failed", error=str(exc))
            record_health(
                session,
                component="forecast_labels",
                state="red",
                message=str(exc),
                error_count=1,
            )
        return counts

    def _upsert_label(
        self,
        session: Session,
        *,
        asset_id: int,
        ts: datetime,
        label_type: str,
        value: float,
        decision_ts: datetime,
        source: str,
    ) -> bool:
        """Delegates to the module-level upsert to avoid duplication."""
        label_value = "1" if value >= 0.5 else "0"
        return upsert_label(
            session,
            asset_id=asset_id,
            ts=ts,
            label_type=label_type,
            label_value=label_value,
            decision_ts=decision_ts,
            source=source,
        )


def upsert_label(
    session: Session,
    *,
    asset_id: int,
    ts: datetime,
    label_type: str,
    label_value: str,
    decision_ts: datetime,
    source: str,
) -> bool:
    """Idempotent label upsert used by both LabelEngine and the bootstrap.

    A dense (interpolated) label never overwrites a real observed label, and
    the source marker is always updated on overwrite so it can never go stale.
    """
    row = session.scalar(
        select(models.Label).where(
            models.Label.asset_id == asset_id,
            models.Label.ts == ts,
            models.Label.label_type == label_type,
        )
    )
    if row:
        existing_dense = str(row.label_source or "").startswith("dense-labels:")
        new_dense = source.startswith("dense-labels:")
        if new_dense and not existing_dense:
            # Interpolated label must not destroy a real observed label.
            return False
        row.label_value = label_value
        row.observed_at = decision_ts
        row.label_source = source
        return False
    session.add(
        models.Label(
            asset_id=asset_id,
            ts=ts,
            observed_at=decision_ts,
            label_type=label_type,
            label_value=label_value,
            label_source=source,
        )
    )
    session.flush()
    return True


def seed_labels_at_feature_timestamps(
    session: Session,
    *,
    decision_ts: datetime | None = None,
) -> dict[str, int]:
    """Generate labels at every timestamp where features already exist.

    The core problem: the standard label engine generates labels at observed
    market snapshot times, but the feature factory generates features at
    different (often later) timestamps.  The forecast model requires both
    labels AND features at the exact same (asset_id, ts) pair.  When they
    don't overlap, the model gets 0 training samples.

    This function fixes the gap by:
    1. Finding every (asset_id, decision_ts) pair that has features
    2. Looking up market snapshots before that timestamp to determine
       the entry price
    3. Looking up market snapshots in the forward window to determine
       the peak/trough prices
    4. Writing ignition + collapse labels at the feature timestamp

    This is the critical bridge that unblocks ML training.
    """
    settings = get_settings()
    # Strip timezone for SQLite compatibility — SQLite stores naive datetimes
    # and comparing aware vs naive silently returns no results from SQL queries.
    decision_ts = ensure_utc(decision_ts or utc_now()).replace(tzinfo=None)
    forward_hours = settings.forecast_forward_hours
    ignition_threshold = settings.forecast_ignition_threshold
    collapse_threshold = settings.forecast_collapse_threshold
    window = timedelta(hours=forward_hours)
    counts = {
        "ignition": 0,
        "collapse": 0,
        "decision_points": 0,
        "forward_max_gain": 0,
        "forward_max_drawdown": 0,
        "hours_to_peak": 0,
        "hours_to_trough": 0,
        "harvest": 0,
        "exit_window": 0,
    }

    try:
        # Find all (asset_id, decision_ts) pairs that have features but no labels
        feature_rows = session.execute(
            select(
                models.Feature.asset_id,
                models.Feature.decision_ts,
            ).distinct()
        ).all()

        processed = 0
        last_commit = monotonic()
        for asset_id_raw, feature_ts in feature_rows:
            processed += 1
            if (
                processed % _LABEL_WRITE_BATCH_SIZE == 0
                or monotonic() - last_commit >= _LABEL_WRITE_MAX_HOLD_SECONDS
            ):
                # Bounded write batches (see _LABEL_WRITE_BATCH_SIZE).
                session.commit()
                last_commit = monotonic()
            asset_id = int(asset_id_raw)
            # Strip timezone info for SQLite compatibility — SQLite stores naive
            # datetimes and comparing aware vs naive silently returns no results.
            feature_ts = ensure_utc(feature_ts).replace(tzinfo=None)
            # Skip if forward window hasn't elapsed yet
            if feature_ts + window > decision_ts:
                continue
            # Skip if labels already exist at this timestamp
            existing = session.scalar(
                select(func.count())
                .select_from(models.Label)
                .where(
                    models.Label.asset_id == asset_id,
                    models.Label.ts == feature_ts,
                )
            )
            if existing is not None and existing > 0:
                continue
            counts["decision_points"] += 1

            # Find the entry price: latest market snapshot at or before feature_ts.
            # Gated on observed_at <= decision_ts so a snapshot ingested after
            # the label-generation run cannot leak into a historical decision.
            entry_snap = session.scalar(
                select(models.MarketSnapshot)
                .join(models.Pair, models.Pair.id == models.MarketSnapshot.pair_id)
                .where(
                    models.Pair.base_asset_id == asset_id,
                    models.MarketSnapshot.ts <= feature_ts,
                    models.MarketSnapshot.observed_at <= decision_ts,
                    models.MarketSnapshot.price_usd.is_not(None),
                    models.MarketSnapshot.price_usd > 0,
                )
                .order_by(models.MarketSnapshot.ts.desc())
                .limit(1)
            )
            if not entry_snap:
                continue
            price_val = entry_snap.price_usd
            if price_val is None or price_val <= 0:
                continue
            entry_price = float(price_val)

            # Find future prices within the forward window — again gated on
            # observed_at so backfilled snapshots stay out of the outcome.
            future_snaps = session.scalars(
                select(models.MarketSnapshot)
                .join(models.Pair, models.Pair.id == models.MarketSnapshot.pair_id)
                .where(
                    models.Pair.base_asset_id == asset_id,
                    models.MarketSnapshot.ts > feature_ts,
                    models.MarketSnapshot.ts <= feature_ts + window,
                    models.MarketSnapshot.observed_at <= decision_ts,
                    models.MarketSnapshot.price_usd.is_not(None),
                    models.MarketSnapshot.price_usd > 0,
                )
            ).all()
            if not future_snaps:
                continue

            future_points = [
                (ensure_utc(snap.ts), float(snap.price_usd))
                for snap in future_snaps
                if snap.price_usd is not None
            ]
            path = forward_path(entry_price, ensure_utc(feature_ts), future_points)
            if path is None:
                continue

            peak_pct = path.max_gain_pct
            trough_pct = path.max_drawdown_pct

            source = f"feature-aligned:{settings.forecast_model_version}"

            # Write ignition label (upsert for idempotency)
            ignition_value = "1" if peak_pct >= ignition_threshold else "0"
            if upsert_label(
                session,
                asset_id=asset_id,
                ts=feature_ts,
                label_type=LABEL_IGNITION,
                label_value=ignition_value,
                decision_ts=decision_ts,
                source=source,
            ):
                counts["ignition"] += 1

            # Continuous forward path, beside the binary labels, with the
            # same symmetric censoring as LabelEngine.generate: a gain
            # below the ignition threshold is a "no pump" claim earned
            # only by forward-evidence density; positives are never gated.
            gain_claim_earned = peak_pct >= ignition_threshold or forward_evidence_sufficient(
                [snap.ts for snap in future_snaps],
                start=feature_ts,
                window=window,
            )
            if gain_claim_earned:
                for label_type, value, count_key in forward_label_specs(path):
                    if upsert_label(
                        session,
                        asset_id=asset_id,
                        ts=feature_ts,
                        label_type=label_type,
                        label_value=f"{value:.6f}",
                        decision_ts=decision_ts,
                        source=source,
                    ):
                        counts[count_key] += 1

            # Harvest labels, beside the forward labels and before the
            # collapse censoring below can skip the point — same
            # placement and gating as LabelEngine.generate (depth path
            # or absence).
            depth_series = point_in_time_depth_series(
                session, asset_id=asset_id, observed_by=decision_ts
            )
            hpath = harvest_path(
                entry_price,
                ensure_utc(feature_ts),
                aligned_harvest_rows(future_points, depth_series),
                settings=settings,
            )
            if hpath is not None:
                for label_type, label_value in harvest_label_specs(hpath):
                    if upsert_label(
                        session,
                        asset_id=asset_id,
                        ts=feature_ts,
                        label_type=label_type,
                        label_value=label_value,
                        decision_ts=decision_ts,
                        source=source,
                    ):
                        counts["harvest"] += 1

            # Exit-window labels (Task 17), beside the harvest labels —
            # same placement and absence rule as LabelEngine.generate.
            ewin = exit_window_feasible(
                aligned_exit_window_rows(
                    [
                        (ensure_utc(snap.ts), float(snap.price_usd), snap.volume_usd)
                        for snap in future_snaps
                        if snap.price_usd is not None
                    ],
                    depth_series,
                ),
                settings=settings,
            )
            if ewin is not None:
                for label_type, label_value in exit_window_label_specs(ewin):
                    if upsert_label(
                        session,
                        asset_id=asset_id,
                        ts=feature_ts,
                        label_type=label_type,
                        label_value=label_value,
                        decision_ts=decision_ts,
                        source=source,
                    ):
                        counts["exit_window"] += 1

            # Write collapse label (upsert for idempotency). A zero is
            # censored when forward evidence is too thin to earn it;
            # positives are never gated.
            collapse_value = "1" if trough_pct <= collapse_threshold else "0"
            if collapse_value == "0" and not forward_evidence_sufficient(
                [snap.ts for snap in future_snaps],
                start=feature_ts,
                window=window,
            ):
                continue
            if upsert_label(
                session,
                asset_id=asset_id,
                ts=feature_ts,
                label_type=LABEL_COLLAPSE,
                label_value=collapse_value,
                decision_ts=decision_ts,
                source=source,
            ):
                counts["collapse"] += 1

        session.flush()
        record_health(
            session,
            component="forecast_labels_bootstrap",
            state="ok",
            message=f"{counts}",
        )
    except Exception as exc:  # noqa: BLE001 - bootstrap labels are additive, never block training.
        log.exception("forecast_labels_bootstrap_failed", error=str(exc))
        record_health(
            session,
            component="forecast_labels_bootstrap",
            state="red",
            message=str(exc),
            error_count=1,
        )
    return counts


# ── Event labels (event-based forecasting, design 2026-12-02 §1/§2) ─────────
#
# Additive, version-separated layer beside the 24h labels above: the
# prediction target is an EVENT (a qualifying rise to a confirmed peak)
# on a variable timescale of 45 minutes to 4-5 weeks, not a fixed
# window. The event cap is a censoring boundary, not a window: a point
# unresolved at the cap (or at data end) is right-censored — written as
# an explicit ``event_censored`` row, never as ``event_occurred="0"``.

LABEL_EVENT_OCCURRED = "event_occurred"
LABEL_EVENT_HOURS_TO_PEAK = "event_hours_to_peak"
LABEL_EVENT_PEAK_GAIN = "event_peak_gain_pct"
LABEL_EVENT_HOURS_TO_TROUGH = "event_hours_to_trough"
LABEL_EVENT_POST_PEAK_DRAWDOWN = "event_post_peak_drawdown_pct"
LABEL_EVENT_FORWARD_MAX_DRAWDOWN = "event_forward_max_drawdown_pct"
LABEL_EVENT_COMPLETE = "event_complete"
LABEL_EVENT_CENSORED = "event_censored"
LABEL_EVENT_CENSORING_CAUSE = "event_censoring_cause"
LABEL_EVENT_OBSERVED_SPAN_HOURS = "event_observed_span_hours"

# Censoring causes (validation-spec.md §2.3, verbatim — the same values
# validation/resolution.py's CensoringCause carries, so the label layer
# and the grading layer name a censored point's state identically).
# Adopted from S06's taxonomy at integration; S06's own module was not
# merged (the foundation emitter is the single label writer).
CENSORING_CAUSE_CAP_NOT_REACHED = "censored_cap_not_reached"
CENSORING_CAUSE_HISTORY_ENDED = "censored_history_ended"
CENSORING_CAUSE_THIN_EVIDENCE = "censored_thin_evidence"
CENSORING_CAUSE_UNCONFIRMED_PEAK = "censored_unconfirmed_peak"
LABEL_EVENT_PEAK_BRACKET = "event_peak_bracket_hours"
LABEL_EVENT_PEAK_INTERVAL_CENSORED = "event_peak_interval_censored"

# A peak-collapse crossing is negated only by a recovery inside this
# window — the same 4h window as forecast.harvest._COLLAPSE_RECOVERY_WINDOW.
_EVENT_PEAK_RECOVERY_WINDOW = timedelta(hours=4)


def event_peak_confirmed(
    points: list[tuple[datetime, float]],
    *,
    settings: Settings,
    entry_price: float,
) -> tuple[datetime, float] | None:
    """The confirmed forward peak of a spot-price series, or ``None``.

    The peak is the running forward maximum (earliest argmax), as in
    ``forecast.harvest._collapse_confirmed`` — but the event layer's
    confirmation is GAIN-RELATIVE (amendment 2026-12-07, Dither's
    ruling): the peak confirms when the price gives back at least
    ``harvest_collapse_drawdown_fraction`` of the peak's GAIN over the
    entry price — the cross line is ``entry + fraction * (peak -
    entry)``, half the rise surrendered at the default 0.50 — and is
    NOT followed, within 4h of the crossing, by a recovery to the
    gain-relative recovery line ``entry + (1 -
    harvest_collapse_recovery_fraction) * (peak - entry)``. The
    recovery line is relativized on the same gain for coherence: the
    price-based line (``peak * (1 - recovery_fraction)``) sits BELOW
    the entry price whenever the peak gain is under ~25%, where
    "recovery" would be meaningless. A crossing that recovers inside
    4h does not confirm; a later crossing that does not recover does.
    Returns ``(peak_ts, peak_price)`` when confirmed.

    The harvest/legacy path keeps its price-based rule
    (``forecast.harvest._collapse_confirmed`` is untouched): the two
    layers answer different questions — harvest confirms a collapse
    from the peak price, the event layer confirms that a rise has
    ended by surrendering half of itself. Under the old price-based
    line a +20% event (peak 1.2 on entry 1.0) confirmed only if the
    price fell below 0.60 — 40% BELOW entry — so pump-and-hold paths
    stayed censored past the cap; under the gain-relative line the
    same event confirms at 1.10.
    """
    if not points:
        return None
    norm = [(ensure_utc(ts), float(price)) for ts, price in sorted(points)]
    peak_ts, peak_price = norm[0]
    for ts, price in norm[1:]:
        if price > peak_price:
            peak_ts, peak_price = ts, price
    if peak_price <= entry_price:
        return None  # no gain over entry: there is no rise to confirm the end of
    peak_index = next(i for i, (_, price) in enumerate(norm) if price == peak_price)
    gain = peak_price - entry_price
    cross_line = entry_price + settings.harvest_collapse_drawdown_fraction * gain
    recovery_line = entry_price + (1.0 - settings.harvest_collapse_recovery_fraction) * gain
    for i in range(peak_index, len(norm)):
        ts, price = norm[i]
        if price > cross_line:
            continue
        recovered = any(
            later_price >= recovery_line
            for later_ts, later_price in norm[i + 1 :]
            if later_ts <= ts + _EVENT_PEAK_RECOVERY_WINDOW
        )
        if not recovered:
            return peak_ts, peak_price
    return None


def event_peak_bracket_hours(
    points: list[tuple[datetime, float]],
    *,
    peak_ts: datetime,
    start: datetime,
    scan_end: datetime,
) -> float:
    """The width in hours of the interval the true peak lies in.

    ``points`` are the forward rows around the peak print at
    ``peak_ts``: the true peak lies in ``(ts_{k-1}, ts_{k+1})`` where
    ``k`` is the peak print's index. For ``k == 0`` the decision time
    ``start`` is the left bound; when the peak print is the last
    forward row, ``scan_end`` is the right bound. The bracket is the
    honest error bar on ``event_hours_to_peak``: on an hourly path
    that value is only the argmax print time, and the true peak can
    sit anywhere inside the bracket.
    """
    norm = sorted((ensure_utc(ts), price) for ts, price in points)
    peak_utc = ensure_utc(peak_ts)
    index = next((i for i, (ts, _) in enumerate(norm) if ts == peak_utc), None)
    if index is not None:
        left = norm[index - 1][0] if index > 0 else ensure_utc(start)
        right = norm[index + 1][0] if index + 1 < len(norm) else ensure_utc(scan_end)
    else:
        earlier = [ts for ts, _ in norm if ts < peak_utc]
        later = [ts for ts, _ in norm if ts > peak_utc]
        left = earlier[-1] if earlier else ensure_utc(start)
        right = later[0] if later else ensure_utc(scan_end)
    return (right - left).total_seconds() / 3600.0


def _delete_event_censored(session: Session, *, asset_id: int, ts: datetime) -> None:
    """Remove the censored rows for a point that has resolved: on
    completion the ``event_censored`` row and its ``event_censoring_cause``
    row replace themselves with the completed label set (design §1)."""
    rows = session.scalars(
        select(models.Label).where(
            models.Label.asset_id == asset_id,
            models.Label.ts == ts,
            models.Label.label_type.in_(
                [
                    LABEL_EVENT_CENSORED,
                    LABEL_EVENT_CENSORING_CAUSE,
                    LABEL_EVENT_OBSERVED_SPAN_HOURS,
                ]
            ),
        )
    ).all()
    for row in rows:
        session.delete(row)
    if rows:
        session.flush()


def _event_censoring_cause(
    *,
    qualifying: bool,
    cap_elapsed: bool,
    forward_points: list[tuple[datetime, float]],
    start: datetime,
    generation_ts: datetime,
) -> str:
    """Why a censored point is censored (S06 taxonomy, validation-spec §2.3).

    Precedence, by the label layer's semantics:

    - a qualifying rise was OBSERVED but its peak never confirmed ->
      ``censored_unconfirmed_peak``. The crossing is a fact on the
      prints; the density rule governs no-event claims, not observed
      crossings, so this cause outranks thin evidence (S06's pinned
      case).
    - the cap elapsed yet the point earned no no-event claim ->
      ``censored_thin_evidence``: the only way to reach the censored
      branch with the cap behind is failing the evidence gate.
    - cap still in the future, and the evidence over the OBSERVED span
      is too gappy for a peak to be ruled in or out ->
      ``censored_thin_evidence``.
    - cap still in the future, evidence dense, and prints reach the
      generation hour -> ``censored_cap_not_reached``: the episode is
      simply still accruing.
    - cap still in the future, evidence dense over the observed span,
      but prints stopped before the generation hour ->
      ``censored_history_ended``: the asset's stream ended under the
      point.
    """
    if qualifying:
        return CENSORING_CAUSE_UNCONFIRMED_PEAK
    if cap_elapsed:
        return CENSORING_CAUSE_THIN_EVIDENCE
    if not forward_points:
        return CENSORING_CAUSE_CAP_NOT_REACHED
    # The density claim covers the OBSERVED span — decision point to
    # the last forward print. Judging it to the generation hour would
    # conflate a stream that simply ended (dense to its last print,
    # then silence) with thin evidence: the tail test would fail on
    # the silence after the stream stopped, which is the
    # history-ended signal, not thinness.
    if forward_points[-1][0] > start and not event_evidence_sufficient(
        [ts for ts, _ in forward_points], start=start, end=forward_points[-1][0]
    ):
        return CENSORING_CAUSE_THIN_EVIDENCE
    if forward_points[-1][0] >= generation_ts:
        return CENSORING_CAUSE_CAP_NOT_REACHED
    return CENSORING_CAUSE_HISTORY_ENDED


def generate_event_labels(
    session: Session,
    decision_ts: datetime | None = None,
) -> dict[str, int]:
    """Generate event labels at every feature decision point.

    Decision points are the distinct ``(Feature.asset_id,
    Feature.decision_ts)`` pairs — the seed-labels convention — so
    every event label sits where training features exist. The entry
    price is the latest MarketSnapshot at-or-before ``t0`` with
    ``observed_at <= decision_ts`` and price > 0 (seed-labels
    convention); forward rows follow the
    ``point_in_time_market_rows`` convention, ``t0 < ts <= t0 + cap``.

    Per point, exactly one resolution state is written (design §1):

    - completed event: qualifying rise (price >= entry *
      (1 + forecast_ignition_threshold)) AND peak confirmed by
      :func:`event_peak_confirmed` -> the full event label set with
      ``event_complete="1"``, including ``event_peak_bracket_hours``
      and ``event_peak_interval_censored`` (completed events only —
      neither the no-event set nor censored points carry them);
    - completed no-event: ``t0 + cap <= decision_ts``, no qualifying
      rise, and ``event_evidence_sufficient`` over the whole cap ->
      ``event_occurred="0"``, ``event_forward_max_drawdown_pct`` and
      ``event_complete="1"``;
    - censored (anything else): ``event_censored="1"`` plus an
      ``event_censoring_cause`` row naming why (S06 taxonomy,
      validation-spec §2.3 — see :func:`_event_censoring_cause`) and
      an ``event_observed_span_hours`` row recording the span to the
      last forward print actually observed (Track B: the span a
      denominated negative may honestly claim; 0 when no forward
      print exists).

    Peak-time precision: ``event_hours_to_peak`` on an hourly path
    is the argmax print time; the true peak lies somewhere in the
    interval between the prints either side of it.
    ``event_peak_bracket_hours`` records the width of that interval
    — the honest error bar on the peak time — and
    ``event_peak_interval_censored`` is ``"1"`` iff the bracket
    exceeds 1.0h (sub-hour precision NOT achieved). The flag lets
    the forecaster/validation exclude or down-weight imprecise peak
    times instead of training on [0,1h] noise as if it were signal:
    a minute-accurate fast-lane peak (bracket of minutes) and an
    hourly-path peak (bracket of ~2h) are no longer
    indistinguishable.

    On completion any ``event_censored`` row for the point is deleted.
    Points already carrying ``event_complete="1"`` are skipped, so
    re-runs are idempotent.

    Returns a counts dict of DECISION POINTS by outcome (not rows
    written): ``completed_events``, ``completed_no_events``,
    ``censored`` and ``skipped_existing_complete``, plus one key per
    censoring cause breaking the censored count down by cause.
    """
    settings = get_settings()
    # Strip timezone for SQLite compatibility, as in
    # seed_labels_at_feature_timestamps: SQLite stores naive datetimes
    # and comparing aware vs naive silently returns no results.
    decision_utc = ensure_utc(decision_ts or utc_now())
    decision_naive = decision_utc.replace(tzinfo=None)
    cap = timedelta(hours=settings.forecast_event_cap_hours)
    source = f"event-labels:{settings.forecast_event_model_version}"
    counts = {
        "completed_events": 0,
        "completed_no_events": 0,
        "censored": 0,
        "skipped_existing_complete": 0,
        CENSORING_CAUSE_CAP_NOT_REACHED: 0,
        CENSORING_CAUSE_HISTORY_ENDED: 0,
        CENSORING_CAUSE_THIN_EVIDENCE: 0,
        CENSORING_CAUSE_UNCONFIRMED_PEAK: 0,
    }

    feature_rows = session.execute(
        select(models.Feature.asset_id, models.Feature.decision_ts).distinct()
    ).all()

    processed = 0
    last_commit = monotonic()
    for asset_id_raw, feature_ts in feature_rows:
        processed += 1
        if (
            processed % _LABEL_WRITE_BATCH_SIZE == 0
            or monotonic() - last_commit >= _LABEL_WRITE_MAX_HOLD_SECONDS
        ):
            # Bounded write batches (see _LABEL_WRITE_BATCH_SIZE).
            session.commit()
            last_commit = monotonic()
        asset_id = int(asset_id_raw)
        t0_utc = ensure_utc(feature_ts)
        t0_naive = t0_utc.replace(tzinfo=None)

        existing_complete = session.scalar(
            select(models.Label).where(
                models.Label.asset_id == asset_id,
                models.Label.ts == t0_naive,
                models.Label.label_type == LABEL_EVENT_COMPLETE,
                models.Label.label_value == "1",
            )
        )
        if existing_complete is not None:
            counts["skipped_existing_complete"] += 1
            continue

        # Entry price: latest snapshot at-or-before t0, gated on
        # observed_at <= decision_ts (seed-labels convention).
        entry_snap = session.scalar(
            select(models.MarketSnapshot)
            .join(models.Pair, models.Pair.id == models.MarketSnapshot.pair_id)
            .where(
                models.Pair.base_asset_id == asset_id,
                models.MarketSnapshot.ts <= t0_naive,
                models.MarketSnapshot.observed_at <= decision_naive,
                models.MarketSnapshot.price_usd.is_not(None),
                models.MarketSnapshot.price_usd > 0,
            )
            .order_by(models.MarketSnapshot.ts.desc())
            .limit(1)
        )
        if entry_snap is None or entry_snap.price_usd is None or entry_snap.price_usd <= 0:
            continue
        entry_price = float(entry_snap.price_usd)

        # Forward rows: point_in_time_market_rows convention (the
        # asset's pairs, observed_at <= decision_ts, price > 0),
        # restricted to t0 < ts <= t0 + cap.
        all_rows = point_in_time_market_rows(session, asset_id=asset_id, decision_ts=decision_naive)
        forward_points = sorted(
            (ensure_utc(row.ts), float(row.price_usd))
            for row in all_rows
            if row.price_usd is not None
            and row.price_usd > 0
            and t0_naive < ensure_utc(row.ts).replace(tzinfo=None) <= t0_naive + cap
        )
        forward_max_drawdown = (
            min(0.0, min(price for _, price in forward_points) / entry_price - 1.0)
            if forward_points
            else 0.0
        )

        qualifying = any(
            price >= entry_price * (1.0 + settings.forecast_ignition_threshold)
            for _, price in forward_points
        )
        confirmed = (
            event_peak_confirmed(forward_points, settings=settings, entry_price=entry_price)
            if qualifying
            else None
        )

        if confirmed is not None:
            peak_ts, peak_price = confirmed
            post_peak = [(ts, price) for ts, price in forward_points if ts >= peak_ts]
            trough_ts, trough_price = post_peak[0]
            for ts, price in post_peak[1:]:
                if price < trough_price:
                    trough_ts, trough_price = ts, price
            peak_bracket = event_peak_bracket_hours(
                forward_points,
                peak_ts=peak_ts,
                start=t0_utc,
                scan_end=min(t0_utc + cap, decision_utc),
            )
            specs: tuple[tuple[str, str], ...] = (
                (LABEL_EVENT_OCCURRED, "1"),
                (LABEL_EVENT_HOURS_TO_PEAK, f"{(peak_ts - t0_utc).total_seconds() / 3600.0:.6f}"),
                (LABEL_EVENT_PEAK_BRACKET, f"{peak_bracket:.6f}"),
                (LABEL_EVENT_PEAK_INTERVAL_CENSORED, "1" if peak_bracket > 1.0 else "0"),
                (LABEL_EVENT_PEAK_GAIN, f"{peak_price / entry_price - 1.0:.6f}"),
                (
                    LABEL_EVENT_HOURS_TO_TROUGH,
                    f"{(trough_ts - t0_utc).total_seconds() / 3600.0:.6f}",
                ),
                (LABEL_EVENT_POST_PEAK_DRAWDOWN, f"{trough_price / peak_price - 1.0:.6f}"),
                (LABEL_EVENT_FORWARD_MAX_DRAWDOWN, f"{forward_max_drawdown:.6f}"),
                (LABEL_EVENT_COMPLETE, "1"),
            )
            for label_type, label_value in specs:
                upsert_label(
                    session,
                    asset_id=asset_id,
                    ts=t0_naive,
                    label_type=label_type,
                    label_value=label_value,
                    decision_ts=decision_naive,
                    source=source,
                )
            _delete_event_censored(session, asset_id=asset_id, ts=t0_naive)
            counts["completed_events"] += 1
        elif (
            not qualifying
            and t0_utc + cap <= decision_utc
            and event_evidence_sufficient(
                [ts for ts, _ in forward_points],
                start=t0_utc,
                end=t0_utc + cap,
            )
        ):
            for label_type, label_value in (
                (LABEL_EVENT_OCCURRED, "0"),
                (LABEL_EVENT_FORWARD_MAX_DRAWDOWN, f"{forward_max_drawdown:.6f}"),
                (LABEL_EVENT_COMPLETE, "1"),
            ):
                upsert_label(
                    session,
                    asset_id=asset_id,
                    ts=t0_naive,
                    label_type=label_type,
                    label_value=label_value,
                    decision_ts=decision_naive,
                    source=source,
                )
            _delete_event_censored(session, asset_id=asset_id, ts=t0_naive)
            counts["completed_no_events"] += 1
        else:
            # Right-censored: the censored row plus its censoring-cause
            # row — never an event_occurred claim the data cannot yet
            # support. The cause is a per-run diagnosis (S06 taxonomy):
            # it is rewritten on every run while the point stays
            # censored and deleted with the censored row on completion.
            cause = _event_censoring_cause(
                qualifying=qualifying,
                cap_elapsed=t0_utc + cap <= decision_utc,
                forward_points=forward_points,
                start=t0_utc,
                generation_ts=decision_utc,
            )
            upsert_label(
                session,
                asset_id=asset_id,
                ts=t0_naive,
                label_type=LABEL_EVENT_CENSORED,
                label_value="1",
                decision_ts=decision_naive,
                source=source,
            )
            upsert_label(
                session,
                asset_id=asset_id,
                ts=t0_naive,
                label_type=LABEL_EVENT_CENSORING_CAUSE,
                label_value=cause,
                decision_ts=decision_naive,
                source=source,
            )
            # Observed span (Track B): hours from t0 to the LAST forward
            # print actually observed for this point — the span over
            # which "no event" was genuinely watched. The event
            # forecaster mints denominated negatives from this row; a
            # point whose prints stopped at 2h carries 2.0 here and can
            # never be read as observed over any longer span.
            observed_span_hours = (
                (forward_points[-1][0] - t0_utc).total_seconds() / 3600.0 if forward_points else 0.0
            )
            upsert_label(
                session,
                asset_id=asset_id,
                ts=t0_naive,
                label_type=LABEL_EVENT_OBSERVED_SPAN_HOURS,
                label_value=f"{observed_span_hours:.6f}",
                decision_ts=decision_naive,
                source=source,
            )
            counts["censored"] += 1
            counts[cause] += 1

    session.flush()
    return counts
