from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import median

from sqlalchemy import select
from sqlalchemy.orm import Session

from common.config import get_settings
from common.time import ensure_utc, hours_between, utc_now
from features.factory import FeatureFactory, FeatureValue
from features.lake import LakeFeatureFactory, load_pair_creation_bounds
from scoring.formulas import compute_scores
from storage import models

# Blended + real-only forecast metrics surfaced from the most recent forecast
# training run onto each scoring backtest run, so walk-forward output reports
# both readings. The real-only names are what dense-label interpolation could
# otherwise mask, so exposing them alongside the scoring metrics keeps the
# operator honest about whether the forecast layer works on observed outcomes.
_FORECAST_METRIC_NAMES = (
    "forecast.precision_at_10",
    "forecast.calibration_error",
    "forecast.precision_at_10_real",
    "forecast.calibration_error_real",
    "forecast.real_test_samples",
    "forecast.test_samples",
)


# Event-based grading cap: a backtested decision is graded by the event
# that followed it, observed for up to six weeks. The cap is a censoring
# boundary, not a window — a case whose event has not resolved by the cap
# (or by the end of the available data) is reported as censored, never
# graded as a loss. Mirrors the label layer's event cap (1008 h).
DEFAULT_EVENT_CAP_HOURS = 1008


@dataclass(frozen=True)
class BacktestConfig:
    start: datetime
    end: datetime
    top_k: int = 10
    event_cap_hours: int = DEFAULT_EVENT_CAP_HOURS
    min_forward_return_pct: float = 20.0
    collapse_return_pct: float = -70.0
    feature_source: str = "sql"  # "sql" (live tables) or "lake" (archived lake replay)


@dataclass(frozen=True)
class ReplayCandidate:
    """One asset selected at one replay decision time.

    Ephemeral by design: the walk-forward replay never writes Score,
    explanation, alert, or risk-outcome rows. A backtest must be a pure
    function of point-in-time inputs, so candidates live only in memory.
    """

    asset_id: int
    decision_ts: datetime
    risk_band: str
    research_priority: float


def build_replay_features(
    session: Session,
    *,
    decision_ts: datetime,
    asset_ids: list[int],
    feature_source: str = "sql",
    pair_created_at: dict[str, datetime] | None = None,
) -> dict[int, dict[str, FeatureValue]]:
    """Build point-in-time features for backtest replay WITHOUT persisting.

    Unlike ``build_and_persist_features`` (the live scoring path), this never
    writes Feature rows: replay must not contaminate feature history with
    recomputed values at historical decision times, and must not read or
    disturb any production state. ``feature_source`` selects the read path:
    ``"sql"`` (live normalized tables) or ``"lake"`` (archived Parquet replay).

    The ``"lake"`` path is bounded by the SQL pair-creation times (loaded
    here when ``pair_created_at`` is not supplied), so a replay step
    reconstructs the same rows the SQL snapshot path would have had.
    """
    if feature_source == "lake":
        assets = session.scalars(select(models.Asset).where(models.Asset.id.in_(asset_ids))).all()
        id_by_address = {asset.address: asset.id for asset in assets if asset.address}
        bounds = (
            pair_created_at
            if pair_created_at is not None
            else load_pair_creation_bounds(session, asset_ids=list(id_by_address.values()))
        )
        by_address = LakeFeatureFactory().build_for_assets(
            list(id_by_address), ensure_utc(decision_ts), pair_created_at=bounds
        )
        return {
            id_by_address[address]: features
            for address, features in by_address.items()
            if address in id_by_address
        }
    if feature_source != "sql":
        raise ValueError(f"feature_source must be 'sql' or 'lake', got {feature_source!r}")
    assets = session.scalars(select(models.Asset).where(models.Asset.id.in_(asset_ids))).all()
    factory = FeatureFactory()
    return {
        asset.id: {
            value.name: value
            for value in factory.build_for_asset(session, asset, ensure_utc(decision_ts))
        }
        for asset in assets
    }


def _score_replay_candidates(
    feature_map: dict[int, dict[str, FeatureValue]], *, decision_ts: datetime
) -> list[ReplayCandidate]:
    """Deterministic rule-methodology scoring for replay.

    Uses ``compute_scores(..., session=None)``: no adaptive calibration
    reads, no ensemble/LLM/fusion, no alerts, no risk outcomes, no
    persistence of any kind. The replay therefore measures the default rule
    methodology — deliberately NOT whatever adaptive production state
    happens to be current when the backtest runs.
    """
    candidates = []
    for asset_id, features in feature_map.items():
        # Scoring-path consistency (reports/backtest-consistency-20261121.md):
        # build `raw` from non-missing features ONLY -- the same convention
        # scoring.engine.score_assets and scripts/rescore.py `_build_features`
        # use. A missing feature placeholder value (0.0) must never reach
        # compute_scores: a missing spread_estimate stored as 0.0 scored as
        # a perfect spread (research_priority inflated via liquidity_access),
        # and a missing catalyst_proximity_hours stored as 0.0 scored as
        # "catalyst right now".
        raw = {name: feature.value for name, feature in features.items() if not feature.missing}
        missing = [name for name, feature in features.items() if feature.missing]
        result = compute_scores(raw, missing, session=None)
        candidates.append(
            ReplayCandidate(
                asset_id=asset_id,
                decision_ts=decision_ts,
                risk_band=result.risk_band.value,
                research_priority=result.research_priority,
            )
        )
    return candidates


def point_in_time_market_rows(
    session: Session, *, asset_id: int, decision_ts: datetime
) -> list[models.MarketSnapshot]:
    pair_ids = session.scalars(
        select(models.Pair.id).where(models.Pair.base_asset_id == asset_id)
    ).all()
    if not pair_ids:
        return []
    return list(
        session.scalars(
            select(models.MarketSnapshot)
            .where(
                models.MarketSnapshot.pair_id.in_(pair_ids),
                models.MarketSnapshot.ts <= decision_ts,
                models.MarketSnapshot.observed_at <= decision_ts,
            )
            .order_by(models.MarketSnapshot.ts)
        )
    )


def _latest_price_at(session: Session, *, asset_id: int, decision_ts: datetime) -> float | None:
    rows = point_in_time_market_rows(session, asset_id=asset_id, decision_ts=decision_ts)
    rows = [row for row in rows if row.price_usd and row.price_usd > 0]
    if not rows:
        return None
    price = rows[-1].price_usd
    return float(price) if price is not None else None


def _future_rows(
    session: Session, *, asset_id: int, start_ts: datetime, end_ts: datetime
) -> list[tuple[datetime, float]]:
    pair_ids = session.scalars(
        select(models.Pair.id).where(models.Pair.base_asset_id == asset_id)
    ).all()
    if not pair_ids:
        return []
    rows = session.scalars(
        select(models.MarketSnapshot)
        .where(
            models.MarketSnapshot.pair_id.in_(pair_ids),
            models.MarketSnapshot.ts > start_ts,
            models.MarketSnapshot.ts <= end_ts,
            models.MarketSnapshot.observed_at <= end_ts,
            models.MarketSnapshot.price_usd.is_not(None),
        )
        .order_by(models.MarketSnapshot.ts)
    ).all()
    return [
        (ensure_utc(row.ts), float(row.price_usd))
        for row in rows
        if row.price_usd is not None and row.price_usd > 0
    ]


def _lead_time_minutes(
    rows: list[tuple[datetime, float]], decision_ts: datetime, entry: float, target_pct: float
) -> float | None:
    """Minutes from the flag until the price first crosses ``target_pct``."""
    threshold = entry * (1.0 + target_pct / 100.0)
    for ts, price in rows:
        if (target_pct >= 0 and price >= threshold) or (target_pct < 0 and price <= threshold):
            return max(0.0, (ts - decision_ts).total_seconds() / 60.0)
    return None


# A crossing of the peak-confirmation drawdown only confirms the peak when
# the price does not recover to within the recovery fraction of the peak
# inside this window. Mirrors forecast.harvest._COLLAPSE_RECOVERY_WINDOW.
_PEAK_RECOVERY_WINDOW = timedelta(hours=4)


@dataclass(frozen=True)
class EventOutcome:
    """Event-based grade for one backtested decision.

    ``resolved`` is False for a censored case: the forward path ended (data
    end or the event cap) while the event was still unresolved. Censored
    cases carry no outcome numbers — grading them as losses would teach
    the same lie the legacy 24h window taught about slow events.
    """

    resolved: bool
    censored_reason: str | None  # "no_forward_data" | "cap_unresolved" | "window_not_elapsed"
    peak_gain_pct: float | None
    time_to_peak_hours: float | None
    post_peak_drawdown_pct: float | None  # min return vs the PEAK price after the peak
    collapse: bool
    win: bool


def _peak_confirmed(rows: list[tuple[datetime, float]], peak_price: float, settings) -> bool:
    """Mirror of forecast.harvest._collapse_confirmed on (ts, price) rows:
    the first >= drawdown-fraction fall from the peak whose following 4h
    hold no recovery to within the recovery fraction of the peak."""
    peak_index = next(i for i, (_, price) in enumerate(rows) if price == peak_price)
    cross_line = peak_price * (1.0 - settings.harvest_collapse_drawdown_fraction)
    recovery_line = peak_price * (1.0 - settings.harvest_collapse_recovery_fraction)
    for i in range(peak_index, len(rows)):
        ts, price = rows[i]
        if price > cross_line:
            continue
        recovered = any(
            later_price >= recovery_line
            for later_ts, later_price in rows[i + 1 :]
            if later_ts <= ts + _PEAK_RECOVERY_WINDOW
        )
        if not recovered:
            return True
    return False


def grade_event_outcome(
    rows: list[tuple[datetime, float]],
    *,
    decision_ts: datetime,
    entry: float,
    cap_end: datetime,
    data_end: datetime | None,
    settings,
    win_threshold_pct: float,
    collapse_threshold_pct: float,
) -> EventOutcome:
    """Grade one decision by the event that followed it.

    The evidence-density predicate is imported at the call site, not at
    module level: forecast.labels imports point_in_time_market_rows from
    this module, so a top-level import of forecast.labels here would be
    a circular import.

    Resolution follows the label layer's event contract: a case resolves
    when (a) a qualifying peak (forward max gain >= the ignition
    threshold) is confirmed by the harvest give-back rule, or (b) the full
    cap elapses with sufficient forward evidence and no qualifying event
    occurred. Anything else — data ending mid-event, or the cap arriving
    while a qualifying rise is still unconfirmed — is censored.
    """
    from forecast.labels import forward_evidence_sufficient

    ignition_pct = settings.forecast_ignition_threshold * 100.0
    if not rows:
        return EventOutcome(False, "no_forward_data", None, None, None, False, False)
    peak_ts, peak_price = max(rows, key=lambda row: row[1])
    # max() keeps the first maximal row, so ties break to the earliest peak.
    peak_gain_pct = (peak_price / entry - 1.0) * 100.0
    time_to_peak_hours = (peak_ts - decision_ts).total_seconds() / 3600.0
    peak_index = next(i for i, (ts, _) in enumerate(rows) if ts == peak_ts)
    post_peak_drawdown_pct = (
        min(price for _, price in rows[peak_index:]) / peak_price - 1.0
    ) * 100.0
    min_return_pct = (min(price for _, price in rows) / entry - 1.0) * 100.0
    collapse = min_return_pct <= collapse_threshold_pct
    win = peak_gain_pct >= win_threshold_pct

    if peak_gain_pct >= ignition_pct and _peak_confirmed(rows, peak_price, settings):
        return EventOutcome(
            True, None, peak_gain_pct, time_to_peak_hours, post_peak_drawdown_pct, collapse, win
        )
    cap_elapsed = data_end is not None and data_end >= cap_end
    if cap_elapsed and forward_evidence_sufficient(
        [ts for ts, _ in rows],
        start=decision_ts,
        window=cap_end - decision_ts,
    ):
        if peak_gain_pct >= ignition_pct:
            # A qualifying rise reached the cap still unconfirmed: the
            # episode is unresolved at the censoring boundary (fixtures
            # Fixture 3), not a resolved event and never a zero.
            return EventOutcome(False, "cap_unresolved", None, None, None, False, False)
        return EventOutcome(
            True, None, peak_gain_pct, time_to_peak_hours, post_peak_drawdown_pct, collapse, win
        )
    return EventOutcome(False, "window_not_elapsed", None, None, None, False, False)


def _asset_data_end(session: Session, *, asset_id: int) -> datetime | None:
    """The last snapshot timestamp available for the asset, across its pairs.

    The censoring boundary for a backtest case is the end of the recorded
    path: a decision whose cap extends past this was never fully observed.
    """
    pair_ids = session.scalars(
        select(models.Pair.id).where(models.Pair.base_asset_id == asset_id)
    ).all()
    if not pair_ids:
        return None
    latest = session.scalar(
        select(models.MarketSnapshot.ts)
        .where(models.MarketSnapshot.pair_id.in_(pair_ids))
        .order_by(models.MarketSnapshot.ts.desc())
        .limit(1)
    )
    return ensure_utc(latest) if latest is not None else None


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:  # noqa: BLE001 - not a git checkout; None is honest.
        return None


def _latest_forecast_metrics(session: Session) -> dict[str, float]:
    """The most recent forecast training run's blended + real-only metrics."""
    run = session.scalar(
        select(models.BacktestRun)
        .where(
            models.BacktestRun.model_version == get_settings().forecast_model_version,
            models.BacktestRun.status == "completed",
        )
        .order_by(models.BacktestRun.started_at.desc())
        .limit(1)
    )
    if run is None:
        return {}
    rows = session.execute(
        select(models.BacktestResult.metric_name, models.BacktestResult.metric_value).where(
            models.BacktestResult.run_id == run.id,
            models.BacktestResult.metric_name.in_(_FORECAST_METRIC_NAMES),
        )
    ).all()
    return {str(name): float(value) for name, value in rows}


class BacktestRunner:
    def __init__(self) -> None:
        self.settings = get_settings()

    def run(self, session: Session, config: BacktestConfig) -> models.BacktestRun:
        start = ensure_utc(config.start)
        end = ensure_utc(config.end)
        run = models.BacktestRun(
            cutoff_start=start,
            cutoff_end=end,
            config_json={
                "top_k": config.top_k,
                # Event-based grading: decisions are graded by the event
                # that followed them over event_cap_hours. "forward_hours"
                # is kept as a provenance alias of the cap so runs stay
                # comparable with the legacy windowed runs' recorded key.
                "grading": "event",
                "event_cap_hours": config.event_cap_hours,
                "forward_hours": config.event_cap_hours,
                "min_forward_return_pct": config.min_forward_return_pct,
                "collapse_return_pct": config.collapse_return_pct,
                "feature_source": config.feature_source,
            },
            git_sha=_git_sha(),
            model_version=self.settings.model_version,
            status="running",
        )
        session.add(run)
        session.flush()

        returns: list[float] = []
        drawdowns: list[float] = []
        peak_gains: list[float] = []
        times_to_peak_hours: list[float] = []
        post_peak_drawdowns: list[float] = []
        ignition_lead_minutes: list[float] = []
        collapse_warning_lead_minutes: list[float] = []
        collapses = 0
        flagged = 0
        selected = 0
        resolved = 0
        censored = 0
        useful = 0
        scam_avoided = 0
        total_decisions = 0
        data_end_cache: dict[int, datetime | None] = {}
        # Snapshot the lake reconstruction cache before the walk-forward so the
        # run can report how many DuckDB queries the (asset, hour) cache saved
        # (replay runs over a warm cache hit instead of re-querying DuckDB).
        lake_cache_before = (
            LakeFeatureFactory.cache_stats() if config.feature_source == "lake" else None
        )
        # Load the SQL pair-creation bounds once for the whole walk-forward:
        # the lake replay must not select observations that predate a pair's
        # creation, exactly like the parity job's bounded reconstruction.
        lake_pair_bounds = (
            load_pair_creation_bounds(session) if config.feature_source == "lake" else None
        )

        for decision_ts in hours_between(start, end):
            asset_ids = [
                asset.id
                for asset in session.scalars(
                    select(models.Asset).where(models.Asset.first_seen_at <= decision_ts)
                ).all()
            ]
            if not asset_ids:
                continue
            # Replay isolation: build point-in-time features WITHOUT persisting
            # them, then score with the deterministic rule methodology. The
            # live ScoringEngine is deliberately NOT used here — it would
            # persist scores/explanations/alerts/risk outcomes, read adaptive
            # production state (calibration thresholds, ensemble weights, RPC
            # health), and trigger LLM/fusion side effects.
            feature_map = build_replay_features(
                session,
                decision_ts=decision_ts,
                asset_ids=asset_ids,
                feature_source=config.feature_source,
                pair_created_at=lake_pair_bounds,
            )
            candidates = sorted(
                (
                    candidate
                    for candidate in _score_replay_candidates(feature_map, decision_ts=decision_ts)
                    if candidate.risk_band != "BLACK"
                ),
                key=lambda candidate: candidate.research_priority,
                reverse=True,
            )[: config.top_k]
            if not candidates:
                continue
            total_decisions += 1
            for candidate in candidates:
                selected += 1
                entry = _latest_price_at(
                    session, asset_id=candidate.asset_id, decision_ts=decision_ts
                )
                cap_end = decision_ts + timedelta(hours=config.event_cap_hours)
                future_rows = _future_rows(
                    session,
                    asset_id=candidate.asset_id,
                    start_ts=decision_ts,
                    end_ts=cap_end,
                )
                if not entry or not future_rows:
                    # No forward path at all: unresolved, counted as
                    # censored — never silently dropped, never a loss.
                    censored += 1
                    continue
                if candidate.asset_id not in data_end_cache:
                    data_end_cache[candidate.asset_id] = _asset_data_end(
                        session, asset_id=candidate.asset_id
                    )
                outcome = grade_event_outcome(
                    future_rows,
                    decision_ts=decision_ts,
                    entry=entry,
                    cap_end=cap_end,
                    data_end=data_end_cache[candidate.asset_id],
                    settings=self.settings,
                    win_threshold_pct=config.min_forward_return_pct,
                    collapse_threshold_pct=config.collapse_return_pct,
                )
                if not outcome.resolved:
                    # Censored: excluded from every rate's denominator,
                    # but always counted (censored_cases / censored_rate).
                    censored += 1
                    continue
                resolved += 1
                flagged += 1
                assert outcome.peak_gain_pct is not None
                assert outcome.time_to_peak_hours is not None
                assert outcome.post_peak_drawdown_pct is not None
                peak_gains.append(outcome.peak_gain_pct)
                if outcome.peak_gain_pct >= self.settings.forecast_ignition_threshold * 100.0:
                    times_to_peak_hours.append(outcome.time_to_peak_hours)
                    post_peak_drawdowns.append(outcome.post_peak_drawdown_pct)
                final_return = (future_rows[-1][1] / entry - 1.0) * 100.0
                min_return = (min(price for _, price in future_rows) / entry - 1.0) * 100.0
                returns.append(final_return)
                drawdowns.append(min_return)
                pump_lead = _lead_time_minutes(
                    future_rows,
                    decision_ts,
                    entry,
                    config.min_forward_return_pct,
                )
                if pump_lead is not None:
                    ignition_lead_minutes.append(pump_lead)
                collapse_lead = _lead_time_minutes(
                    future_rows, decision_ts, entry, config.collapse_return_pct
                )
                if collapse_lead is not None:
                    collapse_warning_lead_minutes.append(collapse_lead)
                if outcome.win:
                    useful += 1
                if outcome.collapse:
                    collapses += 1
                if candidate.risk_band in {"GREEN", "YELLOW"}:
                    scam_avoided += 1

        # All rates are computed over RESOLVED cases only. Censored cases
        # are reported as their own count/share and enter no denominator —
        # the legacy runner divided by every selected candidate, which
        # graded still-unfolding events as failures.
        metrics = {
            "precision_at_10": useful / resolved if resolved else 0.0,
            "median_forward_return": median(returns) if returns else 0.0,
            "median_peak_gain_pct": median(peak_gains) if peak_gains else 0.0,
            "median_time_to_peak_hours": (
                median(times_to_peak_hours) if times_to_peak_hours else 0.0
            ),
            "median_post_peak_drawdown_pct": (
                median(post_peak_drawdowns) if post_peak_drawdowns else 0.0
            ),
            "max_drawdown_after_alert": min(drawdowns) if drawdowns else 0.0,
            "collapse_rate": collapses / resolved if resolved else 0.0,
            "scam_avoidance_rate": scam_avoided / resolved if resolved else 0.0,
            "median_ignition_lead_minutes": (
                median(ignition_lead_minutes) if ignition_lead_minutes else 0.0
            ),
            "median_collapse_warning_lead_minutes": (
                median(collapse_warning_lead_minutes) if collapse_warning_lead_minutes else 0.0
            ),
            "false_alarm_rate": (resolved - useful) / resolved if resolved else 0.0,
            "alerts_evaluated": float(resolved),
            "selected_cases": float(selected),
            "censored_cases": float(censored),
            "censored_rate": censored / selected if selected else 0.0,
            "decision_hours": float(total_decisions),
        }
        if lake_cache_before is not None:
            after = LakeFeatureFactory.cache_stats()
            lake_cache = {key: after[key] - lake_cache_before[key] for key in after}
            metrics["lake_cache.hits"] = float(lake_cache.get("hits", 0))
            metrics["lake_cache.misses"] = float(lake_cache.get("misses", 0))
            metrics["lake_cache.saved_queries"] = float(lake_cache.get("saved_queries", 0))
        for name, value in metrics.items():
            session.add(
                models.BacktestResult(
                    run_id=run.id,
                    metric_name=name,
                    metric_value=float(value),
                    chain_slug=None,
                    details_json={},
                )
            )
        # Surface the latest forecast training's blended + real-only metrics on
        # this run too, so walk-forward output reports both readings (and the
        # real-only ones that dense-label interpolation could mask) next to the
        # scoring metrics.
        for name, value in _latest_forecast_metrics(session).items():
            session.add(
                models.BacktestResult(
                    run_id=run.id,
                    metric_name=name,
                    metric_value=float(value),
                    chain_slug=None,
                    details_json={},
                )
            )
        run.status = "completed"
        session.flush()
        return run


def run_backtest(
    session: Session,
    *,
    start: datetime,
    end: datetime | None = None,
    top_k: int = 10,
    event_cap_hours: int = DEFAULT_EVENT_CAP_HOURS,
    forward_hours: int | None = None,
    feature_source: str = "sql",
) -> models.BacktestRun:
    # ``forward_hours`` is a deprecated alias kept for pre-event callers
    # (the API payload still carries it); when given it sets the cap.
    if forward_hours is not None:
        event_cap_hours = forward_hours
    runner = BacktestRunner()
    return runner.run(
        session,
        BacktestConfig(
            start=start,
            end=end or utc_now(),
            top_k=top_k,
            event_cap_hours=event_cap_hours,
            feature_source=feature_source,
        ),
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Replay-safe backtest runner")
    parser.add_argument("--start", required=True, help="ISO datetime, e.g. 2026-05-01T10:00:00Z")
    parser.add_argument("--end", help="ISO datetime (default: now)")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--event-cap-hours", type=int, default=DEFAULT_EVENT_CAP_HOURS)
    parser.add_argument(
        "--forward-hours",
        type=int,
        default=None,
        help="deprecated alias for --event-cap-hours",
    )
    parser.add_argument(
        "--feature-source",
        choices=["sql", "lake"],
        default="sql",
        help="feature read path: 'sql' (live tables) or 'lake' (archived lake replay)",
    )
    args = parser.parse_args()

    from storage.database import SessionLocal

    start = datetime.fromisoformat(args.start.replace("Z", "+00:00"))
    end = datetime.fromisoformat(args.end.replace("Z", "+00:00")) if args.end else None
    with SessionLocal() as session:
        run = run_backtest(
            session,
            start=start,
            end=end,
            top_k=args.top_k,
            event_cap_hours=args.event_cap_hours,
            forward_hours=args.forward_hours,
            feature_source=args.feature_source,
        )
        session.commit()
        metrics = {
            row.metric_name: row.metric_value
            for row in session.scalars(
                select(models.BacktestResult).where(models.BacktestResult.run_id == run.id)
            )
        }
    print(f"backtest run {run.id}: {run.status} (git {run.git_sha or 'n/a'})")
    for name, value in sorted(metrics.items()):
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()
