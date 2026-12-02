from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import median
from typing import Any, overload

import numpy as np
from sqlalchemy import Text, func, select
from sqlalchemy.orm import Session

from common.config import get_settings
from common.enums import IgnitionEventType, LifecyclePhase
from common.forecast_denomination import DENOMINATION_24H, DENOMINATION_EVENT, view_forecast
from common.logging import get_logger
from common.time import ensure_utc, utc_now
from features.definitions import FEATURE_NAMES
from pump_physics.engine import phase_rank
from storage import models
from storage.repository import upsert_features
from validation.leakage_guard import (
    check_rows_point_in_time,
    frozen_decision_ts,
    require_decision_ts,
)

log = get_logger(__name__)

# Keep feature persistence observable without logging every asset. The start
# checkpoint points at a hung asset; completion summaries stay at the same
# bounded cadence, and only genuinely slow assets get a warning.
_FEATURE_PROGRESS_EVERY = 100
_FEATURE_SLOW_ASSET_SECONDS = 2.0


@dataclass(frozen=True)
class FeatureValue:
    name: str
    value: float
    missing: bool
    source_count: int = 0
    freshness_score: float = 0.0
    source_refs: dict[str, object] | None = None


# Task 16 (spec §4 layer 3) — distribution ensemble constants. The
# effort-vs-result ratio is dimensionless with 1.0 = neutral (recent
# effort buys the same depth-normalized price response as earlier
# effort); the vote threshold sits meaningfully above neutral so
# ordinary noise does not read as distribution. The ratio is capped
# so a near-zero recent response (price pinned while volume prints)
# cannot produce an unbounded value.
DISTRIBUTION_EVR_VOTE_THRESHOLD = 1.5
_EFFORT_RESULT_CAP = 10.0
_EFFORT_RESULT_WINDOW = 12
# Top-holder net flow differences the top 10 wallets by balance at
# decision time; fewer than half of them covered by the prior
# snapshot makes the partial sum a misreading, not a flow.
_TOP_HOLDER_FLOW_MIN_COVERAGE = 5
# "Holder-count growth ≈ 0" operationalized: at or below this many
# holders/hour the count reads as stalled (flat or shrinking).
_HOLDER_STALL_MAX_GROWTH_PER_HOUR = 0.5


@dataclass(frozen=True)
class DistributionVotes:
    """The three layer-3 accelerate votes (spec §4), as booleans.

    Votes only — this object carries no exit action. The exit policy
    (Task 9) consumes ``accelerates``: on an ARMED position, ≥ 2 of 3
    active votes pulls the next ladder tranche forward. Votes never
    arm the ladder by themselves and never fire an exit alone.
    """

    effort_vs_result: bool = False
    top_holder_net_flow: bool = False
    holder_stall: bool = False

    @property
    def active_count(self) -> int:
        return sum((self.effort_vs_result, self.top_holder_net_flow, self.holder_stall))

    @property
    def accelerates(self) -> bool:
        return self.active_count >= 2


def distribution_votes(features: Mapping[str, FeatureValue]) -> DistributionVotes:
    """Derive the accelerate votes from a built feature vector.

    A missing feature is a neutral (inactive) vote, never an active
    one: absent evidence degrades the ensemble to the layers under
    it instead of fabricating a distribution signal.
    """
    evr = features.get("effort_vs_result_depth_normalized")
    flow = features.get("top_holder_net_flow")
    stall = features.get("holder_stall")
    return DistributionVotes(
        effort_vs_result=bool(
            evr is not None and not evr.missing and evr.value > DISTRIBUTION_EVR_VOTE_THRESHOLD
        ),
        top_holder_net_flow=bool(flow is not None and not flow.missing and flow.value < 0.0),
        holder_stall=bool(stall is not None and not stall.missing and stall.value >= 1.0),
    )


@require_decision_ts
def compute_solana_safety_features(
    session: Session, asset: models.Asset, decision_ts: datetime
) -> list[FeatureValue]:
    """Load only safety evidence known at the point-in-time decision."""
    decision_ts = ensure_utc(decision_ts)
    chain_slug = session.scalar(select(models.Chain.slug).where(models.Chain.id == asset.chain_id))
    names = (
        "solana_mint_authority_active",
        "solana_freeze_authority_active",
        "solana_supply",
        "solana_decimals",
        "solana_transfer_fee_enabled",
        "solana_permanent_delegate_enabled",
        "solana_non_transferable_enabled",
        "solana_default_account_frozen",
        "solana_lp_unlocked",
    )
    if chain_slug != "solana":
        return [FeatureValue(name, 0.0, False, source_refs={"applicable": False}) for name in names]

    rows = list(
        session.scalars(
            select(models.SolanaSafetySnapshot)
            .where(
                models.SolanaSafetySnapshot.asset_id == asset.id,
                models.SolanaSafetySnapshot.observed_at <= decision_ts,
            )
            .order_by(models.SolanaSafetySnapshot.observed_at.desc())
            .limit(1)
        )
    )
    check_rows_point_in_time(rows, decision_ts, feature_name="solana_safety")
    row = rows[0] if rows else None
    evidence = row.evidence if row and row.status == "ok" else {}
    refs: dict[str, object] = {
        "observed_at": row.observed_at.isoformat() if row else None,
        "status": row.status if row else "missing",
    }
    specs: tuple[tuple[str, str, bool], ...] = (
        ("solana_mint_authority_active", "mint_authority_active", True),
        ("solana_freeze_authority_active", "freeze_authority_active", True),
        ("solana_supply", "supply", False),
        ("solana_decimals", "decimals", False),
        ("solana_transfer_fee_enabled", "transfer_fee_enabled", True),
        ("solana_permanent_delegate_enabled", "permanent_delegate_enabled", True),
        ("solana_non_transferable_enabled", "non_transferable_enabled", True),
        ("solana_default_account_frozen", "default_account_frozen", True),
    )
    output: list[FeatureValue] = []
    for feature_name, key, is_boolean in specs:
        value = evidence.get(key)
        if is_boolean and isinstance(value, bool):
            output.append(FeatureValue(feature_name, float(value), False, 1, 1.0, refs))
        elif not is_boolean and isinstance(value, (int, float)):
            output.append(FeatureValue(feature_name, float(value), False, 1, 1.0, refs))
        else:
            output.append(FeatureValue(feature_name, 0.0, True, 0, 0.0, refs))

    lp_status = evidence.get("lp_status")
    lp_value = 1.0 if lp_status == "unlocked" else 0.0
    output.append(
        FeatureValue(
            "solana_lp_unlocked",
            lp_value,
            lp_status not in {"unlocked", "burned", "locked"},
            1 if lp_status in {"unlocked", "burned", "locked"} else 0,
            1.0 if lp_status in {"unlocked", "burned", "locked"} else 0.0,
            {**refs, "lp_status": lp_status or "unknown"},
        )
    )
    return output


@overload
def _safe_float(value: Any, default: None) -> float | None: ...


@overload
def _safe_float(value: Any, default: float = 0.0) -> float: ...


def _safe_float(value: Any, default: float | None = 0.0) -> float | None:
    try:
        if value is None:
            return default
        out = float(value)
        if math.isnan(out) or math.isinf(out):
            return default
        return out
    except (TypeError, ValueError):
        return default


def _pct_return(current: float | None, prior: float | None) -> float | None:
    if current is None or prior is None or prior <= 0:
        return None
    return (current / prior - 1.0) * 100.0


def _freshness(observed_at: datetime | None, decision_ts: datetime) -> float:
    if not observed_at:
        return 0.0
    age = max(0.0, (ensure_utc(decision_ts) - ensure_utc(observed_at)).total_seconds())
    return max(0.0, min(1.0, 1.0 - age / 86_400.0))


def _like_escape(value: str) -> str:
    """Escape LIKE metacharacters so a URL containing ``%`` or ``_`` cannot
    widen (or narrow) the ``LIKE '%...%'`` pattern."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _market_sort_key(row: Any) -> tuple:
    """Stable ordering for market rows across both read paths.

    Multiple pools/sources can share the same hourly ``ts``. Picking whichever
    row happened to come first made ``latest_market`` depend on SQL insertion
    order versus the lake's Parquet order. The key deliberately uses only
    fields present on both ORM and reconstructed rows.
    """
    return (
        ensure_utc(row.ts),
        int(row.source_id),
        _safe_float(row.price_usd, float("-inf")),
        _safe_float(row.volume_usd, float("-inf")),
        _safe_float(row.buys, -1.0),
        _safe_float(row.sells, -1.0),
        ensure_utc(row.observed_at),
    )


def _liquidity_sort_key(row: Any) -> tuple:
    return (
        ensure_utc(row.ts),
        int(row.source_id),
        _safe_float(row.reserve_usd, float("-inf")),
        ensure_utc(row.observed_at),
    )


def _latest_snapshot_before(rows: Sequence[Any], cutoff: datetime, key=_market_sort_key):
    candidates = [row for row in rows if ensure_utc(row.ts) <= ensure_utc(cutoff)]
    return max(candidates, key=key) if candidates else None


def _feature(
    name: str, value: float | None, source_count: int, freshness_score: float
) -> FeatureValue:
    if value is None:
        return FeatureValue(
            name=name,
            value=0.0,
            missing=True,
            source_count=source_count,
            freshness_score=freshness_score,
        )
    return FeatureValue(
        name=name,
        value=float(value),
        missing=False,
        source_count=source_count,
        freshness_score=freshness_score,
    )


def _load_source_names(session: Session) -> dict[int, str]:
    """Load the source id→name map in one query.

    The velocity features filter mentions by source name on every asset and
    the mapping is invariant within a scan, so the per-asset build path loads
    it lazily on first use and ``persist_for_assets`` loads it once and passes
    it down — turning O(assets) full-table scans of ``sources`` into one.
    """
    return {
        row.id: str(row.name)
        for row in session.execute(select(models.Source.id, models.Source.name)).all()
    }


def compute_market_block(
    *,
    asset: Any,
    pairs: Sequence[Any],
    market_rows: Sequence[Any],
    liquidity_rows: Sequence[Any],
    decision_ts: datetime,
) -> dict[str, FeatureValue]:
    """The market/liquidity feature block, shared by the SQL and lake read paths.

    Operates on duck-typed rows (``ts``, ``price_usd``, ``volume_usd``,
    ``buys``, ``sells``, ``observed_at``, ``source_id`` for market rows;
    ``ts``, ``reserve_usd``, ``observed_at`` for liquidity rows; pairs need
    ``created_at`` and ``created_at_source``; the asset needs ``first_seen_at``), so the SQL path
    passes ORM rows and the DuckDB lake path passes namespaces reconstructed
    from the Parquet lake. Both paths provably compute identical values.
    """
    decision_ts = ensure_utc(decision_ts)
    market_rows = sorted(
        [
            row
            for row in market_rows
            if ensure_utc(row.ts) <= decision_ts and ensure_utc(row.observed_at) <= decision_ts
        ],
        key=_market_sort_key,
    )
    liquidity_rows = sorted(
        [
            row
            for row in liquidity_rows
            if ensure_utc(row.ts) <= decision_ts and ensure_utc(row.observed_at) <= decision_ts
        ],
        key=_liquidity_sort_key,
    )
    known_pairs = [
        pair
        for pair in pairs
        if getattr(pair, "created_at", None) is not None
        and ensure_utc(pair.created_at) <= decision_ts
    ]
    latest_market = market_rows[-1] if market_rows else None
    latest_liquidity = liquidity_rows[-1] if liquidity_rows else None

    # Ticket 1 (M1) staleness guard: the market refresh revisits each known
    # pair at most once per 24h, so the latest snapshot at decision time can
    # be many hours old. Presenting it as current lets a token sit GREEN on
    # pre-collapse data; past the configured bound the block reads as
    # missing instead, routing the asset into the existing missing-data
    # machinery (unknown-liquidity points, defaulted inputs) in the risk
    # rules. Age is measured against decision time, so point-in-time
    # replays with then-fresh rows are unaffected.
    market_max_age = timedelta(seconds=get_settings().feature_market_max_age_seconds)
    market_stale = (
        latest_market is not None and decision_ts - ensure_utc(latest_market.ts) > market_max_age
    )
    liquidity_stale = (
        latest_liquidity is not None
        and decision_ts - ensure_utc(latest_liquidity.ts) > market_max_age
    )
    if market_stale or liquidity_stale:
        log.debug(
            "staleness guard: asset=%s market_stale=%s liquidity_stale=%s at %s",
            getattr(asset, "id", "?"),
            market_stale,
            liquidity_stale,
            decision_ts,
        )

    current_price = _safe_float(latest_market.price_usd, None) if latest_market else None
    m5 = _latest_snapshot_before(market_rows, decision_ts - timedelta(minutes=5))
    h1 = _latest_snapshot_before(market_rows, decision_ts - timedelta(hours=1))
    latest_volume = _safe_float(latest_market.volume_usd, None) if latest_market else None
    previous_volumes = [
        _safe_float(row.volume_usd, 0.0)
        for row in market_rows
        if row.volume_usd is not None
        and row.ts < (latest_market.ts if latest_market else decision_ts)
    ][-12:]
    volume_accel = None
    if latest_volume is not None and previous_volumes:
        baseline = max(1.0, median(previous_volumes))
        volume_accel = latest_volume / baseline

    latest_liq = _safe_float(latest_liquidity.reserve_usd, None) if latest_liquidity else None
    prev_liq_row = _latest_snapshot_before(
        liquidity_rows, decision_ts - timedelta(hours=1), key=_liquidity_sort_key
    )
    liquidity_change = _pct_return(
        latest_liq, _safe_float(prev_liq_row.reserve_usd, None) if prev_liq_row else None
    )

    buys = _safe_float(latest_market.buys, None) if latest_market else None
    sells = _safe_float(latest_market.sells, None) if latest_market else None
    buy_sell_ratio = (
        (buys + 1.0) / (sells + 1.0) if buys is not None and sells is not None else None
    )

    pair_age = None
    if known_pairs:
        pair_times = [
            pair.created_at_source
            for pair in known_pairs
            if pair.created_at_source and ensure_utc(pair.created_at_source) <= decision_ts
        ]
        if not pair_times and ensure_utc(asset.first_seen_at) <= decision_ts:
            pair_times = [asset.first_seen_at]
        first_pair_time = min(pair_times) if pair_times else None
        # Point-in-time guard: a pair created AFTER the decision time did not
        # exist yet at the decision — the age must read as missing, not clamp
        # to 0.0 (which would silently report "newborn" for a pair that was
        # not even deployed). The lake path reports missing in this case, so
        # this guard keeps the SQL and lake read paths in parity.
        if first_pair_time is not None and ensure_utc(first_pair_time) <= ensure_utc(decision_ts):
            pair_age = max(0.0, (decision_ts - ensure_utc(first_pair_time)).total_seconds() / 60.0)

    venue_agreement = _venue_agreement(market_rows, decision_ts)
    volatility = _volatility(market_rows)
    spread_estimate = None if latest_liq is None else min(100.0, 1000.0 / max(latest_liq, 1.0))

    source_count = len({row.source_id for row in [*market_rows, *liquidity_rows]})
    market_freshness = _freshness(
        max([row.observed_at for row in market_rows], default=None), decision_ts
    )
    liquidity_freshness = _freshness(
        max([row.observed_at for row in liquidity_rows], default=None), decision_ts
    )

    five_min_return = _pct_return(current_price, _safe_float(m5.price_usd, None) if m5 else None)
    one_hour_return = _pct_return(current_price, _safe_float(h1.price_usd, None) if h1 else None)

    # Ticket 1 step 3 (M4): drawdown from the trailing-24h peak, computed
    # from rows already loaded. The risk rules previously had no price-
    # trajectory input at all, so a pure price crater with intact reported
    # liquidity accrued zero risk points.
    window_start = decision_ts - timedelta(hours=24)
    window_prices = [
        price
        for row in market_rows
        if ensure_utc(row.ts) >= window_start
        for price in [_safe_float(row.price_usd, None)]
        if price is not None and price > 0
    ]
    drawdown_from_24h_peak: float | None = None
    if window_prices and current_price is not None and current_price > 0:
        peak = max(window_prices)
        if peak > 0:
            drawdown_from_24h_peak = max(0.0, (peak - current_price) / peak)

    if market_stale:
        # Every market-derived measurement describes the stale snapshot,
        # not the token at decision time. Pair age is exempt: it is a fact
        # about the pair's creation, not a market measurement.
        five_min_return = None
        one_hour_return = None
        volume_accel = None
        buy_sell_ratio = None
        buys = None
        volatility = None
        venue_agreement = None
        drawdown_from_24h_peak = None
    if liquidity_stale:
        latest_liq = None
        liquidity_change = None
        spread_estimate = None

    values = [
        _feature("five_min_return", five_min_return, source_count, market_freshness),
        _feature("one_hour_return", one_hour_return, source_count, market_freshness),
        _feature("volume_acceleration", volume_accel, source_count, market_freshness),
        _feature("liquidity_depth", latest_liq, source_count, liquidity_freshness),
        _feature("liquidity_change", liquidity_change, source_count, liquidity_freshness),
        _feature("buy_sell_ratio", buy_sell_ratio, source_count, market_freshness),
        _feature("unique_buyers_estimate", buys, source_count, market_freshness),
        _feature("pair_age_minutes", pair_age, source_count, market_freshness),
        _feature("spread_estimate", spread_estimate, source_count, liquidity_freshness),
        _feature("volatility", volatility, source_count, market_freshness),
        _feature("venue_agreement", venue_agreement, source_count, market_freshness),
        _feature("drawdown_from_24h_peak", drawdown_from_24h_peak, source_count, market_freshness),
    ]
    return {value.name: value for value in values}


def _venue_agreement(market_rows: Sequence[Any], decision_ts: datetime) -> float | None:
    latest_by_pair: dict[int, Any] = {}
    for row in market_rows:
        if ensure_utc(row.ts) <= ensure_utc(decision_ts) and row.price_usd is not None:
            current = latest_by_pair.get(row.pair_id)
            if current is None or _market_sort_key(row) > _market_sort_key(current):
                latest_by_pair[row.pair_id] = row
    prices = [_safe_float(row.price_usd, 0.0) for row in latest_by_pair.values() if row.price_usd]
    if len(prices) < 2:
        return 100.0 if len(prices) == 1 else None
    avg = float(np.mean(prices))
    if avg <= 0:
        return None
    dispersion = float(np.std(prices) / avg)
    return max(0.0, 100.0 * (1.0 - dispersion))


def _volatility(market_rows: Sequence[Any]) -> float | None:
    rows = [row for row in market_rows if row.price_usd and row.price_usd > 0][-24:]
    if len(rows) < 3:
        return None
    returns: list[float] = []
    for prev, current in zip(rows, rows[1:], strict=False):
        current_price = _safe_float(current.price_usd, None)
        previous_price = _safe_float(prev.price_usd, None)
        if current_price is None or previous_price is None or previous_price <= 0:
            continue
        returns.append(math.log(current_price / previous_price))
    if not returns:
        return None
    return float(np.std(returns) * 100.0)


def _load_pit_market_inputs(
    session: Session, asset_id: int, decision_ts: datetime
) -> tuple[list[models.Pair], list[models.MarketSnapshot], list[models.LiquiditySnapshot]]:
    """Load market evidence whose records and observations existed by decision time."""
    decision_ts = ensure_utc(decision_ts)
    pairs = list(
        session.scalars(
            select(models.Pair).where(
                models.Pair.base_asset_id == asset_id,
                models.Pair.created_at <= decision_ts,
            )
        )
    )
    pair_ids = [pair.id for pair in pairs]
    candidate_pool_ids = [pair.pool_id for pair in pairs if pair.pool_id is not None]
    pool_ids = (
        list(
            session.scalars(
                select(models.Pool.id).where(
                    models.Pool.id.in_(candidate_pool_ids),
                    models.Pool.created_at <= decision_ts,
                )
            )
        )
        if candidate_pool_ids
        else []
    )
    market_rows: list[models.MarketSnapshot] = []
    if pair_ids:
        market_rows = list(
            session.scalars(
                select(models.MarketSnapshot)
                .where(
                    models.MarketSnapshot.pair_id.in_(pair_ids),
                    models.MarketSnapshot.observed_at <= decision_ts,
                    models.MarketSnapshot.ts <= decision_ts,
                )
                .order_by(models.MarketSnapshot.ts)
            )
        )
    liquidity_rows: list[models.LiquiditySnapshot] = []
    if pool_ids:
        liquidity_rows = list(
            session.scalars(
                select(models.LiquiditySnapshot)
                .where(
                    models.LiquiditySnapshot.pool_id.in_(pool_ids),
                    models.LiquiditySnapshot.observed_at <= decision_ts,
                    models.LiquiditySnapshot.ts <= decision_ts,
                )
                .order_by(models.LiquiditySnapshot.ts)
            )
        )
    check_rows_point_in_time(market_rows, decision_ts, feature_name="market_block")
    check_rows_point_in_time(liquidity_rows, decision_ts, feature_name="market_block")
    return pairs, market_rows, liquidity_rows


class FeatureFactory:
    @require_decision_ts
    def build_for_asset(
        self,
        session: Session,
        asset: models.Asset,
        decision_ts: datetime,
        *,
        source_names: dict[int, str] | None = None,
    ) -> list[FeatureValue]:
        decision_ts = ensure_utc(decision_ts)
        pairs, market_rows, liquidity_rows = _load_pit_market_inputs(session, asset.id, decision_ts)
        market_block = compute_market_block(
            asset=asset,
            pairs=pairs,
            market_rows=market_rows,
            liquidity_rows=liquidity_rows,
            decision_ts=decision_ts,
        )

        holder_count, holder_growth, concentration = self._holder_features(
            session, asset.id, decision_ts
        )
        top_holder_net_flow = self._top_holder_net_flow(session, asset.id, decision_ts)
        holder_stall = self._holder_stall(session, asset.id, decision_ts)
        effort_vs_result = self._effort_vs_result(market_rows, liquidity_rows, decision_ts)
        net_inflow = self._net_inflow(liquidity_rows, decision_ts)
        buyer_acceleration = self._buyer_acceleration(market_rows, decision_ts)
        flags = self._contract_flag_count(session, asset.id, decision_ts)
        deployer_history = self._deployer_history(session, asset.id, decision_ts)
        mention_velocity, narrative_acceleration = self._attention_features(
            session, asset, decision_ts
        )
        ignition_signal, withdrawal_signal = self._ignition_features(session, asset.id, decision_ts)
        lp_removal_signal = self._lp_removal_signal(session, asset.id, decision_ts)
        recidivism = self._recidivism_feature(session, asset.id, decision_ts)
        prelaunch_priority = self._prelaunch_feature(session, asset, decision_ts)
        catalyst_proximity = self._catalyst_proximity(session, asset.id, decision_ts)
        cluster_growth, channel_diversity, prelaunch_velocity = self._narrative_metrics(
            session, asset, decision_ts
        )
        kol_velocity, star_velocity, download_velocity = self._velocity_features(
            session, asset, decision_ts, source_names=source_names
        )
        rpc_pool_health = self._rpc_pool_health(session, asset, decision_ts)
        collapse_probability, collapse_denomination = self._forecast_probability(
            session, asset.id, decision_ts
        )
        collapse_probability_24h = (
            collapse_probability if collapse_denomination == DENOMINATION_24H else None
        )
        collapse_probability_event = (
            collapse_probability if collapse_denomination == DENOMINATION_EVENT else None
        )
        # Event-form scoring inputs (design doc §3 delegation): published
        # only when the latest usable forecast is a v2 event row, so the
        # keys reach compute_scores exactly for the assets the event
        # forecaster has scored — and for no one else.
        event_p, event_peak_gain, event_hours_to_peak = self._forecast_event_inputs(
            session, asset.id, decision_ts
        )
        website_presence = self._url_evidenced_before(session, asset.website_url, decision_ts)
        github_presence = self._url_evidenced_before(session, asset.github_url, decision_ts)

        lifecycle_phase = self._lifecycle_phase(session, asset.id, decision_ts)

        values = list(market_block.values()) + [
            _feature(
                "net_inflow_ratio",
                net_inflow,
                1 if net_inflow is not None else 0,
                1.0 if net_inflow is not None else 0.0,
            ),
            _feature(
                "unique_buyers_acceleration",
                buyer_acceleration,
                1 if buyer_acceleration is not None else 0,
                1.0 if buyer_acceleration is not None else 0.0,
            ),
            _feature(
                "holder_count",
                holder_count,
                1 if holder_count is not None else 0,
                1.0 if holder_count is not None else 0.0,
            ),
            _feature(
                "holder_growth",
                holder_growth,
                1 if holder_growth is not None else 0,
                1.0 if holder_growth is not None else 0.0,
            ),
            _feature(
                "top_holder_concentration",
                concentration,
                1 if concentration is not None else 0,
                1.0 if concentration is not None else 0.0,
            ),
            _feature(
                "effort_vs_result_depth_normalized",
                effort_vs_result,
                1 if effort_vs_result is not None else 0,
                1.0 if effort_vs_result is not None else 0.0,
            ),
            _feature(
                "top_holder_net_flow",
                top_holder_net_flow,
                1 if top_holder_net_flow is not None else 0,
                1.0 if top_holder_net_flow is not None else 0.0,
            ),
            _feature(
                "holder_stall",
                holder_stall,
                1 if holder_stall is not None else 0,
                1.0 if holder_stall is not None else 0.0,
            ),
            _feature(
                "mention_velocity",
                mention_velocity,
                1 if mention_velocity is not None else 0,
                0.8 if mention_velocity is not None else 0.0,
            ),
            _feature(
                "website_presence",
                website_presence,
                1 if website_presence is not None else 0,
                1.0 if website_presence is not None else 0.0,
            ),
            _feature(
                "github_presence_public",
                github_presence,
                1 if github_presence is not None else 0,
                1.0 if github_presence is not None else 0.0,
            ),
            _feature(
                "suspicious_contract_flags",
                flags,
                1 if flags is not None else 0,
                1.0 if flags is not None else 0.0,
            ),
            _feature(
                "deployer_history_available",
                deployer_history,
                1 if deployer_history is not None else 0,
                1.0 if deployer_history is not None else 0.0,
            ),
            _feature(
                "narrative_acceleration",
                narrative_acceleration,
                1 if narrative_acceleration is not None else 0,
                0.8 if narrative_acceleration is not None else 0.0,
            ),
            _feature("ignition_signal", ignition_signal, 1, 1.0),
            _feature("liquidity_withdrawal_signal", withdrawal_signal, 1, 1.0),
            _feature("lp_removal_signal", lp_removal_signal, 1, 1.0),
            _feature(
                "recidivism_score",
                recidivism,
                1 if recidivism is not None else 0,
                1.0 if recidivism is not None else 0.0,
            ),
            _feature("prelaunch_priority", prelaunch_priority, 1, 1.0),
            _feature(
                "catalyst_proximity_hours",
                catalyst_proximity,
                1 if catalyst_proximity is not None else 0,
                1.0 if catalyst_proximity is not None else 0.0,
            ),
            _feature(
                "narrative_cluster_growth_7d",
                cluster_growth,
                1 if cluster_growth is not None else 0,
                1.0 if cluster_growth is not None else 0.0,
            ),
            _feature("shill_channel_diversity", channel_diversity, 1, 1.0),
            _feature("prelaunch_narrative_velocity", prelaunch_velocity, 1, 1.0),
            _feature(
                "kol_velocity",
                kol_velocity,
                1 if kol_velocity is not None else 0,
                0.8 if kol_velocity is not None else 0.0,
            ),
            _feature(
                "github_star_velocity",
                star_velocity,
                1 if star_velocity is not None else 0,
                0.7 if star_velocity is not None else 0.0,
            ),
            _feature(
                "hf_download_velocity",
                download_velocity,
                1 if download_velocity is not None else 0,
                0.7 if download_velocity is not None else 0.0,
            ),
            _feature("rpc_pool_health", rpc_pool_health, 1, 1.0),
            _feature(
                "collapse_probability_24h",
                collapse_probability_24h,
                1 if collapse_probability_24h is not None else 0,
                1.0 if collapse_probability_24h is not None else 0.0,
            ),
            _feature(
                "collapse_probability_event",
                collapse_probability_event,
                1 if collapse_probability_event is not None else 0,
                1.0 if collapse_probability_event is not None else 0.0,
            ),
            _feature(
                "p_event",
                event_p,
                1 if event_p is not None else 0,
                1.0 if event_p is not None else 0.0,
            ),
            _feature(
                "expected_peak_gain_pct",
                event_peak_gain,
                1 if event_peak_gain is not None else 0,
                1.0 if event_peak_gain is not None else 0.0,
            ),
            _feature(
                "expected_hours_to_peak",
                event_hours_to_peak,
                1 if event_hours_to_peak is not None else 0,
                1.0 if event_hours_to_peak is not None else 0.0,
            ),
            _feature(
                "lifecycle_phase",
                lifecycle_phase,
                1 if lifecycle_phase is not None else 0,
                1.0 if lifecycle_phase is not None else 0.0,
            ),
        ]
        values.extend(compute_solana_safety_features(session, asset, decision_ts))
        assert {value.name for value in values} == set(FEATURE_NAMES)
        return values

    @require_decision_ts
    def persist_for_assets(
        self, session: Session, *, decision_ts: datetime, asset_ids: list[int] | None = None
    ) -> dict[int, dict[str, FeatureValue]]:
        stmt = select(models.Asset)
        if asset_ids is not None:
            stmt = stmt.where(models.Asset.id.in_(asset_ids))
        assets = session.scalars(stmt).all()
        output: dict[int, dict[str, FeatureValue]] = {}
        # The source id→name map is invariant within a scan: load it once and
        # share it across every per-asset build instead of reloading the whole
        # ``sources`` table inside each asset's velocity features.
        source_names = _load_source_names(session) if assets else {}
        # Freeze the decision time for the whole scan: every per-asset build
        # inside this scope must carry exactly this value (plan #8).
        total_assets = len(assets)
        loop_started = time.monotonic()
        with frozen_decision_ts(decision_ts):
            for index, asset in enumerate(assets, start=1):
                asset_started = time.monotonic()
                if index == 1 or index % _FEATURE_PROGRESS_EVERY == 0 or index == total_assets:
                    log.info(
                        "feature_build_progress",
                        phase="asset_start",
                        asset_id=asset.id,
                        processed=index - 1,
                        total=total_assets,
                        elapsed_sec=round(asset_started - loop_started, 3),
                        decision_ts=decision_ts.isoformat(),
                    )
                values = self.build_for_asset(
                    session, asset, decision_ts, source_names=source_names
                )
                output[asset.id] = {value.name: value for value in values}
                upsert_features(
                    session,
                    asset_id=asset.id,
                    decision_ts=decision_ts,
                    values=values,
                )
                # Per-asset commit: building features for the whole universe in a
                # single transaction held SQLite's write lock for the entire pass
                # and starved the engine's write queue.
                session.commit()
                asset_elapsed = time.monotonic() - asset_started
                if asset_elapsed >= _FEATURE_SLOW_ASSET_SECONDS:
                    log.warning(
                        "feature_build_slow_asset",
                        asset_id=asset.id,
                        elapsed_sec=round(asset_elapsed, 3),
                        processed=index,
                        total=total_assets,
                        decision_ts=decision_ts.isoformat(),
                    )
                if index % _FEATURE_PROGRESS_EVERY == 0 or index == total_assets:
                    elapsed = time.monotonic() - loop_started
                    log.info(
                        "feature_build_progress",
                        phase="asset_complete",
                        asset_id=asset.id,
                        processed=index,
                        total=total_assets,
                        elapsed_sec=round(elapsed, 3),
                        rate_per_sec=round(index / elapsed, 2) if elapsed > 0 else 0.0,
                        last_asset_sec=round(asset_elapsed, 3),
                        decision_ts=decision_ts.isoformat(),
                    )
        return output

    def _net_inflow(self, liquidity_rows: Sequence[Any], decision_ts: datetime) -> float | None:
        """Net-inflow ratio: reserve growth over the configured lookback.

        ``net_inflow_ratio = (reserve_now - reserve_prev) / reserve_prev``
        where ``reserve_now`` is the latest print at or before
        ``decision_ts`` and ``reserve_prev`` the latest print at or before
        ``decision_ts - feature_net_inflow_lookback_hours``. The rows arrive
        point-in-time gated (``ts`` and ``observed_at`` <= decision) from
        ``_load_pit_market_inputs``. ``reserve_quote`` is the primary
        series — on AMM pools its growth is the bonding-curve/pool-reserve
        trajectory itself; where a pool's prints carry no quote reserves
        the feature falls back to the ``reserve_usd`` series. Returns
        ``None`` (missing) when neither series offers a current and a
        prior print, or the prior reserve is non-positive.
        """
        lookback = timedelta(hours=get_settings().feature_net_inflow_lookback_hours)
        rows = sorted(liquidity_rows, key=_liquidity_sort_key)
        for attr in ("reserve_quote", "reserve_usd"):
            series = [
                (ensure_utc(row.ts), value)
                for row in rows
                if (value := _safe_float(getattr(row, attr, None), None)) is not None
            ]
            if not series:
                continue
            now_value = series[-1][1]
            prior = [value for ts, value in series if ts <= decision_ts - lookback]
            if not prior:
                continue
            prior_value = prior[-1]
            if prior_value <= 0:
                continue
            return (now_value - prior_value) / prior_value
        return None

    def _buyer_acceleration(
        self, market_rows: Sequence[Any], decision_ts: datetime
    ) -> float | None:
        """Unique-buyer acceleration: second difference of the buyer estimate.

        With buyer estimates ``b(t-2), b(t-1), b(t)`` at the three most
        recent snapshot times at or before ``decision_ts`` (the rows
        arrive point-in-time gated from ``_load_pit_market_inputs`` — the
        same walk ``unique_buyers_estimate`` is derived from),

        ``acceleration = ((b(t) - b(t-1)) - (b(t-1) - b(t-2))) / spacing``

        where ``spacing`` is the mean grid spacing in hours, so the value
        reads in buyers/hour: positive when buyer growth is speeding up,
        zero under steady linear growth. Returns ``None`` (missing) with
        fewer than three buyer prints — a level and a single difference
        cannot show curvature, and a fabricated 0 would read as "growth
        stalled", the exact fake negative the evidence rules exist to
        prevent. Multiple sources can share a snapshot ``ts``; the print
        that wins is the last under ``_market_sort_key``, mirroring how
        ``compute_market_block`` picks ``latest_market``.
        """
        points: dict[datetime, float] = {}
        for row in sorted(market_rows, key=_market_sort_key):
            buyers = _safe_float(row.buys, None)
            if buyers is not None:
                points[ensure_utc(row.ts)] = buyers
        series = sorted(points.items())
        if len(series) < 3:
            return None
        (t0, b0), (t1, b1), (t2, b2) = series[-3:]
        spacing_hours = (t2 - t0).total_seconds() / 3600.0 / 2.0
        if spacing_hours <= 0:
            return None
        return ((b2 - b1) - (b1 - b0)) / spacing_hours

    def _holder_features(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> tuple[float | None, float | None, float | None]:
        # Holder rows intentionally contain only the ranked top holders. The
        # EVM/GoPlus path also records the exact total in holder_metrics, so use
        # that count when present while still deriving concentration from the
        # top-10 rows themselves.
        metric = session.scalar(
            select(models.HolderMetric)
            .where(
                models.HolderMetric.asset_id == asset_id,
                models.HolderMetric.ts <= decision_ts,
            )
            .order_by(models.HolderMetric.ts.desc())
            .limit(1)
        )
        latest_ts = session.scalar(
            select(func.max(models.Holder.ts)).where(
                models.Holder.asset_id == asset_id,
                models.Holder.observed_at <= decision_ts,
                models.Holder.ts <= decision_ts,
            )
        )
        holders = (
            session.scalars(
                select(models.Holder).where(
                    models.Holder.asset_id == asset_id, models.Holder.ts == latest_ts
                )
            ).all()
            if latest_ts
            else []
        )
        if metric is not None and metric.holder_count is not None:
            holder_count = float(metric.holder_count)
        elif holders:
            holder_count = float(len(holders))
        else:
            return None, None, None
        top_concentration = (
            sum(sorted([_safe_float(row.pct_supply, 0.0) for row in holders], reverse=True)[:10])
            if holders
            else (
                _safe_float(metric.top10_pct, 0.0)
                if metric is not None and metric.top10_pct is not None
                else None
            )
        )
        growth = (
            _safe_float(metric.holder_growth_per_hour)
            if metric is not None and metric.holder_growth_per_hour is not None
            else None
        )
        if growth is None:
            # Older/manual metric rows may not carry growth. Derive the hourly
            # rate from exact metric counts when possible, then fall back to the
            # legacy top-holder rows.
            prior_cutoff = decision_ts - timedelta(hours=1)
            if metric is not None:
                # Growth is anchored to the exact latest observation, not the
                # decision hour, so non-aligned snapshots use their real delta.
                prior_cutoff = ensure_utc(metric.ts) - timedelta(hours=1)
            prior_metric_query = select(models.HolderMetric).where(
                models.HolderMetric.asset_id == asset_id,
                models.HolderMetric.ts <= prior_cutoff,
            )
            if metric is not None:
                # The latest observation is not its own prior observation.
                prior_metric_query = prior_metric_query.where(models.HolderMetric.ts < metric.ts)
            prior_metric = session.scalar(
                prior_metric_query.order_by(models.HolderMetric.ts.desc()).limit(1)
            )
            if (
                metric is not None
                and metric.holder_count is not None
                and prior_metric is not None
                and prior_metric.holder_count is not None
            ):
                hours = (
                    ensure_utc(metric.ts) - ensure_utc(prior_metric.ts)
                ).total_seconds() / 3600.0
                if hours > 0:
                    growth = (holder_count - float(prior_metric.holder_count)) / hours
            else:
                holder_prior_cutoff = (
                    ensure_utc(latest_ts) - timedelta(hours=1)
                    if latest_ts is not None
                    else decision_ts - timedelta(hours=1)
                )
                prior_ts_query = select(func.max(models.Holder.ts)).where(
                    models.Holder.asset_id == asset_id,
                    models.Holder.ts <= holder_prior_cutoff,
                    models.Holder.observed_at <= decision_ts,
                )
                if latest_ts is not None:
                    prior_ts_query = prior_ts_query.where(models.Holder.ts < latest_ts)
                prior_ts = session.scalar(prior_ts_query)
                if prior_ts is not None and latest_ts is not None:
                    prior_count = session.scalar(
                        select(func.count())
                        .select_from(models.Holder)
                        .where(models.Holder.asset_id == asset_id, models.Holder.ts == prior_ts)
                    )
                    hours = (ensure_utc(latest_ts) - ensure_utc(prior_ts)).total_seconds() / 3600.0
                    if hours > 0:
                        growth = (holder_count - float(prior_count or 0)) / hours
        return holder_count, growth, top_concentration

    def _holder_snapshot_pair(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> tuple[dict[str, float], dict[str, float]] | None:
        """Latest and immediately preceding holder snapshots, point-in-time.

        Returns ``(latest_by_wallet, prior_by_wallet)`` balance maps for
        the two most recent distinct snapshot ``ts`` at or before the
        decision, or ``None`` when fewer than two snapshots exist.
        Both the snapshot time and the observation time are gated at
        the decision (the ``_holder_features`` discipline), so a
        restated row observed after the decision cannot enter. Rows
        are applied in ``(ts, observed_at, id)`` order, so where
        several sources report the same wallet at the same ``ts`` the
        freshest observation wins — mirroring ``insert_holder_once``'s
        max-``observed_at`` update semantics.
        """
        rows = session.scalars(
            select(models.Holder)
            .where(
                models.Holder.asset_id == asset_id,
                models.Holder.ts <= decision_ts,
                models.Holder.observed_at <= decision_ts,
            )
            .order_by(models.Holder.ts, models.Holder.observed_at, models.Holder.id)
        ).all()
        by_ts: dict[datetime, dict[str, float]] = {}
        for row in rows:
            by_ts.setdefault(ensure_utc(row.ts), {})[row.wallet_address] = _safe_float(
                row.balance, 0.0
            )
        if len(by_ts) < 2:
            return None
        ordered = sorted(by_ts)
        return by_ts[ordered[-1]], by_ts[ordered[-2]]

    def _holder_balance_deltas(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> dict[str, float] | None:
        """Per-wallet Δbalance between consecutive snapshots ≤ decision.

        Task 16 Step 1 verified Branch A (reports/
        holder-delta-verification-20261128.md): balances are stored
        per (asset, wallet, ts) by both holder ingest paths, so the
        delta is the difference of consecutive per-wallet balances —
        derived here, never a stored column. A wallet present in only
        one of the two snapshots has no difference: entering or
        leaving the ranked list is not a measured flow.
        """
        pair = self._holder_snapshot_pair(session, asset_id, decision_ts)
        if pair is None:
            return None
        latest, prior = pair
        return {
            wallet: balance - prior[wallet] for wallet, balance in latest.items() if wallet in prior
        }

    def _top_holder_net_flow(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> float | None:
        """Sum of Δbalance over the top-10 holders at decision time.

        Negative = the largest holders are distributing. Only top-10
        wallets with a prior-snapshot row can be differenced; when
        fewer than half of the top 10 are covered, the partial sum
        would misread as a flow, so the feature is missing instead.
        """
        pair = self._holder_snapshot_pair(session, asset_id, decision_ts)
        if pair is None:
            return None
        latest, prior = pair
        if not latest:
            return None
        top10 = sorted(latest, key=lambda wallet: latest[wallet], reverse=True)[:10]
        covered = [wallet for wallet in top10 if wallet in prior]
        if len(covered) < _TOP_HOLDER_FLOW_MIN_COVERAGE:
            return None
        return float(sum(latest[wallet] - prior[wallet] for wallet in covered))

    def _holder_stall(self, session: Session, asset_id: int, decision_ts: datetime) -> float | None:
        """1.0 when holder count stalls while concentration rises.

        Reads the two most recent ``holder_metrics`` rows at or before
        the decision. The growth rate prefers the latest row's stored
        ``holder_growth_per_hour`` (anchored ≥ 1h back by
        ``record_holder_metrics``) and otherwise derives it from the
        two rows' counts. Missing when either row lacks a count or a
        concentration — an unobserved stall is not a stall.
        """
        metrics = session.scalars(
            select(models.HolderMetric)
            .where(
                models.HolderMetric.asset_id == asset_id,
                models.HolderMetric.ts <= decision_ts,
            )
            .order_by(models.HolderMetric.ts.desc())
            .limit(2)
        ).all()
        if len(metrics) < 2:
            return None
        latest, prior = metrics[0], metrics[1]
        if latest.holder_count is None or prior.holder_count is None:
            return None
        latest_top10 = _safe_float(latest.top10_pct, None)
        prior_top10 = _safe_float(prior.top10_pct, None)
        if latest_top10 is None or prior_top10 is None:
            return None
        growth = _safe_float(latest.holder_growth_per_hour, None)
        if growth is None:
            hours = (ensure_utc(latest.ts) - ensure_utc(prior.ts)).total_seconds() / 3600.0
            if hours <= 0:
                return None
            growth = (float(latest.holder_count) - float(prior.holder_count)) / hours
        stalled = growth <= _HOLDER_STALL_MAX_GROWTH_PER_HOUR and latest_top10 > prior_top10
        return 1.0 if stalled else 0.0

    def _effort_vs_result(
        self,
        market_rows: Sequence[Any],
        liquidity_rows: Sequence[Any],
        decision_ts: datetime,
    ) -> float | None:
        """Depth-normalized effort-vs-result over the recent prints.

        The last ``_EFFORT_RESULT_WINDOW`` usable market prints
        (point-in-time — the loader already gated ``ts`` and
        ``observed_at`` at the decision) split into earlier and
        recent halves. Effort is traded volume; result is the price
        response per unit of quote depth, ``|Δprice| / mean_depth``
        over the half, with depth from the liquidity prints inside
        the half's span (falling back to the latest depth at or
        before the decision).

        ``evr = (V_recent / V_earlier) * (R_earlier / R_recent)``

        1.0 is neutral; the value rises exactly on the distribution
        pattern — volume climbing while each unit of depth buys less
        price movement. Capped at ``_EFFORT_RESULT_CAP`` so a pinned
        price cannot produce an unbounded reading. Missing with too
        few prints, a volume-less half, no positive depth, or no
        price response in either half (nothing was ever bought, so
        there is no result to compare).
        """
        prints = [
            row
            for row in sorted(market_rows, key=_market_sort_key)
            if _safe_float(row.price_usd, None) is not None
            and _safe_float(row.price_usd, 0.0) > 0
            and _safe_float(row.volume_usd, None) is not None
        ][-_EFFORT_RESULT_WINDOW:]
        if len(prints) < 4:
            return None
        mid = len(prints) // 2
        halves = (prints[:mid], prints[mid:])

        depths = sorted(
            (
                row
                for row in liquidity_rows
                if _safe_float(row.reserve_usd, None) is not None
                and _safe_float(row.reserve_usd, 0.0) > 0
            ),
            key=_liquidity_sort_key,
        )
        latest_depth = _safe_float(depths[-1].reserve_usd, None) if depths else None
        if latest_depth is None:
            return None

        def _half_depth(half: Sequence[Any]) -> float:
            start, end = ensure_utc(half[0].ts), ensure_utc(half[-1].ts)
            inside = [
                _safe_float(row.reserve_usd, 0.0)
                for row in depths
                if start <= ensure_utc(row.ts) <= end
            ]
            return float(np.mean(inside)) if inside else latest_depth

        volumes: list[float] = []
        responses: list[float] = []
        for half in halves:
            volume = float(sum(_safe_float(row.volume_usd, 0.0) for row in half))
            if volume <= 0:
                return None
            price_move = abs(
                _safe_float(half[-1].price_usd, 0.0) - _safe_float(half[0].price_usd, 0.0)
            )
            depth = _half_depth(half)
            if depth <= 0:
                return None
            volumes.append(volume)
            responses.append(price_move / depth)
        if responses[0] <= 0 and responses[1] <= 0:
            return None
        if responses[1] <= 0:
            return _EFFORT_RESULT_CAP
        evr = (volumes[1] / volumes[0]) * (responses[0] / responses[1])
        return min(evr, _EFFORT_RESULT_CAP)

    def _contract_flag_count(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> float | None:
        contract_ids = session.scalars(
            select(models.Contract.id).where(
                models.Contract.asset_id == asset_id,
                models.Contract.created_at <= decision_ts,
                models.Contract.observed_at <= decision_ts,
            )
        ).all()
        if not contract_ids:
            return None
        return float(
            session.scalar(
                select(func.count())
                .select_from(models.ContractFlag)
                .where(
                    models.ContractFlag.contract_id.in_(contract_ids),
                    models.ContractFlag.observed_at <= decision_ts,
                    models.ContractFlag.ts <= decision_ts,
                    models.ContractFlag.severity.in_(["warning", "high", "critical", "black"]),
                )
            )
            or 0
        )

    def _deployer_history(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> float | None:
        """Count contracts with a known deployer observed at or before decision time.

        Both the row's creation and observation must be no later than the
        decision, so a later-discovered contract cannot enter a replay.
        """
        contracts = session.scalars(
            select(models.Contract).where(
                models.Contract.asset_id == asset_id,
                models.Contract.created_at <= decision_ts,
                models.Contract.observed_at <= decision_ts,
            )
        ).all()
        if not contracts:
            return None
        return float(sum(contract.deployer_wallet is not None for contract in contracts))

    def _url_evidenced_before(
        self, session: Session, url: str | None, decision_ts: datetime
    ) -> float | None:
        """Point-in-time website/github presence: 1.0 only when crawler evidence
        referencing the URL was observed at or before the decision time.

        The asset row's ``website_url``/``github_url`` reflect *current* state
        — a URL discovered by a Night Crawler last week would wrongly count
        for a decision a month ago.  Evidence-gating on ``observed_at <=
        decision_ts`` keeps the feature honest for historical snapshots.

        Returns ``None`` — read as "unknown" (missing) downstream — when a URL
        exists on the asset row but no evidence of it was observed at or before
        the decision time.  This is the point-in-time-correct answer for a
        decision that predates the URL's discovery: we cannot say the website
        was absent (it may simply not have been crawled yet), so a confident
        0.0 would be a silent zero, and a 1.0 would leak the live value.
        Only a URL that is absent from the asset row entirely (``url is
        None``) reads as a confident 0.0.

        Evidence sources: a ``SocialMention.raw_ref`` that contains the URL,
        or a ``RawEvidenceItem.payload`` whose JSON text mentions it (crawlers
        store the repo/website URLs inside the payload — the ``url_hash``
        column is a digest of the URL, not the URL itself, so it cannot be
        searched with LIKE).  LIKE metacharacters in the URL are escaped so a
        ``%`` or ``_`` in a link cannot widen the match.
        """
        if not url:
            return 0.0
        needle = _like_escape(url.lower())
        mention = session.scalar(
            select(func.count())
            .select_from(models.SocialMention)
            .where(
                models.SocialMention.observed_at <= decision_ts,
                models.SocialMention.raw_ref.is_not(None),
                func.lower(models.SocialMention.raw_ref).like(f"%{needle}%", escape="\\"),
            )
        )
        if mention:
            return 1.0
        evidence = session.scalar(
            select(func.count())
            .select_from(models.RawEvidenceItem)
            .where(
                models.RawEvidenceItem.observed_at <= decision_ts,
                models.RawEvidenceItem.payload.is_not(None),
                func.lower(func.cast(models.RawEvidenceItem.payload, Text)).like(
                    f"%{needle}%", escape="\\"
                ),
            )
        )
        if evidence:
            return 1.0
        return None

    def _ignition_features(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> tuple[float, float]:
        window_start = decision_ts - timedelta(hours=24)
        ignition_count = (
            session.scalar(
                select(func.count())
                .select_from(models.IgnitionEvent)
                .where(
                    models.IgnitionEvent.asset_id == asset_id,
                    models.IgnitionEvent.event_type.in_(
                        [
                            IgnitionEventType.FIRST_LIQUIDITY_INJECTION.value,
                            IgnitionEventType.SNIPER_BURST.value,
                        ]
                    ),
                    models.IgnitionEvent.ts >= window_start,
                    models.IgnitionEvent.ts <= decision_ts,
                    models.IgnitionEvent.observed_at <= decision_ts,
                )
            )
            or 0
        )
        withdrawal_count = (
            session.scalar(
                select(func.count())
                .select_from(models.IgnitionEvent)
                .where(
                    models.IgnitionEvent.asset_id == asset_id,
                    models.IgnitionEvent.event_type == IgnitionEventType.LIQUIDITY_WITHDRAWAL.value,
                    models.IgnitionEvent.ts >= window_start,
                    models.IgnitionEvent.ts <= decision_ts,
                    models.IgnitionEvent.observed_at <= decision_ts,
                )
            )
            or 0
        )
        return (1.0 if ignition_count else 0.0), float(withdrawal_count)

    def _lp_removal_signal(self, session: Session, asset_id: int, decision_ts: datetime) -> float:
        """Count fresh on-chain LP burns/withdrawals before this decision."""
        count = session.scalar(
            select(func.count())
            .select_from(models.LiquidityRemovalEvent)
            .where(
                models.LiquidityRemovalEvent.asset_id == asset_id,
                models.LiquidityRemovalEvent.ts >= decision_ts - timedelta(hours=24),
                models.LiquidityRemovalEvent.ts <= decision_ts,
                models.LiquidityRemovalEvent.observed_at <= decision_ts,
            )
        )
        return float(count or 0)

    def _prelaunch_feature(
        self, session: Session, asset: models.Asset, decision_ts: datetime
    ) -> float:
        row = session.scalar(
            select(models.PrelaunchCandidate)
            .where(
                models.PrelaunchCandidate.asset_id == asset.id,
                models.PrelaunchCandidate.decision_ts <= decision_ts,
                models.PrelaunchCandidate.decision_ts >= decision_ts - timedelta(days=7),
            )
            .order_by(models.PrelaunchCandidate.decision_ts.desc())
            .limit(1)
        )
        return float(row.priority_score) if row else 0.0

    def _catalyst_proximity(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> float | None:
        nearest = session.scalar(
            select(func.min(models.Catalyst.scheduled_at)).where(
                models.Catalyst.asset_id == asset_id,
                models.Catalyst.scheduled_at >= decision_ts,
                models.Catalyst.observed_at <= decision_ts,
            )
        )
        if nearest is None:
            return None
        return min(168.0, max(0.0, (nearest - decision_ts).total_seconds() / 3600.0))

    def _narrative_metrics(
        self, session: Session, asset: models.Asset, decision_ts: datetime
    ) -> tuple[float | None, float, float]:
        symbol_filter = (models.SocialMention.asset_id == asset.id) | (
            models.SocialMention.topic.ilike(f"%{asset.symbol}%")
        )
        recent = session.scalars(
            select(models.SocialMention).where(
                symbol_filter,
                models.SocialMention.observed_at <= decision_ts,
                models.SocialMention.ts > decision_ts - timedelta(hours=24),
            )
        ).all()
        channel_diversity = float(len({mention.source_id for mention in recent}))

        cluster_keys = {
            (mention.metrics_json or {}).get("cluster_key")
            for mention in recent
            if (mention.metrics_json or {}).get("cluster_key")
        }
        growth: float | None = None
        if cluster_keys:
            window_rows = session.scalars(
                select(models.SocialMention).where(
                    symbol_filter,
                    models.SocialMention.observed_at <= decision_ts,
                    models.SocialMention.ts > decision_ts - timedelta(days=14),
                )
            ).all()
            seven_days_ago = decision_ts - timedelta(days=7)
            for key in cluster_keys:
                current = sum(
                    1
                    for mention in window_rows
                    if ensure_utc(mention.ts) > seven_days_ago
                    and (mention.metrics_json or {}).get("cluster_key") == key
                )
                prior = sum(
                    1
                    for mention in window_rows
                    if ensure_utc(mention.ts) <= seven_days_ago
                    and (mention.metrics_json or {}).get("cluster_key") == key
                )
                ratio = current / max(1, prior)
                if growth is None or ratio > growth:
                    growth = float(ratio)

        prelaunch_velocity = 0.0
        first_pool = session.scalar(
            select(func.min(models.Pool.created_at_source))
            .join(models.Pair, models.Pair.pool_id == models.Pool.id)
            .where(models.Pair.base_asset_id == asset.id)
        )
        cutoff = first_pool or decision_ts
        if first_pool is not None:
            prelaunch_velocity = float(
                session.scalar(
                    select(func.count())
                    .select_from(models.SocialMention)
                    .where(
                        symbol_filter,
                        models.SocialMention.observed_at <= decision_ts,
                        models.SocialMention.ts < cutoff,
                    )
                )
                or 0
            )
        return growth, channel_diversity, prelaunch_velocity

    def _velocity_features(
        self,
        session: Session,
        asset: models.Asset,
        decision_ts: datetime,
        *,
        source_names: dict[int, str] | None = None,
    ) -> tuple[float | None, float | None, float | None]:
        """Blueprint §6 dev-activity proxies from persisted crawler metrics.

        - ``kol_velocity``: distinct KOL identities (YouTube channel ids +
          Telegram channel handles) mentioning the symbol in the last 24h.
        - ``github_star_velocity``: per-repo stars delta over the trailing
          14d window scaled to stars/day (cumulative stars, so delta == rate),
          max across repos the symbol is mentioned with.
        - ``hf_download_velocity``: same for HuggingFace download counts.

        Star/download history comes from ``RawEvidenceItem`` payloads (each
        crawl is a fresh observation), while ``SocialMention`` rows decide which
        repo URLs are relevant to this asset and which channels are KOLs.
        """
        symbol_filter = (models.SocialMention.asset_id == asset.id) | (
            models.SocialMention.topic.ilike(f"%{asset.symbol}%")
        )
        mentions = session.scalars(
            select(models.SocialMention).where(
                symbol_filter,
                models.SocialMention.observed_at <= decision_ts,
                models.SocialMention.ts > decision_ts - timedelta(days=14),
            )
        ).all()
        if source_names is None:
            source_names = _load_source_names(session)
        source_ids_by_name = {name: source_id for source_id, name in source_names.items()}

        # --- kol_velocity: distinct KOL channels in the trailing 24h ----------
        kol_keys: set[str] = set()
        for mention in mentions:
            if ensure_utc(mention.ts) <= decision_ts - timedelta(hours=24):
                continue
            metrics = mention.metrics_json or {}
            name = source_names.get(mention.source_id)
            key: object = None
            if name == "youtube_rss":
                key = metrics.get("channel_id")
            elif name == "telegram":
                key = metrics.get("channel")
            if key:
                kol_keys.add(str(key))
        kol_velocity = float(len(kol_keys)) if kol_keys else None

        # --- star / download velocity: cumulative-metric delta per repo -------
        def _cumulative_rate(source_name: str, metric_key: str) -> float | None:
            source_id = source_ids_by_name.get(source_name)
            if source_id is None:
                return None
            relevant_urls = {
                str(mention.raw_ref)
                for mention in mentions
                if source_names.get(mention.source_id) == source_name and mention.raw_ref
            }
            if not relevant_urls:
                return None
            evidence = session.scalars(
                select(models.RawEvidenceItem).where(
                    models.RawEvidenceItem.source_id == source_id,
                    models.RawEvidenceItem.observed_at <= decision_ts,
                    models.RawEvidenceItem.observed_at > decision_ts - timedelta(days=14),
                )
            ).all()
            observations: dict[str, list[tuple[datetime, float]]] = {}
            for item in evidence:
                payload = item.payload
                entries = payload.get("items") if isinstance(payload, dict) else None
                if not isinstance(entries, list):
                    continue
                observed = ensure_utc(item.observed_at)
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    url = str(entry.get("url") or "")
                    if url not in relevant_urls:
                        continue
                    metrics = entry.get("metrics")
                    value = metrics.get(metric_key) if isinstance(metrics, dict) else None
                    if not isinstance(value, int | float):
                        continue
                    numeric = float(value)
                    observations.setdefault(url, []).append((observed, numeric))
            best: float | None = None
            for series in observations.values():
                series.sort(key=lambda pair: pair[0])
                if len(series) < 2:
                    continue
                first_ts, first_value = series[0]
                last_ts, last_value = series[-1]
                span_hours = max(1.0, (last_ts - first_ts).total_seconds() / 3600.0)
                rate = (last_value - first_value) * (24.0 / span_hours)
                if best is None or rate > best:
                    best = rate
            return min(100_000.0, best) if best is not None else None

        star_velocity = _cumulative_rate("github_public", "stars")
        download_velocity = _cumulative_rate("huggingface", "downloads")
        return kol_velocity, star_velocity, download_velocity

    def _lifecycle_phase(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> float | None:
        row = session.scalar(
            select(models.LifecycleEvent)
            .where(
                models.LifecycleEvent.asset_id == asset_id,
                models.LifecycleEvent.ts <= decision_ts,
                models.LifecycleEvent.observed_at <= decision_ts,
            )
            .order_by(models.LifecycleEvent.ts.desc())
            .limit(1)
        )
        if row is None:
            return None
        try:
            return float(phase_rank(LifecyclePhase(row.phase)))
        except ValueError:
            return None

    def _rpc_pool_health(
        self, session: Session, asset: models.Asset, decision_ts: datetime
    ) -> float:
        """Point-in-time chain RPC health from persisted snapshots in ``[0, 1]``.

        Reads the latest ``RpcPoolSnapshot`` rows observed at or before the
        decision time instead of the live in-process pool — the live pool
        reflects current process memory, which would leak the present into
        historical feature snapshots (and every backtest).  With no snapshot
        yet recorded, a neutral 1.0 is returned (healthy baseline, matching
        the ``_feature_default`` for this name).
        """
        settings = get_settings()
        if not settings.rpc_pool_enabled:
            return 1.0
        chain = session.get(models.Chain, asset.chain_id)
        if chain is None:
            return 1.0
        chain_slug = chain.slug
        latest_ts = session.scalar(
            select(func.max(models.RpcPoolSnapshot.ts)).where(
                models.RpcPoolSnapshot.chain_slug == chain_slug,
                models.RpcPoolSnapshot.ts <= decision_ts,
            )
        )
        if latest_ts is None:
            return 1.0
        states = session.scalars(
            select(models.RpcPoolSnapshot).where(
                models.RpcPoolSnapshot.chain_slug == chain_slug,
                models.RpcPoolSnapshot.ts == latest_ts,
            )
        ).all()
        if not states:
            return 1.0
        return sum(0.0 if row.down else max(0.0, min(1.0, row.health)) for row in states) / len(
            states
        )

    def _latest_forecast_row(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> models.Forecast | None:
        """The latest usable forecast row for an asset at a decision time.

        Shared by the forecast-derived feature readers. Ticket 1 (M2):
        forecasts are written only inside training runs, so an unbounded
        read carries a frozen probability forward indefinitely — past
        the configured max-age bound the forecast is unknown and this
        returns None.
        """
        row = session.scalar(
            select(models.Forecast)
            .where(
                models.Forecast.asset_id == asset_id,
                models.Forecast.decision_ts <= decision_ts,
            )
            .order_by(models.Forecast.decision_ts.desc())
            .limit(1)
        )
        if not row:
            return None
        forecast_max_age = timedelta(seconds=get_settings().feature_forecast_max_age_seconds)
        if ensure_utc(decision_ts) - ensure_utc(row.decision_ts) > forecast_max_age:
            return None
        return row

    def _forecast_probability(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> tuple[float | None, str | None]:
        """Latest forecast's collapse probability, with its denomination.

        Returns ``(value, denomination)`` where denomination is
        ``"event"`` for event-based (v2) rows and ``"24h"`` for legacy
        v1 rows — the value must only ever be published under the
        feature name matching its denomination, so a v2 probability is
        never fed back into the model as if it were a 24h probability.
        ``(None, None)`` when no usable forecast exists.
        """
        row = self._latest_forecast_row(session, asset_id, decision_ts)
        if row is None:
            return None, None
        view = view_forecast(row)
        if view is None or view.p_collapse is None:
            return None, None
        return float(view.p_collapse), view.denomination

    def _forecast_event_inputs(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> tuple[float | None, float | None, float | None]:
        """Latest forecast's event-form scoring inputs.

        Returns ``(p_event, expected_peak_gain_pct,
        expected_hours_to_peak)`` from the latest usable forecast row
        when — and only when — that row is event-denominated (v2).
        These are the keys ``compute_scores`` delegates on (design doc
        2026-12-02 §3): with them present, research_priority takes the
        event form; without them the v1 expression is untouched.

        Legacy v1 rows publish NONE of the three keys. In particular a
        v1 row's stored ``expected_hours_to_peak`` must never surface
        under this name: the v1 priority path reads a missing value as
        the full 24h window (zero lead credit), and publishing a v1
        phase-mean under the key would silently re-denominate it.
        ``(None, None, None)`` when no usable event forecast exists.
        """
        row = self._latest_forecast_row(session, asset_id, decision_ts)
        if row is None:
            return None, None, None
        view = view_forecast(row)
        if view is None or not view.is_event:
            return None, None, None
        return view.p_event, view.expected_peak_gain_pct, view.expected_hours_to_peak

    def _recidivism_feature(
        self, session: Session, asset_id: int, decision_ts: datetime
    ) -> float | None:
        assessment = session.scalar(
            select(models.FingerprintAssessment)
            .where(
                models.FingerprintAssessment.asset_id == asset_id,
                models.FingerprintAssessment.decision_ts <= decision_ts,
            )
            .order_by(models.FingerprintAssessment.decision_ts.desc())
            .limit(1)
        )
        if not assessment:
            return None
        return float(assessment.recidivism_score)

    def _attention_features(
        self, session: Session, asset: models.Asset, decision_ts: datetime
    ) -> tuple[float | None, float | None]:
        current_count = session.scalar(
            select(func.count())
            .select_from(models.SocialMention)
            .where(
                models.SocialMention.observed_at <= decision_ts,
                models.SocialMention.ts > decision_ts - timedelta(hours=1),
                (models.SocialMention.asset_id == asset.id)
                | (models.SocialMention.topic.ilike(f"%{asset.symbol}%")),
            )
        )
        previous_count = session.scalar(
            select(func.count())
            .select_from(models.SocialMention)
            .where(
                models.SocialMention.observed_at <= decision_ts,
                models.SocialMention.ts <= decision_ts - timedelta(hours=1),
                models.SocialMention.ts > decision_ts - timedelta(hours=2),
                (models.SocialMention.asset_id == asset.id)
                | (models.SocialMention.topic.ilike(f"%{asset.symbol}%")),
            )
        )
        news_count = session.scalar(
            select(func.count())
            .select_from(models.NewsItem)
            .where(
                models.NewsItem.observed_at <= decision_ts,
                models.NewsItem.observed_at > decision_ts - timedelta(hours=24),
                models.NewsItem.title.ilike(f"%{asset.symbol}%"),
            )
        )
        if current_count is None:
            return None, None
        velocity = float(current_count)
        acceleration = (float(current_count) + float(news_count or 0)) / max(
            1.0, float(previous_count or 0)
        )
        return velocity, acceleration


def build_and_persist_features(
    session: Session,
    *,
    decision_ts: datetime | None = None,
    asset_ids: list[int] | None = None,
    feature_source: str = "sql",
) -> dict[int, dict[str, FeatureValue]]:
    """Build and persist features for the given assets at a decision time.

    ``feature_source`` selects the read path:

    - ``"sql"`` (default): read the live normalized tables (market/liquidity
      snapshots, holders, contract flags, narrative, lifecycle, ...) via
      ``FeatureFactory`` — the hot-DB path.
    - ``"lake"``: replay the lake-covered block (market/liquidity series,
      on-chain holder features, and the contract-flag count) entirely from
      the archived Parquet lake via ``LakeFeatureFactory`` (DuckDB) and
      persist it with the same batched ``upsert_features`` path — no live market,
      liquidity, holder, or contract-flag tables are touched. Backtests use
      this to replay features from the archived evidence without depending
      on hot-DB state.
    """
    if feature_source not in ("sql", "lake"):
        raise ValueError(f"feature_source must be 'sql' or 'lake', got {feature_source!r}")
    decision_ts = ensure_utc(decision_ts or utc_now())
    if feature_source == "lake":
        from features.lake import LakeFeatureFactory

        return LakeFeatureFactory().persist_for_assets(
            session, decision_ts=decision_ts, asset_ids=asset_ids
        )
    return FeatureFactory().persist_for_assets(
        session, decision_ts=decision_ts, asset_ids=asset_ids
    )
