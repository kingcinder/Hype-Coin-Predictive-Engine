"""Sub-hourly fast lane: promoted assets polled at 5-minute cadence.

Hourly sweep path (reused, not duplicated): ``DexScreenerClient.token_pairs``
(``ingestion/source_clients.py:109``), called by
``IngestionService._snapshot_decision_assets`` (``ingestion/service.py:949``)
and ``_ingest_dexscreener_refresh`` (``service.py:857``), stored via
``_store_normalized_pair`` (``service.py:1487``) which floors ``ts`` to the
hour (``service.py:1548``). The fast lane calls the SAME ``token_pairs``
fetch and the SAME ``insert_market_snapshot_once`` writer, but with the
true minute timestamp instead of ``floor_to_hour`` — so a 45-minute
ignition (fixture 1) becomes resolvable in ``market_snapshots``.

State: in-memory registry on a module-level lane instance (v1, documented
in docs section 7). Rebuilt from triggers on the first pass after a
restart; demotion timers restart with the process, which is conservative
(an asset simply stays promoted up to one extra quiet window).
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from common.config import Settings, get_settings
from common.enums import LifecyclePhase
from common.logging import get_logger
from common.time import ensure_utc, utc_now
from ingestion.normalizers import normalize_dexscreener_pair
from storage import models
from storage.repository import insert_market_snapshot_once, record_health

log = get_logger(__name__)

# pump_physics detect_phase states (common.enums.LifecyclePhase, written to
# LifecycleEvent.phase by pump_physics/engine.py): the ignition/parabolic
# states are "ignition" (LifecyclePhase.IGNITION) and "parabolic"
# (LifecyclePhase.PARABOLIC).
IGNITION_PHASES = {LifecyclePhase.IGNITION.value, LifecyclePhase.PARABOLIC.value}

PairFetcher = Callable[[str, str], list[dict[str, Any]]]
CandleFetcher = Callable[[str, str], list[dict[str, Any]] | None]


def _is_rate_limit(exc: BaseException) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        status = getattr(exc, "status_code", None)
    return status == 429 or "429" in str(exc)


def _floor_to_minute(ts: datetime) -> datetime:
    return ts.replace(second=0, microsecond=0)


@dataclass
class LaneEntry:
    asset_id: int
    promoted_at: datetime
    last_trigger_at: datetime
    quiet_since: datetime
    next_due: datetime
    triggers: list[str] = field(default_factory=list)
    backfill_status: str = "pending"  # backfilled | unavailable
    rank: tuple[float, float] = (0.0, 0.0)
    last_price: float | None = None


class FastLane:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        pair_fetcher: PairFetcher | None = None,
        candle_fetcher: CandleFetcher | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._pair_fetcher = pair_fetcher
        self._candle_fetcher = candle_fetcher
        self.registry: dict[int, LaneEntry] = {}
        self._rebuilt = False
        self.backoff_factor: float = 1.0
        self.cooldown_until: datetime | None = None
        self.promotions_blocked: bool = False
        self.last_429_at: datetime | None = None

    # ------------------------------------------------------------- fetchers
    def _fetch_pairs(self, chain_slug: str, address: str) -> list[dict[str, Any]]:
        if self._pair_fetcher is not None:
            return self._pair_fetcher(chain_slug, address)
        from ingestion.source_clients import DexScreenerClient

        client = DexScreenerClient()
        try:
            return client.token_pairs(chain_slug, address)
        finally:
            client.close()

    def backfill_trailing_hour(self, session: Session, asset_id: int, *, now: datetime) -> str:
        """Attempt a 60-min / 1-min candle backfill; record the outcome.

        The repo's DexScreener client exposes no candle/OHLCV method
        (only token_pairs / profiles / boosts / search), so the default
        outcome is "unavailable". Point-in-time honesty: any rows that ARE
        inserted carry ts=candle time but observed_at=promotion time, so
        the label layer's observed_at <= decision_ts rule excludes them
        from every earlier decision point.
        """
        entry = self.registry.get(asset_id)
        candles: list[dict[str, Any]] | None = None
        if self._candle_fetcher is not None:
            asset = session.get(models.Asset, asset_id)
            chain = session.get(models.Chain, asset.chain_id) if asset else None
            if asset is not None and chain is not None:
                try:
                    candles = self._candle_fetcher(chain.slug, asset.address)
                except Exception:  # noqa: BLE001
                    candles = None
        else:
            from ingestion.source_clients import DexScreenerClient

            client = DexScreenerClient()
            try:
                candle_method = getattr(client, "candles", None) or getattr(
                    client, "token_pair_candles", None
                )
                if candle_method is not None:  # future-proofing; absent today
                    asset = session.get(models.Asset, asset_id)
                    chain = session.get(models.Chain, asset.chain_id) if asset else None
                    if asset is not None and chain is not None:
                        candles = candle_method(chain.slug, asset.address)
            finally:
                client.close()
        if not candles:
            if entry is not None:
                entry.backfill_status = "unavailable"
            return "unavailable"
        source = session.scalar(select(models.Source).where(models.Source.name == "dexscreener"))
        inserted = 0
        if source is not None:
            pair_ids = self._pair_ids(session, asset_id)
            for candle in candles:
                ts_raw = candle.get("ts") or candle.get("timestamp")
                price = candle.get("price_usd") or candle.get("close")
                if ts_raw is None or price is None or not pair_ids:
                    continue
                ts = ensure_utc(ts_raw) if isinstance(ts_raw, datetime) else None
                if ts is None:
                    continue
                insert_market_snapshot_once(
                    session,
                    pair_id=pair_ids[0],
                    source_id=source.id,
                    ts=ts,
                    observed_at=now,
                    price_usd=float(price),
                    volume_usd=candle.get("volume_usd"),
                )
                inserted += 1
        status = "backfilled" if inserted else "unavailable"
        if entry is not None:
            entry.backfill_status = status
        return status

    # ------------------------------------------------------------- helpers
    def _pair_ids(self, session: Session, asset_id: int) -> list[int]:
        return list(
            session.scalars(select(models.Pair.id).where(models.Pair.base_asset_id == asset_id))
        )

    def _series(self, session: Session, asset_id: int) -> list[models.MarketSnapshot]:
        pair_ids = self._pair_ids(session, asset_id)
        if not pair_ids:
            return []
        return list(
            session.scalars(
                select(models.MarketSnapshot)
                .where(models.MarketSnapshot.pair_id.in_(pair_ids))
                .order_by(models.MarketSnapshot.ts)
            )
        )

    def _latest_forecast(self, session: Session, asset_id: int) -> models.Forecast | None:
        return session.scalar(
            select(models.Forecast)
            .where(models.Forecast.asset_id == asset_id)
            .order_by(desc(models.Forecast.decision_ts))
            .limit(1)
        )

    def _p_event(self, session: Session, asset_id: int) -> float:
        fc = self._latest_forecast(session, asset_id)
        if fc is None:
            return 0.0
        if fc.p_event is not None:
            return float(fc.p_event)
        return float(fc.p_ignition_24h or 0.0)

    def _rank(self, session: Session, asset_id: int) -> tuple[float, float]:
        score = session.scalar(
            select(models.Score.research_priority)
            .where(models.Score.asset_id == asset_id)
            .order_by(desc(models.Score.decision_ts))
            .limit(1)
        )
        return (float(score or 0.0), self._p_event(session, asset_id))

    def evaluate_triggers(
        self, session: Session, asset_id: int, *, now: datetime | None = None
    ) -> list[str]:
        s = self.settings
        now = ensure_utc(now or utc_now())
        triggers: list[str] = []
        rows = [r for r in self._series(session, asset_id) if r.price_usd]
        # Recency guard: stale series must not re-trip forever (that would
        # make quiet demotion unreachable). Gain/volume need a print within 3h.
        if rows and ensure_utc(rows[-1].ts) < now - timedelta(hours=3):
            rows = []
        if len(rows) >= 2:
            latest = rows[-1]
            # (a) hourly gain approaching the +20% ignition threshold
            entry_row = None
            for r in reversed(rows[:-1]):
                if ensure_utc(r.ts) <= ensure_utc(latest.ts) - timedelta(hours=1):
                    entry_row = r
                    break
            if entry_row is None:
                entry_row = rows[-2]
            if entry_row.price_usd and latest.price_usd:
                gain = float(latest.price_usd) / float(entry_row.price_usd) - 1.0
                if gain >= s.fast_lane_trigger_gain:
                    triggers.append("gain")
            # (c) trailing-1h volume >= 3x trailing-24h median hourly volume
            if latest.volume_usd is not None:
                cutoff = ensure_utc(latest.ts) - timedelta(hours=24)
                vols = [
                    float(r.volume_usd)
                    for r in rows[:-1]
                    if r.volume_usd is not None and ensure_utc(r.ts) >= cutoff
                ]
                if vols:
                    median = statistics.median(vols)
                    if median > 0 and float(latest.volume_usd) >= (
                        s.fast_lane_trigger_volume_multiple * median
                    ):
                        triggers.append("volume")
        # (b) pump_physics phase in ignition/parabolic states (recent, <=48h)
        phase_row = session.scalar(
            select(models.LifecycleEvent)
            .where(models.LifecycleEvent.asset_id == asset_id)
            .order_by(desc(models.LifecycleEvent.ts))
            .limit(1)
        )
        if (
            phase_row is not None
            and phase_row.phase in IGNITION_PHASES
            and ensure_utc(phase_row.ts) >= now - timedelta(hours=48)
        ):
            triggers.append("phase")
        # (d) forecast p_event (v2), falling back to p_ignition_24h (recent)
        fc = self._latest_forecast(session, asset_id)
        if fc is not None and ensure_utc(fc.decision_ts) < now - timedelta(hours=48):
            fc = None
        if fc is not None:
            p = fc.p_event if fc.p_event is not None else fc.p_ignition_24h
            if p is not None and float(p) >= s.fast_lane_trigger_p_event:
                triggers.append("p_event")
        return triggers

    def _resolution_blocks_promotion(self, session: Session, asset_id: int) -> bool:
        """True when the asset's latest decision point is already resolved:
        an event_complete="1" label exists and no forecast/score decision
        point is newer than it. A newer decision point unblocks promotion."""
        label_ts = session.scalar(
            select(models.Label.ts)
            .where(
                models.Label.asset_id == asset_id,
                models.Label.label_type == "event_complete",
                models.Label.label_value == "1",
            )
            .order_by(desc(models.Label.ts))
            .limit(1)
        )
        if label_ts is None:
            return False
        latest_decision = None
        for model in (models.Forecast, models.Score):
            ts = session.scalar(
                select(model.decision_ts)
                .where(model.asset_id == asset_id)
                .order_by(desc(model.decision_ts))
                .limit(1)
            )
            if ts is not None and (
                latest_decision is None or ensure_utc(ts) > ensure_utc(latest_decision)
            ):
                latest_decision = ts
        return latest_decision is None or ensure_utc(latest_decision) <= ensure_utc(label_ts)

    def _event_resolved(self, session: Session, entry: LaneEntry) -> bool:
        """Latest decision point resolved: an event_complete="1" label exists
        at/after promotion (labels key on (asset_id, ts=decision_ts))."""
        val = session.scalar(
            select(models.Label.id)
            .where(
                models.Label.asset_id == entry.asset_id,
                models.Label.label_type == "event_complete",
                models.Label.label_value == "1",
                models.Label.ts >= entry.promoted_at,
            )
            .limit(1)
        )
        return val is not None

    def _trailing_move(self, session: Session, asset_id: int, now: datetime) -> float:
        rows = [
            r
            for r in self._series(session, asset_id)
            if r.price_usd and ensure_utc(r.ts) >= now - timedelta(hours=6)
        ]
        prices = [float(r.price_usd) for r in rows]  # type: ignore[arg-type]
        if len(prices) < 2 or min(prices) <= 0:
            return 0.0
        return max(prices) / min(prices) - 1.0

    def _on_rate_limit(self, session: Session, now: datetime, exc: BaseException) -> None:
        self.last_429_at = now
        self.promotions_blocked = True
        self.backoff_factor = min(4.0, max(2.0, self.backoff_factor * 2.0))
        self.cooldown_until = now + timedelta(minutes=30)
        try:
            record_health(
                session,
                component="fast_lane",
                state="yellow",
                message=(
                    f"rate limited (429): promotions blocked, polling backoff "
                    f"x{self.backoff_factor:g} until {self.cooldown_until.isoformat()}; {exc}"
                ),
                error_count=1,
            )
            session.flush()
        except Exception:  # noqa: BLE001 - health note must not kill the lane
            log.debug("fast_lane_health_failed", error="record_health failed")
        log.warning("fast_lane_rate_limited", backoff_factor=self.backoff_factor)

    def _maybe_clear_backoff(self, now: datetime) -> None:
        if self.cooldown_until is not None and now >= self.cooldown_until:
            self.cooldown_until = None
            self.promotions_blocked = False
            self.backoff_factor = 1.0

    # ------------------------------------------------------------- polling
    def poll_asset(self, session: Session, asset_id: int, *, now: datetime) -> int:
        asset = session.get(models.Asset, asset_id)
        if asset is None:
            return 0
        chain = session.get(models.Chain, asset.chain_id)
        source = session.scalar(select(models.Source).where(models.Source.name == "dexscreener"))
        if chain is None or source is None:
            return 0
        payloads = self._fetch_pairs(chain.slug, asset.address)
        ts = _floor_to_minute(now)
        count = 0
        # Map pair_address -> Pair for this asset (via Pool address).
        pairs = session.scalars(
            select(models.Pair).where(models.Pair.base_asset_id == asset_id)
        ).all()
        pool_addrs = {
            p.id: session.get(models.Pool, p.pool_id).address  # type: ignore[union-attr]
            for p in pairs
            if p.pool_id is not None
        }
        by_addr = {addr: pid for pid, addr in pool_addrs.items()}
        for payload in payloads:
            norm = normalize_dexscreener_pair(payload)
            if norm is None:
                continue
            pair_id = by_addr.get(norm.pair_address)
            if pair_id is None:
                continue
            before = session.scalar(
                select(models.MarketSnapshot.id).where(
                    models.MarketSnapshot.pair_id == pair_id,
                    models.MarketSnapshot.ts == ts,
                    models.MarketSnapshot.source_id == source.id,
                )
            )
            insert_market_snapshot_once(
                session,
                pair_id=pair_id,
                source_id=source.id,
                ts=ts,
                observed_at=now,
                price_usd=norm.price_usd,
                volume_usd=norm.volume_usd,
                buys=norm.buys,
                sells=norm.sells,
                trades=norm.trades,
            )
            if before is None:
                count += 1
        return count

    # ------------------------------------------------------------- main pass
    def run_pass(self, session: Session, *, now: datetime | None = None) -> dict[str, Any]:
        s = self.settings
        now = ensure_utc(now or utc_now())
        result: dict[str, Any] = {
            "promoted": 0,
            "demoted": 0,
            "polled": 0,
            "snapshots": 0,
            "promoted_assets": [],
            "backoff_factor": self.backoff_factor,
            "promotions_blocked": self.promotions_blocked,
        }
        if not s.fast_lane_enabled:
            result["skipped"] = "disabled"
            return result
        self._maybe_clear_backoff(now)
        if not self._rebuilt:
            self._rebuilt = True  # rebuild-from-triggers happens below, every pass

        # Candidate universe: assets with snapshots, forecasts, or lifecycle rows.
        candidate_ids: set[int] = set()
        candidate_ids.update(
            session.scalars(
                select(models.Pair.base_asset_id)
                .join(models.MarketSnapshot, models.MarketSnapshot.pair_id == models.Pair.id)
                .distinct()
            )
        )
        candidate_ids.update(session.scalars(select(models.Forecast.asset_id).distinct()))
        candidate_ids.update(session.scalars(select(models.LifecycleEvent.asset_id).distinct()))

        evaluated: dict[int, tuple[list[str], tuple[float, float]]] = {}
        for aid in candidate_ids:
            trig = self.evaluate_triggers(session, aid, now=now)
            if trig:
                evaluated[aid] = (trig, self._rank(session, aid))

        # Refresh promoted entries' trigger/quiet state + demotions.
        for aid, entry in list(self.registry.items()):
            trig = evaluated.get(aid, ([], entry.rank))[0]
            if trig:
                entry.last_trigger_at = now
                entry.quiet_since = now
                entry.triggers = trig
            elif self._trailing_move(session, aid, now) > 0.02:
                entry.quiet_since = now
            if self._event_resolved(session, entry):
                del self.registry[aid]
                result["demoted"] += 1
                continue
            quiet_for = (now - entry.quiet_since).total_seconds() / 3600.0
            if quiet_for >= s.fast_lane_quiet_demote_hours:
                del self.registry[aid]
                result["demoted"] += 1

        # Promotions (blocked entirely during a 429 cooldown).
        if not self.promotions_blocked:
            ranked = sorted(evaluated.items(), key=lambda kv: kv[1][1], reverse=True)
            for aid, (trig, rank) in ranked:
                if aid in self.registry:
                    continue
                if self._resolution_blocks_promotion(session, aid):
                    continue
                if len(self.registry) >= s.fast_lane_max_assets:
                    # Displacement: only if the candidate outranks the lowest.
                    lowest_id, lowest = min(self.registry.items(), key=lambda kv: kv[1].rank)
                    if rank > lowest.rank:
                        del self.registry[lowest_id]
                        result["demoted"] += 1
                    else:
                        continue
                entry = LaneEntry(
                    asset_id=aid,
                    promoted_at=now,
                    last_trigger_at=now,
                    quiet_since=now,
                    next_due=now,
                    triggers=trig,
                    rank=rank,
                )
                self.registry[aid] = entry
                result["promoted"] += 1
                result["promoted_assets"].append(aid)
                try:
                    self.backfill_trailing_hour(session, aid, now=now)
                except Exception as exc:  # noqa: BLE001
                    if _is_rate_limit(exc):
                        self._on_rate_limit(session, now, exc)
                        break
                    entry.backfill_status = "unavailable"

        # Polling due assets.
        interval = timedelta(minutes=s.fast_lane_poll_minutes * self.backoff_factor)
        for aid, entry in list(self.registry.items()):
            if entry.next_due > now:
                continue
            try:
                n = self.poll_asset(session, aid, now=now)
            except Exception as exc:  # noqa: BLE001
                if _is_rate_limit(exc):
                    self._on_rate_limit(session, now, exc)
                    result["promotions_blocked"] = True
                    result["backoff_factor"] = self.backoff_factor
                    break
                log.warning("fast_lane_poll_failed", asset_id=aid, error=str(exc))
                entry.next_due = now + interval
                continue
            result["polled"] += 1
            result["snapshots"] += n
            entry.next_due = now + interval
        result["active"] = len(self.registry)
        result["backoff_factor"] = self.backoff_factor
        result["promotions_blocked"] = self.promotions_blocked
        return result


_default_lane: FastLane | None = None


def get_fast_lane() -> FastLane:
    global _default_lane
    if _default_lane is None:
        _default_lane = FastLane()
    return _default_lane


def run_fast_lane_pass(
    session: Session, *, now: datetime | None = None, lane: FastLane | None = None
) -> dict[str, Any]:
    return (lane or get_fast_lane()).run_pass(session, now=now)
