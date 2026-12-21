from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Any

from sqlalchemy import and_, desc, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from common.time import ensure_utc, utc_now
from storage import models


def stable_hash(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _json_safe(value: Any) -> Any:
    """Recursively convert non-JSON-native values to JSON-safe equivalents.

    Crawlers persist ``datetime`` objects (and occasionally sets/bytes) inside
    raw-evidence payloads; the JSON column serializer rejects them and rolls
    back the whole scan. Sanitizing here protects every caller regardless of
    which crawler produced the payload.
    """
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set):
        return [_json_safe(item) for item in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _truncate(value: str | None, limit: int) -> str | None:
    if value is None:
        return None
    return value[:limit]


def get_or_create_chain(
    session: Session, slug: str, *, name: str, vm_type: str, native_symbol: str
) -> models.Chain:
    row = session.scalar(select(models.Chain).where(models.Chain.slug == slug))
    if row:
        return row
    row = models.Chain(
        slug=slug,
        name=name,
        vm_type=vm_type,
        native_symbol=native_symbol,
        finality_profile={"mode": "provider_default"},
    )
    session.add(row)
    session.flush()
    return row


def get_or_create_source(
    session: Session, *, name: str, source_type: str, tier: str, base_url: str | None = None
) -> models.Source:
    row = session.scalar(select(models.Source).where(models.Source.name == name))
    if row:
        return row
    row = models.Source(name=name, source_type=source_type, tier=tier, base_url=base_url)
    session.add(row)
    session.flush()
    return row


def get_or_create_venue(
    session: Session,
    *,
    name: str,
    venue_type: str,
    chain_id: int | None,
    official_url: str | None = None,
) -> models.Venue:
    row = session.scalar(
        select(models.Venue).where(models.Venue.name == name, models.Venue.chain_id == chain_id)
    )
    if row:
        return row
    row = models.Venue(
        name=name, venue_type=venue_type, chain_id=chain_id, official_url=official_url
    )
    session.add(row)
    session.flush()
    return row


def upsert_asset(
    session: Session,
    *,
    chain_id: int,
    address: str,
    symbol: str,
    name: str | None,
    first_seen_at: datetime,
    website_url: str | None = None,
    github_url: str | None = None,
) -> models.Asset:
    row = session.scalar(
        select(models.Asset).where(
            models.Asset.chain_id == chain_id, models.Asset.address == address
        )
    )
    safe_symbol = _truncate(symbol or "UNKNOWN", 64) or "UNKNOWN"
    safe_name = _truncate(name, 256)
    safe_website = _truncate(website_url, 1024)
    safe_github = _truncate(github_url, 1024)
    if row:
        row.symbol = safe_symbol or row.symbol
        row.name = safe_name or row.name
        row.website_url = safe_website or row.website_url
        row.github_url = safe_github or row.github_url
        row.updated_at = utc_now()
        return row
    row = models.Asset(
        chain_id=chain_id,
        address=address,
        symbol=safe_symbol,
        name=safe_name,
        first_seen_at=first_seen_at,
        identity_confidence=0.3,
        website_url=safe_website,
        github_url=safe_github,
    )
    session.add(row)
    session.flush()
    return row


def upsert_contract(
    session: Session,
    *,
    chain_id: int,
    asset_id: int | None,
    address: str,
    observed_at: datetime,
    verified_flag: bool = False,
    proxy_flag: bool = False,
    deployer_wallet: str | None = None,
) -> models.Contract:
    row = session.scalar(
        select(models.Contract).where(
            models.Contract.chain_id == chain_id, models.Contract.address == address
        )
    )
    if row:
        row.asset_id = asset_id or row.asset_id
        row.verified_flag = row.verified_flag or verified_flag
        row.proxy_flag = row.proxy_flag or proxy_flag
        row.deployer_wallet = deployer_wallet or row.deployer_wallet
        row.observed_at = max(ensure_utc(row.observed_at), ensure_utc(observed_at))
        return row
    row = models.Contract(
        chain_id=chain_id,
        asset_id=asset_id,
        address=address,
        verified_flag=verified_flag,
        proxy_flag=proxy_flag,
        deployer_wallet=deployer_wallet,
        observed_at=observed_at,
        created_at=observed_at,
    )
    session.add(row)
    session.flush()
    return row


def upsert_pool_and_pair(
    session: Session,
    *,
    chain_id: int,
    dex_id: str,
    pair_address: str,
    base_asset_id: int,
    quote_asset_id: int | None,
    created_at_source: datetime | None,
    first_available_at: datetime | None = None,
) -> tuple[models.Pool, models.Pair]:
    pool = session.scalar(
        select(models.Pool).where(
            models.Pool.chain_id == chain_id, models.Pool.address == pair_address
        )
    )
    if not pool:
        pool = models.Pool(
            chain_id=chain_id,
            address=pair_address,
            dex_id=dex_id,
            base_asset_id=base_asset_id,
            quote_asset_id=quote_asset_id,
            created_at_source=created_at_source,
            **({"created_at": first_available_at} if first_available_at is not None else {}),
        )
        session.add(pool)
        session.flush()
    venue = get_or_create_venue(session, name=dex_id, venue_type="dex", chain_id=chain_id)
    pair = session.scalar(
        select(models.Pair).where(
            models.Pair.venue_id == venue.id,
            models.Pair.base_asset_id == base_asset_id,
            models.Pair.quote_asset_id == quote_asset_id,
            models.Pair.pool_id == pool.id,
        )
    )
    if not pair:
        pair = models.Pair(
            venue_id=venue.id,
            chain_id=chain_id,
            base_asset_id=base_asset_id,
            quote_asset_id=quote_asset_id,
            pool_id=pool.id,
            created_at_source=created_at_source,
            **({"created_at": first_available_at} if first_available_at is not None else {}),
        )
        session.add(pair)
        session.flush()
    return pool, pair


def store_raw_evidence(
    session: Session,
    *,
    source: models.Source,
    payload: Any,
    observed_at: datetime,
    effective_at: datetime | None = None,
    raw_path: str | None = None,
) -> models.RawEvidenceItem:
    content_hash = stable_hash(payload)
    row = session.scalar(
        select(models.RawEvidenceItem).where(
            models.RawEvidenceItem.source_id == source.id,
            models.RawEvidenceItem.content_hash == content_hash,
        )
    )
    if row:
        return row
    row = models.RawEvidenceItem(
        source_id=source.id,
        source_type=source.source_type,
        source_tier=source.tier,
        observed_at=observed_at,
        effective_at=effective_at,
        raw_path=raw_path,
        content_hash=content_hash,
        payload=_json_safe(payload if isinstance(payload, dict) else {"items": payload}),
    )
    session.add(row)
    session.flush()
    return row


def insert_market_snapshot_once(
    session: Session,
    *,
    pair_id: int,
    source_id: int,
    ts: datetime,
    observed_at: datetime,
    price_usd: float | None,
    volume_usd: float | None,
    buys: int | None = None,
    sells: int | None = None,
    trades: int | None = None,
    raw_evidence_id: int | None = None,
) -> models.MarketSnapshot:
    row = session.scalar(
        select(models.MarketSnapshot).where(
            models.MarketSnapshot.pair_id == pair_id,
            models.MarketSnapshot.ts == ts,
            models.MarketSnapshot.source_id == source_id,
        )
    )
    if row:
        return row
    row = models.MarketSnapshot(
        pair_id=pair_id,
        source_id=source_id,
        ts=ts,
        observed_at=observed_at,
        open=price_usd,
        high=price_usd,
        low=price_usd,
        close=price_usd,
        price_usd=price_usd,
        volume_usd=volume_usd,
        buys=buys,
        sells=sells,
        trades=trades,
        raw_evidence_id=raw_evidence_id,
    )
    session.add(row)
    session.flush()
    return row


def insert_liquidity_snapshot_once(
    session: Session,
    *,
    pool_id: int,
    source_id: int,
    ts: datetime,
    observed_at: datetime,
    reserve_usd: float | None,
    reserve_base: float | None = None,
    reserve_quote: float | None = None,
    raw_evidence_id: int | None = None,
) -> models.LiquiditySnapshot:
    row = session.scalar(
        select(models.LiquiditySnapshot).where(
            models.LiquiditySnapshot.pool_id == pool_id,
            models.LiquiditySnapshot.ts == ts,
            models.LiquiditySnapshot.source_id == source_id,
        )
    )
    if row:
        return row
    row = models.LiquiditySnapshot(
        pool_id=pool_id,
        source_id=source_id,
        ts=ts,
        observed_at=observed_at,
        reserve_base=reserve_base,
        reserve_quote=reserve_quote,
        reserve_usd=reserve_usd,
        raw_evidence_id=raw_evidence_id,
    )
    session.add(row)
    session.flush()
    return row


def insert_holder_once(
    session: Session,
    *,
    asset_id: int,
    wallet_address: str,
    source_id: int,
    ts: datetime,
    observed_at: datetime,
    balance: float,
    pct_supply: float | None,
) -> models.Holder:
    row = session.scalar(
        select(models.Holder).where(
            models.Holder.asset_id == asset_id,
            models.Holder.wallet_address == wallet_address,
            models.Holder.ts == ts,
            models.Holder.source_id == source_id,
        )
    )
    if row:
        row.observed_at = max(ensure_utc(row.observed_at), ensure_utc(observed_at))
        row.balance = balance
        row.pct_supply = pct_supply
        return row
    row = models.Holder(
        asset_id=asset_id,
        wallet_address=wallet_address,
        source_id=source_id,
        ts=ts,
        observed_at=observed_at,
        balance=balance,
        pct_supply=pct_supply,
    )
    session.add(row)
    session.flush()
    return row


def upsert_feature(
    session: Session,
    *,
    asset_id: int,
    decision_ts: datetime,
    feature_name: str,
    feature_value: float,
    source_count: int,
    freshness_score: float,
    missing_flag: bool,
    source_refs: dict[str, Any] | None = None,
) -> models.Feature:
    row = session.scalar(
        select(models.Feature).where(
            models.Feature.asset_id == asset_id,
            models.Feature.decision_ts == decision_ts,
            models.Feature.feature_name == feature_name,
        )
    )
    if row:
        row.feature_value = feature_value
        row.source_count = source_count
        row.freshness_score = freshness_score
        row.missing_flag = missing_flag
        row.observed_at = utc_now()
        row.source_refs = source_refs or {}
        return row
    row = models.Feature(
        asset_id=asset_id,
        decision_ts=decision_ts,
        observed_at=utc_now(),
        feature_name=feature_name,
        feature_value=feature_value,
        source_count=source_count,
        freshness_score=freshness_score,
        missing_flag=missing_flag,
        source_refs=source_refs or {},
    )
    session.add(row)
    session.flush()
    return row


def upsert_features(
    session: Session,
    *,
    asset_id: int,
    decision_ts: datetime,
    values: Iterable[Any],
) -> list[models.Feature]:
    """Upsert one asset's feature set with one lookup and one flush.

    ``upsert_feature`` is intentionally kept for single writes and tests, but
    the scan path writes ~45 features per asset. Calling it in a loop issues
    one SELECT and one flush per feature; on a mature feature table that makes
    persistence the dominant scoring cost. Loading the asset's current row set
    once turns that into one indexed SELECT per asset and one batched flush.

    ``values`` is an iterable of ``FeatureValue``-like objects (``name``,
    ``value``, ``source_count``, ``freshness_score``, ``missing``, and
    ``source_refs``).
    """
    values = list(values)
    if not values:
        return []
    existing = {
        row.feature_name: row
        for row in session.scalars(
            select(models.Feature).where(
                models.Feature.asset_id == asset_id,
                models.Feature.decision_ts == decision_ts,
            )
        )
    }
    observed_at = utc_now()
    rows: list[models.Feature] = []
    for value in values:
        row = existing.get(value.name)
        if row is None:
            row = models.Feature(
                asset_id=asset_id,
                decision_ts=decision_ts,
                observed_at=observed_at,
                feature_name=value.name,
                feature_value=value.value,
                source_count=value.source_count,
                freshness_score=value.freshness_score,
                missing_flag=value.missing,
                source_refs=value.source_refs or {},
            )
            session.add(row)
        else:
            row.feature_value = value.value
            row.source_count = value.source_count
            row.freshness_score = value.freshness_score
            row.missing_flag = value.missing
            row.observed_at = observed_at
            row.source_refs = value.source_refs or {}
        rows.append(row)
    session.flush()
    return rows


def upsert_social_mention(
    session: Session,
    *,
    asset_id: int | None,
    topic: str | None,
    source_id: int,
    ts: datetime,
    observed_at: datetime,
    author_hash: str | None = None,
    metrics_json: dict[str, Any] | None = None,
    raw_ref: str | None = None,
) -> models.SocialMention:
    ref = raw_ref or f"mention:{source_id}:{ts.isoformat()}:{stable_hash(topic or '')}"
    row = session.scalar(
        select(models.SocialMention).where(
            models.SocialMention.source_id == source_id,
            models.SocialMention.ts == ts,
            models.SocialMention.raw_ref == ref,
        )
    )
    if row:
        row.asset_id = asset_id or row.asset_id
        row.topic = topic or row.topic
        row.metrics_json = metrics_json or row.metrics_json
        return row
    row = models.SocialMention(
        asset_id=asset_id,
        topic=topic,
        source_id=source_id,
        ts=ts,
        observed_at=observed_at,
        author_hash=author_hash,
        metrics_json=metrics_json or {},
        raw_ref=ref,
    )
    session.add(row)
    session.flush()
    return row


def upsert_news_item(
    session: Session,
    *,
    source_id: int,
    published_at: datetime | None,
    observed_at: datetime,
    source_domain: str,
    title: str,
    url: str,
    official_flag: bool = False,
    raw_evidence_id: int | None = None,
) -> models.NewsItem:
    url_hash = stable_hash(url)
    row = session.scalar(select(models.NewsItem).where(models.NewsItem.url_hash == url_hash))
    if row:
        # The RSS parser used to return None for every feed date, so existing
        # rows carry a NULL published_at; backfill it when we now know it.
        if row.published_at is None and published_at is not None:
            row.published_at = published_at
        return row
    row = models.NewsItem(
        source_id=source_id,
        published_at=published_at,
        observed_at=observed_at,
        source_domain=source_domain[:256],
        title_hash=stable_hash(title),
        title=title,
        url_hash=url_hash,
        official_flag=official_flag,
        raw_evidence_id=raw_evidence_id,
    )
    session.add(row)
    session.flush()
    return row


def upsert_catalyst(
    session: Session,
    *,
    asset_id: int,
    catalyst_type: str,
    scheduled_at: datetime | None,
    published_at: datetime | None,
    observed_at: datetime,
    confidence: float,
    source_id: int,
) -> models.Catalyst:
    row = session.scalar(
        select(models.Catalyst).where(
            models.Catalyst.asset_id == asset_id,
            models.Catalyst.catalyst_type == catalyst_type,
            models.Catalyst.scheduled_at == scheduled_at,
            models.Catalyst.source_id == source_id,
        )
    )
    if row:
        return row
    row = models.Catalyst(
        asset_id=asset_id,
        catalyst_type=catalyst_type,
        scheduled_at=scheduled_at,
        published_at=published_at,
        observed_at=observed_at,
        confidence=confidence,
        source_id=source_id,
    )
    session.add(row)
    session.flush()
    return row


def upsert_prelaunch_candidate(
    session: Session,
    *,
    asset_id: int,
    decision_ts: datetime,
    priority_score: float,
    drivers: dict[str, Any],
    model_version: str,
) -> models.PrelaunchCandidate:
    row = session.scalar(
        select(models.PrelaunchCandidate).where(
            models.PrelaunchCandidate.asset_id == asset_id,
            models.PrelaunchCandidate.decision_ts == decision_ts,
            models.PrelaunchCandidate.model_version == model_version,
        )
    )
    if row:
        row.priority_score = priority_score
        row.drivers = drivers
        row.observed_at = utc_now()
        return row
    row = models.PrelaunchCandidate(
        asset_id=asset_id,
        decision_ts=decision_ts,
        observed_at=utc_now(),
        priority_score=priority_score,
        drivers=drivers,
        model_version=model_version,
    )
    session.add(row)
    session.flush()
    return row


def upsert_forecast(
    session: Session,
    *,
    asset_id: int,
    decision_ts: datetime,
    p_ignition_24h: float,
    p_collapse_24h: float,
    expected_hours_to_peak: float | None,
    expected_hours_to_collapse: float | None,
    calibration_bucket: str | None,
    calibrated: bool,
    details: dict[str, Any],
    model_version: str,
) -> models.Forecast:
    row = session.scalar(
        select(models.Forecast).where(
            models.Forecast.asset_id == asset_id,
            models.Forecast.decision_ts == decision_ts,
            models.Forecast.model_version == model_version,
        )
    )
    if row:
        row.p_ignition_24h = p_ignition_24h
        row.p_collapse_24h = p_collapse_24h
        row.expected_hours_to_peak = expected_hours_to_peak
        row.expected_hours_to_collapse = expected_hours_to_collapse
        row.calibration_bucket = calibration_bucket
        row.calibrated = calibrated
        row.details = details
        row.observed_at = utc_now()
        return row
    row = models.Forecast(
        asset_id=asset_id,
        decision_ts=decision_ts,
        observed_at=utc_now(),
        p_ignition_24h=p_ignition_24h,
        p_collapse_24h=p_collapse_24h,
        expected_hours_to_peak=expected_hours_to_peak,
        expected_hours_to_collapse=expected_hours_to_collapse,
        calibration_bucket=calibration_bucket,
        calibrated=calibrated,
        details=details,
        model_version=model_version,
    )
    session.add(row)
    session.flush()
    return row


def upsert_event_forecast(
    session: Session,
    *,
    asset_id: int,
    decision_ts: datetime,
    p_event: float,
    p_collapse_event: float,
    expected_hours_to_peak: float | None,
    expected_hours_to_collapse: float | None,
    expected_peak_gain_pct: float | None,
    event_cap_hours: float,
    calibration_bucket: str | None,
    calibrated: bool,
    details: dict[str, Any],
    model_version: str,
) -> models.Forecast:
    """Write an event-denominated forecast row (event-based redesign).

    The probabilities are denominated over the censoring cap
    ``event_cap_hours`` (hours from ``decision_ts``), NOT the 24h forward
    window: ``p_event`` is P(qualifying ignition event within the cap) and
    ``p_collapse_event`` is P(collapse event within the cap).
    ``expected_hours_to_peak`` / ``expected_hours_to_collapse`` are uncapped
    event times (same columns the v1 writer uses, wider range). The row is
    stamped in ``details`` with ``horizon_semantics="event_cap"`` and
    ``event_cap_hours`` so its denomination is self-describing alongside
    ``model_version``.

    The legacy NOT NULL columns ``p_ignition_24h`` / ``p_collapse_24h`` are
    mirrored with the event probabilities to satisfy the constraint; on an
    event row those columns are cap-denominated and must never be read as
    24h probabilities — v2-aware readers use ``p_event`` /
    ``p_collapse_event`` and key denomination off ``model_version``.
    """
    stamped_details = {
        **details,
        "horizon_semantics": "event_cap",
        "event_cap_hours": event_cap_hours,
    }
    row = session.scalar(
        select(models.Forecast).where(
            models.Forecast.asset_id == asset_id,
            models.Forecast.decision_ts == decision_ts,
            models.Forecast.model_version == model_version,
        )
    )
    if row:
        row.p_ignition_24h = p_event
        row.p_collapse_24h = p_collapse_event
        row.p_event = p_event
        row.p_collapse_event = p_collapse_event
        row.expected_hours_to_peak = expected_hours_to_peak
        row.expected_hours_to_collapse = expected_hours_to_collapse
        row.expected_peak_gain_pct = expected_peak_gain_pct
        row.event_cap_hours = event_cap_hours
        row.calibration_bucket = calibration_bucket
        row.calibrated = calibrated
        row.details = stamped_details
        row.observed_at = utc_now()
        return row
    row = models.Forecast(
        asset_id=asset_id,
        decision_ts=decision_ts,
        observed_at=utc_now(),
        p_ignition_24h=p_event,
        p_collapse_24h=p_collapse_event,
        p_event=p_event,
        p_collapse_event=p_collapse_event,
        expected_hours_to_peak=expected_hours_to_peak,
        expected_hours_to_collapse=expected_hours_to_collapse,
        expected_peak_gain_pct=expected_peak_gain_pct,
        event_cap_hours=event_cap_hours,
        calibration_bucket=calibration_bucket,
        calibrated=calibrated,
        details=stamped_details,
        model_version=model_version,
    )
    session.add(row)
    session.flush()
    return row


def queued_write[T](fn: Callable[[Session], T], *, timeout: float | None = None) -> T:
    """Run ``fn(session)`` as one serialized write transaction on the writer thread.

    This is the preferred write path for contended writers: the callable runs on
    the process-wide write queue's dedicated thread (see :mod:`storage.write_queue`),
    so concurrent threads never wedge on SQLite's single write lock. ``fn`` may
    ``session.flush()`` but must not commit/rollback/close the session — the queue
    owns the transaction boundary — and must return plain data (ids, dicts,
    primitives), never live ORM instances, which stay bound to the writer
    thread's session.

    Raises :class:`storage.write_queue.WriteQueueNotRunning` when the queue was
    never started (``engine/run.py`` starts it with the engine lifecycle).
    """
    from storage.write_queue import (
        require_write_queue,  # noqa: PLC0415 - lazy, avoids import cycle.
    )

    return require_write_queue().submit_sync(fn, timeout=timeout)


def record_health(
    session: Session,
    *,
    component: str,
    state: str,
    message: str | None = None,
    freshness_sec: float | None = None,
    lag_sec: float | None = None,
    error_count: int = 0,
    ts: datetime | None = None,
) -> models.SystemHealth | None:
    """Persist a SystemHealth telemetry row.

    When the process-wide write queue (:mod:`storage.write_queue`) is running
    and the caller is not the writer thread itself, the row is routed through
    the queue instead of the passed session, so health telemetry never contends
    for SQLite's single write lock. Routing is fire-and-forget: the row commits
    in its own transaction on the writer thread and this call returns None.
    When no queue is running (tests, CLIs, direct-DB scripts) the row is written
    directly on ``session`` exactly as before and returned.
    """
    from storage.write_queue import get_write_queue  # noqa: PLC0415 - lazy, avoids import cycle.

    write_queue = get_write_queue()
    if write_queue is not None and not write_queue.is_writer_thread():
        # Health telemetry must never block a scan on a busy writer: submit
        # fire-and-forget, falling back to the direct write if submission fails
        # (e.g. the queue is mid-shutdown).
        try:
            write_queue.submit(
                lambda wsession: record_health(
                    wsession,
                    component=component,
                    state=state,
                    message=message,
                    freshness_sec=freshness_sec,
                    lag_sec=lag_sec,
                    error_count=error_count,
                    ts=ts or utc_now(),
                )
            )
            return None
        except Exception:  # noqa: BLE001 - fall through to the direct write.
            pass
    row = models.SystemHealth(
        component=component,
        ts=ts or utc_now(),
        freshness_sec=freshness_sec,
        lag_sec=lag_sec,
        error_count=error_count,
        state=state,
        message=message,
    )
    try:
        with session.begin_nested():
            session.add(row)
            session.flush()
    except IntegrityError:
        # (component, ts) is unique, and two health writes for one component
        # can land in the same clock tick: Windows datetime.now() granularity
        # is ~15ms, so back-to-back passes (e.g. the calibration-gap check,
        # which records a row every pass) collide deterministically there.
        # Health telemetry must never crash the path recording it, so merge
        # into the row that won the tick: same component, same instant, the
        # latest state wins. The savepoint rollback leaves the caller's
        # transaction intact.
        if row in session.new:
            session.expunge(row)
        existing = session.scalar(
            select(models.SystemHealth).where(
                models.SystemHealth.component == component,
                models.SystemHealth.ts == row.ts,
            )
        )
        if existing is None:
            raise
        existing.freshness_sec = freshness_sec
        existing.lag_sec = lag_sec
        existing.error_count = error_count
        existing.state = state
        existing.message = message
        session.flush()
        return existing
    return row


def latest_features_for_asset(
    session: Session, asset_id: int, decision_ts: datetime
) -> dict[str, models.Feature]:
    rows = session.scalars(
        select(models.Feature).where(
            models.Feature.asset_id == asset_id,
            models.Feature.decision_ts == decision_ts,
        )
    ).all()
    return {row.feature_name: row for row in rows}


def latest_scores(
    session: Session,
    *,
    limit: int = 50,
    include_black: bool = False,
    order_by: str = "research_priority",
) -> list[models.Score]:
    latest_ts = session.scalar(select(func.max(models.Score.decision_ts)))
    if latest_ts is None:
        return []
    stmt = select(models.Score).where(models.Score.decision_ts == latest_ts)
    if not include_black:
        stmt = stmt.where(models.Score.risk_band != "BLACK")
    order_columns = {
        "hype": models.Score.hype,
        "research_priority": models.Score.research_priority,
        "confidence": models.Score.confidence,
        "risk": models.Score.risk,
        "exit_risk": models.Score.exit_risk,
        "uncertainty": models.Score.uncertainty,
    }
    stmt = stmt.order_by(desc(order_columns.get(order_by, models.Score.research_priority)))
    return list(session.scalars(stmt.limit(limit)))


def record_scan_result(
    session: Session,
    *,
    ts: datetime,
    duration_sec: float | None = None,
    pairs: int = 0,
    profiles: int = 0,
    scores: int = 0,
    ignition_events: int = 0,
    fingerprints: int = 0,
    forecasts: int = 0,
    lifecycle: int = 0,
    narrative: int = 0,
    mempool: int = 0,
    lp_removals: int = 0,
    prelaunch: int = 0,
    catalysts: int = 0,
    archive: int = 0,
    ntfy_sent: int = 0,
    rpc_pool_notifications: int = 0,
    rpc_pool_snapshots: int = 0,
    state: str = "ok",
    error_message: str | None = None,
    details: dict[str, Any] | None = None,
) -> models.ScanResult:
    row = models.ScanResult(
        ts=ts,
        duration_sec=duration_sec,
        pairs=pairs,
        profiles=profiles,
        scores=scores,
        ignition_events=ignition_events,
        fingerprints=fingerprints,
        forecasts=forecasts,
        lifecycle=lifecycle,
        narrative=narrative,
        mempool=mempool,
        lp_removals=lp_removals,
        prelaunch=prelaunch,
        catalysts=catalysts,
        archive=archive,
        ntfy_sent=ntfy_sent,
        rpc_pool_notifications=rpc_pool_notifications,
        rpc_pool_snapshots=rpc_pool_snapshots,
        state=state,
        error_message=error_message,
        details=details or {},
    )
    session.add(row)
    session.flush()
    return row


def latest_scan_result(session: Session) -> models.ScanResult | None:
    return session.scalar(select(models.ScanResult).order_by(desc(models.ScanResult.ts)).limit(1))


def latest_health(session: Session, *, limit: int | None = None) -> list[models.SystemHealth]:
    """Return the latest health row per component.

    No limit by default: truncating this list silently drops components from
    ``/health``, and a dropped row (e.g. the ``outcome_labels`` backlog) can
    hide degraded state. Callers that only need a bounded sample pass
    ``limit`` explicitly.
    """
    sub = (
        select(models.SystemHealth.component, func.max(models.SystemHealth.ts).label("max_ts"))
        .group_by(models.SystemHealth.component)
        .subquery()
    )
    stmt = (
        select(models.SystemHealth)
        .join(
            sub,
            and_(
                models.SystemHealth.component == sub.c.component,
                models.SystemHealth.ts == sub.c.max_ts,
            ),
        )
        .order_by(models.SystemHealth.component)
    )
    if limit is not None:
        stmt = stmt.limit(limit)
    return list(session.scalars(stmt))


def latest_watchdog_timeouts(session: Session, *, limit: int = 20) -> list[models.SystemHealth]:
    """Recent engine phase-watchdog alarms (most recent first).

    These are the ``red`` rows recorded by ``engine/run.py`` when a blocking
    phase (retention / forecast / parity / nightcrawler / data-lake) exceeded
    its watchdog deadline and was abandoned. Identified by the message shape
    ``*watchdog timeout; pass abandoned, engine loop continuing``. Surfaced in
    Feed Health and the Archive & Retention view.
    """
    return list(
        session.scalars(
            select(models.SystemHealth)
            .where(models.SystemHealth.message.like("%watchdog timeout; pass abandoned%"))
            .order_by(desc(models.SystemHealth.ts))
            .limit(limit)
        )
    )


def assets_for_ids(session: Session, asset_ids: Iterable[int]) -> dict[int, models.Asset]:
    ids = list(asset_ids)
    if not ids:
        return {}
    return {
        asset.id: asset
        for asset in session.scalars(select(models.Asset).where(models.Asset.id.in_(ids))).all()
    }


_CODE_SHA: str | None = None


def _code_sha() -> str:
    """git HEAD for prediction records, resolved once per process."""
    global _CODE_SHA
    if _CODE_SHA is None:
        try:
            sha = (
                subprocess.run(
                    ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
                ).stdout.strip()
                or "unknown"
            )
        except Exception:  # noqa: BLE001
            sha = "unknown"
        _CODE_SHA = (sha + "0" * 40)[:40]
    return _CODE_SHA


# Any setting whose name matches this is treated as a credential and kept out
# of the config fingerprint (C1): ``*_key``, ``*_secret``, ``*_token``,
# ``*password*`` and ``*signer*`` cover the provider keys plus future additions
# without maintaining a hand-written list.
_SECRET_SETTING_NAME = re.compile(r"secret|key|token|password|signer|hash", re.IGNORECASE)


def _config_fingerprint_input() -> str:
    """JSON input hashed into ``config_sha256``; secrets are excluded by name."""
    from common.config import get_settings  # noqa: PLC0415 - lazy, avoids import cycle.

    settings_dict = {
        name: value
        for name, value in get_settings().model_dump(mode="json").items()
        if not _SECRET_SETTING_NAME.search(name)
    }
    return json.dumps(settings_dict, sort_keys=True, default=str)


def record_prediction(
    session: Session,
    *,
    asset_id: int,
    scored_at: datetime,
    evidence_ts: datetime,
    risk_band: str,
    risk_score: float,
    confidence: float | None,
    confidence_source: str,
    missing_features: dict | None = None,
) -> models.PredictionRecord:
    """Record a prediction for a token (append-only).

    Computes code_sha from git HEAD and config_sha256 from settings,
    then stores the PredictionRecord immutably.
    """
    code_sha = _code_sha()
    config_sha256 = hashlib.sha256(_config_fingerprint_input().encode()).hexdigest()

    record = models.PredictionRecord(
        asset_id=asset_id,
        scored_at=scored_at,
        evidence_ts=evidence_ts,
        risk_band=risk_band,
        risk_score=risk_score,
        confidence=confidence,
        confidence_source=confidence_source,
        missing_features=missing_features or {},
        code_sha=code_sha,
        config_sha256=config_sha256,
    )
    session.add(record)
    session.flush()
    return record
