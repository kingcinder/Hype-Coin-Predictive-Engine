from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from common.time import utc_now
from storage.database import Base


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class Chain(Base, TimestampMixin):
    __tablename__ = "chains"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    slug: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    vm_type: Mapped[str] = mapped_column(String(32), nullable=False)
    native_symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    finality_profile: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class Source(Base, TimestampMixin):
    __tablename__ = "sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False)
    tier: Mapped[str] = mapped_column(String(64), nullable=False)
    base_url: Mapped[str | None] = mapped_column(String(512))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class Asset(Base, TimestampMixin):
    __tablename__ = "assets"
    __table_args__ = (
        UniqueConstraint("chain_id", "address", name="uq_assets_chain_address"),
        Index("ix_assets_chain_symbol", "chain_id", "symbol"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    chain_id: Mapped[int] = mapped_column(ForeignKey("chains.id"), nullable=False)
    address: Mapped[str] = mapped_column(String(160), nullable=False)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str | None] = mapped_column(String(256))
    asset_type: Mapped[str] = mapped_column(String(64), default="token", nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String(64), default="raw_discovery", nullable=False)
    identity_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    website_url: Mapped[str | None] = mapped_column(String(1024))
    github_url: Mapped[str | None] = mapped_column(String(1024))


class MarketAnalysisRun(Base):
    __tablename__ = "market_analysis_runs"
    __table_args__ = (Index("ix_market_analysis_asset_generated", "asset_id", "generated_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    llm_model: Mapped[str | None] = mapped_column(String(128))
    narrative_status: Mapped[str] = mapped_column(String(32), nullable=False)
    evidence: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    narrative: Mapped[str] = mapped_column(Text, nullable=False, default="")
    risk_assessment: Mapped[str] = mapped_column(Text, nullable=False, default="")


class Contract(Base, TimestampMixin):
    __tablename__ = "contracts"
    __table_args__ = (UniqueConstraint("chain_id", "address", name="uq_contracts_chain_address"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    chain_id: Mapped[int] = mapped_column(ForeignKey("chains.id"), nullable=False)
    asset_id: Mapped[int | None] = mapped_column(ForeignKey("assets.id"))
    address: Mapped[str] = mapped_column(String(160), nullable=False)
    verified_flag: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    proxy_flag: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    implementation_address: Mapped[str | None] = mapped_column(String(160))
    deployer_wallet: Mapped[str | None] = mapped_column(String(160))
    bytecode_hash: Mapped[str | None] = mapped_column(String(128))
    abi_hash: Mapped[str | None] = mapped_column(String(128))
    observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class Venue(Base, TimestampMixin):
    __tablename__ = "venues"
    __table_args__ = (UniqueConstraint("name", "chain_id", name="uq_venues_name_chain"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    venue_type: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    chain_id: Mapped[int | None] = mapped_column(ForeignKey("chains.id"))
    official_url: Mapped[str | None] = mapped_column(String(512))


class Pool(Base, TimestampMixin):
    __tablename__ = "pools"
    __table_args__ = (UniqueConstraint("chain_id", "address", name="uq_pools_chain_address"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    chain_id: Mapped[int] = mapped_column(ForeignKey("chains.id"), nullable=False)
    address: Mapped[str] = mapped_column(String(192), nullable=False)
    dex_id: Mapped[str] = mapped_column(String(128), nullable=False)
    base_asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    quote_asset_id: Mapped[int | None] = mapped_column(ForeignKey("assets.id"))
    created_at_source: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Pair(Base, TimestampMixin):
    __tablename__ = "pairs"
    __table_args__ = (
        UniqueConstraint(
            "venue_id", "base_asset_id", "quote_asset_id", "pool_id", name="uq_pairs_natural"
        ),
        Index("ix_pairs_base_asset", "base_asset_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    venue_id: Mapped[int] = mapped_column(ForeignKey("venues.id"), nullable=False)
    chain_id: Mapped[int] = mapped_column(ForeignKey("chains.id"), nullable=False)
    base_asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    quote_asset_id: Mapped[int | None] = mapped_column(ForeignKey("assets.id"))
    pool_id: Mapped[int | None] = mapped_column(ForeignKey("pools.id"))
    created_at_source: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class RetentionRun(Base):
    """One retention-autopilot pass: lake totals and growth vs the previous run.

    The autopilot runs compaction + pruning on a configurable cadence and
    records the Parquet lake's size here so Feed Health can report how fast the
    evidence lake is growing (``growth_bytes`` / ``growth_pct`` since the
    previous retention pass)."""

    __tablename__ = "retention_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    partitions: Mapped[int] = mapped_column(Integer, nullable=False)
    archived_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    byte_size: Mapped[int] = mapped_column(Integer, nullable=False)
    compacted: Mapped[int] = mapped_column(Integer, nullable=False)
    pruned: Mapped[int] = mapped_column(Integer, nullable=False)
    growth_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    growth_pct: Mapped[float | None] = mapped_column(Float)
    duration_sec: Mapped[float | None] = mapped_column(Float)


class FeatureRetentionRun(Base):
    """One features-table retention pass: rows before/after and keys kept.

    The features-table pruner (``ops.features_retention``) runs on a
    configurable cadence and records each pass here so Feed Health can
    report how fast the features table is shrinking/growing and the
    ``--check-due`` gate can tell whether a pass is due. A dry-run pass
    records the would-be pruned count with ``dry_run=True`` and deletes
    nothing."""

    __tablename__ = "feature_retention_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    rows_before: Mapped[int] = mapped_column(Integer, nullable=False)
    rows_after: Mapped[int] = mapped_column(Integer, nullable=False)
    rows_pruned: Mapped[int] = mapped_column(Integer, nullable=False)
    keys_kept: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_sec: Mapped[float | None] = mapped_column(Float)
    dry_run: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    error: Mapped[str | None] = mapped_column(Text)


class ScoreDriftRun(Base):
    """One persisted-drift probe measurement — the trend-series point.

    Each probe that produces a comparable sample (``compared >= 2``) appends
    a row here with the pure-numpy KS D/p, the persisted-vs-live distinct-
    value quantization ratio, and the mean per-token |delta|, so divergence
    is visible *growing* over time instead of only the latest ntfy page /
    health row. Rows are pruned to the newest ``SCORE_DRIFT_RUNS_KEEP`` on
    every probe — the table is a bounded trend series, not an archive.
    """

    __tablename__ = "score_drift_runs"
    __table_args__ = (Index("ix_score_drift_runs_run_ts", "run_ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    sampled: Mapped[int] = mapped_column(Integer, nullable=False)
    compared: Mapped[int] = mapped_column(Integer, nullable=False)
    ks_d: Mapped[float] = mapped_column(Float, nullable=False)
    ks_p: Mapped[float] = mapped_column(Float, nullable=False)
    distinct_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    mean_abs_delta: Mapped[float] = mapped_column(Float, nullable=False)
    distinct_persisted: Mapped[int] = mapped_column(Integer, nullable=False)
    distinct_live: Mapped[int] = mapped_column(Integer, nullable=False)
    no_features: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    errors: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)


class ParityMismatch(Base):
    """One lake-vs-SQL divergence recorded by a parity run.

    Point-in-time evidence for operators: the run timestamp, the comparison
    decision hour, the asset, the feature, the SQL value, the lake value, and
    which side (if either) was missing — so divergence *history* can be
    reviewed instead of only the latest ntfy page.
    """

    __tablename__ = "parity_mismatches"
    __table_args__ = (
        Index("ix_parity_mismatch_run_ts", "run_ts"),
        Index("ix_parity_mismatch_decision_ts", "decision_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    decision_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    asset_id: Mapped[int | None] = mapped_column(ForeignKey("assets.id"))
    symbol: Mapped[str | None] = mapped_column(String(64))
    feature_name: Mapped[str] = mapped_column(String(128), nullable=False)
    sql_value: Mapped[float | None] = mapped_column(Float)
    lake_value: Mapped[float | None] = mapped_column(Float)
    sql_missing: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    lake_missing: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)


class RawEvidenceItem(Base):
    __tablename__ = "raw_evidence_items"
    __table_args__ = (
        UniqueConstraint("source_id", "content_hash", name="uq_raw_evidence_source_hash"),
        Index("ix_raw_evidence_observed_at", "observed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False)
    source_tier: Mapped[str] = mapped_column(String(64), nullable=False)
    url_hash: Mapped[str | None] = mapped_column(String(128))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    effective_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    raw_path: Mapped[str | None] = mapped_column(String(1024))
    content_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ArchiveManifest(Base):
    """One row per Parquet partition written by the ops/archive compactor."""

    __tablename__ = "archive_manifests"
    __table_args__ = (UniqueConstraint("object_key", name="uq_archive_manifest_object_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    object_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    partition_year: Mapped[int] = mapped_column(Integer, nullable=False)
    partition_month: Mapped[int] = mapped_column(Integer, nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    byte_size: Mapped[int] = mapped_column(Integer, nullable=False)
    # SHA-256 hex of the exact bytes written for this partition, captured at
    # write time. Lets operators verify a stored object against the manifest
    # instead of discovering bit-rot only on the next read (after prune).
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    first_observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class MarketSnapshot(Base):
    __tablename__ = "market_snapshots"
    __table_args__ = (
        UniqueConstraint("pair_id", "ts", "source_id", name="uq_market_pair_ts_source"),
        Index("ix_market_pair_ts", "pair_id", "ts"),
        Index("ix_market_observed_at", "observed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pair_id: Mapped[int] = mapped_column(ForeignKey("pairs.id"), nullable=False)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    open: Mapped[float | None] = mapped_column(Float)
    high: Mapped[float | None] = mapped_column(Float)
    low: Mapped[float | None] = mapped_column(Float)
    close: Mapped[float | None] = mapped_column(Float)
    price_usd: Mapped[float | None] = mapped_column(Float)
    volume_usd: Mapped[float | None] = mapped_column(Float)
    buys: Mapped[int | None] = mapped_column(Integer)
    sells: Mapped[int | None] = mapped_column(Integer)
    trades: Mapped[int | None] = mapped_column(Integer)
    raw_evidence_id: Mapped[int | None] = mapped_column(ForeignKey("raw_evidence_items.id"))


class LiquiditySnapshot(Base):
    __tablename__ = "liquidity_snapshots"
    __table_args__ = (
        UniqueConstraint("pool_id", "ts", "source_id", name="uq_liquidity_pool_ts_source"),
        Index("ix_liquidity_pool_ts", "pool_id", "ts"),
        Index("ix_liquidity_observed_at", "observed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pool_id: Mapped[int] = mapped_column(ForeignKey("pools.id"), nullable=False)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    reserve_base: Mapped[float | None] = mapped_column(Float)
    reserve_quote: Mapped[float | None] = mapped_column(Float)
    reserve_usd: Mapped[float | None] = mapped_column(Float)
    lp_concentration_hhi: Mapped[float | None] = mapped_column(Float)
    raw_evidence_id: Mapped[int | None] = mapped_column(ForeignKey("raw_evidence_items.id"))


class Holder(Base):
    __tablename__ = "holders"
    __table_args__ = (
        UniqueConstraint(
            "asset_id", "wallet_address", "ts", "source_id", name="uq_holders_asset_wallet_ts"
        ),
        Index("ix_holders_asset_ts", "asset_id", "ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    wallet_address: Mapped[str] = mapped_column(String(192), nullable=False)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    balance: Mapped[float] = mapped_column(Float, nullable=False)
    pct_supply: Mapped[float | None] = mapped_column(Float)


class WalletCluster(Base, TimestampMixin):
    __tablename__ = "wallet_clusters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    method_version: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class WalletClusterMember(Base):
    __tablename__ = "wallet_cluster_members"
    __table_args__ = (
        UniqueConstraint("cluster_id", "wallet_address", name="uq_wallet_cluster_member"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    cluster_id: Mapped[int] = mapped_column(ForeignKey("wallet_clusters.id"), nullable=False)
    wallet_address: Mapped[str] = mapped_column(String(192), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="unknown", nullable=False)


class ContractFlag(Base):
    __tablename__ = "contract_flags"
    __table_args__ = (
        UniqueConstraint("contract_id", "ts", "flag_type", "source_id", name="uq_contract_flag"),
        Index("ix_contract_flags_contract_ts", "contract_id", "ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    contract_id: Mapped[int] = mapped_column(ForeignKey("contracts.id"), nullable=False)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    flag_type: Mapped[str] = mapped_column(String(128), nullable=False)
    severity: Mapped[str] = mapped_column(String(32), nullable=False)
    evidence_id: Mapped[int | None] = mapped_column(ForeignKey("raw_evidence_items.id"))
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class SocialMention(Base):
    __tablename__ = "social_mentions"
    __table_args__ = (Index("ix_social_mentions_asset_ts", "asset_id", "ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int | None] = mapped_column(ForeignKey("assets.id"))
    topic: Mapped[str | None] = mapped_column(String(256))
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    author_hash: Mapped[str | None] = mapped_column(String(128))
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    raw_ref: Mapped[str | None] = mapped_column(String(1024))


class NewsItem(Base):
    __tablename__ = "news_items"
    __table_args__ = (UniqueConstraint("url_hash", name="uq_news_url_hash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    source_domain: Mapped[str] = mapped_column(String(256), nullable=False)
    title_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    url_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    official_flag: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    raw_evidence_id: Mapped[int | None] = mapped_column(ForeignKey("raw_evidence_items.id"))


class Catalyst(Base, TimestampMixin):
    __tablename__ = "catalysts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    catalyst_type: Mapped[str] = mapped_column(String(128), nullable=False)
    scheduled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)


class Feature(Base):
    __tablename__ = "features"
    __table_args__ = (
        UniqueConstraint(
            "asset_id", "decision_ts", "feature_name", name="uq_features_asset_ts_name"
        ),
        Index("ix_features_asset_decision", "asset_id", "decision_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    decision_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    feature_name: Mapped[str] = mapped_column(String(128), nullable=False)
    feature_value: Mapped[float] = mapped_column(Float, nullable=False)
    source_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    freshness_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    missing_flag: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    source_refs: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class SolanaSafetySnapshot(Base):
    __tablename__ = "solana_safety_snapshots"
    __table_args__ = (Index("ix_solana_safety_asset_observed", "asset_id", "observed_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    evidence: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class Score(Base):
    __tablename__ = "scores"
    __table_args__ = (
        UniqueConstraint(
            "asset_id", "decision_ts", "model_version", name="uq_scores_asset_ts_model"
        ),
        Index("ix_scores_research_priority", "decision_ts", "research_priority"),
        Index("ix_scores_risk_band", "risk_band"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    decision_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    hype: Mapped[float] = mapped_column(Float, nullable=False)
    ethos: Mapped[float] = mapped_column(Float, nullable=False)
    risk: Mapped[float] = mapped_column(Float, nullable=False)
    liquidity_access: Mapped[float] = mapped_column(Float, nullable=False)
    manipulation: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    uncertainty: Mapped[float] = mapped_column(Float, nullable=False)
    catalyst: Mapped[float] = mapped_column(Float, nullable=False)
    exit_risk: Mapped[float] = mapped_column(Float, nullable=False)
    research_priority: Mapped[float] = mapped_column(Float, nullable=False)
    risk_band: Mapped[str] = mapped_column(String(16), nullable=False)
    confidence_source: Mapped[str] = mapped_column(String(16), nullable=False, default="fallback")
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    # Ensemble weights in effect when this row was written ({"rule": ..,
    # "ml": .., "heuristic": ..}), recorded by the engine score path and
    # by scripts/rescore.py (migration 0042). The drift probe re-blends
    # with these stored weights so an hourly weight recalibration cannot
    # flip a healthy probe red. NULL for rows written before 0042 (the
    # probe then falls back to the current weights, as before).
    ensemble_weights: Mapped[dict[str, float] | None] = mapped_column(JSON, nullable=True)


class ScoreExplanation(Base):
    __tablename__ = "score_explanations"
    __table_args__ = (UniqueConstraint("score_id", name="uq_score_explanations_score"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    score_id: Mapped[int] = mapped_column(ForeignKey("scores.id"), nullable=False)
    drivers: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    risk_reasons: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    missing_features: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    changed_features: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class AlertTypeControl(Base):
    __tablename__ = "alert_type_controls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    alert_type: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    reenabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class Alert(Base):
    __tablename__ = "alerts"
    __table_args__ = (
        Index("ix_alerts_created_at", "created_at"),
        # Scoring checks for an existing alert on every new score and the
        # quality gate counts acknowledged alerts by type. Both lookups used
        # to full-scan the alert table, which grows by thousands of rows per
        # scan.
        Index("ix_alerts_asset_score_type", "asset_id", "score_id", "alert_type"),
        Index("ix_alerts_type_acked", "alert_type", "acked_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    score_id: Mapped[int | None] = mapped_column(ForeignKey("scores.id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    alert_type: Mapped[str] = mapped_column(String(128), nullable=False)
    threshold_version: Mapped[str] = mapped_column(String(128), nullable=False)
    score_snapshot_ref: Mapped[str | None] = mapped_column(String(256))
    state: Mapped[str] = mapped_column(String(32), default="open", nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    notified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    acked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ack_quality: Mapped[str | None] = mapped_column(String(32))
    snoozed_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class NotificationDigest(Base):
    """Durable once-per-UTC-day state for the ntfy event digest."""

    __tablename__ = "notification_digests"
    __table_args__ = (UniqueConstraint("digest_key", name="uq_notification_digest_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    digest_key: Mapped[str] = mapped_column(String(32), nullable=False)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    terminal_count: Mapped[int] = mapped_column(Integer, nullable=False)
    ignition_count: Mapped[int] = mapped_column(Integer, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Label(Base):
    __tablename__ = "labels"
    __table_args__ = (
        UniqueConstraint("asset_id", "ts", "label_type", name="uq_labels_asset_ts_type"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    label_type: Mapped[str] = mapped_column(String(128), nullable=False)
    label_value: Mapped[str] = mapped_column(String(256), nullable=False)
    label_source: Mapped[str] = mapped_column(String(128), nullable=False)


class IgnitionEvent(Base):
    __tablename__ = "ignition_events"
    __table_args__ = (
        UniqueConstraint("asset_id", "event_type", "ts", "source_id", name="uq_ignition_event"),
        Index("ix_ignition_events_asset_ts", "asset_id", "ts"),
        Index("ix_ignition_events_type_ts", "event_type", "ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class LiquidityRemovalEvent(Base):
    """On-chain LP burn/withdrawal evidence for early exit-risk scoring."""

    __tablename__ = "liquidity_removal_events"
    __table_args__ = (
        UniqueConstraint(
            "chain_slug",
            "tx_hash",
            "log_index",
            "event_kind",
            name="uq_liquidity_removal_chain_tx_log_kind",
        ),
        Index("ix_liquidity_removal_asset_ts", "asset_id", "ts"),
        Index("ix_liquidity_removal_observed_at", "observed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    pool_id: Mapped[int] = mapped_column(ForeignKey("pools.id"), nullable=False)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    chain_slug: Mapped[str] = mapped_column(String(32), nullable=False)
    event_kind: Mapped[str] = mapped_column(String(64), nullable=False)
    tx_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    log_index: Mapped[int] = mapped_column(Integer, nullable=False)
    block_number: Mapped[int] = mapped_column(Integer, nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.9, nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class LifecycleEvent(Base):
    """Hype-lifecycle state machine transitions (SEEDING -> ... -> COLLAPSE)."""

    __tablename__ = "lifecycle_events"
    __table_args__ = (
        UniqueConstraint(
            "asset_id", "phase", "ts", "event_type", name="uq_lifecycle_asset_phase_ts"
        ),
        Index("ix_lifecycle_asset_ts", "asset_id", "ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    phase: Mapped[str] = mapped_column(String(32), nullable=False)
    event_type: Mapped[str] = mapped_column(String(32), default="phase_transition", nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class FingerprintAssessment(Base):
    __tablename__ = "fingerprint_assessments"
    __table_args__ = (
        UniqueConstraint(
            "asset_id",
            "decision_ts",
            "model_version",
            name="uq_fingerprint_asset_ts_version",
        ),
        Index("ix_fingerprint_asset_ts", "asset_id", "decision_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    decision_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    recidivism_score: Mapped[float] = mapped_column(Float, nullable=False)
    matched_cluster_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    matched_wallet_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    matched_roles: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    matched_clusters: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)


class PrelaunchCandidate(Base):
    __tablename__ = "prelaunch_candidates"
    __table_args__ = (
        UniqueConstraint("asset_id", "decision_ts", "model_version", name="uq_prelaunch_asset_ts"),
        Index("ix_prelaunch_asset_ts", "asset_id", "decision_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    decision_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    priority_score: Mapped[float] = mapped_column(Float, nullable=False)
    drivers: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)


class Forecast(Base):
    __tablename__ = "forecasts"
    __table_args__ = (
        UniqueConstraint(
            "asset_id", "decision_ts", "model_version", name="uq_forecast_asset_ts_version"
        ),
        Index("ix_forecast_asset_ts", "asset_id", "decision_ts"),
        Index("ix_forecast_collapse", "decision_ts", "p_collapse_24h"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    decision_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    p_ignition_24h: Mapped[float] = mapped_column(Float, nullable=False)
    p_collapse_24h: Mapped[float] = mapped_column(Float, nullable=False)
    expected_hours_to_peak: Mapped[float | None] = mapped_column(Float)
    expected_hours_to_collapse: Mapped[float | None] = mapped_column(Float)
    # Event-based (v2) outputs, migration 0044: probability that the asset
    # makes a qualifying rise within the event cap, and the regressor's
    # expected peak gain for that event. Nullable — v1 rows leave them None.
    p_event: Mapped[float | None] = mapped_column(Float)
    expected_peak_gain_pct: Mapped[float | None] = mapped_column(Float)
    calibration_bucket: Mapped[str | None] = mapped_column(String(32))
    calibrated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    # Event-denominated fields (migration 0044; event-based redesign).
    # Populated ONLY on rows whose model_version is an event model
    # (Settings.forecast_event_model_version, "gbm-hist-v2-event"); NULL on
    # every legacy gbm-hist-v1 row, whose probabilities stay 24h-denominated
    # in p_ignition_24h / p_collapse_24h. On event rows the probabilities are
    # denominated over the censoring cap recorded in event_cap_hours (hours),
    # expected_hours_to_peak / expected_hours_to_collapse carry uncapped
    # event times (range up to the cap, not 24), and details carries
    # "horizon_semantics": "event_cap" plus "event_cap_hours". Readers must
    # key denomination off model_version — never read an event row's legacy
    # columns as 24h probabilities (the event writer mirrors the event
    # probabilities there only to satisfy their NOT NULL constraint).
    p_event: Mapped[float | None] = mapped_column(Float)
    p_collapse_event: Mapped[float | None] = mapped_column(Float)
    expected_peak_gain_pct: Mapped[float | None] = mapped_column(Float)
    event_cap_hours: Mapped[float | None] = mapped_column(Float)


class NarrativeCluster(Base):
    __tablename__ = "narrative_clusters"
    __table_args__ = (
        UniqueConstraint("cluster_key", name="uq_narrative_cluster_key"),
        Index("ix_narrative_clusters_last_seen", "last_seen_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    cluster_key: Mapped[str] = mapped_column(String(128), nullable=False)
    seed_topic: Mapped[str] = mapped_column(String(256), nullable=False)
    mention_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class SystemHealth(Base):
    __tablename__ = "system_health"
    __table_args__ = (
        UniqueConstraint("component", "ts", name="uq_system_health_component_ts"),
        Index("ix_system_health_component_ts", "component", "ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    component: Mapped[str] = mapped_column(String(128), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    freshness_sec: Mapped[float | None] = mapped_column(Float)
    error_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    lag_sec: Mapped[float | None] = mapped_column(Float)
    state: Mapped[str] = mapped_column(String(32), nullable=False)
    message: Mapped[str | None] = mapped_column(Text)


class RpcPoolSnapshot(Base):
    """Per-endpoint RPC state captured by the worker at the end of a scan."""

    __tablename__ = "rpc_pool_snapshots"
    __table_args__ = (
        UniqueConstraint("chain_slug", "url", "ts", name="uq_rpc_pool_snapshot"),
        Index("ix_rpc_pool_snapshots_chain_ts", "chain_slug", "ts"),
        Index("ix_rpc_pool_snapshots_url_ts", "url", "ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    chain_slug: Mapped[str] = mapped_column(String(32), nullable=False)
    url: Mapped[str] = mapped_column(String(1024), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    health: Mapped[float] = mapped_column(Float, nullable=False)
    consecutive_failures: Mapped[int] = mapped_column(Integer, nullable=False)
    down: Mapped[bool] = mapped_column(Boolean, nullable=False)
    last_probe_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_probe_ok: Mapped[bool | None] = mapped_column(Boolean)
    probe_count: Mapped[int] = mapped_column(Integer, nullable=False)
    probe_successes: Mapped[int] = mapped_column(Integer, nullable=False)
    probe_failures: Mapped[int] = mapped_column(Integer, nullable=False)
    probe_history: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    request_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    success_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class IngestionWatermark(Base):
    __tablename__ = "ingestion_watermarks"
    __table_args__ = (
        UniqueConstraint("source_id", "chain_id", "cursor_name", name="uq_watermark"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    chain_id: Mapped[int | None] = mapped_column(ForeignKey("chains.id"))
    cursor_name: Mapped[str] = mapped_column(String(128), nullable=False)
    cursor_value: Mapped[str | None] = mapped_column(String(512))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class ScanResult(Base):
    """One ingestion scan's pipeline stage counts and timing."""

    __tablename__ = "scan_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    duration_sec: Mapped[float | None] = mapped_column(Float)
    pairs: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    profiles: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    scores: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    ignition_events: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fingerprints: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    forecasts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    lifecycle: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    narrative: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    mempool: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    lp_removals: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    prelaunch: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    catalysts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    archive: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    ntfy_sent: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    rpc_pool_notifications: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    rpc_pool_snapshots: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="ok", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class BacktestRun(Base):
    __tablename__ = "backtest_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    cutoff_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    cutoff_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    git_sha: Mapped[str | None] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="running", nullable=False)


class BacktestResult(Base):
    __tablename__ = "backtest_results"
    __table_args__ = (
        UniqueConstraint(
            "run_id", "metric_name", "chain_slug", name="uq_backtest_result_metric_chain"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("backtest_runs.id"), nullable=False)
    metric_name: Mapped[str] = mapped_column(String(128), nullable=False)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    chain_slug: Mapped[str | None] = mapped_column(String(32))
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class WebhookConfig(Base, TimestampMixin):
    """Registered webhook endpoint for real-time alerts."""

    __tablename__ = "webhook_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    url: Mapped[str] = mapped_column(String(2048), nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    secret: Mapped[str | None] = mapped_column(String(256))
    event_types: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    cooldown_seconds: Mapped[int] = mapped_column(Integer, default=300, nullable=False)
    chain_filter: Mapped[str | None] = mapped_column(String(32))
    min_signal_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    last_dispatched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class WebhookDispatch(Base):
    """Record of a single webhook dispatch attempt."""

    __tablename__ = "webhook_dispatches"
    __table_args__ = (
        Index("ix_webhook_dispatches_config_ts", "webhook_config_id", "dispatched_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    webhook_config_id: Mapped[int] = mapped_column(ForeignKey("webhook_configs.id"), nullable=False)
    event_type: Mapped[str] = mapped_column(String(128), nullable=False)
    dispatched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    success: Mapped[bool] = mapped_column(Boolean, nullable=False)
    status_code: Mapped[int | None] = mapped_column(Integer)
    error_message: Mapped[str | None] = mapped_column(Text)
    duration_ms: Mapped[float | None] = mapped_column(Float)


class RiskOutcome(Base):
    """Tracks what actually happened to tokens after being scored at each risk band.

    One row per score — records the risk band at scoring time, then gets
    updated with the actual lifecycle outcome after the observation window
    elapses.  Feeds the adaptive risk calibrator.
    """

    __tablename__ = "risk_outcomes"
    __table_args__ = (
        Index("ix_risk_outcomes_score_id", "score_id"),
        Index("ix_risk_outcomes_risk_band", "risk_band"),
        Index("ix_risk_outcomes_scored_at", "scored_at"),
        # Append-only relabels add a v2 row per score, so uniqueness is per
        # (score, label_version), not per score.
        UniqueConstraint("score_id", "label_version", name="uq_risk_outcomes_score_label"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    score_id: Mapped[int] = mapped_column(ForeignKey("scores.id"), nullable=False)
    risk_band: Mapped[str] = mapped_column(String(16), nullable=False)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    lifecycle_phase_at_score: Mapped[str] = mapped_column(String(32), nullable=False)
    # Populated after the observation window elapses
    evaluated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Set when the observation window closed without a collapse/survival label.
    # The row stays auditable but is no longer retried as an unresolved backlog.
    censored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lifecycle_phase_at_eval: Mapped[str | None] = mapped_column(String(32))
    price_change_pct: Mapped[float | None] = mapped_column(Float)
    collapsed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    rugged: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    survived: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # Per-token ensemble feedback tracking — set when this outcome is
    # fed to the ensemble engine so it is never double-counted.
    ensemble_fed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # ML-specific prediction snapshot (ml_risk_band, ml_prediction) so the
    # ML scorer calibrates independently of the rule engine.
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    label_version: Mapped[str] = mapped_column(
        String(16), nullable=False, default="v1_unbounded", server_default="v1_unbounded"
    )
    # Set on append-only relabel copies: the v1 row this row corrects.
    correction_of: Mapped[int | None] = mapped_column(Integer)


class RiskCalibration(Base):
    """Persisted adaptive risk threshold calibration state."""

    __tablename__ = "risk_calibrations"
    __table_args__ = (Index("ix_risk_calibrations_version", "version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    calibrated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    # Calibrated score thresholds (replacing hardcoded values)
    yellow_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    orange_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    red_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    # ML-specific collapse-probability thresholds (0.0-1.0 scale), learned
    # directly from ML scorer outcomes (RiskOutcome.details["ml_risk_band"])
    # rather than bridged from rule-engine score thresholds.  Defaults match
    # the pre-calibration hardcoded probability band boundaries.
    # Per-reason weight adjustments learned from outcomes
    reason_weights: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    ml_yellow_threshold: Mapped[float] = mapped_column(Float, default=0.10, nullable=False)
    ml_orange_threshold: Mapped[float] = mapped_column(Float, default=0.30, nullable=False)
    ml_red_threshold: Mapped[float] = mapped_column(Float, default=0.50, nullable=False)
    # Precision metrics from the calibration window
    band_precisions: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    # Precision metrics for the ML-specific bands
    ml_band_precisions: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class RiskConfidenceCalibration(Base):
    """Versioned isotonic confidence map and its chronological evaluation."""

    __tablename__ = "risk_confidence_calibrations"
    __table_args__ = (Index("ix_risk_confidence_calibrations_active", "active", "trained_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(48), nullable=False)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    training_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    training_ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    validation_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    validation_sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    baseline_ece: Mapped[float | None] = mapped_column(Float)
    calibrated_ece: Mapped[float | None] = mapped_column(Float)
    x_points: Mapped[list[float]] = mapped_column(JSON, default=list, nullable=False)
    y_points: Mapped[list[float]] = mapped_column(JSON, default=list, nullable=False)
    yellow_threshold: Mapped[float | None] = mapped_column(Float)
    orange_threshold: Mapped[float | None] = mapped_column(Float)
    red_threshold: Mapped[float | None] = mapped_column(Float)
    active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class LLMCalibrationRecord(Base):
    """Tracks individual LLM prediction outcomes for adaptive weight calibration.

    Each row records one LLM prediction: what it predicted, what actually
    happened, and whether the LLM delta improved or degraded scoring accuracy.
    The calibrator aggregates these over a rolling window to adjust the
    ensemble weight dynamically.
    """

    __tablename__ = "llm_calibration_records"
    __table_args__ = (
        Index("ix_llm_cal_asset_ts", "asset_id", "prediction_ts"),
        Index("ix_llm_cal_prediction_ts", "prediction_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    score_id: Mapped[int | None] = mapped_column(ForeignKey("scores.id"))
    prediction_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    # LLM deltas applied
    hype_delta: Mapped[float] = mapped_column(Float, nullable=False)
    risk_delta: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_delta: Mapped[float] = mapped_column(Float, nullable=False)
    llm_weight_at_time: Mapped[float] = mapped_column(Float, nullable=False)
    # Base (rule-only) scores at prediction time
    base_hype: Mapped[float] = mapped_column(Float, nullable=False)
    base_risk: Mapped[float] = mapped_column(Float, nullable=False)
    base_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    # Final (LLM-adjusted) scores
    final_hype: Mapped[float] = mapped_column(Float, nullable=False)
    final_risk: Mapped[float] = mapped_column(Float, nullable=False)
    final_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    # Outcome: populated after observation window
    evaluated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    actual_risk_band: Mapped[str | None] = mapped_column(String(16))
    price_change_pct: Mapped[float | None] = mapped_column(Float)
    collapsed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # Did LLM delta improve accuracy? (evaluated vs base-only prediction)
    llm_improved: Mapped[bool | None] = mapped_column(Boolean)
    evaluation_details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class LLMCalibrationState(Base):
    """Persists the current adaptive LLM weight and calibration history."""

    __tablename__ = "llm_calibration_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    current_weight: Mapped[float] = mapped_column(Float, nullable=False)
    previous_weight: Mapped[float] = mapped_column(Float, nullable=False)
    weight_history: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    total_predictions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_improved: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_degraded: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_calibration_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class EnsembleState(Base):
    """Persists the adaptive ensemble weights and scorer accuracy history.

    Without this, ensemble weights reset to defaults (0.50/0.30/0.20) on
    every process restart.  This model stores the learned weights and
    per-scorer accuracy so the ensemble survives restarts and accumulates
    knowledge across scoring passes.
    """

    __tablename__ = "ensemble_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    current_weights: Mapped[dict[str, float]] = mapped_column(JSON, nullable=False)
    scorer_accuracy: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    calibration_buckets: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    weight_history: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    total_predictions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_recalibrated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class CrossSourceSignal(Base):
    """Records cross-source signal fusion results per asset.

    When multiple crawlers independently detect the same asset, this
    table records the fused confidence boost.  High corroboration
    across independent sources increases the ensemble's confidence
    in the signal.
    """

    __tablename__ = "cross_source_signals"
    __table_args__ = (
        Index("ix_cross_source_signals_asset_ts", "asset_id", "observed_at"),
        Index("ix_cross_source_signals_source_count", "source_count"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    source_count: Mapped[int] = mapped_column(Integer, nullable=False)
    sources: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    fusion_score: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_boost: Mapped[float] = mapped_column(Float, nullable=False)
    signal_agreement: Mapped[float] = mapped_column(Float, nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class PredictionRecord(Base):
    """Immutable per-score prediction snapshot for out-of-sample evaluation."""

    __tablename__ = "prediction_records"
    __table_args__ = (Index("ix_prediction_records_asset_scored_at", "asset_id", "scored_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    evidence_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    risk_band: Mapped[str] = mapped_column(String(16), nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float)
    confidence_source: Mapped[str] = mapped_column(String(16), nullable=False)
    missing_features: Mapped[dict | None] = mapped_column(JSON)
    code_sha: Mapped[str] = mapped_column(String(40), nullable=False)
    config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    calibration_snapshot_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class LedgerOpenPosition(Base):
    """An open position that can be reviewed/closed.

    Stores all the information about a paper-trade open position, including
    entry prices, stop/target, source signal, and the rules hash for audit.
    """

    __tablename__ = "ledger_open_positions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mode: Mapped[str] = mapped_column(String(8), nullable=False)
    mint: Mapped[str] = mapped_column(String(64), nullable=False)
    chain: Mapped[str] = mapped_column(String(16), nullable=False)
    source_signal: Mapped[str] = mapped_column(String(128), nullable=False)
    entry_quote_price: Mapped[Any] = mapped_column(Numeric(38, 18), nullable=False)
    entry_effective_price: Mapped[Any] = mapped_column(Numeric(38, 18), nullable=False)
    # Slippage-adjusted per-token price in the chain's native currency (SOL
    # on Solana) at entry. None for positions opened before the native
    # pricing fix -- their qty is the legacy scaled count
    # (net_sol / usd_price), not a token count, and they close on the USD
    # ratio. Its presence is the flag close_trade uses to pick the math.
    entry_price_native: Mapped[Any] = mapped_column(Numeric(38, 18), nullable=True)
    qty: Mapped[Any] = mapped_column(Numeric(38, 12), nullable=False)
    size_sol: Mapped[Any] = mapped_column(Numeric(30, 9), nullable=False)
    entry_fees_sol: Mapped[Any] = mapped_column(Numeric(30, 9), nullable=False)
    entry_slip_pct: Mapped[Any] = mapped_column(Numeric(10, 4), nullable=False)
    is_new_token: Mapped[bool] = mapped_column(Boolean, nullable=False)
    stop_pct: Mapped[Any] = mapped_column(Numeric(10, 4), nullable=False)
    target_pct: Mapped[Any] = mapped_column(Numeric(10, 4), nullable=True)
    time_stop_minutes: Mapped[Any] = mapped_column(Integer, nullable=True)
    stop_price: Mapped[Any] = mapped_column(Numeric(38, 18), nullable=False)
    target_price: Mapped[Any] = mapped_column(Numeric(38, 18), nullable=True)
    time_stop_at: Mapped[Any] = mapped_column(DateTime(timezone=True), nullable=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    price_source: Mapped[str] = mapped_column(String(32), nullable=False)
    price_source_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    candidate_evidence_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    why_entered: Mapped[str] = mapped_column(Text, nullable=False)
    rules_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class LedgerTrade(Base):
    """A closed trade with PnL realized.

    Stores a completed trade with entry and exit prices, fees, PnL, and
    exit reason for review and copy-trading analytics.
    """

    __tablename__ = "ledger_trades"
    __table_args__ = (
        Index("ix_ledger_trades_mint_opened", "mint", "opened_at"),
        Index("ix_ledger_trades_closed_at", "closed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mode: Mapped[str] = mapped_column(String(8), nullable=False)
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    closed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    mint: Mapped[str] = mapped_column(String(64), nullable=False)
    chain: Mapped[str] = mapped_column(String(16), nullable=False)
    source_signal: Mapped[str] = mapped_column(String(128), nullable=False)
    entry_price: Mapped[Any] = mapped_column(Numeric(38, 18), nullable=False)
    size_sol: Mapped[Any] = mapped_column(Numeric(30, 9), nullable=False)
    fees_sol: Mapped[Any] = mapped_column(Numeric(30, 9), nullable=False)
    slippage_sol: Mapped[Any] = mapped_column(Numeric(30, 9), nullable=False)
    stop_pct: Mapped[Any] = mapped_column(Numeric(10, 4), nullable=False)
    target_pct: Mapped[Any] = mapped_column(Numeric(10, 4), nullable=True)
    time_stop_minutes: Mapped[Any] = mapped_column(Integer, nullable=True)
    exit_price: Mapped[Any] = mapped_column(Numeric(38, 18), nullable=False)
    pnl_sol: Mapped[Any] = mapped_column(Numeric(30, 9), nullable=False)
    tx_signature: Mapped[str | None] = mapped_column(String(128))
    why_entered: Mapped[str] = mapped_column(Text, nullable=False)
    why_exited: Mapped[str] = mapped_column(Text, nullable=False)
    lesson: Mapped[str] = mapped_column(Text, nullable=False)
    candidate_evidence_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    price_source: Mapped[str] = mapped_column(String(32), nullable=False)
    price_source_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    rules_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    correction_of: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class LedgerReviewAck(Base):
    """A review acknowledgment for a ledger trade."""

    __tablename__ = "ledger_review_acks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    acked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    note: Mapped[str | None] = mapped_column(Text)


class LedgerScorecard(Base):
    """A scorecard snapshot for a trade or run."""

    __tablename__ = "ledger_scorecards"
    __table_args__ = (Index("ix_ledger_scorecards_created_at", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    mode: Mapped[str | None] = mapped_column(String(8))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)


class PriceEvidence(Base):
    """Captured price at the time a trade decision was made."""

    __tablename__ = "price_evidence"
    __table_args__ = (
        Index("ix_price_evidence_mint_ts", "mint", "source_ts"),
        Index("ix_price_evidence_trade_ref", "trade_ref"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mint: Mapped[str] = mapped_column(String(64), nullable=False)
    chain: Mapped[str] = mapped_column(String(16), nullable=False)
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    price: Mapped[Any] = mapped_column(Numeric(38, 18), nullable=False)
    price_source: Mapped[str] = mapped_column(String(32), nullable=False)
    source_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    trade_ref: Mapped[str | None] = mapped_column(String(64))


class LiveGateState(Base, TimestampMixin):
    __tablename__ = "live_gate_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(128), nullable=True)


class LiveFill(Base, TimestampMixin):
    __tablename__ = "live_fills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[str] = mapped_column(String(128), nullable=False)
    mint: Mapped[str] = mapped_column(String(64), nullable=False)
    chain: Mapped[str] = mapped_column(String(16), nullable=False)
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    price: Mapped[Any] = mapped_column(Numeric(38, 18), nullable=False)
    size_sol: Mapped[Decimal] = mapped_column(Numeric(30, 9), nullable=False)
    fee_sol: Mapped[Decimal] = mapped_column(Numeric(30, 9), nullable=False)
    slippage_pct: Mapped[Decimal] = mapped_column(Numeric(10, 4), nullable=False)
    tx_signature: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    ledger_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)


class TradeDivergence(Base, TimestampMixin):
    __tablename__ = "trade_divergence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    trade_ref: Mapped[str] = mapped_column(String(64), nullable=False)
    expected_price: Mapped[Any] = mapped_column(Numeric(38, 18), nullable=False)
    fill_price: Mapped[Any] = mapped_column(Numeric(38, 18), nullable=False)
    delta_pct: Mapped[Decimal] = mapped_column(Numeric(12, 4), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class FirstBuy(Base):
    __tablename__ = "first_buys"
    __table_args__ = (Index("ix_first_buys_asset_ts", "asset_id", "ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    wallet: Mapped[str] = mapped_column(String(64), nullable=False)
    size_usd: Mapped[Any] = mapped_column(Numeric(30, 9), nullable=True)
    seconds_after_pair_creation: Mapped[int | None] = mapped_column(Integer)
    is_tracked_wallet: Mapped[bool] = mapped_column(Boolean, nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class PairFirstWindowStats(Base):
    __tablename__ = "pair_first_window_stats"
    __table_args__ = (UniqueConstraint("asset_id", name="uq_pair_first_window_asset"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    window_minutes: Mapped[int | None] = mapped_column(Integer)
    buys: Mapped[int | None] = mapped_column(Integer)
    sells: Mapped[int | None] = mapped_column(Integer)
    buy_sell_ratio: Mapped[Any] = mapped_column(Numeric(18, 6), nullable=True)
    computed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DevWalletStats(Base):
    __tablename__ = "dev_wallet_stats"
    __table_args__ = (UniqueConstraint("asset_id", name="uq_dev_wallet_stats_asset"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    deployer: Mapped[str | None] = mapped_column(String(64))
    dev_holding_pct: Mapped[Any] = mapped_column(Numeric(10, 4), nullable=True)
    dev_sold: Mapped[bool | None] = mapped_column(Boolean)
    last_checked_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class HolderMetric(Base):
    __tablename__ = "holder_metrics"
    __table_args__ = (Index("ix_holder_metrics_asset_ts", "asset_id", "ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    top10_pct: Mapped[Any] = mapped_column(Numeric(10, 4), nullable=True)
    holder_count: Mapped[int | None] = mapped_column(Integer)
    holder_growth_per_hour: Mapped[Any] = mapped_column(Numeric(18, 6), nullable=True)


class CopyLog(Base):
    __tablename__ = "copy_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    wallet: Mapped[str] = mapped_column(String(64), nullable=False)
    mint: Mapped[str] = mapped_column(String(64), nullable=False)
    size_sol: Mapped[Decimal] = mapped_column(Numeric(30, 9), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    detail: Mapped[str | None] = mapped_column(Text)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
