from __future__ import annotations

import os
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal, get_args

from pydantic import (
    AliasChoices,
    Field,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

# Database URL override sources, highest precedence first. ``SERPENT_DB_PATH``
# is project-specific (a SQLite file path or a full ``scheme://`` URL);
# ``DATABASE_URL`` is the generic 12-factor connection URL. Both are resolved
# ONCE, into ``Settings.database_url`` at construction time (see
# ``apply_database_url_env_override`` below), so *every* consumer that reads
# ``settings.database_url`` — session_scope() users, alembic migrations,
# diagnose_retention's ``--db`` default, bootstrap_local's written config, the
# watchdog's sqlite checks — binds the effective URL, not a per-layer guess.


def _allows_none(annotation: object) -> bool:
    """Whether a field annotation accepts ``None`` (``X | None``/``Optional``)."""
    if annotation is type(None):
        return True
    return any(_allows_none(arg) for arg in get_args(annotation))


def secret_value(value: SecretStr | str | None) -> str | None:
    """Plaintext of a ``SecretStr`` field (or of a plain string set by a test).

    ``Settings`` stores credentials as ``SecretStr`` so ``repr``/logging and JSON
    dumps cannot leak them; call sites that must actually send a credential go
    through this helper.
    """
    if value is None:
        return None
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    return str(value)


def database_url_env_override() -> tuple[str, str] | None:
    """The env override for ``database_url`` as ``(source, effective_url)``.

    Mirror of the precedence the storage layer used to own:
    ``SERPENT_DB_PATH`` (project-specific) beats ``DATABASE_URL`` (generic
    12-factor) when both are set, and a bare filesystem path is normalized to
    a ``sqlite://`` URL (forward slashes on every OS so ``sqlite:////tmp/x.db``
    and ``sqlite:///C:/x.db`` parse; ``Path.as_posix`` emits no backslashes on
    Windows). Returns ``None`` when neither var is set, in which case the
    configured/default URL stands.

    Scope note: only *os.environ* is consulted — a ``DATABASE_URL`` line
    supplied via the ``.env`` file is folded into the URL by pydantic-settings
    but is outside this override (and therefore outside the boot warning in
    ``storage.database.make_engine``). Treat ``.env`` as deliberate
    configuration, not a throwaway redirect.
    """
    override = (os.environ.get("SERPENT_DB_PATH") or "").strip()
    if override:
        if "://" in override:
            return "SERPENT_DB_PATH", override
        return "SERPENT_DB_PATH", f"sqlite:///{Path(override).expanduser().as_posix()}"
    override = (os.environ.get("DATABASE_URL") or "").strip()
    if override:
        return "DATABASE_URL", override
    return None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    env: str = "local"
    log_level: str = "INFO"

    database_url: str = "postgresql+psycopg://serpent:serpent@localhost:5432/serpent"
    # Budget for session_scope(): warn when a session is held open longer
    # than this (seconds). See storage/database.py session_scope.
    session_scope_budget_seconds: float = 10.0
    # Hard bound (seconds) on establishing a new Postgres connection,
    # applied as psycopg connect_timeout by storage.database.make_engine.
    # Without a bound, an unreachable Postgres blocks the caller for the OS
    # TCP retransmit budget (minutes), wedging best-effort paths such as
    # the ensemble weight load. libpq treats values below 2 as 2, hence
    # ge=2. SQLite connects locally and is bounded by sqlite_busy_timeout_ms.
    database_connect_timeout_seconds: int = Field(default=5, ge=2, le=120)
    redis_url: str = "redis://localhost:6379/0"
    minio_endpoint: str = "http://localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: SecretStr = SecretStr("minioadmin")
    minio_bucket: str = "raw-evidence"

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"
    ui_host: str = "127.0.0.1"
    engine_allow_lan: bool = False
    # ── API authentication (H4) ──────────────────────────────────────────
    # Bearer-token gate for every API endpoint (HTTP + WebSocket). Set
    # ENGINE_API_TOKEN to a long random secret and send it as
    # ``Authorization: Bearer <token>`` on every request. When unset, every
    # request is refused with 403 (fail closed) unless
    # ENGINE_API_AUTH_BYPASS=1 is explicitly set. Non-loopback binds also
    # require ENGINE_ALLOW_LAN=1, a token, and bypass disabled.
    engine_api_token: SecretStr | None = None
    engine_api_auth_bypass: bool = False
    # SQLite busy timeout (ms) before a write gives up on a transient lock and
    # raises "database is locked". Higher than the SQLite default so genuine
    # intra-process write collisions (worker thread + API thread on one file)
    # wait instead of failing spuriously. Cross-process contention is handled
    # separately by the single-writer lock guard.
    sqlite_busy_timeout_ms: int = 30000

    # Streamlit GUI (single-command engine: `python -m engine`)
    ui_port: int = 8501
    ui_refresh_seconds: int = 30

    scan_interval_seconds: int = 300
    # Task 0 coverage gate: the share of forecasted/scored assets whose
    # forward windows must meet the label density rule
    # (forecast.labels.forward_evidence_sufficient) for the snapshot
    # pipeline to be considered healthy. scripts/snapshot_coverage_report.py
    # exits non-zero below this share.
    snapshot_coverage_min_pass_share: float = 0.80
    request_timeout_seconds: float = 20.0
    max_request_retries: int = 3

    # Ticket 1 (M1) feature staleness bounds: a market/liquidity snapshot
    # older than this at decision time is treated as missing rather than
    # presented as current, and a forecast older than its bound reads as
    # unknown instead of a frozen probability carried forward forever.
    feature_market_max_age_seconds: float = 7200.0
    feature_forecast_max_age_seconds: float = 93600.0
    # Task 5 net-inflow feature: reserve growth is measured against the
    # latest liquidity print at or before decision_ts minus this lookback.
    feature_net_inflow_lookback_hours: float = 1.0

    target_chains_csv: str = Field(
        default="solana,base,ethereum",
        validation_alias="TARGET_CHAINS",
    )
    solana_rpc_url: str = "https://api.mainnet-beta.solana.com"
    base_rpc_url: str = "https://base.meowrpc.com"
    ethereum_rpc_url: str = "https://eth.meowrpc.com"

    # curated free RPC endpoint pools per chain (blueprint §2): health-scored
    # rotation and automatic failover when a public endpoint rate-limits or dies
    rpc_pool_enabled: bool = True
    solana_rpc_pool_csv: str = (
        "https://api.mainnet-beta.solana.com,https://solana-rpc.publicnode.com"
    )
    base_rpc_pool_csv: str = (
        "https://base.meowrpc.com,"
        "https://gateway.tenderly.co/public/base,"
        "https://base-mainnet.public.blastapi.io,"
        "https://mainnet.base.org,"
        "https://base-rpc.publicnode.com"
    )
    ethereum_rpc_pool_csv: str = (
        "https://eth.meowrpc.com,"
        "https://rpc.mevblocker.io,"
        "https://ethereum-rpc.publicnode.com,"
        "https://eth.llamarpc.com,"
        "https://eth.drpc.org"
    )
    rpc_pool_failure_threshold: int = 2
    rpc_pool_recovery_health: float = 0.55
    rpc_pool_background_probe_enabled: bool = True
    rpc_pool_probe_interval_seconds: int = 300
    rpc_pool_alert_cooldown_seconds: int = 900

    helius_api_key: SecretStr | None = None
    alchemy_api_key: SecretStr | None = None
    # Optional Birdeye enhancement; without it the feed is skipped instead of
    # recording a 401 as a transient failure on every scan.
    birdeye_api_key: SecretStr | None = None
    quicknode_evm_rpc_url: str | None = None
    etherscan_api_key: SecretStr | None = None
    reddit_client_id: str | None = None
    reddit_client_secret: SecretStr | None = None

    # Minimum evaluated outcomes per risk band before the band→survival
    # confidence table is treated as validated (scoring/band_calibration.py).
    risk_confidence_band_min_samples: int = 30
    min_discovery_liquidity_usd: float = 15_000
    min_validated_liquidity_usd: float = 50_000
    min_liquid_momentum_usd: float = 250_000
    black_min_liquidity_usd: float = 15_000
    solana_holder_scan_limit: int = 1
    solana_holder_rpc_pause_seconds: float = 0.75
    # EVM holder snapshots via GoPlus's keyless token-security API, so the
    # per-chain scan limit stays small and the pause keeps the worker under the
    # free rate limit.
    evm_holder_scan_limit: int = 2
    evm_holder_rpc_pause_seconds: float = 20.0

    # radar: t0 ignition detection
    radar_ignition_pool_age_hours: int = 24
    min_ignition_liquidity_usd: float = 50_000
    radar_sniper_window_hours: int = 2
    radar_sniper_min_buys: int = 25
    radar_sniper_min_buy_sell_ratio: float = 2.5
    radar_withdrawal_window_hours: int = 24
    radar_withdrawal_drop_pct: float = 0.5
    radar_withdrawal_volume_fraction: float = 0.5
    radar_alert_quiet_hours: int = 24
    # on-chain LP burn/withdrawal watcher (EVM pair logs)
    liquidity_removal_watcher_enabled: bool = True
    liquidity_removal_lookback_blocks: int = 1_500
    liquidity_removal_max_pools: int = 200

    # fingerprint: syndicate recidivism
    fingerprint_min_cooccurrence: int = 2
    fingerprint_top_holders: int = 10
    fingerprint_learn_top_holders: int = 15
    recidivism_alert_threshold: float = 70.0

    # prelaunch queue
    prelaunch_alert_threshold: float = 60.0
    prelaunch_model_version: str = "prelaunch-rules-v1"

    # mempool: sub-minute t0 watchers
    mempool_enabled: bool = True
    mempool_burst_window_seconds: int = 120
    mempool_burst_min_txs: int = 15
    mempool_solana_poll_limit: int = 100
    evm_factory_addresses_csv: str = (
        "base:0x8909Dc15e40173Ff4699343b6eB8132c65e18eC6,"
        "ethereum:0x5C69bEe701ef814a2B6a3EDD4B1652CB9cc5aA6f"
    )
    evm_lookback_hours: int = 24

    # narrative radar
    narrative_crawl_enabled: bool = True
    narrative_cluster_threshold: float = 0.6
    narrative_cluster_sig_size: int = 64
    reddit_subreddits_csv: str = "CryptoCurrency,CryptoMoonShots,SolanaMemeCoins,BaseTokens"
    youtube_channels_csv: str = ""
    github_search_queries_csv: str = "solana token launch,base memecoin,erc20 launch"
    hf_trending_enabled: bool = True
    # Default crypto-news RSS feeds (all verified live 2026-11-20: each
    # returns HTTP 200 with 25-37 items). Empty the value to disable.
    rss_feed_urls_csv: str = (
        "https://www.coindesk.com/arc/outboundfeeds/rss,"
        "https://cointelegraph.com/rss,"
        "https://decrypt.co/feed"
    )
    narrative_endpoint_pool_enabled: bool = True
    narrative_background_probe_enabled: bool = True
    narrative_probe_interval_seconds: int = 300
    narrative_endpoint_failure_threshold: int = 2
    reddit_endpoint_pool_csv: str = "https://www.reddit.com,https://old.reddit.com"
    github_endpoint_pool_csv: str = "https://api.github.com"
    huggingface_endpoint_pool_csv: str = "https://huggingface.co"

    # telegram public-channel crawler (Telethon; free, one-time session login)
    telegram_enabled: bool = False
    telegram_api_id: int | None = None
    telegram_api_hash: SecretStr | None = None
    telegram_session_file: str = "telegram.session"
    telegram_channel_handles_csv: str = ""
    telegram_message_limit: int = 30
    telegram_rate_limit_pause_seconds: float = 2.0

    @field_validator("*", mode="before")
    @classmethod
    def _blank_optional_is_unset(cls, value: object, info: ValidationInfo) -> object:
        """Treat an empty ``KEY=`` line on an optional field as unset, not invalid.

        ``.env.example`` ships placeholder blanks for optional numbers and API
        keys (``TELEGRAM_API_ID``, ``LIVE_MAX_BANKROLL_SOL``, ``HELIUS_API_KEY``,
        …). Pydantic would otherwise raise a ``decimal_parsing`` error — aborting
        the whole engine — or hand consumers an empty ``SecretStr`` that looks
        configured. Fields that cannot be ``None`` are left untouched.
        """
        if not isinstance(value, str) or value.strip():
            return value
        field_name = info.field_name
        field = cls.model_fields.get(field_name) if field_name else None
        if field is not None and _allows_none(field.annotation):
            return None
        return value

    # ntfy.sh push notifier (free, no account on ntfy.sh)
    ntfy_enabled: bool = False
    ntfy_base_url: str = "https://ntfy.sh"
    ntfy_topic: str = ""
    ntfy_timeout_seconds: float = 10.0
    ntfy_backlog_hours: int = 24
    # Per-scan flush budget: the notifier stage runs inside the synchronous
    # scan, so its backlog retry must be bounded or a dead endpoint can eat
    # the scan cadence (2026-12-01: scans stretched to 4.5h on ~30s/push
    # timeouts against an unreachable endpoint, starving snapshot buckets).
    ntfy_flush_max_attempts: int = 100
    ntfy_flush_budget_seconds: float = 60.0
    ntfy_daily_digest_enabled: bool = True
    ntfy_alert_types_csv: str = (
        "ignition_detected,liquidity_withdrawal_warning,syndicate_recidivism,"
        "lifecycle_transition,phase_wedge_timeout,tracked_wallet_first_buy"
    )

    # archive & retention: Parquet compaction of raw evidence
    archive_enabled: bool = True
    archive_backend: str = "s3"  # "s3" (MinIO) or "local" (zero-container disk)
    archive_local_dir: str = "data/archive"
    archive_compact_after_hours: float = 72.0
    archive_retention_days: int = 90
    archive_batch_size: int = 5_000
    archive_prefix: str = "evidence"
    # assumed capacity cap for the lake (bytes); used by the Archive & Retention
    # view to project a disk-full horizon from recent growth. Tune to the real
    # volume for the local disk or MinIO bucket.
    archive_lake_max_bytes: int = 100 * 1024**3  # 100 GiB

    # retention autopilot: scheduled compaction + pruning + lake-growth report
    retention_autopilot_enabled: bool = True
    retention_cadence_hours: float = 24.0
    # Bound partition fan-out per pass to smooth compaction I/O.
    retention_max_partitions_per_pass: int = 1
    # retention budget alert: warn via ntfy when the projected lake growth
    # would fill ARCHIVE_LAKE_MAX_BYTES within this many days, then re-warn
    # at most once per cooldown window.
    retention_budget_alert_days: float = 14.0
    retention_budget_alert_cooldown_hours: float = 24.0
    retention_stale_warning_after_cycles: int = 3
    retention_stale_warning_cooldown_hours: float = 24.0
    retention_backlog_warning_threshold: int = 2
    retention_backlog_warning_cooldown_hours: float = 24.0
    # Retention watchdog: max wall-clock time for the retention *stage* inside
    # the engine loop before it is abandoned in a daemon thread and the loop
    # continues. The retention stage runs synchronously in the engine's main
    # thread, so a wedged pass (e.g. SQLite lock contention, or a hung
    # object-store/DuckDB call) would otherwise freeze the whole loop — no
    # further scans and no operational watchdog (WAL checkpoint / VACUUM /
    # failure tracking). A pass compacts at most
    # RETENTION_MAX_PARTITIONS_PER_PASS partitions of ARCHIVE_BATCH_SIZE rows,
    # so 10 minutes is generous yet bounded.
    retention_timeout_seconds: float = 600.0

    # features-table retention: prune feature rows the trainer,
    # validation harness, and live scoring no longer need. The policy is
    # label-anchored, not an arbitrary day count -- a row is kept only if
    # it is at a labeled key, in the pending/resolving window for a label
    # that has not landed yet, or at one of the latest two decision_ts per
    # asset (drift probe + _changed_features + API latest-per-asset).
    # See ops/features_retention.py for the full policy.
    features_retention_enabled: bool = True
    features_retention_cadence_hours: float = 24.0
    # Pending window: under event-based labels a point stays unresolved
    # until its event completes (confirmed peak / collapse) or the 1008h
    # censoring cap (forecast_event_cap_hours) hits; points younger than
    # this are kept if an entry price exists so the label seeder can
    # still label them when their event resolves -- minutes later for a
    # fast-lane event, weeks later for a slow build.
    features_retention_pending_hours: float = 1008.0
    # Resolving window: points older than the pending window but younger
    # than this, with an entry price AND future prices already inside the
    # event horizon, are awaiting the daily retrain's label seeder;
    # 1056h = the 1008h cap plus 48h (two missed-retrain days) of slack.
    features_retention_resolving_hours: float = 1056.0
    # Mission horizon: labelable keys (entry price AND forward prices in
    # the event horizon) younger than this are kept even with no label
    # row yet. Mission labels resolve only when an episode completes --
    # under event semantics as late as the 1008h cap -- so this matches
    # the resolving bound: cap + 48h seeder slack. Pruning these keys
    # first would destroy the mission training pool before its labels
    # exist. See Rule 6 in ops/features_retention.py.
    features_retention_mission_horizon_hours: float = 1056.0
    # Live paths need the latest N decision_ts per asset (drift probe
    # samples the latest; scoring._changed_features needs the previous).
    features_retention_latest_per_asset: int = 2
    # Safety cap: max rows deleted in one pass (0 = unlimited). The pass
    # deletes in id-range batches of FEATURES_RETENTION_BATCH_SIZE so it
    # never holds a long write lock against the live engine.
    features_retention_max_rows_per_pass: int = 0
    features_retention_batch_size: int = 20_000

    # Shared watchdog ceiling for the other blocking engine phases (seconds).
    # Each phase also owns a per-phase setting so an operator can tune an
    # outlier — e.g. a slow night-crawler fleet — without relaxing the rest;
    # they all default to PHASE_TIMEOUT_SECONDS. Any phase that stops making
    # progress (wedged DB lock, hung DuckDB/HTTP/LLM call) would otherwise run
    # synchronously in the main thread and freeze the whole loop the same way
    # the retention stage did.
    phase_timeout_seconds: float = 900.0
    forecast_timeout_seconds: float = phase_timeout_seconds
    parity_timeout_seconds: float = phase_timeout_seconds
    data_lake_timeout_seconds: float = phase_timeout_seconds
    nightcrawler_timeout_seconds: float = 1800.0

    # A wedged phase reports one red alarm on its first timeout, then *skips*
    # while the abandoned run is still in flight — which would leave it silent
    # for the whole wedge. After this many consecutive skips the phase re-alerts
    # (a fresh red watchdog row) so a long-running wedge keeps surfacing instead
    # of going dark; 0 disables re-alerting entirely.
    skip_alert_cycles: int = 20
    # Re-alert caps per wedge episode (a completed run — or an engine restart —
    # starts a fresh episode with fresh caps): SKIP_ALERT_MAX_ALERTS bounds how
    # many re-alert rows one episode may record, and SKIP_ALERT_MAX_MINUTES
    # bounds how long re-alerting continues, measured from the episode's first
    # skipped iteration. Whichever limit is hit first mutes further re-alerts
    # (an ``engine_stage_watchdog_skip_muted`` log marks the cutoff), so a phase
    # wedged for many SKIP_ALERT_CYCLES cycles eventually stops paging instead
    # of re-alerting forever. The initial timeout alarm and the live
    # ``watchdog.phases`` SSE state are never capped. Set either knob to 0 to
    # lift that cap (unlimited).
    skip_alert_max_alerts: int = 5
    skip_alert_max_minutes: float = 720.0

    # lake-vs-SQL parity CI: daily comparison of the DuckDB lake read path
    # against the live SQL path over the archived evidence, paging a mismatch
    # via ntfy. PARITY_COMPARE_HOURS_AGO is the decision-time horizon for the
    # comparison and must exceed ARCHIVE_COMPACT_AFTER_HOURS +
    # RETENTION_CADENCE_HOURS so every piece of evidence at the decision time
    # is provably inside the archived lake (the module clamps it upward
    # automatically).
    parity_enabled: bool = True
    parity_frequency_hours: float = 24.0
    parity_compare_hours_ago: float = 96.0
    parity_tolerance: float = 1e-3
    parity_max_assets: int = 0  # 0 = compare every asset
    parity_alert_threshold: int = 1  # page when mismatches >= this
    parity_alert_cooldown_hours: float = 24.0
    # How long per-mismatch divergence history is kept for review before each
    # parity run prunes it (bounded history, not just the latest ntfy page).
    parity_history_retention_days: float = 90.0

    # catalyst timetable
    catalyst_alert_hours: float = 72.0

    # data lake manager: signal scoring, label densification, webhook dispatch
    data_lake_enabled: bool = True
    data_lake_signal_batch_size: int = 500
    webhook_enabled: bool = True
    webhook_default_cooldown_seconds: int = 300
    webhook_http_timeout_seconds: float = 10.0
    # ── Webhook URL validation (H6 SSRF) ──────────────────────────────────
    # Registered webhook URLs must be http/https with no credentials, and the
    # resolved IP must be a public address (private/loopback/link-local/
    # multicast/reserved ranges are blocked). The same check runs at dispatch
    # time. Two operator escape hatches:
    # - WEBHOOK_URL_ALLOWLIST_CSV: comma-separated hostnames that are always
    #   permitted (exact, case-insensitive match), e.g. a local automation
    #   endpoint. Still requires http/https and no credentials.
    # - WEBHOOK_ALLOW_PRIVATE_HOSTS=1: allow private/loopback/link-local
    #   targets for homelab use. Off by default.
    webhook_url_allowlist_csv: str | None = None
    webhook_allow_private_hosts: bool = False

    # night crawlers: expanded data sources for the engine
    nightcrawler_enabled: bool = True
    nightcrawler_interval_minutes: int = 30
    nightcrawler_coingecko_enabled: bool = True
    # pump.fun HTTP is Cloudflare-blocked (challenge page on every call);
    # the signal is covered by the PumpPortal WebSocket feed instead.
    nightcrawler_pumpfun_enabled: bool = False
    nightcrawler_defillama_enabled: bool = True
    nightcrawler_whale_enabled: bool = True
    nightcrawler_explorer_enabled: bool = True
    # Social scraping stays off unless an operator explicitly opts in.
    nightcrawler_nitter_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "NIGHTCRAWLER_ENABLE_NITTER",
            "NIGHTCRAWLER_NITTER_ENABLED",
            "nightcrawler_nitter_enabled",
        ),
    )
    # Presale sources (PinkSale, CryptoRank) are Cloudflare-blocked;
    # the crawler returns [] on every run while burning HTTP calls.
    nightcrawler_presale_enabled: bool = False
    nightcrawler_cmc_enabled: bool = True
    cmc_api_key: SecretStr | None = None
    nightcrawler_farcaster_enabled: bool = True
    # Phase 8 fleet expansion: gas tracker, CoinPaprika, GitHub trending, X trends
    nightcrawler_gas_tracker_enabled: bool = True
    gas_tracker_solana_enabled: bool = True
    gas_tracker_pending_tx_enabled: bool = True
    nightcrawler_coinpaprika_enabled: bool = True
    nightcrawler_github_trending_enabled: bool = True
    # The old default ("crypto token memecoin created:>30d") matches zero
    # repos on GitHub search; the bare keyword is what returns results.
    github_trending_search_query: str = "memecoin"
    # Optional GitHub token raises the search API rate limit from 10 to 5000 req/h.
    github_token: SecretStr | None = None
    nightcrawler_x_trends_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "NIGHTCRAWLER_ENABLE_X_TRENDS",
            "NIGHTCRAWLER_X_TRENDS_ENABLED",
            "nightcrawler_x_trends_enabled",
        ),
    )
    x_trends_crypto_keywords_csv: str = (
        "BTC,crypto,bitcoin,ethereum,solana,token,memecoin,airdrop,presale,nft,defi,altcoin"
    )
    # Round 2 fleet expansion: pump.fun live launches, DexScreener boosts,
    # Google Trends narrative momentum
    nightcrawler_pump_portal_enabled: bool = True
    nightcrawler_dexscreener_trends_enabled: bool = True
    # Google Trends keyless endpoints (realtimetrends/dailytrends) return
    # 404 as of 2026-11-20; keep the crawler off until a working route exists.
    nightcrawler_google_trends_enabled: bool = False
    # M46: when the PumpPortal HTTP endpoint is empty/failing, fall back to a
    # short-lived live WebSocket tap. Disable for deterministic HTTP-only runs.
    pump_portal_ws_fallback_enabled: bool = True
    google_trends_geo: str = "US"
    farcaster_api_key: str | None = None
    farcaster_tracked_fids_csv: str = "365,fid:warpcast,fid:dwrk9611,fid:danielleecroft"
    farcaster_tracked_channels_csv: str = (
        "crypto,base,solana,meme-coins,nft,dao,defi,devs,token-launch,airdrops"
    )
    farcaster_search_queries_csv: str = (
        "token launch,new memecoin,presale live,dev activity,"
        "smart contract deploy,liquidity pool create,airdrop claim,"
        "NFT mint,DAO proposal,protocol upgrade,base chain launch,solana token"
    )

    # forecast layer
    forecast_enabled: bool = True
    forecast_forward_hours: int = 24
    forecast_ignition_threshold: float = 0.20
    # Entry-gate precondition (spec §3/§10): a newest forecast older than
    # this is stale — entry_validated reads False with a named reason
    # instead of evaluating stale rows as if they were current.
    forecast_max_staleness_hours: float = 6.0
    forecast_collapse_threshold: float = -0.70
    forecast_min_samples: int = 30
    # Event-based redesign: labels and forecasts resolve on EVENT
    # COMPLETION (confirmed peak / collapse), not at the end of a fixed
    # forward window. This is the censoring cap: an event still
    # unresolved 1008h (6 weeks) after its decision point is censored.
    # Every consumer that must outlive an open event -- retention
    # keep-rules, coverage scope, the decision-snapshot stage -- derives
    # its horizon from this cap, never from forecast_forward_hours.
    # (Single definition; S18's duplicate was deduped at integration.)
    forecast_event_cap_hours: int = 1008
    forecast_event_model_version: str = "gbm-hist-v2-event"
    forecast_event_min_samples: int = 30
    forecast_train_frequency_hours: int = 24
    forecast_drift_trailing_hours: int = 168
    forecast_drift_min_samples: int = 5
    forecast_drift_precision_margin: float = 0.15
    forecast_drift_min_precision: float = 0.4
    forecast_drift_cal_margin: float = 0.10
    forecast_drift_max_cal_error: float = 0.25
    forecast_drift_precision_fraction: float = 0.6
    forecast_drift_severe_precision: float = 0.2

    # Entry ranking (Task 5): wash-lite adjustment in
    # scoring/entry_rank.py. When volume_acceleration per unique buyer
    # exceeds entry_wash_volume_per_buyer, the row's buy_sell_ratio is
    # pulled toward 1.0 by entry_wash_downweight and the row is flagged.
    entry_wash_volume_per_buyer: float = 20.0
    entry_wash_downweight: float = 0.5

    # Social-presence prior (Task 13, spec §3 item 3): a candidate with
    # Telegram or website presence at first observation gets its
    # entry rank_sum multiplied by this factor (a prior, never a
    # standalone signal). Demotion rule: if the contingency
    # falsification (scripts/social_prior_falsification.py) measures
    # lift < 2x, this default becomes 1.0 and presence only breaks
    # exact rank_sum ties in rank_entry_cohort.
    entry_social_prior_multiplier: float = 1.25

    # Launch bundle-share gate (Task 12c, spec §3 item 4): a cohort
    # row whose same-block bundled share of launch-window buys reaches
    # this threshold is flagged on the EntryCandidate (informational
    # in v1 — the flag never alters the rank). NOT the funding-cluster
    # share: spec item 4's 40% governs the share of early float held
    # by wallets sharing a funding source, a different measure whose
    # build is deferred to its own timeframe. 0.30 here governs
    # same-block bundle share only; neither number is a typo for the
    # other.
    entry_bundle_share_threshold: float = 0.30

    # Harvest labels (Task 7, spec §4/§5): the executable episode.
    # harvest_theta: the harvest window reaches rows whose executable
    # value is within this fraction of the executable peak (at the 10%
    # reference size) while depth holds >= 50% of peak depth.
    harvest_theta: float = 0.125
    # Collapse-confirmation: price gives back this share of the peak
    # price, with no recovery to within
    # harvest_collapse_recovery_fraction of the peak inside 4h.
    harvest_collapse_drawdown_fraction: float = 0.50
    harvest_collapse_recovery_fraction: float = 0.20
    # Second leg: after a drawdown of this share from the prior EV
    # peak, a new EV peak above harvest_second_leg_multiple x the
    # prior peak flags a second leg (kept, never deleted).
    harvest_second_leg_multiple: float = 1.5
    harvest_second_leg_drawdown_fraction: float = 0.30

    # Exit-window labels (Task 17, spec §5/§8): at each reference
    # size's executable peak, exit is feasible only if the pool is
    # still trading — trailing volume at the peak row at or above
    # this share of the episode's peak trailing volume — and the
    # constant-product fill of f * D_peak against the depth there
    # implies slippage at or under this cap (percent).
    exit_window_volume_floor_share: float = 0.25
    exit_window_max_slippage_pct: float = 10.0
    # Cohort stage (Task 17): the cohort peak hazard at the position's
    # phase / hours-in-position counts as the exit policy's
    # structural-confirmation (completion) vote at or above this
    # hazard; it is a vote alongside failed-retest structure, never
    # a trigger that fires an exit alone.
    cohort_hazard_complete_threshold: float = 0.5

    # Exit policy (Task 9, spec §4): the rule-based exit ladder.
    # Rungs are forward-gain thresholds on entry price; each rung
    # sells exit_ladder_fraction of the ORIGINAL position, once.
    exit_ladder_rungs: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
    exit_ladder_fraction: float = 0.25
    # Pacing cap: one armed tranche's quote value may not exceed
    # this fraction of current quote depth (spec §4 layer 4: 10-15%).
    exit_max_depth_fraction: float = 0.125
    # EV trail: once active (armed, or all rungs hit), a giveback of
    # this fraction from the peak price exits the runner in full.
    exit_trail_fraction: float = 0.15
    # Arming: net-flow ratio at or below this threshold (flow
    # rollover) together with a unique-buyer stall arms the ladder.
    exit_nfr_arm_threshold: float = 0.0
    # Depth-paced tranche sizing. GATE (Task 15, binding): this may
    # default True only on a recorded depth-lead study PASS (median
    # depth lead > 0 on live episodes). The live study is UNMEASURED
    # (no reports/depth-lead-study-* artifact; see STATE.md Task 15),
    # so it ships False and armed tranches fall back to the ladder's
    # fixed fractions until the study clears it.
    exit_pacing_enabled: bool = False

    # Model persistence & comparison thresholds
    model_compare_precision_delta: float = 0.05
    model_compare_cal_delta: float = 0.05
    model_compare_severe_delta: float = 0.1
    model_max_versions: int = 5
    # Calibration-bias guard: when the real-only test calibration error
    # exceeds the blended (dense-label-inclusive) one by this much, emit a
    # notifier warning — dense-label interpolation may be masking true model
    # performance on observed outcomes.
    forecast_cal_gap_threshold: float = 0.10
    forecast_cal_gap_min_samples: float = 5
    forecast_cal_gap_cooldown_hours: float = 24
    # Gate forecast *usage* on the real-only test readout (not the blended one,
    # which dense-label interpolation can inflate): when the trained model is
    # untrustworthy on real observed samples — too few real test samples, or
    # real-only calibration error above a ceiling — don't emit production
    # forecasts and degrade to yellow health until the real-only numbers
    # recover. Off by default: enabling it can stop forecast production, so
    # turn it on deliberately.
    forecast_gate_on_real_metrics: bool = False
    forecast_gate_min_real_samples: float = 5
    forecast_gate_max_real_cal_error: float = 0.25

    # Alert quality guard: quiet a family after enough operator ratings show it
    # is mostly noise. An explicit re-enable control overrides the quieting.
    alert_quality_noise_floor: float = 0.25
    alert_quality_min_ratings: int = 5

    # Scheduled backtest autopilot: walk-forward run + drift detection every
    # 24h.  Compares headline metrics (precision@10, median forward return,
    # collapse rate) against the previous completed run and records a
    # ``backtest_drift`` SystemHealth component on meaningful degradation.
    backtest_autopilot_enabled: bool = True
    backtest_autopilot_interval_hours: float = 24.0
    backtest_lookback_days: int = 30
    backtest_autopilot_top_k: int = 10
    # Event-based grading cap for the scheduled backtest (was a 24h
    # forward window): decisions are graded by the event that followed
    # them over up to six weeks, with unresolved cases censored.
    # (Renamed from backtest_autopilot_forward_hours by S17; the S02-era
    # annotation -- bound is the 1008h event censoring cap, not a fixed
    # 24h forward slice -- follows the new name.)
    backtest_autopilot_event_cap_hours: int = 1008
    backtest_autopilot_feature_source: str = "sql"
    backtest_drift_precision_margin: float = 0.15  # precision@10 drop vs previous run
    backtest_drift_return_floor: float = -10.0  # median forward return below this = drift
    backtest_drift_collapse_rise: float = 0.15  # collapse-rate spike vs previous run

    # Score-distribution drift alarm: compares the risk distribution PERSISTED
    # in the scores table (what the GUI serves) against what the CURRENT live
    # formula yields when re-run over the same sampled feature vectors. A
    # formula change (e.g. the rescore migration) quantizes the stored risk to a
    # few bands while live computation is continuous; until a rescore lands, the
    # GUI silently serves stale scores. Each scan samples the latest decision
    # window, recomputes live scores for the same (asset, decision_ts) pairs,
    # and grades the divergence with a two-sample Kolmogorov-Smirnov D (pure
    # numpy — scipy is not a dependency), a distinct-value quantization ratio
    # (persisted distinct values / live distinct values; ~1 = same richness,
    # <<1 = stored scores collapsed to a handful of bands), and the mean |delta|
    # per token. Red records score_drift SystemHealth + a deduped score_drift
    # Alert and pages ntfy at most once per cooldown.
    score_drift_enabled: bool = True
    score_drift_sample_size: int = 300
    score_drift_min_samples: int = 10
    score_drift_ks_d_warn: float = 0.20
    score_drift_ks_d_red: float = 0.35
    score_drift_ks_p_red: float = 0.01  # K-S red also requires p below this
    score_drift_distinct_ratio_warn: float = 0.35
    score_drift_distinct_ratio_red: float = 0.15
    score_drift_mean_delta_warn: float = 5.0
    score_drift_mean_delta_red: float = 15.0
    score_drift_alert_cooldown_hours: float = 24.0
    # Bounded trend-history window: each probe appends a ``score_drift_runs``
    # row (KS D/p, distinct ratio, mean |delta|) and prunes rows beyond the
    # newest RUNS_KEEP, so the series shows divergence growing before it
    # crosses red without becoming an archive.
    score_drift_runs_keep: int = 5000
    # Watchdog ceiling for the score-drift phase inside the engine loop (it
    # re-runs live scores over a bounded sample each iteration, so even a
    # pathological feature block stays bounded).
    score_drift_timeout_seconds: float = 120.0

    # Risk outcome tracking: observation window for evaluating flagged tokens
    risk_outcome_window_hours: float = 48.0
    # Freshness gate for recording risk outcomes: a token whose last valid
    # market snapshot is older than this at scoring time gets no outcome
    # row (it is not a live prediction).  Prevents stale tokens fading to
    # DEAD inside their window from manufacturing collapse labels (v3).
    risk_outcome_max_snapshot_age_hours: float = 24.0
    # Price-change thresholds for the unknown-outcome fallback in ensemble
    # feedback: below drop = collapsed-like, above gain = survived-like.
    risk_outcome_price_drop_threshold: float = -0.5  # 50% drop
    risk_outcome_price_gain_threshold: float = 0.2  # 20% gain
    risk_calibration_frequency_hours: float = 24.0
    risk_calibration_min_samples: int = 10
    risk_confidence_calibration_min_samples: int = Field(default=100, ge=30)

    # Local LLM integration. ``llm_ollama_url`` remains as a deprecated
    # compatibility alias when ``LLM_BASE_URL`` is unset.
    llm_enabled: bool = True
    llm_provider: Literal["ollama", "openai_compat"] = "ollama"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b"
    llm_weight: float = 0.10  # ensemble weight for LLM layer
    llm_max_tokens_per_call: int = 512
    llm_batch_size: int = 10  # max tokens per batch predict call
    llm_timeout_seconds: float = Field(default=180.0, gt=0, le=900)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_circuit_breaker_failures: int = Field(default=3, ge=1, le=20)
    llm_circuit_breaker_seconds: float = Field(default=60.0, gt=0, le=3600)
    llm_predict_cache_ttl_seconds: float = 3600.0  # in-process TTL for on-demand /llm/predict

    # Adaptive LLM weight calibration: adjusts llm_weight dynamically based
    # on whether LLM predictions improve or degrade scoring accuracy over time.
    llm_calibration_enabled: bool = True
    llm_calibration_min_samples: int = 10  # min predictions before adjusting
    llm_calibration_window_hours: float = 168.0  # 7-day rolling window
    llm_calibration_step: float = 0.01  # weight adjustment per calibration pass
    llm_calibration_floor: float = 0.0  # minimum allowed LLM weight
    llm_calibration_ceiling: float = 0.30  # maximum allowed LLM weight
    llm_calibration_eval_hours: float = 48.0  # hours after prediction to evaluate

    model_version: str = "mvp-rules-v1"
    fingerprint_model_version: str = "cooccurrence-v1"
    forecast_model_version: str = "gbm-hist-v1"
    lifecycle_model_version: str = "lifecycle-rules-v1"
    # Where trained forecast model artifacts are persisted. Containerized
    # deployments override this to a path inside the data volume so models
    # survive container recreation (forecast/persistence.py reads it).
    model_artifact_dir: str = "models/forecast"

    @property
    def evm_factories(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for part in self.evm_factory_addresses_csv.split(","):
            part = part.strip()
            if not part:
                continue
            chain, _, address = part.partition(":")
            if chain and address:
                out.append((chain.strip().lower(), address.strip()))
        return out

    @property
    def reddit_subreddits(self) -> list[str]:
        return [part.strip() for part in self.reddit_subreddits_csv.split(",") if part.strip()]

    @property
    def youtube_channels(self) -> list[str]:
        return [part.strip() for part in self.youtube_channels_csv.split(",") if part.strip()]

    @property
    def github_search_queries(self) -> list[str]:
        return [part.strip() for part in self.github_search_queries_csv.split(",") if part.strip()]

    @property
    def narrative_endpoint_pools(self) -> dict[str, list[str]]:
        return {
            "reddit": [
                part.strip() for part in self.reddit_endpoint_pool_csv.split(",") if part.strip()
            ],
            "github": [
                part.strip() for part in self.github_endpoint_pool_csv.split(",") if part.strip()
            ],
            "huggingface": [
                part.strip()
                for part in self.huggingface_endpoint_pool_csv.split(",")
                if part.strip()
            ],
        }

    @property
    def ntfy_alert_types(self) -> list[str]:
        return [part.strip() for part in self.ntfy_alert_types_csv.split(",") if part.strip()]

    @property
    def telegram_channel_handles(self) -> list[str]:
        return [
            part.strip() for part in self.telegram_channel_handles_csv.split(",") if part.strip()
        ]

    @property
    def archive_backend_is_local(self) -> bool:
        return self.archive_backend.strip().lower() == "local"

    @model_validator(mode="after")
    def apply_local_single_profile(self) -> Settings:
        """Zero-container profile: SQLite + local Parquet archive.

        With ``env=local-single`` the whole engine runs on one machine with no
        Postgres/Redis/MinIO containers. The URL/backend are only swapped when
        they still hold their defaults, so an explicit override in the
        environment always wins.
        """
        if self.env == "local-single":
            # Only apply profile defaults for fields the operator did not set
            # explicitly (via init kwargs or environment variables).
            if "database_url" not in self.model_fields_set and database_url_env_override() is None:
                self.database_url = "sqlite:///serpent.db"
            if "archive_backend" not in self.model_fields_set:
                self.archive_backend = "local"
        return self

    @model_validator(mode="after")
    def apply_database_url_env_override(self) -> Settings:
        """Resolve the ``SERPENT_DB_PATH`` / ``DATABASE_URL`` override.

        Runs after the profile defaults so ``settings.database_url`` is the
        *effective* URL for every consumer. ``SERPENT_DB_PATH`` is
        project-specific and always wins when set — even over an explicit
        ``database_url=`` — exactly as the storage layer used to resolve it.
        ``DATABASE_URL`` yields to an explicit init kwarg (pydantic's
        ``init > env`` priority) but otherwise overrides the configured
        default/profile value. Either way, no consumer that reads
        ``settings.database_url`` can silently bypass the override, because
        the resolution now lives here rather than in the storage layer.
        """
        resolved = database_url_env_override()
        if resolved is None:
            return self
        source, url = resolved
        if source == "DATABASE_URL" and "database_url" in self.model_fields_set:
            return self  # explicit init kwarg beat the 12-factor var
        self.database_url = url
        return self

    @property
    def database_url_env(self) -> str | None:
        """Which env var overrides ``database_url`` (or None).

        Diagnostics can surface this so an operator can tell at a glance
        whether a run is bound to the configured DB, a 12-factor
        ``DATABASE_URL``, or a project-specific ``SERPENT_DB_PATH`` override.
        (The effective URL is always ``database_url``; this reports the
        override source in effect when no explicit value beat it.)
        """
        resolved = database_url_env_override()
        return resolved[0] if resolved is not None else None

    @property
    def farcaster_tracked_fids(self) -> list[str]:
        """Parsed list of FIDs to track.

        Entries may be bare numeric FIDs (``"365"``) or prefixed
        ``"fid:<label>"`` which is stripped to just the number.
        """
        out: list[str] = []
        for part in self.farcaster_tracked_fids_csv.split(","):
            part = part.strip()
            if not part:
                continue
            # Accept "fid:label" syntax — extract the numeric part
            if part.startswith("fid:"):
                part = part[4:].strip()
            if part:
                out.append(part)
        return out

    @property
    def farcaster_tracked_channels(self) -> list[str]:
        """Parsed list of Farcaster channel slugs to monitor.

        Entries may be bare slugs (``"crypto"``), prefixed with
        ``"channel:label"`` (stripped to just the slug), or use the
        ``/channel`` notation (leading slash removed).  All slugs are
        lowercased for consistency.
        """
        out: list[str] = []
        for part in self.farcaster_tracked_channels_csv.split(","):
            part = part.strip().lower()
            if not part:
                continue
            if part.startswith("channel:"):
                part = part[8:].strip()
            part = part.strip("/")
            if part:
                out.append(part)
        return out

    @property
    def rss_feed_urls(self) -> list[str]:
        return [part.strip() for part in self.rss_feed_urls_csv.split(",") if part.strip()]

    def rpc_pool_endpoints(self, chain_slug: str) -> list[str]:
        """Effective pool for a chain: the primary URL first, then the curated CSV.

        The primary is the operator's explicit override when one exists (e.g. a
        Helius key for Solana or QuickNode for EVM), otherwise the built-in
        default URL. Deduplicated, order preserved.
        """
        if chain_slug == "solana":
            csv = self.solana_rpc_pool_csv
        elif chain_slug == "base":
            csv = self.base_rpc_pool_csv
        elif chain_slug == "ethereum":
            csv = self.ethereum_rpc_pool_csv
        else:
            return []
        entries = [part.strip() for part in csv.split(",") if part.strip()]
        primary = self.rpc_url_for_chain(chain_slug)
        if primary and primary not in entries:
            entries.insert(0, primary)
        return entries

    # ── Ingestion: sub-hourly fast lane (separate from the forecast block) ──
    # Promoted assets are polled at minute cadence into market_snapshots so
    # sub-hourly events (45-minute ignitions) are resolvable. See
    # ingestion/fast_lane.py and docs section 7.
    fast_lane_enabled: bool = True
    fast_lane_poll_minutes: int = 5
    fast_lane_max_assets: int = 100
    fast_lane_quiet_demote_hours: float = 36.0
    fast_lane_trigger_gain: float = 0.10
    fast_lane_trigger_volume_multiple: float = 3.0
    fast_lane_trigger_p_event: float = 0.5

    # ── UNCONFIRMED defaults - needs user approval ──────────────────────
    # These are paper-trading defaults; the human may change them before
    # switching LIVE_TRADING_ENABLED=1.
    paper_bankroll_sol: Decimal = Decimal("10")
    risk_per_trade_pct: Decimal = Decimal("1")
    drawdown_review_pct: Decimal = Decimal("-10")
    trading_chain: str = "solana"
    gmgn_fee_pct_per_tx: Decimal = Decimal("1")
    slippage_pct_normal: Decimal = Decimal("30")
    slippage_pct_new_token: Decimal = Decimal("50")
    priority_fee_sol: Decimal = Decimal("0.001")
    new_token_age_minutes: int = 60
    trading_rules_path: str = "config/trading_rules.json"
    candidate_max_age_hours: int = 24
    live_trading_enabled: str = "0"
    live_max_bankroll_sol: Decimal | None = None
    live_daily_loss_limit_sol: Decimal | None = None
    live_max_risk_pct: Decimal = Decimal("1")
    gmgn_api_base: str = ""
    gmgn_api_key: SecretStr | None = None
    gmgn_wallet_address: str | None = None
    gmgn_signer_secret: SecretStr | None = None
    first_buy_window_minutes: int = 5
    # Fetch pool trades while a pair is inside its first-buy window so tracked
    # wallet buys can queue copy signals from real ingestion, not only the API.
    first_buy_trade_fetch_enabled: bool = True
    first_buy_trade_max_pools_per_scan: int = 8
    # DexScreener refresh: re-fetch known pairs once a day so today's feature
    # points get priced. Discovery-only ingestion leaves the forecast trainer
    # pool frozen (2,288 samples, ~1.5% of points priced); this stage revisits
    # live pairs via token-pairs (1 call per asset). 0 disables the stage.
    dexscreener_refresh_assets_per_scan: int = 100
    # Only assets whose latest DexScreener snapshot is inside this window are
    # refresh candidates: older pairs are overwhelmingly dead (40-60% of pairs
    # are gone from DexScreener within days) and refreshing them cannot price
    # any feature point. This is a refresh-economics bound, NOT the label
    # horizon: under event-based labels a point's forward path can span up
    # to the 1008h censoring cap, and assets with open events are kept
    # priced by the forward-window snapshot stage (ingestion/service.py),
    # not by this discovery refresh.
    dexscreener_refresh_alive_hours: int = 72
    first_buy_swap_tx_limit: int = 8
    first_buy_swap_cache_seconds: float = 300.0
    # EVM first-buy RPC fallback: when GeckoTerminal rate-limits, rebuild an
    # EVM pool's first buys from its Uniswap V2/V3 Swap logs on a public RPC.
    # Without it, a GeckoTerminal 429 means every EVM first-buy in that scan is lost.
    first_buy_evm_rpc_fallback_enabled: bool = True
    # Max block range for one eth_getLogs call in the EVM fallback. The 5-minute
    # first-buy window is ~150 blocks on Base (~25 on Ethereum), so this is a
    # safety net, not a tuning knob.
    first_buy_evm_rpc_max_blocks: int = 2000
    # Catch-up: re-check EVM pairs whose first-buy window closed before they were
    # observed (discovered during a GeckoTerminal cooldown, or fetched while the
    # provider was rate-limited). The on-chain logs let the window be rebuilt
    # after it closed, which the trades endpoint cannot do.
    first_buy_catchup_enabled: bool = True
    first_buy_catchup_max_pools_per_scan: int = 8
    # Only pairs created within this window are catch-up candidates.
    first_buy_catchup_lookback_hours: float = 24.0
    # A closed-window pair is not re-attempted until this long after its last
    # observation attempt, so one quiet pair is not re-fetched every scan.
    first_buy_catchup_retry_hours: float = 6.0
    geckoterminal_min_interval_seconds: float = 2.1
    solana_swap_rpc_min_interval_seconds: float = 0.5
    provider_circuit_break_seconds: float = 60.0
    copy_trading_enabled: bool = False
    copy_max_size_sol: Decimal = Decimal("0.1")
    copy_max_risk_pct: Decimal = Decimal("1")
    copy_delay_seconds: int = 30
    # An approval claims a log before opening the trade. If the process dies
    # between the claim and submission, a retry may reclaim it after this lease.
    copy_approval_claim_timeout_seconds: int = 300
    copy_requires_confirmation: bool = True

    @property
    def target_chains(self) -> list[str]:
        return [part.strip().lower() for part in self.target_chains_csv.split(",") if part.strip()]

    def rpc_url_for_chain(self, chain_slug: str) -> str | None:
        if chain_slug == "solana":
            helius_key = secret_value(self.helius_api_key)
            if helius_key:
                return f"https://mainnet.helius-rpc.com/?api-key={helius_key}"
            return self.solana_rpc_url
        if chain_slug == "base":
            return self.quicknode_evm_rpc_url or self.base_rpc_url
        if chain_slug == "ethereum":
            # This Alchemy key is enabled for Ethereum only (``base-mainnet``
            # returns 403), so Alchemy is wired for Ethereum alone.
            alchemy_key = secret_value(self.alchemy_api_key)
            if self.quicknode_evm_rpc_url:
                return self.quicknode_evm_rpc_url
            if alchemy_key:
                return f"https://eth-mainnet.g.alchemy.com/v2/{alchemy_key}"
            return self.ethereum_rpc_url
        return None


def _restrict_secret_file(path: Path) -> None:
    """Make a just-written secret file readable only by its owner.

    POSIX: chmod 0600. Windows has no POSIX modes (``os.chmod`` only toggles
    the read-only bit there, and ``st_mode`` reports 0666), so the equivalent
    is an explicit ACL: drop inherited entries and grant full control only to
    the current user, SYSTEM, and Administrators (the latter two can take
    ownership of any local file regardless). Fails closed: if the ACL cannot
    be applied, raise rather than leave a bearer token in a file whose
    inherited ACL may grant other local users read access.
    """
    if os.name != "nt":
        os.chmod(path, 0o600)
        return
    import getpass
    import subprocess

    user = getpass.getuser()
    result = subprocess.run(
        [
            "icacls",
            str(path),
            "/inheritance:r",
            "/grant:r",
            f"{user}:(F)",
            "/grant:r",
            "SYSTEM:(F)",
            "/grant:r",
            "Administrators:(F)",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise OSError(f"could not restrict ACL on {path} (icacls exit {result.returncode})")


def ensure_api_token(env_path: str | os.PathLike[str] = ".env") -> str | None:
    """First-run provisioning of ``ENGINE_API_TOKEN`` (H4).

    Returns ``None`` when the local-dev bypass is on. Otherwise returns the
    existing token (from the environment or ``env_path``), or generates one
    once, writes it to ``env_path`` owner-only (mode 0600 on POSIX, an
    owner-only ACL on Windows) and exports it to ``os.environ`` before
    ``get_settings()`` is first called. The value is never logged.
    """
    import os
    import secrets
    from pathlib import Path

    bypass = os.environ.get("ENGINE_API_AUTH_BYPASS", "").strip().lower()
    if bypass in {"1", "true", "yes", "on"}:
        return None
    existing = os.environ.get("ENGINE_API_TOKEN", "").strip()
    if existing:
        get_settings.cache_clear()
        return existing

    path = Path(env_path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for line in lines:
        key, sep, value = line.partition("=")
        if sep and key.strip() == "ENGINE_API_TOKEN" and value.strip():
            os.environ["ENGINE_API_TOKEN"] = value.strip()
            get_settings.cache_clear()
            return value.strip()

    token = secrets.token_urlsafe(32)
    kept = [line for line in lines if line.partition("=")[0].strip() != "ENGINE_API_TOKEN"]
    kept.append(f"ENGINE_API_TOKEN={token}")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write("\n".join(kept) + "\n")
    _restrict_secret_file(path)
    os.environ["ENGINE_API_TOKEN"] = token
    get_settings.cache_clear()
    return token


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
