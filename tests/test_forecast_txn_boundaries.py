"""Transaction-boundary discipline for the forecast pass (2026-12-07).

The pass used to run as ONE session with a single commit at the very end
(``maybe_run_forecast``): the write transaction opened at the first label
flush and stayed open across all training compute, so every other writer
in the process (write queue, ingestion, health telemetry) starved at the
30 s busy timeout for the pass's full duration — ~59 minutes on the old
live DB, worse on the merged one. The fix moves only commit boundaries:
each label sub-pass commits as its own short transaction, assembly and
training compute run outside any open write transaction, and the
prediction loops commit in bounded batches.

Two proofs live here:

- ``test_forecast_pass_output_matches_golden`` — the fixed pass produces
  byte-identical label / forecast / metrics content to the pre-fix code
  on the same fixture (golden dump generated from the pre-fix code with
  ``WRITE_FORECAST_GOLDEN=1``; only ids and wall-clock timestamps are
  excluded from the comparison).
- ``test_writers_interleave_throughout_forecast_pass`` — while the pass
  runs (including while its training stages are artificially held open),
  a second connection's writes keep succeeding within the busy timeout.
  On the pre-fix code the probe writes time out during the held stages,
  because the label flushes are still uncommitted at that point.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

from forecast.engine import ForecastEngine
from forecast.event_engine import EventForecastEngine
from storage import models
from storage.repository import (
    insert_liquidity_snapshot_once,
    insert_market_snapshot_once,
    record_health,
    upsert_asset,
    upsert_feature,
    upsert_pool_and_pair,
)
from tests.conftest import seed_reference

T0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
# Each asset lives in its own 120h band, staggered by 96h across a 792h
# timeline — the live-data shape (many assets, staggered lifetimes). The
# staggering is load-bearing for the event engine: a sample's purge
# embargo is its own resolution span, so points whose forward prints all
# run to one global data end purge the entire test split; per-asset bands
# keep resolutions inside the band, as they are on live data.
BAND_HOURS = 120
BAND_STAGGER = 96
_ASSETS = (
    ("BND0", "pump", 0),
    ("BND1", "flat", 1),
    ("BND2", "pump_late", 2),
    ("BND3", "flat2", 3),
    ("BND4", "crash", 4),
    ("BND5", "pump", 5),
    ("BND6", "flat", 6),
    ("BND7", "pump_late", 7),
)
DECISION_TS = T0 + timedelta(hours=BAND_STAGGER * 7 + BAND_HOURS)
GOLDEN_PATH = Path(__file__).parent / "fixtures" / "forecast_pass_golden.json"

_RISE_START = {"pump": 24, "pump_late": 48}


def _arc(kind: str) -> list[float]:
    """Band-local hourly prices, BAND_HOURS long."""
    if kind == "flat":
        return [1.0] * BAND_HOURS
    if kind == "flat2":
        return [1.05] * BAND_HOURS
    if kind == "pump":
        # The fall ends BELOW entry (0.25 vs 1.0): completed points carry
        # a forward drawdown past the -0.70 collapse threshold, so the
        # event engine's collapse sub-model gets both classes and the
        # predict phase can actually write v2 rows.
        return (
            [1.0] * 24
            + [1.0 + 2.0 * (i + 1) / 24 for i in range(24)]
            + [3.0 - 2.75 * (i + 1) / 24 for i in range(24)]
            + [0.25] * 48
        )
    if kind == "pump_late":
        # The fall halves the peak (3.0 -> 1.5, enough to confirm it) but
        # never goes below entry, so this arc's completed points carry
        # SHALLOW forward drawdowns — the collapse-negative class the
        # deep-dump arcs cannot supply.
        return (
            [1.0] * 48
            + [1.0 + 2.0 * (i + 1) / 24 for i in range(24)]
            + [3.0 - 1.5 * (i + 1) / 24 for i in range(24)]
            + [1.5] * 24
        )
    if kind == "crash":
        return (
            [1.0] * 36
            + [1.0 - 0.75 * (i + 1) / 12 for i in range(12)]
            + [0.25] * 48
            + [0.25 + 0.35 * (i + 1) / 24 for i in range(24)]
        )
    raise ValueError(kind)


def _seed_arc(session, *, symbol: str, kind: str, band_start: int) -> models.Asset:
    chain, source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address=f"Addr{symbol}11111111111111111111111111111111111",
        symbol=symbol,
        name=symbol,
        first_seen_at=T0 + timedelta(hours=band_start),
    )
    quote = upsert_asset(
        session,
        chain_id=chain.id,
        address=f"Quote{symbol}1111111111111111111111111111111111",
        symbol="USDC",
        name="USD Coin",
        first_seen_at=T0 - timedelta(days=365),
    )
    pool, pair = upsert_pool_and_pair(
        session,
        chain_id=chain.id,
        dex_id="raydium",
        pair_address=f"Pair{symbol}1111111111111111111111111111111111",
        base_asset_id=asset.id,
        quote_asset_id=quote.id,
        created_at_source=T0 + timedelta(hours=band_start),
    )
    for local_hour, price in enumerate(_arc(kind)):
        ts = T0 + timedelta(hours=band_start + local_hour)
        insert_market_snapshot_once(
            session,
            pair_id=pair.id,
            source_id=source.id,
            ts=ts,
            observed_at=ts,
            price_usd=price,
            volume_usd=1_000,
            buys=10,
            sells=5,
        )
        insert_liquidity_snapshot_once(
            session,
            pool_id=pool.id,
            source_id=source.id,
            ts=ts,
            observed_at=ts,
            reserve_usd=200_000,
        )
    return asset


def _seed_features(
    session, asset: models.Asset, *, band_start: int, local_hour: int, kind: str
) -> None:
    ts = T0 + timedelta(hours=band_start + local_hour)
    values = {
        "liquidity_depth": 200_000.0,
        "one_hour_return": 0.0,
        "five_min_return": 0.0,
        "volume_acceleration": 1.0,
        "top_holder_concentration": 0.1,
        "volatility": 5.0,
        "spread_estimate": 1.0,
        "rpc_pool_health": 1.0,
    }
    rise_start = _RISE_START.get(kind)
    if rise_start is not None and rise_start - 48 <= local_hour < rise_start:
        # Pre-ignition signal so the pump class is learnable.
        values["volume_acceleration"] = 3.0
    if kind == "crash" and local_hour >= 24:
        values["liquidity_change"] = -40.0
    for name, value in values.items():
        upsert_feature(
            session,
            asset_id=asset.id,
            decision_ts=ts,
            feature_name=name,
            feature_value=value,
            source_count=1,
            freshness_score=1.0,
            missing_flag=False,
        )


def _build_fixture(session) -> None:
    for symbol, kind, band in _ASSETS:
        band_start = band * BAND_STAGGER
        asset = _seed_arc(session, symbol=symbol, kind=kind, band_start=band_start)
        for local_hour in range(0, BAND_HOURS, 6):
            _seed_features(session, asset, band_start=band_start, local_hour=local_hour, kind=kind)
    session.commit()


def _canon(value: object) -> object:
    if isinstance(value, dict):
        return {key: _canon(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_canon(item) for item in value]
    return value


def _dump_pass(session, result: dict) -> dict:
    symbols = {asset.id: asset.symbol for asset in session.scalars(select(models.Asset)).all()}
    labels = sorted(
        [
            symbols[label.asset_id],
            label.ts.isoformat(),
            label.label_type,
            label.label_value,
            label.label_source,
        ]
        for label in session.scalars(select(models.Label)).all()
    )
    forecasts = sorted(
        json.dumps(
            _canon(
                {
                    "asset": symbols[row.asset_id],
                    "decision_ts": row.decision_ts.isoformat(),
                    "model_version": row.model_version,
                    "p_ignition_24h": row.p_ignition_24h,
                    "p_collapse_24h": row.p_collapse_24h,
                    "expected_hours_to_peak": row.expected_hours_to_peak,
                    "expected_hours_to_collapse": row.expected_hours_to_collapse,
                    "p_event": row.p_event,
                    "expected_peak_gain_pct": row.expected_peak_gain_pct,
                    "p_collapse_event": row.p_collapse_event,
                    "event_cap_hours": row.event_cap_hours,
                    "calibration_bucket": row.calibration_bucket,
                    "calibrated": row.calibrated,
                    "details": row.details,
                }
            ),
            sort_keys=True,
        )
        for row in session.scalars(select(models.Forecast)).all()
    )
    runs = session.scalars(select(models.BacktestRun)).all()
    run_version = {run.id: run.model_version for run in runs}
    backtest_runs = sorted(
        json.dumps(
            _canon(
                {
                    "model_version": run.model_version,
                    "status": run.status,
                    "cutoff_start": run.cutoff_start.isoformat() if run.cutoff_start else None,
                    "cutoff_end": run.cutoff_end.isoformat() if run.cutoff_end else None,
                    "config": run.config_json,
                }
            ),
            sort_keys=True,
        )
        for run in runs
    )
    backtest_results = sorted(
        [
            run_version[row.run_id],
            row.metric_name,
            repr(row.metric_value),
            row.chain_slug,
            json.dumps(_canon(row.details_json), sort_keys=True),
        ]
        for row in session.scalars(select(models.BacktestResult)).all()
    )
    health = sorted(
        [row.component, row.state, row.message, row.error_count]
        for row in session.scalars(select(models.SystemHealth)).all()
    )
    event_forecast = result.get("event_forecast") or {}
    return {
        "result": {
            "status": result["status"],
            "samples": result["samples"],
            "forecasts": result["forecasts"],
            "labels": result["labels"],
            "event_forecast": {
                key: event_forecast.get(key)
                for key in (
                    "status",
                    "samples",
                    "events",
                    "censored",
                    "forecasts",
                    "training_horizon_hours",
                    "training_denominated_negatives",
                    "reason",
                )
            },
        },
        "labels": labels,
        "forecasts": forecasts,
        "backtest_runs": backtest_runs,
        "backtest_results": backtest_results,
        "health": health,
    }


def _run_pass(session) -> dict:
    engine = ForecastEngine()
    engine.settings.forecast_min_samples = 5
    result = engine.run(session, decision_ts=DECISION_TS)
    session.commit()
    return result


def test_forecast_pass_output_matches_golden(session) -> None:
    _build_fixture(session)
    result = _run_pass(session)
    # Fixture sanity: both engines must actually train and write, or the
    # equivalence comparison below proves nothing.
    assert result["status"] == "ok", result
    assert result["forecasts"] > 0
    assert (result.get("event_forecast") or {}).get("status") == "ok", result
    assert (result.get("event_forecast") or {}).get("forecasts", 0) > 0

    dump = _dump_pass(session, result)
    if os.environ.get("WRITE_FORECAST_GOLDEN"):
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(json.dumps(dump, indent=1, sort_keys=True))
        return
    golden = json.loads(GOLDEN_PATH.read_text())
    _assert_dump_matches(dump, golden)


def _assert_dump_matches(dump: object, golden: object, path: str = "$") -> None:
    """Exact structural equality, float-tolerant for numeric leaves.

    The golden was generated on Linux; HistGBM training sums floats in
    BLAS order, so a metric can differ in the last ULP across platforms
    (observed: event.hours_to_peak_mae_hours 17.879967972765858 on
    Linux vs ...585 on Windows). The equivalence this test pins is
    "the txn-boundary refactor changed no pass output", so numeric
    leaves compare with a tight relative tolerance while every
    structural fact (rows, keys, counts, labels) stays exact.
    """
    if isinstance(golden, dict):
        assert isinstance(dump, dict), f"{path}: expected dict, got {type(dump)}"
        assert dump.keys() == golden.keys(), (
            f"{path}: keys differ: {sorted(dump.keys())} vs {sorted(golden.keys())}"
        )
        for key in golden:
            _assert_dump_matches(dump[key], golden[key], f"{path}.{key}")
        return
    if isinstance(golden, list):
        assert isinstance(dump, list), f"{path}: expected list, got {type(dump)}"
        assert len(dump) == len(golden), f"{path}: length {len(dump)} != {len(golden)}"
        for i, (d_item, g_item) in enumerate(zip(dump, golden, strict=True)):
            _assert_dump_matches(d_item, g_item, f"{path}[{i}]")
        return
    d_num = _as_float(dump)
    g_num = _as_float(golden)
    if d_num is not None and g_num is not None:
        assert math.isclose(d_num, g_num, rel_tol=1e-9, abs_tol=1e-12), (
            f"{path}: {dump!r} != {golden!r} (beyond float tolerance)"
        )
        return
    assert dump == golden, f"{path}: {dump!r} != {golden!r}"


def _as_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def test_writers_interleave_throughout_forecast_pass(session, monkeypatch) -> None:
    _build_fixture(session)
    engine = session.bind
    db_path = engine.url.database
    assert db_path

    probe_engine = create_engine(
        f"sqlite+pysqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(probe_engine, "connect")
    def _probe_pragmas(dbapi_connection, _record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        # The production busy timeout (storage/database.py): a probe write
        # may legitimately wait out ONE bounded sub-pass transaction
        # (a label pass on a loaded box runs seconds), but it must land
        # well inside the timeout at every stage — and on the pre-fix
        # code it cannot land at all while the pass's single transaction
        # is held across the blocked training stages below.
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()

    probe_sessions = sessionmaker(bind=probe_engine, autoflush=False, expire_on_commit=False)
    run_sessions = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    failures: list[str] = []
    latencies: list[float] = []
    stop_probing = threading.Event()

    def _probe() -> None:
        while not stop_probing.is_set():
            started = time.monotonic()
            try:
                with probe_sessions() as probe:
                    record_health(
                        probe, component="txn_probe", state="ok", message="interleave probe"
                    )
                    probe.commit()
                latencies.append(time.monotonic() - started)
            except Exception as exc:  # noqa: BLE001 - recorded, asserted below.
                failures.append(f"{type(exc).__name__}: {exc}")
            stop_probing.wait(0.05)

    v1_in_train = threading.Event()
    release_v1 = threading.Event()
    event_in_train = threading.Event()
    release_event = threading.Event()
    original_v1_train = ForecastEngine._train
    original_event_train = EventForecastEngine._train

    def _blocking_v1_train(self, session_, samples, decision_ts):
        v1_in_train.set()
        release_v1.wait(timeout=60)
        return original_v1_train(self, session_, samples, decision_ts)

    def _blocking_event_train(self, session_, train, test, samples, decision_ts, censored):
        event_in_train.set()
        release_event.wait(timeout=60)
        return original_event_train(self, session_, train, test, samples, decision_ts, censored)

    monkeypatch.setattr(ForecastEngine, "_train", _blocking_v1_train)
    monkeypatch.setattr(EventForecastEngine, "_train", _blocking_event_train)

    outcome: dict = {}

    def _run() -> None:
        try:
            with run_sessions() as run_session:
                outcome["result"] = _run_pass(run_session)
        except Exception as exc:  # noqa: BLE001 - re-raised via assertion below.
            outcome["error"] = exc

    prober = threading.Thread(target=_probe, daemon=True)
    runner = threading.Thread(target=_run, daemon=True)
    prober.start()
    runner.start()
    try:
        assert v1_in_train.wait(timeout=120), "pass never reached v1 training"
        # Hold the v1 training stage open: on the pre-fix code the label
        # flushes are still uncommitted here, so every probe write times
        # out; on the fixed code the labels are already committed and the
        # compute holds no write transaction.
        time.sleep(1.5)
        release_v1.set()
        assert event_in_train.wait(timeout=120), "pass never reached event training"
        time.sleep(1.5)
        release_event.set()
        runner.join(timeout=180)
    finally:
        release_v1.set()
        release_event.set()
        stop_probing.set()
        prober.join(timeout=30)
    assert not runner.is_alive(), "forecast pass did not finish"
    assert "error" not in outcome, outcome.get("error")
    assert outcome["result"]["status"] == "ok", outcome["result"]
    assert failures == []
    # Every probe write landed, and the worst wait stayed well inside
    # the 30 s busy timeout: the longest any writer can be held off is
    # one bounded sub-pass / write batch, never the whole pass.
    assert latencies, "prober never wrote"
    assert max(latencies) < 25.0, f"worst probe wait {max(latencies):.1f}s"


def test_writers_interleave_during_slow_prediction(session, monkeypatch) -> None:
    """Prediction must release the write lock on a TIME bound, not only
    on a batch count. Live 2026-12-07: per-asset prediction (feature-
    contribution explanations over a large GBM) cost ~2 s, so a
    500-forecast count batch held the write lock ~17 min and
    system_health starved again despite the batch commits. Slowing
    _model_probability makes the fixture's 8-asset prediction take
    ~30 s with only 8 appends — far under the count batch — so only
    the time-bounded commit can interleave the prober."""
    _build_fixture(session)
    engine = session.bind
    db_path = engine.url.database
    assert db_path

    probe_engine = create_engine(
        f"sqlite+pysqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(probe_engine, "connect")
    def _probe_pragmas(dbapi_connection, _record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()

    probe_sessions = sessionmaker(bind=probe_engine, autoflush=False, expire_on_commit=False)
    run_sessions = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    original_probability = ForecastEngine._model_probability

    def _slow_probability(model, row, *, target):
        time.sleep(0.05)
        return original_probability(model, row, target=target)

    monkeypatch.setattr(ForecastEngine, "_model_probability", staticmethod(_slow_probability))

    failures: list[str] = []
    stop_probing = threading.Event()

    def _probe() -> None:
        while not stop_probing.is_set():
            try:
                with probe_sessions() as probe:
                    record_health(
                        probe, component="txn_probe", state="ok", message="interleave probe"
                    )
                    probe.commit()
            except Exception as exc:  # noqa: BLE001 - recorded, asserted below.
                failures.append(f"{type(exc).__name__}: {exc}")
            stop_probing.wait(0.05)

    outcome: dict = {}

    def _run() -> None:
        try:
            with run_sessions() as run_session:
                outcome["result"] = _run_pass(run_session)
        except Exception as exc:  # noqa: BLE001 - re-raised via assertion below.
            outcome["error"] = exc

    prober = threading.Thread(target=_probe, daemon=True)
    runner = threading.Thread(target=_run, daemon=True)
    prober.start()
    runner.start()
    try:
        runner.join(timeout=300)
    finally:
        stop_probing.set()
        prober.join(timeout=30)
    assert not runner.is_alive(), "forecast pass did not finish"
    assert "error" not in outcome, outcome.get("error")
    assert outcome["result"]["status"] == "ok", outcome["result"]
    assert outcome["result"]["forecasts"] == 8, outcome["result"]
    assert failures == []
