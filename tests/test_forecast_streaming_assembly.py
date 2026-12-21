"""Streaming sample assembly (2026-12-08 memory-wall fix).

The collectors in ``forecast/engine.py`` (``_collect_samples``) and
``forecast/event_engine.py`` (``_collect_event_samples``) used to
materialize label rows as ORM entities — ``session.scalars(
select(Label)...).all()`` — before aggregating them. On the merged
production DB that is 9,947,779 Label entities for the v1 collector
(~7.5M of them event-bookkeeping rows it never reads) and ~7.66M for
the event collector, plus a dict-of-dicts over all ~2.54M bookkept
event points. The qualifying sample sets are small (140,230 v1
points, ~126k event points at merged scale); the scan itself was the
wall that OOM-killed the 2026-12-07 merged-DB forecast pass at
~9.7 GB anon RSS.

Both collectors now stream bare column tuples in bounded chunks
(v1: filtered to the four label types it aggregates, in legacy rowid
order; event: ordered by (asset_id, ts) and adjudicated point by
point, the legacy sorted order). Two proofs live here:

- ``test_streaming_collectors_match_legacy_census`` — the streaming
  collectors and verbatim copies of the legacy algorithms produce
  IDENTICAL ordered sample lists and identical event censuses on a
  fixture that exercises every collector branch, and the census also
  matches hand-computed expectations (so the pair cannot be wrong
  together).
- ``test_streaming_collectors_memory_bounded`` — on a synthetic
  merged-shape database (1,000,000 label rows, 99% of them rows the
  collectors must not retain), a fresh subprocess running ONLY the
  streaming collectors peaks under a stated VmHWM bound that the
  legacy entity materialization exceeds several times over.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from common.time import ensure_utc
from forecast.engine import ForecastEngine, Sample
from forecast.event_engine import (
    _EVENT_LABEL_TYPES,
    CAUSE_UNRECORDED,
    DENOMINATED_NEGATIVE_CAUSES,
    EventAssembly,
    EventForecastEngine,
    EventSample,
    _event_cap_hours,
    span_tier_hours,
)
from forecast.labels import (
    LABEL_COLLAPSE,
    LABEL_EVENT_CENSORED,
    LABEL_EVENT_CENSORING_CAUSE,
    LABEL_EVENT_COMPLETE,
    LABEL_EVENT_FORWARD_MAX_DRAWDOWN,
    LABEL_EVENT_HOURS_TO_PEAK,
    LABEL_EVENT_HOURS_TO_TROUGH,
    LABEL_EVENT_OBSERVED_SPAN_HOURS,
    LABEL_EVENT_OCCURRED,
    LABEL_EVENT_PEAK_GAIN,
    LABEL_HOURS_TO_PEAK,
    LABEL_HOURS_TO_TROUGH,
    LABEL_IGNITION,
)
from storage import models
from storage.database import Base
from storage.repository import upsert_asset, upsert_feature
from tests.conftest import seed_reference

T0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
DECISION_TS = T0 + timedelta(days=30)

# ---------------------------------------------------------------------------
# Legacy reference implementations (verbatim pre-fix algorithms)
# ---------------------------------------------------------------------------


def _legacy_collect_samples(
    engine: ForecastEngine, session: Session, decision_ts: datetime
) -> list[Sample]:
    forward = timedelta(hours=engine.settings.forecast_forward_hours)
    targets: dict[tuple[int, datetime], dict[str, int]] = defaultdict(dict)
    sources: dict[tuple[int, datetime], str] = {}
    event_hours: dict[tuple[int, datetime], float] = {}
    for label in session.scalars(
        select(models.Label).where(models.Label.observed_at <= decision_ts)
    ).all():
        key = (label.asset_id, ensure_utc(label.ts))
        if label.label_type in (LABEL_HOURS_TO_PEAK, LABEL_HOURS_TO_TROUGH):
            try:
                hours = float(label.label_value)
            except (TypeError, ValueError):
                continue
            event_hours[key] = max(event_hours.get(key, 0.0), hours)
            continue
        if label.label_type not in (LABEL_IGNITION, LABEL_COLLAPSE):
            continue
        targets[key][label.label_type] = 1 if label.label_value == "1" else 0
        if label.label_source:
            sources[key] = label.label_source
    samples: list[Sample] = []
    for (asset_id, ts), values in targets.items():
        if ts + forward > decision_ts:
            continue
        if LABEL_IGNITION not in values or LABEL_COLLAPSE not in values:
            continue
        features = engine._features_at(session, asset_id, ts)
        if not features:
            continue
        fired = values[LABEL_IGNITION] == 1 or values[LABEL_COLLAPSE] == 1
        span_hours = event_hours.get((asset_id, ts))
        if fired and span_hours is not None:
            event_end = ts + timedelta(hours=span_hours)
        else:
            event_end = ts + forward
        samples.append(
            Sample(
                asset_id=asset_id,
                ts=ts,
                features=features,
                y_ignition=values[LABEL_IGNITION],
                y_collapse=values[LABEL_COLLAPSE],
                label_source=sources.get((asset_id, ts), ""),
                event_end=event_end,
            )
        )
    return samples


def _legacy_collect_event_samples(
    engine: EventForecastEngine, session: Session, decision_ts: datetime
) -> EventAssembly:
    values_by_key: dict[tuple[int, datetime], dict[str, str]] = defaultdict(dict)
    censored_observed_at: dict[tuple[int, datetime], datetime] = {}
    for label in session.scalars(
        select(models.Label).where(
            models.Label.observed_at <= decision_ts,
            models.Label.label_type.in_(_EVENT_LABEL_TYPES),
        )
    ).all():
        key = (label.asset_id, ensure_utc(label.ts))
        values_by_key[key][label.label_type] = label.label_value
        if label.label_type == LABEL_EVENT_CENSORED:
            censored_observed_at[key] = ensure_utc(label.observed_at)

    def _float(values: dict[str, str], name: str) -> float | None:
        raw = values.get(name)
        return float(raw) if raw is not None else None

    cap = _event_cap_hours(engine.settings)
    samples: list[EventSample] = []
    censored = 0
    censored_by_cause: dict[str, int] = defaultdict(int)
    resolved_missing_labels = 0
    completed_missing_features = 0
    denominated_negatives = 0
    for (asset_id, ts), values in sorted(values_by_key.items()):
        if values.get(LABEL_EVENT_CENSORED) == "1":
            cause = values.get(LABEL_EVENT_CENSORING_CAUSE) or CAUSE_UNRECORDED
            span = _float(values, LABEL_EVENT_OBSERVED_SPAN_HOURS)
            if span is None and cause == "censored_cap_not_reached":
                generated_at = censored_observed_at.get((asset_id, ts))
                if generated_at is not None:
                    span = (generated_at - ts).total_seconds() / 3600.0
            tier = (
                span_tier_hours(min(span, cap), cap)
                if span is not None and cause in DENOMINATED_NEGATIVE_CAUSES
                else None
            )
            features = engine._v1._features_at(session, asset_id, ts) if tier else None
            if tier is None or not features or span is None:
                censored += 1
                censored_by_cause[cause] += 1
                continue
            denominated_negatives += 1
            samples.append(
                EventSample(
                    asset_id=asset_id,
                    ts=ts,
                    features=features,
                    occurred=0,
                    hours_to_peak=None,
                    peak_gain_pct=None,
                    hours_to_trough=None,
                    forward_max_drawdown_pct=None,
                    observed_span_hours=min(span, cap),
                    denominated_negative=True,
                    negative_tier_hours=tier,
                )
            )
            continue
        if values.get(LABEL_EVENT_COMPLETE) != "1":
            continue
        if LABEL_EVENT_OCCURRED not in values:
            resolved_missing_labels += 1
            continue
        features = engine._v1._features_at(session, asset_id, ts)
        if not features:
            completed_missing_features += 1
            continue
        samples.append(
            EventSample(
                asset_id=asset_id,
                ts=ts,
                features=features,
                occurred=1 if values[LABEL_EVENT_OCCURRED] == "1" else 0,
                hours_to_peak=_float(values, LABEL_EVENT_HOURS_TO_PEAK),
                peak_gain_pct=_float(values, LABEL_EVENT_PEAK_GAIN),
                hours_to_trough=_float(values, LABEL_EVENT_HOURS_TO_TROUGH),
                forward_max_drawdown_pct=_float(values, LABEL_EVENT_FORWARD_MAX_DRAWDOWN),
            )
        )
    return EventAssembly(
        samples=samples,
        censored=censored,
        censored_by_cause=dict(sorted(censored_by_cause.items())),
        resolved_missing_labels=resolved_missing_labels,
        completed_missing_features=completed_missing_features,
        denominated_negatives=denominated_negatives,
    )


# ---------------------------------------------------------------------------
# Census fixture: every collector branch, hand-computed expectations
# ---------------------------------------------------------------------------


def _add_label(
    session: Session,
    asset_id: int,
    ts: datetime,
    label_type: str,
    value: str,
    *,
    observed_at: datetime | None = None,
    source: str = "",
) -> None:
    session.add(
        models.Label(
            asset_id=asset_id,
            ts=ts,
            observed_at=observed_at if observed_at is not None else ts,
            label_type=label_type,
            label_value=value,
            label_source=source,
        )
    )


def _add_features(session: Session, asset_id: int, ts: datetime) -> None:
    for name, value in (
        ("liquidity_depth", 200_000.0),
        ("one_hour_return", 0.5),
        ("volume_acceleration", 2.0),
    ):
        upsert_feature(
            session,
            asset_id=asset_id,
            decision_ts=ts,
            feature_name=name,
            feature_value=value,
            source_count=1,
            freshness_score=1.0,
            missing_flag=False,
        )


def _seed_census_fixture(session: Session) -> tuple[int, int, int]:
    chain, _source = seed_reference(session)
    ids = {}
    for symbol in ("AAA", "BBB", "CCC"):
        asset = upsert_asset(
            session,
            chain_id=chain.id,
            address=f"Addr{symbol}11111111111111111111111111111111111",
            symbol=symbol,
            name=symbol,
            first_seen_at=T0,
        )
        ids[symbol] = asset.id
    a, b, c = ids["AAA"], ids["BBB"], ids["CCC"]
    day = timedelta(days=1)

    # --- v1 points (asset A unless noted) ---
    # +1d: fired sample, span from hours labels; also a completed event point.
    _add_label(session, a, T0 + 1 * day, LABEL_IGNITION, "1", source="forecast:v1")
    _add_label(session, a, T0 + 1 * day, LABEL_COLLAPSE, "0")
    _add_label(session, a, T0 + 1 * day, LABEL_HOURS_TO_PEAK, "5.5")
    _add_label(session, a, T0 + 1 * day, LABEL_HOURS_TO_TROUGH, "9.25")
    _add_features(session, a, T0 + 1 * day)
    # +2d: negative sample (event_end = ts + forward).
    _add_label(session, a, T0 + 2 * day, LABEL_IGNITION, "0")
    _add_label(session, a, T0 + 2 * day, LABEL_COLLAPSE, "0")
    _add_features(session, a, T0 + 2 * day)
    # +3d: ignition only -> excluded.
    _add_label(session, a, T0 + 3 * day, LABEL_IGNITION, "1")
    _add_features(session, a, T0 + 3 * day)
    # +4d: fired sample, unparseable hours label -> span falls back to forward.
    _add_label(session, a, T0 + 4 * day, LABEL_IGNITION, "1")
    _add_label(session, a, T0 + 4 * day, LABEL_COLLAPSE, "1")
    _add_label(session, a, T0 + 4 * day, LABEL_HOURS_TO_PEAK, "garbage")
    _add_features(session, a, T0 + 4 * day)
    # +5d: both labels but only missing-flag features -> excluded.
    _add_label(session, a, T0 + 5 * day, LABEL_IGNITION, "0")
    _add_label(session, a, T0 + 5 * day, LABEL_COLLAPSE, "1")
    upsert_feature(
        session,
        asset_id=a,
        decision_ts=T0 + 5 * day,
        feature_name="liquidity_depth",
        feature_value=1.0,
        source_count=1,
        freshness_score=1.0,
        missing_flag=True,
    )
    # +6d: labels observed after decision_ts -> invisible.
    late = T0 + 31 * day
    _add_label(session, a, T0 + 6 * day, LABEL_IGNITION, "1", observed_at=late)
    _add_label(session, a, T0 + 6 * day, LABEL_COLLAPSE, "0", observed_at=late)
    _add_features(session, a, T0 + 6 * day)
    # +29.5d: immature (ts + forward > decision_ts) -> excluded.
    _add_label(session, a, T0 + timedelta(days=29, hours=12), LABEL_IGNITION, "1")
    _add_label(session, a, T0 + timedelta(days=29, hours=12), LABEL_COLLAPSE, "0")
    _add_features(session, a, T0 + timedelta(days=29, hours=12))
    # Asset B +1d: collapse sample with empty label_source.
    _add_label(session, b, T0 + 1 * day, LABEL_IGNITION, "0")
    _add_label(session, b, T0 + 1 * day, LABEL_COLLAPSE, "1")
    _add_features(session, b, T0 + 1 * day)

    # --- event points ---
    # A +1d (same point as above): completed, occurred=1, full detail rows.
    _add_label(session, a, T0 + 1 * day, LABEL_EVENT_COMPLETE, "1")
    _add_label(session, a, T0 + 1 * day, LABEL_EVENT_OCCURRED, "1")
    _add_label(session, a, T0 + 1 * day, LABEL_EVENT_HOURS_TO_PEAK, "5.5")
    _add_label(session, a, T0 + 1 * day, LABEL_EVENT_PEAK_GAIN, "120.0")
    _add_label(session, a, T0 + 1 * day, LABEL_EVENT_HOURS_TO_TROUGH, "9.25")
    _add_label(session, a, T0 + 1 * day, LABEL_EVENT_FORWARD_MAX_DRAWDOWN, "-30.0")
    # B +2d: complete without occurred -> resolved_missing_labels.
    _add_label(session, b, T0 + 2 * day, LABEL_EVENT_COMPLETE, "1")
    # C +3d: complete with occurred but no features -> completed_missing_features.
    _add_label(session, c, T0 + 3 * day, LABEL_EVENT_COMPLETE, "1")
    _add_label(session, c, T0 + 3 * day, LABEL_EVENT_OCCURRED, "0")
    # A +7d: censored cap_not_reached, NO span row -> span from the censored
    # row's observed_at (ts + 100h) -> tier 72 -> minted (features present).
    gen7 = T0 + 7 * day + timedelta(hours=100)
    _add_label(session, a, T0 + 7 * day, LABEL_EVENT_CENSORED, "1", observed_at=gen7)
    _add_label(
        session,
        a,
        T0 + 7 * day,
        LABEL_EVENT_CENSORING_CAUSE,
        "censored_cap_not_reached",
        observed_at=gen7,
    )
    _add_features(session, a, T0 + 7 * day)
    # A +8d: censored history_ended, span 200 -> tier 168 -> minted.
    _add_label(session, a, T0 + 8 * day, LABEL_EVENT_CENSORED, "1")
    _add_label(session, a, T0 + 8 * day, LABEL_EVENT_CENSORING_CAUSE, "censored_history_ended")
    _add_label(session, a, T0 + 8 * day, LABEL_EVENT_OBSERVED_SPAN_HOURS, "200")
    _add_features(session, a, T0 + 8 * day)
    # B +9d: censored thin_evidence (ineligible cause) -> censored.
    _add_label(session, b, T0 + 9 * day, LABEL_EVENT_CENSORED, "1")
    _add_label(session, b, T0 + 9 * day, LABEL_EVENT_CENSORING_CAUSE, "censored_thin_evidence")
    _add_label(session, b, T0 + 9 * day, LABEL_EVENT_OBSERVED_SPAN_HOURS, "500")
    # B +10d: censored cap_not_reached, span 10 < smallest tier -> censored.
    _add_label(session, b, T0 + 10 * day, LABEL_EVENT_CENSORED, "1")
    _add_label(session, b, T0 + 10 * day, LABEL_EVENT_CENSORING_CAUSE, "censored_cap_not_reached")
    _add_label(session, b, T0 + 10 * day, LABEL_EVENT_OBSERVED_SPAN_HOURS, "10")
    # C +11d: censored with NO cause row -> cause_unrecorded -> censored.
    _add_label(session, c, T0 + 11 * day, LABEL_EVENT_CENSORED, "1")
    _add_label(session, c, T0 + 11 * day, LABEL_EVENT_OBSERVED_SPAN_HOURS, "100")
    # C +12d: censored history_ended, span 300, but asset C has no features
    # -> counted censored, never minted.
    _add_label(session, c, T0 + 12 * day, LABEL_EVENT_CENSORED, "1")
    _add_label(session, c, T0 + 12 * day, LABEL_EVENT_CENSORING_CAUSE, "censored_history_ended")
    _add_label(session, c, T0 + 12 * day, LABEL_EVENT_OBSERVED_SPAN_HOURS, "300")
    # B +14d: occurred row alone (no complete, no censored) -> ignored entirely.
    _add_label(session, b, T0 + 14 * day, LABEL_EVENT_OCCURRED, "1")
    # A +13d: completed point observed after decision_ts -> invisible.
    _add_label(session, a, T0 + 13 * day, LABEL_EVENT_COMPLETE, "1", observed_at=late)
    _add_label(session, a, T0 + 13 * day, LABEL_EVENT_OCCURRED, "1", observed_at=late)

    session.commit()
    return a, b, c


def test_streaming_collectors_match_legacy_census(session: Session) -> None:
    a, b, _c = _seed_census_fixture(session)
    v1 = ForecastEngine()
    event = EventForecastEngine()

    legacy_samples = _legacy_collect_samples(v1, session, DECISION_TS)
    streamed_samples = v1._collect_samples(session, DECISION_TS)
    # IDENTICAL ordered sample lists (dataclass equality covers every
    # field, including the per-sample feature dicts and event spans).
    assert streamed_samples == legacy_samples
    assert len(streamed_samples) == 4
    by_key = {(s.asset_id, s.ts): s for s in streamed_samples}
    fired = by_key[(a, T0 + timedelta(days=1))]
    assert (fired.y_ignition, fired.y_collapse) == (1, 0)
    assert fired.event_end == T0 + timedelta(days=1, hours=9.25)
    assert fired.label_source == "forecast:v1"
    negative = by_key[(a, T0 + timedelta(days=2))]
    assert negative.event_end == T0 + timedelta(days=3)
    b_sample = by_key[(b, T0 + timedelta(days=1))]
    assert b_sample.label_source == ""

    legacy_assembly = _legacy_collect_event_samples(event, session, DECISION_TS)
    streamed_assembly = event._collect_event_samples(session, DECISION_TS)
    assert streamed_assembly == legacy_assembly
    # Hand-computed census (see fixture comments): the pair cannot be
    # wrong together.
    assert len(streamed_assembly.samples) == 3
    assert streamed_assembly.censored == 4
    assert streamed_assembly.censored_by_cause == {
        "censored_cap_not_reached": 1,
        "censored_history_ended": 1,
        "censored_thin_evidence": 1,
        CAUSE_UNRECORDED: 1,
    }
    assert streamed_assembly.resolved_missing_labels == 1
    assert streamed_assembly.completed_missing_features == 1
    assert streamed_assembly.denominated_negatives == 2
    minted = [s for s in streamed_assembly.samples if s.denominated_negative]
    assert [(s.observed_span_hours, s.negative_tier_hours) for s in minted] == [
        (100.0, 72.0),
        (200.0, 168.0),
    ]


# ---------------------------------------------------------------------------
# Memory bound: merged-shape synthetic set, measured in a fresh subprocess
# ---------------------------------------------------------------------------

_SYNTHETIC_ASSETS = 200
_SYNTHETIC_POINTS_PER_ASSET = 1000
# Expected collector outcomes on the synthetic set (see builder below).
_SYNTHETIC_V1_SAMPLES = 20_000
_SYNTHETIC_EVENT_SAMPLES = 2_000
_SYNTHETIC_EVENT_CENSORED = 198_000
# Peak-RSS bound for the streaming collectors over ~1.04M label
# rows. Measured on the 2026-12-08 fix workstation: the subprocess
# (interpreter + numpy/sklearn import baseline included) peaked at
# 305,236 kB (~298 MB) total VmHWM, while the legacy entity
# materialization of the same label set adds ~700 MB on top of the
# same baseline (9.95M entities ≈ 9.7 GB at production scale).
_SYNTHETIC_VMHWM_BOUND_KB = 512 * 1024

_COLLECT_SCRIPT = """
import json
import sys
from datetime import datetime

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from forecast.engine import ForecastEngine
from forecast.event_engine import EventForecastEngine

db_path, decision_iso = sys.argv[1], sys.argv[2]
decision_ts = datetime.fromisoformat(decision_iso)
engine = create_engine(f"sqlite+pysqlite:///{db_path}")
SessionLocal = sessionmaker(bind=engine)
with SessionLocal() as session:
    v1_samples = ForecastEngine()._collect_samples(session, decision_ts)
    assembly = EventForecastEngine()._collect_event_samples(session, decision_ts)
def _peak_rss_kb() -> int:
    # Peak resident set size of this subprocess. Linux: VmHWM from
    # /proc. Windows: psutil's peak working set (the same quantity).
    if sys.platform.startswith("linux"):
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
        return 0
    import psutil

    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", info.rss)
    return int(peak) // 1024


vmhwm_kb = _peak_rss_kb()
print(
    json.dumps(
        {
            "v1_samples": len(v1_samples),
            "event_samples": len(assembly.samples),
            "event_censored": assembly.censored,
            "event_denominated_negatives": assembly.denominated_negatives,
            "vmhwm_kb": vmhwm_kb,
        }
    )
)
"""


def _build_synthetic_db(db_path: Path) -> datetime:
    """Merged-shape label set: 200 assets x 1,000 hourly points.

    Every point carries the three event-bookkeeping rows plus two
    v1-ignored noise rows (the merged DB's dominant shape: 2.5M
    censored points whose spans are almost all < 24h). Every 10th
    point also carries an ignition/collapse pair and 8 feature rows;
    every 100th point is a completed event point instead of a censored
    one. Total: 1,000,000 label rows, 160,000 feature rows.
    """
    engine = create_engine(f"sqlite+pysqlite:///{db_path}")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    feature_names = (
        "liquidity_depth",
        "one_hour_return",
        "five_min_return",
        "volume_acceleration",
        "top_holder_concentration",
        "volatility",
        "spread_estimate",
        "rpc_pool_health",
    )
    with SessionLocal() as session:
        chain, _source = seed_reference(session)
        asset_ids = []
        for index in range(_SYNTHETIC_ASSETS):
            asset = upsert_asset(
                session,
                chain_id=chain.id,
                address=f"Synth{index:04d}11111111111111111111111111111111",
                symbol=f"SYN{index}",
                name=f"SYN{index}",
                first_seen_at=T0,
            )
            asset_ids.append(asset.id)
        session.commit()

        label_rows: list[dict[str, object]] = []
        feature_rows: list[dict[str, object]] = []

        def flush() -> None:
            if label_rows:
                session.execute(models.Label.__table__.insert(), label_rows)
                label_rows.clear()
            if feature_rows:
                session.execute(models.Feature.__table__.insert(), feature_rows)
                feature_rows.clear()
            session.commit()

        for asset_id in asset_ids:
            for point in range(_SYNTHETIC_POINTS_PER_ASSET):
                ts = T0 + timedelta(hours=point)
                observed = ts + timedelta(hours=2)
                if point % 100 == 0:
                    for label_type, value in (
                        (LABEL_EVENT_COMPLETE, "1"),
                        (LABEL_EVENT_OCCURRED, "1"),
                        (LABEL_EVENT_HOURS_TO_PEAK, "5.0"),
                        (LABEL_EVENT_PEAK_GAIN, "50.0"),
                        (LABEL_EVENT_HOURS_TO_TROUGH, "9.0"),
                        (LABEL_EVENT_FORWARD_MAX_DRAWDOWN, "-20.0"),
                    ):
                        label_rows.append(
                            {
                                "asset_id": asset_id,
                                "ts": ts,
                                "observed_at": observed,
                                "label_type": label_type,
                                "label_value": value,
                                "label_source": "",
                            }
                        )
                else:
                    for label_type, value in (
                        (LABEL_EVENT_CENSORED, "1"),
                        (LABEL_EVENT_CENSORING_CAUSE, "censored_cap_not_reached"),
                        (LABEL_EVENT_OBSERVED_SPAN_HOURS, "1.0"),
                        ("second_leg", "0"),
                        ("forward_max_gain_pct", "0.0"),
                    ):
                        label_rows.append(
                            {
                                "asset_id": asset_id,
                                "ts": ts,
                                "observed_at": observed,
                                "label_type": label_type,
                                "label_value": value,
                                "label_source": "",
                            }
                        )
                if point % 10 == 0:
                    label_rows.append(
                        {
                            "asset_id": asset_id,
                            "ts": ts,
                            "observed_at": observed,
                            "label_type": LABEL_IGNITION,
                            "label_value": "1" if point % 20 == 0 else "0",
                            "label_source": "forecast:v1",
                        }
                    )
                    label_rows.append(
                        {
                            "asset_id": asset_id,
                            "ts": ts,
                            "observed_at": observed,
                            "label_type": LABEL_COLLAPSE,
                            "label_value": "0",
                            "label_source": "",
                        }
                    )
                    for name in feature_names:
                        feature_rows.append(
                            {
                                "asset_id": asset_id,
                                "decision_ts": ts,
                                "observed_at": observed,
                                "feature_name": name,
                                "feature_value": 1.0,
                                "source_count": 1,
                                "freshness_score": 1.0,
                                "missing_flag": False,
                                "source_refs": {},
                            }
                        )
                if len(label_rows) >= 20_000:
                    flush()
        flush()
    engine.dispose()
    return T0 + timedelta(hours=_SYNTHETIC_POINTS_PER_ASSET + 72)


def test_streaming_collectors_memory_bounded(tmp_path: Path) -> None:
    db_path = tmp_path / "synthetic.db"
    decision_ts = _build_synthetic_db(db_path)
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("SERPENT_DB_PATH", "DATABASE_URL")
    }
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    result = subprocess.run(
        [sys.executable, "-c", _COLLECT_SCRIPT, str(db_path), decision_ts.isoformat()],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
        env=env,
        timeout=900,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    outcome = json.loads(result.stdout.strip().splitlines()[-1])
    assert outcome["v1_samples"] == _SYNTHETIC_V1_SAMPLES
    assert outcome["event_samples"] == _SYNTHETIC_EVENT_SAMPLES
    assert outcome["event_censored"] == _SYNTHETIC_EVENT_CENSORED
    assert outcome["event_denominated_negatives"] == 0
    assert outcome["vmhwm_kb"] <= _SYNTHETIC_VMHWM_BOUND_KB, (
        f"streaming collectors peaked at {outcome['vmhwm_kb'] / 1024:.0f} MB VmHWM "
        f"over 1,000,000 label rows; bound is {_SYNTHETIC_VMHWM_BOUND_KB // 1024} MB"
    )
