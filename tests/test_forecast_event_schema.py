"""Event-denominated forecast schema (stream S11).

Round-trips a gbm-hist-v2-event forecast through the ORM + repository
writer and proves the legacy gbm-hist-v1 rows beside it are untouched and
distinguishable: v1 probabilities stay 24h-denominated in the legacy
columns with NULL event fields; v2 probabilities are denominated over the
recorded censoring cap in p_event / p_collapse_event.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from common.config import Settings
from storage import models
from storage.database import Base
from storage.repository import (
    get_or_create_chain,
    upsert_asset,
    upsert_event_forecast,
    upsert_forecast,
)

T0 = datetime(2026, 12, 2, 6, 0, tzinfo=UTC)
EVENT_CAP_HOURS = 1008.0


@pytest.fixture()
def session() -> Session:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    with factory() as sess:
        yield sess


def _seed_asset(session: Session) -> models.Asset:
    chain = get_or_create_chain(
        session, "solana", name="Solana", vm_type="SVM", native_symbol="SOL"
    )
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address="So11111111111111111111111111111111111111112",
        symbol="EVENT",
        name="Event Token",
        first_seen_at=T0,
    )
    session.commit()
    return asset


def _write_v1(session: Session, asset_id: int, decision_ts: datetime) -> models.Forecast:
    row = upsert_forecast(
        session,
        asset_id=asset_id,
        decision_ts=decision_ts,
        p_ignition_24h=0.31,
        p_collapse_24h=0.12,
        expected_hours_to_peak=9.5,
        expected_hours_to_collapse=20.0,
        calibration_bucket="10-20%",
        calibrated=True,
        details={"source_features_ts": decision_ts.isoformat(), "hazard_phase": "ignition"},
        model_version="gbm-hist-v1",
    )
    session.commit()
    return row


def _write_v2(session: Session, asset_id: int, decision_ts: datetime) -> models.Forecast:
    row = upsert_event_forecast(
        session,
        asset_id=asset_id,
        decision_ts=decision_ts,
        p_event=0.42,
        p_collapse_event=0.17,
        # A 3-week slow build: event times far beyond the old 24h cap must
        # round-trip through the existing expected-hours columns unchanged.
        expected_hours_to_peak=504.25,
        expected_hours_to_collapse=700.5,
        expected_peak_gain_pct=2.2,
        event_cap_hours=EVENT_CAP_HOURS,
        calibration_bucket="10-20%",
        calibrated=True,
        details={"source_features_ts": decision_ts.isoformat(), "hazard_phase": "seeding"},
        model_version=Settings().forecast_event_model_version,
    )
    session.commit()
    return row


def _reload(session: Session, forecast_id: int) -> models.Forecast:
    session.expire_all()
    row = session.get(models.Forecast, forecast_id)
    assert row is not None
    return row


def test_event_model_version_setting() -> None:
    settings = Settings()
    assert settings.forecast_event_model_version == "gbm-hist-v2-event"
    # The v1 default is untouched: existing writers keep their denomination.
    assert settings.forecast_model_version == "gbm-hist-v1"


def test_v1_forecast_round_trip_has_null_event_fields(session: Session) -> None:
    asset = _seed_asset(session)
    written = _write_v1(session, asset.id, T0)
    row = _reload(session, written.id)
    assert row.model_version == "gbm-hist-v1"
    assert row.p_ignition_24h == 0.31
    assert row.p_collapse_24h == 0.12
    assert row.expected_hours_to_peak == 9.5
    assert row.p_event is None
    assert row.p_collapse_event is None
    assert row.expected_peak_gain_pct is None
    assert row.event_cap_hours is None
    assert "horizon_semantics" not in row.details


def test_event_forecast_round_trip(session: Session) -> None:
    asset = _seed_asset(session)
    written = _write_v2(session, asset.id, T0)
    row = _reload(session, written.id)
    assert row.model_version == "gbm-hist-v2-event"
    assert row.p_event == 0.42
    assert row.p_collapse_event == 0.17
    assert row.expected_peak_gain_pct == 2.2
    assert row.event_cap_hours == EVENT_CAP_HOURS
    assert row.expected_hours_to_peak == 504.25
    assert row.expected_hours_to_collapse == 700.5
    # Denomination is self-describing on the row itself.
    assert row.details["horizon_semantics"] == "event_cap"
    assert row.details["event_cap_hours"] == EVENT_CAP_HOURS
    # Legacy NOT NULL columns mirror the event probabilities (documented on
    # upsert_event_forecast); they are cap-denominated on this row.
    assert row.p_ignition_24h == 0.42
    assert row.p_collapse_24h == 0.17


def test_v1_and_v2_rows_coexist_and_stay_distinguishable(session: Session) -> None:
    asset = _seed_asset(session)
    v1 = _write_v1(session, asset.id, T0)
    _write_v2(session, asset.id, T0)
    rows = list(
        session.scalars(
            select(models.Forecast).where(models.Forecast.asset_id == asset.id)
        )
    )
    assert len(rows) == 2
    by_version = {row.model_version: row for row in rows}
    assert set(by_version) == {"gbm-hist-v1", "gbm-hist-v2-event"}
    # The v2 write did not touch the v1 row.
    assert by_version["gbm-hist-v1"].id == v1.id
    assert by_version["gbm-hist-v1"].p_ignition_24h == 0.31
    assert by_version["gbm-hist-v1"].p_event is None
    # A later decision point for the same asset is an independent v2 row.
    _write_v2(session, asset.id, T0 + timedelta(hours=1))
    assert (
        session.scalar(
            select(models.Forecast).where(
                models.Forecast.model_version == "gbm-hist-v2-event"
            )
        )
        is not None
    )
    count = len(
        list(
            session.scalars(
                select(models.Forecast).where(models.Forecast.asset_id == asset.id)
            )
        )
    )
    assert count == 3


def test_event_forecast_upsert_updates_in_place(session: Session) -> None:
    asset = _seed_asset(session)
    first = _write_v2(session, asset.id, T0)
    again = upsert_event_forecast(
        session,
        asset_id=asset.id,
        decision_ts=T0,
        p_event=0.55,
        p_collapse_event=0.21,
        expected_hours_to_peak=300.0,
        expected_hours_to_collapse=None,
        expected_peak_gain_pct=1.4,
        event_cap_hours=EVENT_CAP_HOURS,
        calibration_bucket="20-30%",
        calibrated=False,
        details={"source_features_ts": T0.isoformat(), "hazard_phase": "ignition"},
        model_version="gbm-hist-v2-event",
    )
    session.commit()
    assert again.id == first.id
    row = _reload(session, first.id)
    assert row.p_event == 0.55
    assert row.p_collapse_event == 0.21
    assert row.expected_hours_to_peak == 300.0
    assert row.expected_hours_to_collapse is None
    assert row.details["horizon_semantics"] == "event_cap"
