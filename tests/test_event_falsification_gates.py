"""Falsification-gate wiring tests (amendment 2026-12-07, spec §6/§8).

The S16 F1–F6 bars were a tested library that nothing called. These
tests pin the wiring that makes them STATUS GATES:

- ``validation.status.event_validation_status`` reads the newest
  report's falsification block into the gate states (falsified /
  validated / not_yet_falsifiable / unreported), with the spec's
  denominator rules intact — below the verdict floor a bar is
  not-yet, never failed, and its shortfall is numeric;
- ``run_harness`` grades the eval tail with ``grade_event_model`` and
  stamps the block + §6.2 declaration onto the report;
- the event forecast engine surfaces a falsified gate as its run
  status (forecasts still written — the gate governs the model's
  reported status, not the data pipeline) and records red health.

The bars' own math is pinned by tests/test_event_validation_cells.py;
here the synthetic row builders from that file are reused for the
clearing case, and a deliberately inverted ranking provides the
failing one.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select

from forecast.event_engine import EventForecastEngine
from storage import models
from storage.repository import upsert_asset, upsert_feature
from tests.conftest import seed_reference
from tests.test_event_validation_cells import _clearing_entry_rows, _clearing_exit_rows
from validation.event_cells import EventEntryRow, grade_event_model
from validation.harness import run_harness
from validation.report import ValidationReport
from validation.status import event_validation_status, mission_validation_status

T0 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
EVENT_VERSION = "gbm-hist-v2-event"


# --- report-file helpers ----------------------------------------------------


def _write_report(directory: Path, name: str, payload: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(payload), encoding="utf-8")


def _bar_dict(bar: str, status: str, **extra: object) -> dict:
    base: dict = {
        "bar": bar,
        "status": status,
        "n": 320,
        "floor": 100,
        "value": 0.5,
        "ci_low": 0.4,
        "ci_high": 0.6,
        "shortfall": "",
        "note": "",
    }
    base.update(extra)
    return base


def _gated_payload(bars: list[dict], *, entry: bool, exit_: bool) -> dict:
    return {
        "generated_at_utc": "2026-12-07T00:00:00+00:00",
        "cells": [],
        "falsification": bars,
        "event_entry_validated": entry,
        "event_exit_validated": exit_,
        "event_better_than_v1_baseline": entry and exit_,
        "event_declaration_note": "synthetic declaration",
    }


# --- status gate: the four states -------------------------------------------


def test_status_falsified_when_any_bar_failed(tmp_path: Path) -> None:
    bars = [_bar_dict("F1", "failed", note="precision@20 0.000 vs bar 0.25")]
    bars += [_bar_dict(f"F{i}", "not_yet_falsifiable", shortfall="n short") for i in range(2, 7)]
    _write_report(
        tmp_path, "validation-2026-12-07.json", _gated_payload(bars, entry=False, exit_=False)
    )
    status = event_validation_status(tmp_path)
    assert status["event_validation_state"] == "falsified"
    assert status["event_entry_validated"] is False
    assert status["event_exit_validated"] is False
    assert "F1" in status["event_validation_reason"]
    assert status["event_validation_report"] == "validation-2026-12-07.json"
    assert status["event_falsification"][0]["bar"] == "F1"


def test_status_validated_when_declaration_holds(tmp_path: Path) -> None:
    bars = [_bar_dict(f"F{i}", "cleared") for i in range(1, 7)]
    _write_report(
        tmp_path, "validation-2026-12-07.json", _gated_payload(bars, entry=True, exit_=True)
    )
    status = event_validation_status(tmp_path)
    assert status["event_validation_state"] == "validated"
    assert status["event_entry_validated"] is True
    assert status["event_exit_validated"] is True
    assert status["event_better_than_v1_baseline"] is True


def test_status_not_yet_falsifiable_carries_shortfalls(tmp_path: Path) -> None:
    bars = [
        _bar_dict(
            "F1", "not_yet_falsifiable", n=40, shortfall="ranked resolved n = 40 vs floor 100"
        )
    ]
    bars += [_bar_dict(f"F{i}", "not_yet_falsifiable", shortfall="n short") for i in range(2, 7)]
    _write_report(
        tmp_path, "validation-2026-12-07.json", _gated_payload(bars, entry=False, exit_=False)
    )
    status = event_validation_status(tmp_path)
    assert status["event_validation_state"] == "not_yet_falsifiable"
    assert status["event_entry_validated"] is False
    assert "40 vs floor 100" in status["event_validation_reason"]


def test_status_unreported_for_legacy_report_without_block(tmp_path: Path) -> None:
    # A report written before the gates were wired carries no
    # falsification block: the gate reads unreported — NOT a pass.
    _write_report(
        tmp_path,
        "validation-2026-12-01.json",
        {"generated_at_utc": "2026-12-01T00:00:00+00:00", "cells": []},
    )
    status = event_validation_status(tmp_path)
    assert status["event_validation_state"] == "unreported"
    assert status["event_entry_validated"] is False
    assert status["event_exit_validated"] is False
    assert "predates" in status["event_validation_reason"]


def test_status_unreported_with_no_reports(tmp_path: Path) -> None:
    status = event_validation_status(tmp_path)
    assert status["event_validation_state"] == "unreported"
    assert status["event_validation_report"] is None


def test_mission_status_carries_event_keys_beside_24h_keys(tmp_path: Path) -> None:
    bars = [_bar_dict(f"F{i}", "cleared") for i in range(1, 7)]
    _write_report(
        tmp_path, "validation-2026-12-07.json", _gated_payload(bars, entry=True, exit_=True)
    )
    merged = mission_validation_status(tmp_path)
    # The 24h gates keep their keys; the event gate is additive (§6.2:
    # beside, never instead of).
    assert "entry_validated" in merged
    assert "exit_validated" in merged
    assert merged["event_validation_state"] == "validated"
    assert merged["event_entry_validated"] is True


# --- denominators: the spec's floors survive the wiring ----------------------


def _stamp_report_from_grading(tmp_path: Path, grading) -> None:
    """Stamp a report exactly as run_harness does, then save it."""
    report = ValidationReport()
    report.falsification = [bar.as_dict() for bar in grading.falsification]
    report.event_entry_validated = grading.event_entry_validated
    report.event_exit_validated = grading.event_exit_validated
    report.event_better_than_v1_baseline = grading.better_than_v1_baseline
    report.event_declaration_note = grading.declaration_note
    report.event_entry_summary = grading.entry_summary.as_dict()
    report.event_exit_summary = grading.exit_summary.as_dict()
    report.save(tmp_path / "validation-2026-12-07.json")


def _resolved_rows(n_events: int, n_non_events: int, *, events_on_top: bool) -> list[EventEntryRow]:
    rows: list[EventEntryRow] = []
    for i in range(n_events):
        rows.append(
            EventEntryRow(
                asset_id=1000 + i,
                decision_ts=T0 + timedelta(hours=i),
                p_event=0.8,
                expected_hours_to_peak=10.0,
                expected_peak_gain_pct=1.0,
                research_priority=10.0 + i if events_on_top else 0.01 * (i + 1),
                volume_rank_value=100.0 + i,
                resolution="resolved_event",
                actual_hours_to_peak=10.0,
                actual_peak_gain_pct=1.2,
                actual_max_gain_pct=1.2,
            )
        )
    for j in range(n_non_events):
        rows.append(
            EventEntryRow(
                asset_id=2000 + j,
                decision_ts=T0 + timedelta(hours=j),
                p_event=0.2,
                expected_hours_to_peak=10.0,
                expected_peak_gain_pct=0.3,
                research_priority=0.01 * (j + 1) if events_on_top else 10.0 + j,
                volume_rank_value=100.0 + j,
                resolution="resolved_no_event",
                actual_max_gain_pct=0.05,
            )
        )
    return rows


def test_below_report_floor_bars_are_not_yet_never_failed(tmp_path: Path) -> None:
    # n = 10 resolved: below the n>=30 report floor and the n>=100
    # verdict floor. Every bar must read not_yet_falsifiable with a
    # numeric shortfall — insufficient data is not a falsification.
    grading = grade_event_model(_resolved_rows(5, 5, events_on_top=True), [])
    assert grading.falsification
    assert all(bar.status == "not_yet_falsifiable" for bar in grading.falsification)
    f1 = next(bar for bar in grading.falsification if bar.bar == "F1")
    assert "100" in f1.shortfall
    _stamp_report_from_grading(tmp_path, grading)
    status = event_validation_status(tmp_path)
    assert status["event_validation_state"] == "not_yet_falsifiable"


def test_between_floors_bars_are_still_not_yet(tmp_path: Path) -> None:
    # n = 40 resolved: above the report floor (cells grade), below
    # the verdict floor — the bars still may not fail or clear.
    grading = grade_event_model(_resolved_rows(20, 20, events_on_top=True), [])
    f1 = next(bar for bar in grading.falsification if bar.bar == "F1")
    assert f1.status == "not_yet_falsifiable"
    assert "100" in f1.shortfall
    _stamp_report_from_grading(tmp_path, grading)
    assert event_validation_status(tmp_path)["event_validation_state"] == "not_yet_falsifiable"


def test_failed_bar_at_full_denominator_falsifies_through_the_chain(tmp_path: Path) -> None:
    # 320 resolved rows with the ranking INVERTED — every top-20 slot
    # is a non-event, so precision@20 is 0 at a full denominator:
    # F1 fails, and the failure survives report -> status intact.
    grading = grade_event_model(_resolved_rows(160, 160, events_on_top=False), [])
    f1 = next(bar for bar in grading.falsification if bar.bar == "F1")
    assert f1.status == "failed"
    assert grading.event_entry_validated is False
    _stamp_report_from_grading(tmp_path, grading)
    status = event_validation_status(tmp_path)
    assert status["event_validation_state"] == "falsified"
    assert "F1" in status["event_validation_reason"]


def test_clearing_bars_validate_through_the_chain(tmp_path: Path) -> None:
    grading = grade_event_model(_clearing_entry_rows(), _clearing_exit_rows())
    assert grading.event_entry_validated is True
    assert grading.event_exit_validated is True
    _stamp_report_from_grading(tmp_path, grading)
    status = event_validation_status(tmp_path)
    assert status["event_validation_state"] == "validated"
    assert status["event_better_than_v1_baseline"] is True


# --- harness wiring ------------------------------------------------------------


def _seed_label(session, asset_id: int, ts: datetime, label_type: str, value: str) -> None:
    session.add(
        models.Label(
            asset_id=asset_id,
            ts=ts,
            observed_at=ts,
            label_type=label_type,
            label_value=value,
            label_source=f"event-labels:{EVENT_VERSION}",
        )
    )


def _seed_forecast(
    session,
    asset_id: int,
    feature_ts: datetime,
    *,
    decision_ts: datetime,
    p_event: float | None,
    expected_hours: float | None,
    expected_gain: float | None,
) -> None:
    session.add(
        models.Forecast(
            asset_id=asset_id,
            decision_ts=decision_ts,
            observed_at=decision_ts,
            p_ignition_24h=0.5,
            p_collapse_24h=0.2,
            expected_hours_to_peak=expected_hours,
            expected_hours_to_collapse=None,
            p_event=p_event,
            expected_peak_gain_pct=expected_gain,
            details={"source_features_ts": feature_ts.isoformat()},
            model_version=EVENT_VERSION,
        )
    )


def test_run_harness_stamps_falsification_block(session) -> None:
    chain, _source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address="GateSeed1111111111111111111111111111111111",
        symbol="GATE",
        name="Gate Fixture",
        first_seen_at=T0,
    )
    forecast_now = datetime.now(UTC) - timedelta(hours=1)
    # 3 completed events + 1 completed no-event + 1 censored point,
    # graded through the event-label fallback (no S15 label universe
    # seeded): every forecast point must be denominated.
    for idx, (hours, gain) in enumerate([(8.0, 0.5), (12.0, 0.8), (20.0, 1.2)]):
        ts = T0 + timedelta(hours=idx)
        _seed_label(session, asset.id, ts, "event_occurred", "1")
        _seed_label(session, asset.id, ts, "event_complete", "1")
        _seed_label(session, asset.id, ts, "event_hours_to_peak", f"{hours:.6f}")
        _seed_label(session, asset.id, ts, "event_peak_gain_pct", f"{gain:.6f}")
        _seed_forecast(
            session,
            asset.id,
            ts,
            decision_ts=forecast_now + timedelta(minutes=idx),
            p_event=0.8,
            expected_hours=hours,
            expected_gain=gain,
        )
    no_event_ts = T0 + timedelta(hours=3.0)
    _seed_label(session, asset.id, no_event_ts, "event_occurred", "0")
    _seed_label(session, asset.id, no_event_ts, "event_complete", "1")
    _seed_forecast(
        session,
        asset.id,
        no_event_ts,
        decision_ts=forecast_now + timedelta(minutes=3),
        p_event=0.1,
        expected_hours=None,
        expected_gain=None,
    )
    censored_ts = T0 + timedelta(hours=4.0)
    _seed_label(session, asset.id, censored_ts, "event_censored", "1")
    _seed_forecast(
        session,
        asset.id,
        censored_ts,
        decision_ts=forecast_now + timedelta(minutes=4),
        p_event=0.99,
        expected_hours=1.0,
        expected_gain=9.0,
    )
    session.commit()

    report = run_harness(session, min_samples=1)

    assert [bar["bar"] for bar in report.falsification] == ["F1", "F2", "F3", "F4", "F5", "F6"]
    # Five points is far below every verdict floor: not-yet, honestly.
    assert all(bar["status"] == "not_yet_falsifiable" for bar in report.falsification)
    assert report.event_entry_validated is False
    assert report.event_exit_validated is False
    assert report.event_entry_summary["eligible"] == 5
    assert report.event_entry_summary["resolved"] == 4
    assert report.event_entry_summary["censored"] == 1
    outputs = {cell.output for cell in report.cells}
    assert "entry_event" in outputs
    assert "exit_event" in outputs
    # The report-only event_forecast cells stay available, unchanged.
    assert "event_forecast" in outputs
    assert any(note.startswith("event falsification gates:") for note in report.notes)
    payload = json.loads(report.to_json())
    assert payload["falsification"][0]["bar"] == "F1"
    assert payload["event_entry_validated"] is False
    assert "event_entry_summary" in payload


# --- engine gate -----------------------------------------------------------------


def _engine_asset(session, symbol: str) -> models.Asset:
    chain, _source = seed_reference(session)
    return upsert_asset(
        session,
        chain_id=chain.id,
        address=f"Addr{symbol}11111111111111111111111111111111111",
        symbol=symbol,
        name=symbol,
        first_seen_at=T0,
    )


def _engine_features(session, asset: models.Asset, ts: datetime, *, signal: float) -> None:
    values = {
        "volume_acceleration": signal,
        "liquidity_depth": 200_000.0,
        "volatility": 5.0,
        "rpc_pool_health": 1.0,
    }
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


def _engine_label(session, asset: models.Asset, ts: datetime, label_type: str, value: str) -> None:
    session.add(
        models.Label(
            asset_id=asset.id,
            ts=ts,
            observed_at=ts,
            label_type=label_type,
            label_value=value,
            label_source=f"event-labels:{EVENT_VERSION}",
        )
    )


def _engine_completed_point(
    session,
    asset: models.Asset,
    ts: datetime,
    *,
    occurred: bool,
    hours_to_peak: float = 12.0,
    peak_gain_pct: float = 0.6,
    forward_max_drawdown_pct: float = -0.2,
) -> None:
    _engine_label(session, asset, ts, "event_occurred", "1" if occurred else "0")
    if occurred:
        _engine_label(session, asset, ts, "event_hours_to_peak", f"{hours_to_peak:.6f}")
        _engine_label(session, asset, ts, "event_peak_gain_pct", f"{peak_gain_pct:.6f}")
        _engine_label(session, asset, ts, "event_hours_to_trough", f"{hours_to_peak + 6.0:.6f}")
    _engine_label(
        session, asset, ts, "event_forward_max_drawdown_pct", f"{forward_max_drawdown_pct:.6f}"
    )
    _engine_label(session, asset, ts, "event_complete", "1")


def _seed_trainable_population(session) -> None:
    # The 40-asset alternating fixture from test_event_engine.py: a
    # trainable two-class population whose run publishes forecasts.
    for index in range(40):
        asset = _engine_asset(session, f"G{index:02d}")
        ts = T0 + timedelta(hours=index)
        occurred = index % 2 == 0
        _engine_features(session, asset, ts, signal=3.0 if occurred else 0.1)
        _engine_completed_point(
            session,
            asset,
            ts,
            occurred=occurred,
            hours_to_peak=6.0 + index,
            peak_gain_pct=0.3 + 0.02 * index,
            forward_max_drawdown_pct=-0.85 if index % 5 == 0 else -0.15,
        )
    session.flush()


def _last_health_state(session) -> str:
    health = session.scalars(
        select(models.SystemHealth).where(models.SystemHealth.component == "forecast_event")
    ).all()
    assert health
    return health[-1].state


def test_engine_run_flips_to_falsified_when_gate_falsified(session, monkeypatch) -> None:
    _seed_trainable_population(session)
    gate = {
        "event_validation_state": "falsified",
        "event_validation_report": "validation-2026-12-07.json",
        "event_validation_reason": "event model FALSIFIED by F1",
        "event_falsification": [_bar_dict("F1", "failed", note="precision@20 0.000")],
    }
    monkeypatch.setattr("forecast.event_engine._falsification_gate", lambda: gate)
    result = EventForecastEngine().run(session, decision_ts=T0 + timedelta(days=200))
    # The gate flips the STATUS; the forecasts are still written.
    assert result["status"] == "falsified"
    assert result["forecasts"] > 0
    assert result["falsification"][0]["bar"] == "F1"
    assert result["validation"]["state"] == "falsified"
    assert _last_health_state(session) == "red"


def test_engine_run_stays_ok_when_gate_not_yet_falsifiable(session, monkeypatch) -> None:
    _seed_trainable_population(session)
    gate = {
        "event_validation_state": "not_yet_falsifiable",
        "event_validation_report": "validation-2026-12-07.json",
        "event_validation_reason": "event model not yet falsifiable",
        "event_falsification": [_bar_dict("F1", "not_yet_falsifiable", shortfall="n short")],
    }
    monkeypatch.setattr("forecast.event_engine._falsification_gate", lambda: gate)
    result = EventForecastEngine().run(session, decision_ts=T0 + timedelta(days=200))
    assert result["status"] == "ok"
    assert result["validation"]["state"] == "not_yet_falsifiable"
    assert "falsification" not in result
    assert _last_health_state(session) == "ok"


def test_engine_run_unaffected_when_gate_unreadable(session, monkeypatch) -> None:
    _seed_trainable_population(session)
    monkeypatch.setattr("forecast.event_engine._falsification_gate", lambda: None)
    result = EventForecastEngine().run(session, decision_ts=T0 + timedelta(days=200))
    assert result["status"] == "ok"
    assert "validation" not in result
    assert _last_health_state(session) == "ok"
