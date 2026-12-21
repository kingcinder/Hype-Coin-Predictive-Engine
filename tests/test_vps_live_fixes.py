"""Coverage for the six production fixes that ran uncommitted on the VPS
from 2026-12-01 and were landed verbatim (see PR description). Each test
pins the behavior the fix introduced, not the pre-fix behavior.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import respx
from httpx import Response
from sqlalchemy import func, select

from crawlers.sources.whale_tracker import _WSOL_MINT, _extract_sol_transfer
from ingestion.data_quality import check_market_snapshots
from ops.notifier import NtfyNotifier
from storage import models
from tests.conftest import seed_market_asset

NOW = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
WATCH = "H8sMJSCQxfKiFTCfDR3DUMLPwcRbM61LGFJ8N4dK3WjS"


def _sol_tx(*, native_delta_lamports: int, wsol_pre: float, wsol_post: float) -> dict:
    return {
        "transaction": {"message": {"accountKeys": [{"pubkey": WATCH}, {"pubkey": "Other"}]}},
        "meta": {
            "preBalances": [10_000_000_000, 0],
            "postBalances": [10_000_000_000 + native_delta_lamports, 0],
            "preTokenBalances": [
                {"owner": WATCH, "mint": _WSOL_MINT, "uiTokenAmount": {"uiAmount": wsol_pre}}
            ],
            "postTokenBalances": [
                {"owner": WATCH, "mint": _WSOL_MINT, "uiTokenAmount": {"uiAmount": wsol_post}}
            ],
        },
    }


def test_extract_sol_transfer_sums_native_and_wsol_legs() -> None:
    # Exchange wallets move SOL value as wSOL token balances; the native
    # leg alone measured ~0 and the whale threshold could never fire.
    tx = _sol_tx(native_delta_lamports=-2_000_000_000, wsol_pre=100.0, wsol_post=1_500.0)
    assert _extract_sol_transfer(tx, WATCH) == 1_398.0


def test_extract_sol_transfer_wsol_only_when_account_not_in_keys() -> None:
    tx = _sol_tx(native_delta_lamports=0, wsol_pre=0.0, wsol_post=250.0)
    tx["transaction"]["message"]["accountKeys"] = [{"pubkey": "SomeoneElse"}]
    assert _extract_sol_transfer(tx, WATCH) == 250.0
    # Truly absent account still yields None, not a fabricated zero.
    tx["meta"]["preTokenBalances"] = []
    tx["meta"]["postTokenBalances"] = []
    assert _extract_sol_transfer(tx, WATCH) is None


def test_data_quality_judges_staleness_on_observed_at() -> None:
    # Stored ts is the hourly candle open: a just-fetched current-hour
    # candle is up to ~60min "old" on ts alone and must not flag stale
    # when observed_at is fresh. Without observed_at, ts still governs.
    snap = {
        "pair_id": 1,
        "price_usd": 1.0,
        "ts": NOW - timedelta(minutes=55),
        "observed_at": NOW - timedelta(minutes=1),
    }
    assert check_market_snapshots([snap], decision_ts=NOW).stale_count == 0
    del snap["observed_at"]
    assert check_market_snapshots([snap], decision_ts=NOW).stale_count == 1


def test_notifier_flush_budget_defers_backlog(session, monkeypatch) -> None:
    asset = seed_market_asset(session)
    for _ in range(3):
        session.add(
            models.Alert(
                asset_id=asset.id,
                alert_type="ignition_detected",
                threshold_version="test",
                state="open",
                message="ignition_detected fired",
                created_at=NOW,
            )
        )
    session.commit()

    notifier = NtfyNotifier()
    # Settings is a shared singleton: monkeypatch so the budget of 1
    # cannot leak into other notifier tests.
    monkeypatch.setattr(notifier.settings, "ntfy_enabled", True)
    monkeypatch.setattr(notifier.settings, "ntfy_topic", "serpent-test")
    monkeypatch.setattr(notifier.settings, "ntfy_daily_digest_enabled", False)
    monkeypatch.setattr(notifier.settings, "ntfy_flush_max_attempts", 1)

    with respx.mock:
        route = respx.post("https://ntfy.sh/").mock(return_value=Response(200, content=b"ok"))
        result = notifier.flush(session, decision_ts=NOW)
        session.commit()

    # One attempt inside the budget; the rest stay un-notified for the
    # next scan instead of stretching this one.
    assert route.call_count == 1
    assert result["sent"] == 1
    assert result["deferred"] == 2
    assert result["pending"] == 3


def test_evm_watcher_rewinds_cursor_beyond_getlogs_span(session, monkeypatch) -> None:
    from mempool.evm import _MAX_GETLOGS_SPAN, EVMFactoryWatcher

    watcher = EVMFactoryWatcher("base", "0x8909Dc15e40173Ff4699343b6eB8132c65e18eC6")
    latest = 200_000
    spans: list[tuple[int, int]] = []
    monkeypatch.setattr(watcher, "_cursor_block", lambda *a, **k: 0)
    monkeypatch.setattr(watcher, "_block_number", lambda: latest)
    monkeypatch.setattr(
        watcher,
        "_pair_created_logs",
        lambda start, end: spans.append((start, end)) or [],
    )
    monkeypatch.setattr(watcher, "_set_cursor_block", lambda *a, **k: None)
    try:
        source = SimpleNamespace(id=1)
        assert watcher.watch(session, source=source, decision_ts=NOW) == 0
    finally:
        watcher.close()
    # A cursor 200k blocks behind can never be served by eth_getLogs;
    # the watcher must skip to the servable tail window, not wedge.
    assert spans == [(latest - _MAX_GETLOGS_SPAN, latest)]


def test_probe_asset_websites_stores_evidence(session, monkeypatch) -> None:
    from ingestion.service import IngestionService

    service = IngestionService()
    service.ensure_reference_data(session)
    seed_market_asset(session)  # website_url=https://example.org
    session.commit()

    class _FakeWebsiteClient:
        def probe(self, url: str) -> dict:
            return {"url": url, "ok": True, "status_code": 200}

        def close(self) -> None:
            pass

    monkeypatch.setattr("ingestion.service.StaticWebsiteClient", _FakeWebsiteClient)
    assert service._probe_asset_websites(session) == 1
    session.commit()

    source = session.scalar(select(models.Source).where(models.Source.name == "website_probe"))
    evidence = session.scalar(
        select(func.count())
        .select_from(models.RawEvidenceItem)
        .where(models.RawEvidenceItem.source_id == source.id)
    )
    assert evidence == 1
