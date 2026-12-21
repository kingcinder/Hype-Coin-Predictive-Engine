"""Event-based exit signals (S14: exit logic re-based on the event
forecast).

The exit stack's timing now comes from the EVENT — the forecast's
predicted hours-to-peak and the episode's own confirmed peak ->
trough resolution — never from the retired 24h pacing horizon:

- ``forecast.cohort_exit.predicted_peak_exit_signal`` times the
  recommendation at the predicted peak: ~500h for a three-week
  build, 0.75h for a 45-minute ignition, clamped at the 1008h
  censoring cap.
- ``backtest.replay`` episodes resolve over the event span under the
  default (cap) window: an event that completes inside the observed
  rows earns its episode even when the cap has not elapsed, and its
  path times the peak at its true hour.
- ``trading.exit_policy.replay_exit_rows`` builds its grading
  episodes at the cap.

Hard limits pinned here: ``exit_pacing_enabled`` stays False and the
entry social prior stays 1.25 — this stream changed what the signals
compute, not any gated behavior.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from backtest.replay import iter_replay_entries
from common.config import Settings
from forecast.cohort_exit import predicted_peak_exit_signal
from forecast.hazard import HazardFit
from storage.repository import (
    insert_market_snapshot_once,
    upsert_asset,
    upsert_pool_and_pair,
)
from tests.conftest import seed_reference

T0 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
H = timedelta(hours=1)
M = timedelta(minutes=1)


# ── predicted_peak_exit_signal: timing comes from the forecast ─────────────


def _fit(mean: float, curve: tuple[float, ...]) -> HazardFit:
    return HazardFit(mean_time_to_collapse=mean, event_count=10, at_risk_count=20, curve=curve)


def test_signal_times_a_500h_event_at_500h_not_24h():
    model = {"parabolic": _fit(500.0, (1.0, 0.9, 0.5))}
    signal = predicted_peak_exit_signal(
        model,
        phase="parabolic",
        expected_hours_to_peak=500.0,
        expected_peak_gain_pct=2.0,
        settings=Settings(),
    )
    assert signal.basis == "predicted_peak"
    assert signal.exit_at_hours == pytest.approx(500.0)
    assert signal.expected_peak_gain_pct == pytest.approx(2.0)


def test_signal_times_a_45_minute_event_at_three_quarters_of_an_hour():
    model = {"ignition": _fit(0.75, (1.0, 0.4, 0.1))}
    signal = predicted_peak_exit_signal(
        model, phase="ignition", expected_hours_to_peak=0.75, settings=Settings()
    )
    assert signal.basis == "predicted_peak"
    assert signal.exit_at_hours == pytest.approx(0.75)


def test_signal_clamps_a_prediction_past_the_cap_to_the_cap():
    settings = Settings()
    signal = predicted_peak_exit_signal(
        {}, phase="parabolic", expected_hours_to_peak=5000.0, settings=settings
    )
    assert signal.exit_at_hours == pytest.approx(float(settings.forecast_event_cap_hours))


def test_signal_falls_back_to_the_cohort_mean_without_a_forecast_prediction():
    model = {"saturation": _fit(500.0, (1.0, 0.9, 0.5))}
    signal = predicted_peak_exit_signal(model, phase="saturation", settings=Settings())
    assert signal.basis == "cohort_mean"
    assert signal.exit_at_hours == pytest.approx(500.0)


def test_signal_with_no_evidence_is_no_signal():
    signal = predicted_peak_exit_signal({}, phase="ignition", settings=Settings())
    assert signal.basis == "none"
    assert signal.exit_at_hours is None
    assert signal.closing_hazard == 0.0


def test_gated_defaults_untouched():
    settings = Settings()
    assert settings.exit_pacing_enabled is False
    assert settings.entry_social_prior_multiplier == 1.25
    assert settings.forecast_event_cap_hours == 1008


# ── replay episodes resolve over the event span ─────────────────────────────


def _seed_series(session, points, *, symbol: str):
    chain, source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address=f"{symbol}1111111111111111111111111111111111",
        symbol=symbol,
        name=f"{symbol} Fixture",
        first_seen_at=T0 - timedelta(days=1),
    )
    quote = upsert_asset(
        session,
        chain_id=chain.id,
        address="USDC111111111111111111111111111111111111",
        symbol="USDC",
        name="USD Coin",
        first_seen_at=T0 - timedelta(days=365),
    )
    _pool, pair = upsert_pool_and_pair(
        session,
        chain_id=chain.id,
        dex_id="raydium",
        pair_address=f"{symbol}Pair111111111111111111111111111111",
        base_asset_id=asset.id,
        quote_asset_id=quote.id,
        created_at_source=T0 - timedelta(days=1),
    )
    for ts, price in points:
        insert_market_snapshot_once(
            session,
            pair_id=pair.id,
            source_id=source.id,
            ts=ts,
            observed_at=ts,
            price_usd=price,
            volume_usd=10_000.0,
        )
    session.commit()
    return asset


def _slow_event_price(h: int) -> float:
    """Three-week build: peak 3.0 at +500h, confirmed cross at +505h,
    trough 1.2 at +510h, partial recovery after."""
    if h < 490:
        return 1.0
    if h < 500:
        return 1.0 + (h - 490) * 0.2
    if h == 500:
        return 3.0
    if h <= 504:
        return 2.6
    if h == 505:
        return 1.4
    if h <= 509:
        return 1.3
    if h == 510:
        return 1.2
    return 1.35


def test_replay_episode_times_a_500h_peak_at_500h(session):
    points = [(T0 + h * H, _slow_event_price(h)) for h in range(521)]
    asset = _seed_series(session, points, symbol="SLOWEV")
    end = T0 + 520 * H
    entries = list(
        iter_replay_entries(session, asset_ids=[asset.id], start=T0, end=end, step_hours=520.0)
    )
    assert len(entries) == 1
    entry = entries[0]
    # The peak is timed on the event clock — 500h, not truncated to 24h.
    assert entry.path.hours_to_peak == pytest.approx(500.0)
    # The episode ends at its trough print, not at the cap or at 24h.
    assert entry.forward_rows[-1][0] == T0 + 510 * H
    assert entry.forward_rows[-1][1] == pytest.approx(1.2)

    # Contrast: the same path under the old fixed 24h window sees no
    # event at all — the forward slice closes a day in, mid-build.
    fixed = list(
        iter_replay_entries(
            session,
            asset_ids=[asset.id],
            start=T0,
            end=end,
            step_hours=520.0,
            forward_hours=24,
        )
    )
    assert len(fixed) == 1
    assert fixed[0].forward_rows[-1][0] == T0 + 24 * H
    assert fixed[0].path.max_gain_pct < 0.20


def test_replay_episode_times_a_45_minute_peak(session):
    # 5-minute prints: entry at +5m, peak 2.6 at +45m, give-back cross
    # at +60m, trough at +65m, quiet recovery to 1.25 after.
    prices = {
        0: 1.0,
        5: 1.0,
        15: 1.3,
        30: 1.9,
        45: 2.6,
        50: 2.6,
        60: 1.2,
        65: 1.15,
    }
    points = [(T0 + m * M, price) for m, price in sorted(prices.items())]
    points += [(T0 + m * M, 1.25) for m in range(75, 181, 5)]
    asset = _seed_series(session, points, symbol="FASTEV")
    end = T0 + 3 * H
    entries = list(
        iter_replay_entries(session, asset_ids=[asset.id], start=T0, end=end, step_hours=3.0)
    )
    assert len(entries) == 1
    entry = entries[0]
    assert entry.path.hours_to_peak == pytest.approx(0.75)
    assert entry.forward_rows[-1][0] == T0 + 65 * M


def test_replay_censored_event_earns_no_episode(session):
    # Still rising at the replay end, cap nowhere near elapsed: the
    # event is unresolved (censored) — skipped, never a fake episode.
    points = [(T0 + h * H, 1.0 + 0.05 * h) for h in range(49)]
    asset = _seed_series(session, points, symbol="CENEV")
    entries = list(
        iter_replay_entries(
            session, asset_ids=[asset.id], start=T0, end=T0 + 48 * H, step_hours=48.0
        )
    )
    assert entries == []


# ── replay_exit_rows builds episodes at the cap ─────────────────────────────


def test_replay_exit_rows_passes_the_event_cap(monkeypatch, session):
    import trading.exit_policy as exit_policy

    asset = _seed_series(session, [(T0, 1.0)], symbol="CAPEV")
    assert asset.id is not None
    captured: dict = {}

    def fake_iter(_session, **kwargs):
        captured.update(kwargs)
        return iter(())

    monkeypatch.setattr(exit_policy, "iter_replay_entries", fake_iter)
    rows = exit_policy.replay_exit_rows(session, start=T0, end=T0 + H, settings=Settings())
    assert rows == []
    assert captured["forward_hours"] == Settings().forecast_event_cap_hours
    assert captured["forward_hours"] != Settings().forecast_forward_hours
