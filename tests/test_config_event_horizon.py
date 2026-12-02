"""Event-horizon config alignment (stream S02).

Pins the config-secondary slice of the event-based redesign:

- the dead ``data_lake_dense_label_forward_hours`` setting is gone (it had
  zero consumers; the dense seeder reads the forecast horizon, never a
  lake-local window);
- the features-retention windows are derived from the 1008h event
  censoring cap, not from the retired fixed 24h forward window;
- the backtest autopilot's forward bound is the cap, not a 24h slice.
"""

from __future__ import annotations

from common.config import Settings

EVENT_CAP_HOURS = 1008.0


def test_dead_dense_label_setting_removed() -> None:
    assert "data_lake_dense_label_forward_hours" not in Settings.model_fields
    settings = Settings(_env_file=None)
    assert not hasattr(settings, "data_lake_dense_label_forward_hours")


def test_retention_windows_derive_from_event_cap() -> None:
    settings = Settings(_env_file=None)
    # A point stays unresolved until its event completes or the cap
    # censors it, so the pending window spans the full cap.
    assert settings.features_retention_pending_hours == EVENT_CAP_HOURS
    # Rule 6 protects labelable keys for the cap PLUS the same 48h
    # seeder slack as resolving (integration ruling on the S02/S18
    # conflict: S02 had mission == cap exactly; S18's cap + 48h won --
    # a row pruned at exactly the cap hour can vanish between label
    # resolution and the next training pass, and Rule 6's own
    # max(mission, cap) floor keeps the slack from ever undercutting
    # the cap). 
    assert (
        settings.features_retention_mission_horizon_hours
        == EVENT_CAP_HOURS + 48.0
    )
    # Resolving keeps the original slack derivation: two missed-retrain
    # days (48h) beyond the window it follows -- now the cap.
    assert (
        settings.features_retention_resolving_hours
        == settings.features_retention_pending_hours + 48.0
    )


def test_backtest_autopilot_forward_bound_is_event_cap() -> None:
    # S17 renamed the setting to backtest_autopilot_event_cap_hours;
    # the bound it names is still the event cap.
    settings = Settings(_env_file=None)
    assert settings.backtest_autopilot_event_cap_hours == int(EVENT_CAP_HOURS)
    assert not hasattr(settings, "backtest_autopilot_forward_hours")


def test_retention_windows_still_env_overridable(monkeypatch) -> None:
    monkeypatch.setenv("FEATURES_RETENTION_MISSION_HORIZON_HOURS", "168")
    settings = Settings(_env_file=None)
    assert settings.features_retention_mission_horizon_hours == 168.0
