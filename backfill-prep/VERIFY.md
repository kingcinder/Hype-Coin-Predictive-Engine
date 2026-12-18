# Post-Backfill Verification Pack

**Purpose.** Prove — from the live database and the service's own logs, not
from the import's self-report — that the codypc-era historical backfill gave
the VPS engine real labels, a trainable sample pool, live forecasts, and a
healthy post-restart cycle. Every check prints `PASS` / `FAIL` / `N-A` with
its numbers. The script exits non-zero if any must-pass check fails.

**Files** (both in `/opt/serpent/backfill-prep/`, serpent-owned):

- `verify_backfill.py` — the checker.
- `VERIFY.md` — this runbook.
- Pre-existing staging it reads: `counts-before.txt` (assets 3,500 /
  features 2,727,900 / market_snapshots 25,487 / labels 0 / forecasts 0)
  and `schema-vps.txt`.

## How to run

On the VPS, as a user who can read the systemd journal (the `serpent` user
cannot; use sudo). The database is only ever opened read-only:

```bash
sudo env PYTHONDONTWRITEBYTECODE=1 \
    /opt/serpent/.venv/bin/python \
    /opt/serpent/backfill-prep/verify_backfill.py
echo $?   # 0 = every must-pass check passed
```

Options: `--db <path>` and `--engine-root <path>` override the defaults
(`/opt/serpent/serpent.db`, `/opt/serpent`).

**When to run:** after the import, after the direct
`ForecastEngine().run()`, and after `serpent.service` has been restarted and
completed at least one full scan cycle. Running it earlier is safe and
useful — it reports the not-yet state honestly (see "Expected before-state"
below) — but the service checks are only meaningful once a post-restart
cycle exists.

## Read-only guarantee

- Direct SQL goes through a `mode=ro` SQLite URI with `PRAGMA query_only`.
- The one engine function used (`data_lake.labels.label_generation_progress`)
  runs on a SQLAlchemy session bound to a read-only connection creator, and
  the session is rolled back, never committed.
- Service evidence is `systemctl is-active/show` and `journalctl` reads,
  with a fallback to the engine's own `GET /engine/status`. The script never
  starts, stops, or restarts anything and writes nothing.

## The checks

### 1. `label_census_core` — must-pass
Counts by `(label_type, label_value)`. PASS requires **ignition > 0 at both
values 0 and 1, and collapse > 0 at both values 0 and 1**. A one-sided
census means the imported window produced only pumps or only collapses —
the trainer would learn a degenerate class balance. The full census table
(all types; continuous types with distinct/min/max) is printed above the
verdicts.

### 2. `label_census_mission_continuous` — must-pass
`forward_max_gain_pct`, `forward_max_drawdown_pct`, `hours_to_peak`,
`hours_to_trough` each > 0. These are written wherever a forward path was
earned (positives always; zero-claims only with sufficient forward-snapshot
density), so with a real sample pool all four must be populated.
`harvest_window_start_hours` is printed in the census for information only —
it is legitimately absent when no episode row qualified.

### 3. `label_census_mission_harvest` — must-pass when depth inputs exist
`executable_peak_gain_s02/s10/s25`, `collapse_confirmed`, `second_leg` each
> 0. These labels are written only for points with a usable depth path
(`liquidity_snapshots.reserve_usd > 0` aligned to the forward window);
absence where no depth path exists is by design, not zeros. The check
therefore first measures its input proxy — labeled assets that have a
positive-depth liquidity path. Proxy = 0 → **N-A**. Proxy > 0 and any type
at 0 → FAIL. (`collapse_confirmed` / `second_leg` need only be *populated*;
their 0/1 split depends on market outcomes.)

### 4. `label_census_mission_exit_window` — must-pass when depth+volume inputs exist
`exit_window_feasible_s02/s10/s25` each > 0. Same absence rule as harvest,
plus a volume leg: the input proxy is labeled assets with both a depth path
and at least one `market_snapshots.volume_usd` print. Proxy = 0 → **N-A**.

### 5. `training_samples` — must-pass
The engine's own recount, `data_lake.labels.label_generation_progress()`:
PASS requires `usable_forecast_samples >= 30` (the configured
`forecast_min_samples`) **and** `ready_to_train == True`. This is the exact
gate `ForecastEngine.run` applies, recomputed independently of the run that
produced the labels.

### 6. `forecasts_present` — must-pass
PASS requires all of: `COUNT(forecasts) > 0`; **every** forecast row has
`model_version = 'gbm-hist-v1'` (the configured `forecast_model_version`);
the latest `observed_at` is ≤ 2h old. The check also reports the latest
`decision_ts`/`observed_at` ages and the **asset-origin split** of forecast
rows — `live_only` (asset has live-era features), `imported_only` (asset's
features are all pre-frontier history), `both` (an asset the VPS already
tracked live that also received imported history), `unclassified`.
Definitions: the *live frontier* is the earliest `features.decision_ts`
among rows observed in the live era (`observed_at >= 2026-12-01 00:00:00`,
the fresh DB's first live day); an asset "has imported history" if it has
feature keys older than that frontier. Expect `both` and `live_only` rows
(the model predicts for live assets) plus `imported_only` rows for
history-only assets.

### 7. `forecast_health_row` — must-pass
Latest `system_health` row with `component='forecast'`: PASS requires
`state='ok'` and the success message shape `"<N> forecasts, <M> labeled
samples"` written by `ForecastEngine.run`. A `yellow` row saying
`"… labeled samples < min 30; model not trained"` is the pre-backfill state
and FAILs.

### 8. `retention_safety` — informational (never fails the run)
Imported feature keys are the distinct `(asset_id, decision_ts)` keys older
than the live frontier (definition in check 6). The check counts how many
carry ≥ 1 label at the same key — features-retention **Rule 1 keeps labeled
keys at any age**, so those keys are prune-proof — versus unlabeled imported
keys, which remain prunable. Unlabeled imported keys are *expected*: they
are the density-censored points that never earned labels and contribute no
samples. If no imported keys exist yet, the check is **N-A**. Read the two
numbers as the retention exposure report, not as a verdict on the backfill.

### 9. `service_active` — must-pass
`systemctl is-active serpent.service` must print `active`.

### 10. `latest_scan_completed` — must-pass
The journal's latest `engine_scan_complete` event must be timestamped at or
after the current service start (`ExecMainStartTimestamp`), proving a scan
completed under the *restarted* process, not the pre-import one. If the
journal is unreadable, the check falls back to `GET /engine/status`
(status running, an iteration underway/completed) and says so.

### 11. `forecast_stage_clean` — must-pass when evidence exists
The latest post-restart `engine_forecast_training_complete` journal event
must not have `status = insufficient_data` (or `error`). If no training run
has been logged since the restart — expected once a model exists, because
training is cadence-gated to 24h — the check accepts a latest
`component='forecast'` health row in state `ok` as the evidence instead. If
neither exists yet, **N-A**: re-run after the first full post-restart cycle.

## Expected before-state (verified 2026-12-01 ~22:21 UTC)

Run against the live DB before the backfill lands, the pack reported
exactly the honest zero state — this output is the pack's own test that it
works:

- totals: labels=0, forecasts=0 (assets/features/snapshots already grown
  past the staged before-counts by live operation)
- `label_census_core` FAIL (0/0/0/0), `label_census_mission_continuous`
  FAIL (all four at 0)
- `label_census_mission_harvest` N-A, `label_census_mission_exit_window`
  N-A (no labeled assets, so no input proxies)
- `training_samples` FAIL (usable=0, ready_to_train=False)
- `forecasts_present` FAIL (count=0)
- `forecast_health_row` FAIL (yellow, "0 labeled samples < min 30; model
  not trained")
- `retention_safety` N-A (no imported keys yet)
- `service_active` PASS, `latest_scan_completed` PASS (iteration 9)
- `forecast_stage_clean` FAIL (latest run: insufficient_data, samples=0)
- **Summary: 2 PASS, 6 FAIL (must-pass), 3 N-A — verdict FAIL, exit 1**

## Reading a post-backfill run

A healthy landing is: all of checks 1, 2, 5, 6, 7, 9, 10, 11 PASS; checks 3
and 4 PASS (the codypc-era DB has deep liquidity history, so their proxies
should be > 0); check 8 reports a large labeled/protected count with a
smaller prunable remainder. Anything else names its own fault:

- Core census one-sided → imported window's class balance is degenerate;
  widen the extract window.
- Samples < 30 despite labels → labels and features don't share keys
  (timestamp format drift on import is the prime suspect).
- Forecasts present but wrong version or stale → a different writer than
  the trained engine produced them, or inference isn't refreshing.
- Health row still yellow → the direct `ForecastEngine().run()` never
  completed a training pass, whatever the import did.
