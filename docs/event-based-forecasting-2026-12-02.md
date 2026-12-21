# Event-Based Forecasting — Design (2026-12-02)

Dither's criteria correction, verbatim in substance (2026-12-02 06:06–06:09 PST):
the prediction target is NOT a 24-hour event. The event's timescale is
variable — **45 minutes to 4–5 weeks**. `forecast_forward_hours=24` is a
config artifact, not the mission. Chosen design: **event-based —
time-to-peak, no fixed window.**

The 24h machinery stays exactly as it is (labels, forecaster, cycle). The
event-based layer is additive and version-separated, the same pattern the
codebase already uses for dense/replay labels and additive label passes.

## 1. Event definition

From a decision point (a feature snapshot at time `t0`, entry price `p0`):

- **Qualifying rise (the event):** price reaches `p0 * (1 + ignition_threshold)`
  at any time after `t0`. Threshold **reused**: `forecast_ignition_threshold`
  = **0.20** (`common/config.py:514`) — the same constant the existing
  `ignition` label uses. (Note: +100% appears in validation as a *hit
  criterion* for grading 24h forecasts; it is not the label-code threshold.
  The label code's ignition threshold is +20%, and that is what "ignition"
  means everywhere in this codebase, so the event reuses it.)

  **Two constants, two roles — do not conflate them (constants audit,
  2026-12-02):** `forecast_ignition_threshold = 0.20`
  (`common/config.py:515`) is the *label* ignition threshold and IS the
  event definition for this redesign (the +20% label event with a
  confirmed peak). `ENTRY_GAIN_THRESHOLD = 1.0`
  (`validation/harness.py:107`) is the *validation hit* definition (+100%)
  used by the entry-precision / falsify cells; it stays in that validation
  role only and is never the event definition. Event validation reads
  occurrence from the `event_occurred` label as written; it does not
  re-derive occurrence from any gain bar.
- **Peak:** the running forward maximum after `t0`. The peak is **confirmed**
  when the price subsequently falls by `harvest_collapse_drawdown_fraction`
  = **0.50** from the peak and does not recover to within
  `harvest_collapse_recovery_fraction` = **0.20** of the peak within
  `_COLLAPSE_RECOVERY_WINDOW` = **4h** — the existing peak-collapse
  confirmation rule from `forecast/harvest.py` (`_collapse_confirmed`),
  applied to the spot-price series instead of the depth-weighted EV series.
  All three constants are reused, not re-chosen.
- **Event cap:** `forecast_event_cap_hours` = **1008** (6 weeks, new
  constant). The cap is a **censoring boundary, not a window**: nothing is
  claimed about times beyond it, and an event unresolved at the cap is
  right-censored — never labeled 0.
- **Exit side:** after the confirmed peak, the trough is the minimum price
  from the peak onward (to cap / data end); post-peak drawdown is measured
  **from the peak** (`trough / peak − 1`) — the give-back an exit near the
  peak avoids.

### Resolution states per decision point

| State | Condition | Rows written |
|---|---|---|
| **Completed — event** | Qualifying rise occurred AND peak confirmed | full event label set, `event_complete="1"` |
| **Completed — no event** | `t0 + cap <= now`, no qualifying rise, forward evidence sufficient over the whole span (reused `forward_evidence_sufficient` with `window=cap`) | `event_occurred="0"`, `event_complete="1"` |
| **Censored** | Anything else: still rising, peak unconfirmed, cap not yet elapsed, data ended early, or evidence too thin to claim no-event | `event_censored="1"` plus an `event_censoring_cause` row naming why (S06 taxonomy, validation-spec §2.3: `censored_unconfirmed_peak` / `censored_thin_evidence` / `censored_history_ended` / `censored_cap_not_reached`) |

Censoring is explicit (a row), unlike the 24h labels where a censored zero
is represented by absence — because the deploy census must *count* censored
points, and training must exclude them by a positive rule, not by absence
of evidence. When a censored point later completes, the `event_censored`
row for that `(asset_id, ts)` is deleted and the completed set is written.

## 2. Labels

Generator: `generate_event_labels(session, decision_ts=None) -> dict` in
`forecast/labels.py`, called additively from `ForecastEngine.run`
(try/except, failure-isolated, same as the seed/dense passes).

- Decision points: distinct `(Feature.asset_id, Feature.decision_ts)` —
  the seed-labels convention — so every event label sits where training
  features exist.
- Forward rows: `point_in_time_market_rows` convention (MarketSnapshot via
  the asset's Pairs, `observed_at <= decision_ts`, `price_usd > 0`),
  `t0 < ts <= t0 + cap`. Entry price: latest snapshot at-or-before `t0`
  (seed-labels convention).
- Source marker: `event-labels:{forecast_event_model_version}`.
- Old 24h labels are never touched; event labels are new `label_type`s.

| label_type | value | meaning |
|---|---|---|
| `event_occurred` | `"1"`/`"0"` | qualifying rise occurred (only when determinable) |
| `event_hours_to_peak` | float h | `t0` → confirmed peak |
| `event_peak_gain_pct` | float | `peak/p0 − 1` |
| `event_hours_to_trough` | float h | `t0` → post-peak trough |
| `event_post_peak_drawdown_pct` | float ≤ 0 | `trough/peak − 1` |
| `event_forward_max_drawdown_pct` | float ≤ 0 | min over whole scan, from entry |
| `event_complete` | `"1"` | point resolved (event or no-event) |
| `event_censored` | `"1"` | point right-censored (replaces itself with the completed set on resolution) |
| `event_censoring_cause` | cause string | why the point is censored (S06 taxonomy, validation-spec §2.3); written only beside `event_censored`, rewritten each run, deleted on completion |

Completed no-event points also carry `event_forward_max_drawdown_pct`
(needed to train the `p_collapse_cap` classifier across all completed
samples).

## 3. Forecaster

`EventForecastEngine` in new module `forecast/event_engine.py`, called
additively from `ForecastEngine.run` (try/except). Model version:
`forecast_event_model_version` = **`gbm-hist-v2-event`** (new constant).
`forecast_model_version` stays `gbm-hist-v1` — a version bump would orphan
v1 label/metric history, which is version-keyed.

- **Samples:** decision points with `event_complete="1"` and features at
  `t0` (reuses `ForecastEngine._features_at` / `_matrix` /
  `FORECAST_FEATURE_NAMES`). Censored points are excluded by construction
  (no `event_complete` row). Chronological 70/30 split with **per-sample
  purge**: a test sample is dropped if any same-asset train sample's
  resolution time (`t0 + hours to resolution`) is after the test sample's
  `t0` — the embargo is the sample's own event span, not a fixed window,
  so a 1008h scalar embargo cannot purge the whole test set.
- **Models** (same estimator family/settings as v1 `_fit_classifier`):
  - `p_event`: `HistGradientBoostingClassifier` on `event_occurred`,
    isotonic-calibrated on cross-fitted OOF probabilities (v1 pattern).
  - `expected_hours_to_peak`: `HistGradientBoostingRegressor` on
    `log1p(event_hours_to_peak)`, trained on completed events only;
    prediction `expm1`, floored at 0.
  - `expected_peak_gain_pct`: `HistGradientBoostingRegressor` on
    `event_peak_gain_pct`, completed events only.
  - `p_collapse_cap`: classifier on `event_forward_max_drawdown_pct <=
    forecast_collapse_threshold` (−0.70, reused) — probability of a
    −70%-from-entry drawdown anywhere within the cap.
  - Gate: fewer than `forecast_event_min_samples` (30, new constant
    mirroring `forecast_min_samples`) completed samples → `insufficient_data`,
    no forecasts, health row says so. Single-class targets → that model is
    `None` and its outputs are `None`, never fabricated.
- **Forecast rows** (`storage.Forecast`, `model_version="gbm-hist-v2-event"`,
  unique key already includes `model_version`, so v1/v2 rows coexist):
  - Migration **0044** adds nullable `p_event` and `expected_peak_gain_pct`
    columns to `forecasts`.
  - `p_event` column ← p_event; `expected_peak_gain_pct` column ← gain
    regressor; `expected_hours_to_peak` column ← peak-time regressor
    (per-asset, replacing v1's phase-mean behaviour for v2 rows).
  - Legacy NOT-NULL columns on v2 rows, documented semantics:
    `p_ignition_24h` := `p_event` (ignition *is* the qualifying rise; the
    horizon is the cap, marked by `model_version`), `p_collapse_24h` :=
    `p_collapse_cap`. `details` JSON carries
    `{event_based: true, cap_hours: 1008, p_event, expected_peak_gain_pct,
    research_priority, source_features_ts}` so no consumer has to guess.
  - Metrics persisted as `BacktestRun`/`BacktestResult` under the v2
    version string (separate history): `event.precision_at_10`,
    `event.hours_to_peak_mae_hours` (on the log-scale predictions,
    reported in hours), `event.peak_gain_mae`, test/train counts.
    Model pickle: `models/forecast/forecast_gbm-hist-v2-event_<ts>.pkl`.

### research_priority (event form)

`research_priority_event(p_event, expected_peak_gain_pct,
expected_hours_to_peak)` in `scoring/formulas.py`, same 0.45/0.30/0.25
weights as the Task-10 rule formula:

```
score = 0.45 * clamp(p_event * 100)
      + 0.30 * clamp(expected_peak_gain_pct * 100)
      + 0.25 * lead_score
lead_score = 100 * (ln(1008) − ln(h)) / (ln(1008) − ln(0.75)),  h clamped to [0.75, 1008]
```

The lead-time term is a **log-scale** map over the full event timescale:
0.75h → 100 (a 45-minute ignition is maximally urgent), 1008h → 0 (a
6-week build gets no urgency credit, but is not zeroed — the p_event and
gain terms still rank it). The gain term uses the real predicted gain —
the insertion point the v1 formula left as a placeholder
(`expected_gain_pct = p_ignition`, `formulas.py:316-322`). The event
engine computes this priority for every forecast it writes and stores it
in `details`; the v1 rule formula is unchanged unless a caller passes
event keys, in which case it delegates to the event form.

### Exit side

Predicted peak timing (`expected_hours_to_peak` on v2 rows) is the exit
signal input that replaces the 24h pacing assumptions conceptually;
`exit_pacing_enabled` stays **False** — it is falsification-gated on an
unmeasured study and this redesign does not flip it. No exit-policy code
changes in this build; the v2 forecast row is the deliverable the exit
side consumes.

## 4. Validation

The validation layer is added in `validation/harness.py`:

- **`EventRow` dataclass** — one graded v2 forecast joined to its event
  outcome.
- **`load_event_rows`** — v2 forecasts joined to event labels by
  `(asset_id, ts)` via `details["source_features_ts"]`, with fallback to
  `decision_ts`.
- **`load_event_label_census`** — counts of `completed_events` /
  `completed_no_events` / `censored` points.
- **`evaluate_event_outcomes(rows, *, regime, min_samples=30)`** —
  emits `output="event_forecast"` cells:
  - `precision_at_10` (`p_event`, completed rows)
  - `time_to_peak_mae_hours` (median |pred − actual|; baseline = median
    absolute deviation from the median)
  - `peak_gain_mae`
  - `peak_timing_hit_rate` (|ln(pred/actual)| <= ln(1.5); baseline =
    naive median predictor)
  - `post_peak_drawdown_mean` (descriptive, not a skill claim)

**Zero-denominator rule:** `insufficient_data` cells, never numeric
values on empty populations; censored points are excluded from every
denominator and counted in a report note.

Report-only: no `status.py` gate changes.

## 5. Honest data limit

The VPS has only collected snapshots since **2026-11-30**. At launch, only
fast events (hours to a few days) can possibly have completed labels;
week-scale events are all still censored, correctly. The training set at
launch is therefore biased toward fast events — the model will say so in
its metrics (censored share is reported), and no week-scale claim is made
until week-scale events have had time to happen. The machinery is correct
under censoring from day one; it is not backfilled with assumptions.

## 6. Constants: reused vs chosen

**Reused:** ignition threshold 0.20, collapse threshold −0.70, peak-confirm
fractions 0.50 / 0.20 / 4h window (harvest), evidence-density rule
(1 snapshot / 6h + final-quartile presence), estimator family + isotonic
OOF calibration pattern, min-samples gate value 30, research_priority
weights 0.45/0.30/0.25.
**Chosen (new):** cap 1008h, model version `gbm-hist-v2-event`, the
`event_*` label type names, log-scale lead map over [0.75h, 1008h],
per-sample resolution-time purge.
**Adopted at integration:** the S06 censoring-cause taxonomy
(validation-spec §2.3 names verbatim — `censored_unconfirmed_peak`,
`censored_thin_evidence`, `censored_history_ended`,
`censored_cap_not_reached`) as the `event_censoring_cause` label,
written by the foundation emitter beside `event_censored` (S06's own
module was not merged; the foundation emitter is the single label
writer, and the grading layer's `validation/resolution.py` already
carries the same values).

## Appendix: Build streams and status

| Stream | Scope | Status |
|---|---|---|
| Labels | Event label generation (`generate_event_labels` in `forecast/labels.py`): event definition, resolution states, and the `event_*` label types in section 2 | landed (foundation); S06 cause taxonomy adopted at integration |
| Forecaster | Event forecaster (`EventForecastEngine` in `forecast/event_engine.py`, model version `gbm-hist-v2-event`): `p_event`, `expected_hours_to_peak`, `expected_peak_gain_pct`, `p_collapse_cap`, forecast rows and migration 0044 | landed (foundation) |
| Scoring + validation | `research_priority_event` in `scoring/formulas.py` and the validation layer in `validation/harness.py` (`EventRow`, `load_event_rows`, `load_event_label_census`, `evaluate_event_outcomes`) in section 4 | landed (foundation); S15 resolution state machine + S16 grading cells (library) merged at integration |
| Test support | Tests covering the labels, forecaster, scoring, and validation streams | landed; fixture-seam rewire of `tests/test_event_fixtures.py` owed at the gates stage |
| Deploy support | Deployment support for the event-based layer | runbook landed (`docs/event-deploy-runbook-2026-12-02.md`); deploy itself pending the full gate |

## 7. Sub-hourly fast lane

The hourly snapshot cadence (data-span audit: waves on the hour, median
per-pair gap 1.0h) makes a 45-minute ignition physically unresolvable:
fixture 1's peak at 0.75h can only ever be interval-censored to [0, 1h].
The fast lane fixes the sampling, not the labels: promoted assets are
polled every 5 minutes into the SAME `market_snapshots` table, so the
existing label generator (which already consumes mixed resolution)
resolves sub-hour peaks and peak-bracket timing natively.

**Implementation:** `ingestion/fast_lane.py` (`FastLane.run_pass` /
`run_fast_lane_pass`), invoked failure-isolated from
`IngestionService.run_once` in `ingestion/service.py` immediately after
the decision-snapshots stage (try/except, result under
`result["fast_lane"]`, no other scan behaviour changed), behind
`fast_lane_enabled`.

**Fetch path (reused, no second integration):** the hourly sweep fetches
via `DexScreenerClient.token_pairs` (`ingestion/source_clients.py:109`),
called by `IngestionService._snapshot_decision_assets`
(`ingestion/service.py:949`) and `_ingest_dexscreener_refresh`
(`service.py:857`), and stores via `_store_normalized_pair`
(`service.py:1487`), which floors the snapshot `ts` to the hour
(`service.py:1548`). The lane calls the same `token_pairs` fetch and the
same writer (`storage.repository.insert_market_snapshot_once`), but with
`ts` floored to the minute instead of the hour.

**Settings** (`common/config.py`, in a dedicated ingestion/fast-lane
block, separate from the forecast block): `fast_lane_enabled=True`,
`fast_lane_poll_minutes=5`, `fast_lane_max_assets=100`,
`fast_lane_quiet_demote_hours=36.0`, `fast_lane_trigger_gain=0.10`,
`fast_lane_trigger_volume_multiple=3.0`, `fast_lane_trigger_p_event=0.5`.

**Promotion triggers** (any one; evaluated each cycle over assets with
snapshots, forecasts, or lifecycle rows; stale evidence older than 3h
for prints / 48h for phase and forecast does not re-trip):

- (a) **Gain:** latest hourly gain >= `fast_lane_trigger_gain` (0.10) —
  half the +20% ignition threshold (`forecast_ignition_threshold`).
- (b) **Phase:** the asset's latest `pump_physics` phase is in an
  ignition/parabolic state — the real `LifecyclePhase` values written to
  `LifecycleEvent.phase` by `pump_physics/engine.py::detect_phase`:
  `LifecyclePhase.IGNITION` (`"ignition"`) or
  `LifecyclePhase.PARABOLIC` (`"parabolic"`).
- (c) **Volume:** trailing-1h volume >= 3.0x the asset's trailing-24h
  median hourly volume.
- (d) **Forecast:** latest forecast `p_event` >= 0.5 (v2 event
  forecast); when no v2 row/`p_event` exists, falls back to
  `p_ignition_24h` >= 0.5.

**Polling:** each engine cycle, promoted assets whose next-due time has
passed are polled (effective interval = `fast_lane_poll_minutes` x the
429 backoff factor). Each poll inserts `market_snapshots` rows with true
minute timestamps for the asset's existing pairs only.

**Backfill — seam, and point-in-time honesty:** on promotion,
`backfill_trailing_hour(asset)` attempts to fetch the trailing 60
minutes at 1-minute resolution through the existing client interface.
The repo's `DexScreenerClient` exposes NO candle/OHLCV method (only
`token_pairs`, `latest_token_profiles`, `top_boosts`, `search_pairs`),
so today the seam records `backfill_status="unavailable"` in the lane
registry (a fake candle client in tests exercises the `"backfilled"`
path). No new API client was invented. Honesty rule, by construction:
backfilled rows carry `ts` = candle time but `observed_at` = promotion
(fetch) time, so the label layer's `observed_at <= decision_ts` rule
excludes them from every earlier decision point — they can never rewrite
an earlier decision point and create retroactive decision points. They
give the promotion-time decision point its true entry context and
mid-flight state only.

**Demotion:** (i) event resolved — an `event_complete="1"` label exists
for the asset's latest decision point (a newer forecast/score decision
point after the label unblocks future promotion); or (ii) quiet — no
trigger re-trip and no print moving >2% within the trailing 6h for
`fast_lane_quiet_demote_hours` (36h) — then the asset returns to hourly.

**Budget & ranking:** at most `fast_lane_max_assets` (100) promoted at
once, ranked by research_priority (latest `Score.research_priority`)
then `p_event`. A new candidate displaces the lowest-ranked promoted
asset only if it outranks it.

**Rate limits:** on HTTP 429 from the source the lane NEVER retries
around it: new promotions stop (`promotions_blocked`), the effective
poll interval doubles up to 4x for a 30-minute cooldown, and the backoff
is recorded as a `SystemHealth` row (`component="fast_lane"`,
`state="yellow"`, via `storage.repository.record_health` — the same
pattern other ingestion sources use).

**State / restart semantics (v1 choice):** the promotion registry is
in-memory on a module-level lane instance — no new DB table. On the
first pass after a restart the registry is rebuilt from triggers (an
asset with recent fast snapshots and an unresolved event re-promotes by
trigger anyway). The cost is that demotion timers restart with the
process: an asset may stay promoted up to one extra quiet window after a
restart. That is conservative (extra snapshots, never missing ones) and
is the documented v1 trade-off.

**DB growth:** at cap, 100 assets x 12 polls/h = 1,200 rows/h =
28,800 rows/day while fully promoted. A `MarketSnapshot` row (3 id/FK
integers, 2 datetimes, 6 floats, 3 counters, 1 nullable FK) costs
roughly 200–250 bytes in SQLite including its three indexes
(unique pair/ts/source, pair/ts, observed_at), so full-cap operation
adds roughly **6–7 MB/day** to `market_snapshots`. With average
residence ~36h the promoted set is bounded at the cap; row accumulation
itself is bounded by the existing retention machinery, not by the lane.
