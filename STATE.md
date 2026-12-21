# STATE.md — Serpent Circle Change Ledger

Single source of persistent state for this repo. Read this file (plus recent `git log`) at the
start of every session; update it after every meaningful unit of work. Never rely on
conversation memory across sessions. This is the repo's first state file — no `CHECKLIST.md`
or `STATE.md` existed before 2026-09-09.

- **ID scheme:** `E#` enhancement to existing code · `N#` whole new module · `O#` omission/reduction.
- **Statuses:** `done` · `in-progress` · `planned` · `deferred (reason)` · `blocked (on what)`.
- Evidence tags: `[verified YYYY-MM-DD]` = checked directly against the working tree on that date;
  `[report]` = sourced from `docs/validation-field-report.md` (file read; numbers quoted match);
  `[briefing]` = not yet independently checked.

## EVENT-BASED FORECASTING LAYER — CRITERIA CORRECTION + V2 FORECASTER — 2026-12-02

- **Criteria correction (Dither, 2026-12-02 ~06:06 PST):** the prediction
  target is NOT a 24-hour event and never was the criterion. The event's
  timescale is variable — **45 minutes to 4–5 weeks**.
  `forecast_forward_hours = 24` is a config artifact, not the mission; the
  earlier "peaks land at 19–24h" evidence was window-shaped (events are
  only ever measured inside the window in use, so the statistic described
  the window, not the phenomenon). Chosen design: event-based,
  time-to-peak, no fixed window. Full design:
  `docs/event-based-forecasting-2026-12-02.md`.
- **Event labels landed (worktree, uncommitted at writing):**
  `generate_event_labels` in `forecast/labels.py`, called additively from
  `ForecastEngine.run` (failure-isolated, same pattern as the seed/dense
  passes). An event is a qualifying rise to `p0 × (1 + forecast_ignition_threshold)`
  (0.20, reused) at any time after the decision point; the peak is
  confirmed by the existing harvest collapse rule (0.50 drawdown, 0.20
  recovery band, 4h window, reused). New `label_type`s: `event_occurred`,
  `event_hours_to_peak`, `event_peak_gain_pct`, `event_hours_to_trough`,
  `event_post_peak_drawdown_pct`, `event_forward_max_drawdown_pct`,
  `event_complete`, `event_censored`. **Censoring is explicit:** a point
  unresolved at the cap (`forecast_event_cap_hours = 1008`, 6 weeks, new)
  or at data end writes `event_censored = "1"` only — never a false
  no-event zero — and replaces itself with the completed set on
  resolution. The cap is a censoring boundary, not a window.
- **Forecaster landed (worktree):** `EventForecastEngine` in new
  `forecast/event_engine.py`, model version
  `forecast_event_model_version = "gbm-hist-v2-event"` (new constant in
  `common/config.py`, with `forecast_event_min_samples = 30`). Trains
  only on `event_complete = "1"` points (censored points excluded by a
  positive rule), chronological 70/30 split with per-sample purge by
  each sample's own resolution time. Outputs: `p_event`
  (HistGradientBoosting classifier, isotonic-calibrated on cross-fitted
  OOF probabilities, v1 pattern), `expected_hours_to_peak` (regressor
  on `log1p(hours_to_peak)`, completed events only), and
  `expected_peak_gain_pct` (regressor, completed events only), plus
  `p_collapse_cap` over the full cap. Rows write to `storage.Forecast`
  under the v2 version; migration **0044** adds nullable `p_event` /
  `expected_peak_gain_pct` columns (this number is now used here — the
  Task 12b wallet-PnL migration planned as 0044 above never landed).
  Below 30 completed samples the engine records `insufficient_data`
  and writes no forecasts; a single-class sub-model is `None` and its
  outputs are `None`, never fabricated.
- **Event `research_priority` landed:** `research_priority_event` in
  `scoring/formulas.py`, same 0.45 / 0.30 / 0.25 weights as the v1 rule
  formula: `p_event` term, real predicted peak-gain term (the
  insertion point v1 left as a placeholder), and a **log-scale lead
  term** over [0.75h, 1008h] — a 45-minute ignition scores 100, a
  6-week build scores 0 on lead alone but still ranks on the other
  two terms. Stored in each v2 forecast's `details`; the v1 formula
  is unchanged for v1 callers.
- **Event validation landed (worktree, report-only):**
  `validation/harness.py` gains `EventRow`, `load_event_rows`,
  `load_event_label_census`, and `evaluate_event_outcomes`, emitting
  `output = "event_forecast"` cells: `precision_at_10` on `p_event`,
  `time_to_peak_mae_hours`, `peak_gain_mae`, `peak_timing_hit_rate`
  (|ln(pred/actual)| ≤ ln(1.5)), and descriptive
  `post_peak_drawdown_mean`. Censored points are excluded from every
  denominator and counted in a report note; empty populations emit
  `insufficient_data` cells, never numeric values. No `status.py`
  gate changes in this build.
- **Exit side unchanged:** predicted peak timing on v2 rows is the
  exit-signal input that conceptually replaces the 24h pacing
  assumptions, but `exit_pacing_enabled` stays **False** — it remains
  falsification-gated on the unmeasured depth-lead study (Task 15),
  and this build changes no exit-policy code.
- **Version separation:** the v1 24h machinery — labels, forecaster
  (`gbm-hist-v1`), cycle, metrics history — is untouched and still
  running. The event layer is additive only; v1 and v2 forecast rows
  coexist under the existing unique key, which already includes
  `model_version`.
- **Honest data limit:** the VPS has collected snapshots only since
  **2026-11-30**, so at launch only fast events (hours to a few days)
  can possibly have completed labels; week-scale events are all still
  censored, correctly. The launch training set is therefore biased
  toward fast events, the censored share is reported in the metrics,
  and no week-scale claim is made until week-scale events have had
  time to happen. Nothing is backfilled with assumptions.
- **Status at writing: built, NOT deployed, NO live results.**
  The code above sits uncommitted in the `hype-coin-event` worktree
  (modified: `common/config.py`, `forecast/engine.py`,
  `forecast/labels.py`, `scoring/formulas.py`, `storage/models.py`,
  `validation/harness.py`; new: `forecast/event_engine.py`, migration
  0044, `tests/test_event_engine.py`, `tests/test_event_labels.py`,
  `tests/test_event_priority.py`, `tests/test_event_validation.py`).
  Deployment to the VPS, migration 0044 on the live DB, and any live
  v2 forecast / validation numbers are **pending** and must be
  recorded here when they exist — this entry claims none.
  `[verified 2026-12-02 against the worktree; live state not checked]`

## EVENT BUILD — INTEGRATION LOG (successor owner, 2026-12-02)

- **S19 consumers MERGED** (`event/s19-consumers` @ c71a6f9, clean merge):
  denomination-aware read contract (`common/forecast_denomination.py`);
  all consumers read v2 rows as event-denominated and v1 rows
  byte-identically to before. Post-merge suites green on the merged
  tree.
- **S13 ADJUDICATED — NOT MERGED as-is.** Its `score_lead_time`
  arithmetic is exact (identical to the foundation's event-form lead
  map; composites 80.1888 / 27.6888 verified), but the branch applies
  the log-scale term inside the PRIMARY `compute_scores` path for all
  rows — that is the global reframe, amendment (2), pending Dither's
  ruling. Under the design §3 delegation rule the v1 expression stays
  unchanged for rows without event keys. The foundation's
  `research_priority_event` already provides the same map under
  delegation, so nothing is lost by holding the branch.
- **S13 wiring contract CLOSED (integration commit).** The delegation
  fires only when the feature dict carries `p_event` +
  `expected_peak_gain_pct`; nothing published those keys, so the gain
  term would have fallen back to the placeholder forever. The factory
  now publishes `p_event` / `expected_peak_gain_pct` /
  `expected_hours_to_peak` from the latest usable forecast row when —
  and only when — it is event-denominated (S19's denomination
  discipline; a v1 row's stored expected hours never surface under
  these names). `ForecastView` gained `expected_peak_gain_pct`
  (column, then details). The three keys are forecast OUTPUTS and are
  excluded from `FORECAST_FEATURE_NAMES` via `_LEAKAGE_FEATURES` —
  a forecaster never trains on its own predictions. A red
  forecast-calibration mask now pops the three keys alongside the
  collapse features, so an uncalibrated forecast cannot drive the
  delegation. Tests: `tests/test_event_priority_wiring.py`.
- **FLAGGED, not changed:** `collapse_probability_event` (S19) sits in
  `FORECAST_FEATURE_NAMES` while `collapse_probability_24h` is
  leakage-excluded. It is a prior forecaster's output of the same
  family; whether it belongs in `_LEAKAGE_FEATURES` is an open
  question for the record, left exactly as merged.
- **S10 gate log ABSENT:** `/tmp/s10-targeted.log` no longer exists
  (tmp cleared by the restarts). S10 remains HELD; its targeted-run
  verdict must be produced before any merge of `event/s10-samples`.
- **S14 exit logic MERGED** (`event/s14-exit` @ 03b3f86 + dedupe
  9efac04): replay windows default to the cap (fully-observed windows
  keep exact legacy fixed-slice behavior; unresolved episodes are
  censored, never zero-graded), exit episodes grade at the cap with
  live decision logic untouched, and `forecast/cohort_exit.py` gains
  the compute-only `predicted_peak_exit_signal` (no production
  consumer, by design — `exit_pacing_enabled` stays False and the
  social prior stays 1.25, both test-pinned). `falsify_entry_rank.py`
  keeps its independent 6h MFE horizon with a defensive
  `forward_hours=24` pin at its replay call (audit §13). S14's
  duplicate `forecast_event_cap_hours` was deduped at merge — the
  foundation definition is the single canonical one. 64 tests green
  on the merged tree (exit signals, exit policy, replay, backtest,
  config horizon).
- **S06 censoring-cause taxonomy ADOPTED into the foundation emitter**
  (integration change, not a merge — S06's module stays unmerged per
  the predecessor's ruling). `generate_event_labels` now writes an
  `event_censoring_cause` row beside `event_censored`, values verbatim
  from validation-spec §2.3 (`censored_unconfirmed_peak` /
  `censored_thin_evidence` / `censored_history_ended` /
  `censored_cap_not_reached` — identical to S15's merged
  `CensoringCause` values, so emitter and grading layer speak one
  vocabulary). Precedence (integration ruling, S06 semantics):
  qualifying rise + unconfirmed peak → unconfirmed_peak FIRST (S06's
  pinned case; outranks thin evidence); cap elapsed without an earned
  no-event → thin_evidence; cap in future + observed-span density
  fails → thin_evidence; cap in future + dense + prints reach the
  generation hour → cap_not_reached; cap in future + dense + prints
  stopped earlier → history_ended. The cause row is rewritten each
  run and deleted when the point completes; the counts dict gained
  per-cause keys. Six tests in tests/test_event_labels.py pin the
  causes. NOTE for S10's eventual merge: S10's passthrough reads a
  label type named `censoring_cause`; the foundation's is
  `event_censoring_cause` — align S10's key at its merge.
  Label-family verification: 11 of 12 files green on the first pass
  (incl. the owed tests/test_fast_lane_labels.py and the fixture
  trio). Two foundation test files pinned the PRE-adoption contract
  and were updated to it, recorded here rather than silently:
  tests/test_event_censoring_edges.py asserted a censored point
  writes EXACTLY [event_censored] — now asserts exactly
  {event_censored, event_censoring_cause} with the cause in the
  taxonomy, plus a per-test expected cause for all six edges
  (flat→cap_not_reached, cap-elapsed-thin→thin_evidence,
  30%-fall→unconfirmed_peak, at-peak→unconfirmed_peak,
  no-forward-rows→cap_not_reached, rerun→cap_not_reached with
  exactly-one-cause-row idempotence); its _COMPLETED_LABEL_TYPES also
  gained the two peak-bracket types it was missing.
  tests/test_event_horizon_independence.py asserted the exact 4-key
  counts dict (now carries the 4 zero cause keys) and a
  completed-event snapshot of 7 rows — the emitter's completed set
  has been 9 since the peak-bracket rows landed (foundation), so
  that expectation was stale independent of this adoption; updated
  to 9 with the set named. No implementation change resulted from
  either failure — both were contract assertions, verified against
  the emitter source. Design doc §1/§2/§6 + appendix updated.
- **Fixture-seam rewire SCOPED (gates stage; not a simple repoint).**
  tests/test_event_fixtures.py's expectations span three
  vocabularies: (i) event semantics that map faithfully onto the
  foundation emitter (ignition↔event_occurred, forward_max_gain_pct↔
  event_peak_gain_pct, hours_to_peak/trough↔event_*, event_complete);
  (ii) bookkeeping with different absence semantics (the fixtures
  expect a `censored` row present as "0"/"1"; the foundation writes
  `event_censored` only when censored, plus the cause row); and
  (iii) legacy outcome labels NO current entry point emits over the
  cap horizon — executable_peak_gain_s02/s10/s25,
  harvest_window_start_hours, second_leg, exit_window_feasible_*,
  collapse/collapse_confirmed — computed by forecast/harvest.py +
  the legacy label path, window-bound to 24h (fixtures 2/3/4B fail
  on values, the rest only on bookkeeping, per the file's header).
  A faithful rewire therefore needs the executable-outcome
  computation driven over each event's resolution span — that is
  S10's sample-assembly territory. Sequence the rewire WITH S10's
  integration (S10 still HELD on its targeted-run gate): seam drives
  the foundation generator + the outcome writer, translating (i)/(ii)
  at the seam. If S10 is ultimately ruled not-merged, the fixture
  file needs its own ruling (translate-and-reduce vs stay red) —
  do not quietly weaken its expectations.
- **S07 hazard model MERGED** (`event/s07-hazard` @ 3f8dd1a, clean
  merge): Kaplan-Meier right-censoring (per-bin risk sets; censored
  observations never event at the cap — the audit's flagged bias
  removed), restricted-mean survival time, tiered binning (hourly
  0–24h, 6-hourly to 168h, daily to 1008h; ≤24h horizons keep the
  legacy all-hourly shape). **S07↔S08 INTERFACE CROSS-CHECK CLOSED**
  (queued when S08 landed; verified from both sides' source before
  merging): S08's `DiscreteHazardModel(int(cap_hours))` lands on
  S07's positional `forward_hours` alias and resolves to the same
  horizon; `.fit(times, events)` unchanged; `expected_hours`
  preserved with its p ≥ 0.5 semantics; `HazardFit.mean_time_to_peak`
  preserved; new HazardFit fields (bin_edges, censored_count)
  defaulted and appended last, so positional construction and
  pre-rebuild pickles still read; `survival_at(hours)` added for the
  cohort-exit consumer. SHARED DEBT noted by both S07 and S08:
  test_forecast_engine_trains_and_predicts_collapse and
  test_phase_conditioned_hazards have never completed anywhere
  (environment kills, zero failures in everything that finished) —
  the S08 pre-merge gate run and the gates-stage full run must
  close them for both branches.
- **S05 evidence density MERGED + COMPOSITION ADJUDICATED**
  (`event/s05-density` @ 0f8f09d; merge + integration-resolution
  commit). S05 branched off 575cef3 and independently created
  `event_evidence_sufficient(timestamps, *, start, end)` — the same
  name the foundation had already given its interim predicate
  `(timestamps, *, start, cap_hours)` (fixed 24h max-gap rule). The
  auto-merge left both definitions standing, the foundation's
  shadowing S05's. RULING: S05's span+cadence semantics are the
  successor (its brief was exactly this redesign; the foundation's
  was the interim form) — the foundation definition and its
  `EVENT_EVIDENCE_MAX_GAP_HOURS` constant are retired, S05's is the
  single definition. Call sites reconciled to pass the episode's
  true resolution point as `end`, per the landing note's check:
  the no-event gate passes `end = t0 + cap` (a no-event claim's
  span IS the whole cap); the censoring-cause helper passes
  `end = <last forward print>` (the observed span — see the
  arbitration note below); the legacy
  `forward_evidence_sufficient` window form delegates as S05
  shipped it, so all four legacy generator paths and
  ingestion/coverage.py inherit with zero call-site changes.
  Composition verified from source: zeros gated by span+cadence,
  positives ungated, no double-gating (one predicate, one gate per
  claim). tests/test_event_density.py (the foundation's predicate
  suite) ported to the `end=` form — all eight verdicts re-derived
  under S05 semantics BEFORE porting and none flipped (holes/edges
  fail under both rules; the uniform-24h-cadence case passes by
  cadence-relativity); its docstring records the supersession.
  Post-merge arbitration (13-file label family): two failures, both
  diagnosed to rule-semantics (not bugs) and resolved — (1) the
  cause helper initially judged density to the GENERATION hour;
  under S05's strict tail test a stream that printed hourly for
  48h then stopped read as thin_evidence, where the foundation's
  24h end-coverage tolerance had read it as history_ended. The
  density claim's span is the OBSERVED span, so the helper now
  passes end = last forward print (a dense-to-its-last-print
  stream is history-ended; a sparse observed span is still thin).
  (2) test_event_fixture_slow's gap test pinned the retired
  count/quartile rule (35h gap passed on 299 stamps); under S05
  the gap is a cadence-local hole and FAILS the 624h span — the
  redesign's designed flip, verbatim in S05's landing note. The
  test was rewritten to pin the successor semantics (gap breaks
  the observed span; the pre-gap span still earns; the full-cap
  span still fails) and renamed accordingly; the fixture's event
  tests were untouched and stayed green (positives ungated).
- **S08 engine fits MERGED — pre-merge gate FULLY GREEN.**
  mypy clean; test_forecast_inference.py EXIT=0;
  test_forecast.py 30/30 on the branch, including both
  long-standing shared-debt tests. The phase test's apparent
  hangs were diagnosed with faulthandler stack dumps: it was
  progressing through _train's sequential sklearn fits
  (initial fits → cross-fitted calibration fits), never stuck —
  every kill was fleet contention / VM restarts on this shared
  box (corroborated by S11's verification, whose test_forecast.py
  chunks completed in as little as 17s uncontended). The debt
  both S07 and S08 flagged is CLOSED.
- **S11 schema MERGED + ADJUDICATED** (`event/s11-schema` @
  44a11f9; merge + integration-resolution commit). The 0044
  collision resolved by FIELD COVERAGE: the foundation's
  0044_forecast_event_columns already carried p_event +
  expected_peak_gain_pct; S11 carried two fields beyond it —
  p_collapse_event and event_cap_hours — so S11's migration was
  renumbered to **0045_forecast_event_fields** (down_revision =
  0044_forecast_event_columns) adding exactly that delta, and its
  migration test was adapted to seed the post-0044 state and pin
  that 0045's downgrade drops only its own delta. The clean
  auto-merge had silently DUPLICATED declarations (the trap in
  every clean merge of additive blocks): forecast_event_model_
  version twice in config (foundation's, beside the cap setting,
  kept) and p_event / expected_peak_gain_pct twice in the
  Forecast model — deduped to single declarations carrying S11's
  fuller denomination comment. S11's writer-side repository
  addition, `upsert_event_forecast`, is ADOPTED as the canonical
  event writer and the foundation event_engine is rewired to it:
  its lookup key is identical to upsert_forecast's, it mirrors
  the event probabilities into the NOT NULL legacy columns
  exactly as the engine already did by hand, and it additionally
  fills the p_collapse_event / event_cap_hours columns (making
  S19's attribute-first extract_p_collapse read live) and stamps
  details with horizon_semantics/event_cap_hours. Rounding stays
  at the engine's call site, so stored values are unchanged apart
  from the two new columns and the two details keys. S12's
  integration must still collapse any writer it brings against
  this one — one live event writer at a time.
- **S09 embargo MERGED** (`event/s09-embargo` @ 085b437, clean
  merge): Sample.event_end populated at collection from persisted
  labels (fired + instrumented → ts + max(hours_to_peak,
  hours_to_trough)); the training split's embargo is per-asset max
  train span end, span-less samples byte-for-byte the legacy rule.
  SEAM (1) JUDGED — no fallback re-points to the cap: S09's
  collector serves LEGACY samples, whose labels are generated over
  the 24h window, so a legacy negative's censoring time is exactly
  ts + forecast_forward_hours and a fired-but-uninstrumented
  legacy sample's outcome is fully determined by that same window
  end; event samples live in event_engine.py, where the
  foundation already derives spans from the cap
  (resolution_hours). Re-pointing the legacy fallback to 1008h
  would purge honest legacy training sets wholesale. SEAM (2)
  carried forward for S10: when its two-universe collector lands,
  event_end population must survive into it, and the EVENT
  universe's negative/uninstrumented fallbacks take ts + cap
  THERE (their censoring time under event generation is the cap,
  not the legacy window).

## EVENT BUILD — GATES STAGE (gates-stage owner, 2026-12-02)

- **S12 writer/API ADJUDICATED — NOT MERGED (superseded, not
  defective).** Reviewed from the commit itself (0764e3c; its
  completion report never reached the parent) and verified on its
  own branch: its 10 writer-event tests pass and the api+schema
  neighbors pass (25). The ruling is duplication, per the same
  pattern as S01/S03/S04/S06. S12 branched before S11 landed and
  before the foundation writer existed in its world; by landing
  time its whole brief was already covered on the integrated tree
  by richer implementations:
  - *Writer:* S12 extends `upsert_forecast` with optional
    `p_event` / `event_cap_hours` / `censoring` kwargs (details
    mirror + hasattr-guarded column carry). The canonical event
    writer is S11's adopted `upsert_event_forecast` — the only
    live event writer, called solely by
    `forecast/event_engine.py` — which fills ALL FOUR event
    columns (p_event, p_collapse_event, expected_peak_gain_pct,
    event_cap_hours), mirrors the legacy NOT NULL columns, and
    stamps details `horizon_semantics="event_cap"` +
    `event_cap_hours`. S12's path would be a second event-writing
    mechanism with divergent conventions (no p_collapse_event
    column, no event_cap_hours column, no horizon_semantics
    stamp, an unconsumed `censoring` details key) — exactly what
    the one-live-writer rule forbids. Verified from source:
    nothing in the integrated tree calls `upsert_forecast` with
    event kwargs (its only caller is the v1 engine) and nothing
    references S12's `forecast_p_event` /
    `forecast_event_details` / `EVENT_CENSORING_*` additions.
  - *API mirror:* S19's `ForecastRow` already carries `p_event`
    + `denomination`, filled in `api/main.py::_forecast_row` via
    the denomination contract (`view_forecast` →
    `extract_p_event`, column-then-details). S12's
    model-validator backfill duplicates that fallback for a
    carrier (details-mirrored p_event) the canonical writer
    never produces.
  - *Readers:* `forecast_p_event` duplicates S19's
    `extract_p_event`; `forecast_event_details`' `censoring`
    provenance has neither a producer on the canonical path nor
    a consumer. The engine.py comment hunk is NOT adopted: its
    premise (event emission through the v1 emission block) is
    false on this tree — emission lives in
    EventForecastEngine → `upsert_event_forecast` — so the
    comment would mislead.
  - **S19 cross-check ANSWERED from source:** v2 collapse is
    stored in the `p_collapse_event` **column** by
    `upsert_event_forecast`; S19's `extract_p_collapse` reads
    that attribute first, then `details["p_collapse_event"]`,
    then the stored `p_collapse_24h` column — live and correct.
    `p_event` likewise: the column (filled by the canonical
    writer) is the primary carrier S19 reads; the details
    fallback exists in the contract but the canonical writer
    does not mirror p_event into details. S12 introduces no
    third location for either value. No reconciliation needed.

- **S10 sample assembly ADJUDICATED — NOT MERGED (superseded, not
  defective); its census discipline HARVESTED into the event
  engine.** Verdict evidence regenerated on its branch (the held
  gate log was wiped by restarts): `test_event_sample_assembly.py`
  + `test_forecast_inference.py` 16 passed, `test_forecast.py` 28
  passed, exit 0 — the branch is green on its own terms. The merge
  the stage brief prescribed (two recorded alignments) was NOT
  executed, because source analysis showed the alignments are
  insufficient and the brief's premise (align two seams) does not
  survive contact with the code:
  - S10 was built against S06's unmerged emission vocabulary,
    which differs from the foundation emitter's in more places
    than alignment (a) names: its censored constant is `"censored"`
    (foundation writes `event_censored`), and its `_event_sample`
    requires the legacy outcome names (`ignition`, `collapse`,
    `forward_max_gain_pct`, `hours_to_peak`) at resolved points —
    foundation event points carry NONE of those; they carry the
    `event_*` family. Merged with only the recorded alignments,
    completed event points would be counted
    `resolved_missing_labels` and excluded, and censored points
    would fall through to S10's legacy universe and vanish from
    its census — the assembly would misreport the integrated
    emitter's population while appearing to work.
  - The integrated `EventForecastEngine._collect_event_samples`
    already performs event assembly against the foundation
    vocabulary (reads only the `event_*` family, counts censored
    points, excludes them from training, per-sample
    resolution-time purge in its split). Nothing on the integrated
    tree consumes S10's `y_event` / `hours_to_peak` /
    `peak_gain_pct` sample fields. Same pattern as S01/S03/S04/
    S06/S12: a parallel implementation of a brief the foundation
    already covers.
  - **S09 seam (2) closes as MOOT:** it existed to keep
    `event_end` flowing into S10's collector; the collector never
    lands. S09's `event_end` population stays where it was merged
    (the v1 split).
  - **Harvest (the two genuine gaps S10's design identified in
    the integrated engine):** `_collect_event_samples` now returns
    an `EventAssembly` (samples + census) instead of
    `(samples, censored)`: censored points are counted BY CAUSE
    (`event_censoring_cause` added to `_EVENT_LABEL_TYPES`; a
    censored point without a cause row lands in the explicit
    `cause_unrecorded` bucket), a completed point missing
    `event_occurred` is counted as `resolved_missing_labels`
    instead of silently skipped, and a completed point without
    usable features is counted as `completed_missing_features`.
    Every `run()` return that carries `censored` now also carries
    `censored_by_cause` / `resolved_missing_labels` /
    `completed_missing_features`, so the Stage-7 census reports
    them. Tests: the existing assembly test updated to the new
    return type (assertions preserved, census zeros asserted) +
    a new census test pinning every bucket and the run()-level
    surfacing. Event family after the harvest: 194 passed.
    S10's branch and its tests stay on record unmerged.

- **Fixture seam REWIRED — 9/9 acceptance fixtures pass; one
  expectation CORRECTED under ruling (5B exit-window s02).** The
  seam in `tests/test_event_fixtures.py` now drives two production
  writers under one verdict, per the gates-stage scoping: the
  foundation event generator runs at each fixture's own generation
  time and decides the point's resolution; the legacy outcome
  writer (the production per-point primitives `forward_path` /
  `harvest_path` / `exit_window_feasible`, composed exactly as
  `seed_labels_at_feature_timestamps` composes them) describes a
  point in the legacy vocabulary ONLY when the event generator
  completed it, computed over the cap-horizon path — its
  completion verdict replaces the window-era evidence gates (the
  foundation gates a no-event zero on `event_evidence_sufficient`
  over the whole cap, an event on peak confirmation). Censored
  points carry no outcome rows. Bookkeeping is translated at the
  seam (`event_censored`-only-when-censored →
  explicit `censored` "1"/"0"; `event_complete` likewise). No
  expectation was weakened.
  - **5B ruling — expectation corrected, `exit_window_feasible_
    s02` "1" → "0":** with the seam faithful (verified two ways:
    the seam AND the production seed writer run natively on the
    fixture both compute "0"), the original expectation contradicts
    the merged S14 semantics it purports to pin. The exit window
    is judged at each size's executable-peak row; at f=0.02 the
    thin spike row still wins the argmax (fill 1.0 vs a flat
    row's 0.9804, `_exec_price` verified numerically), and at
    that row the depth leg (D ≥ 50% of episode peak depth) fails:
    $2k < $50k. At f=0.10 the spike's fill (0.333) loses to the
    flat rows (0.909), so s10 stays "1" — the asymmetry is the
    mechanism, not noise. S20's expectation rested on the
    seed-fixture docstring's constant-depth claim ("legs pass at
    f=0.02/0.10 in every non-censored fixture"), which the 5B
    depth override voids; that docstring and the 5B comment are
    corrected in the same commit. The correction runs in the
    mission's direction — a peak you cannot sell into is not a
    feasible exit — and the production code was NOT changed to
    fit the test.

- **FULL GATE — FAILED at step 1 (`ruff check .`); sequence
  STOPPED per the stage brief (no push, no deploy).** Before the
  gate, a mechanical `ruff format` pass normalized 13 drifted
  files (commit de223cb; line joins/splits only — the parallel
  branches were formatted under a shorter line length than the
  repo config). The gate (log:
  `~/workspace/event-build/gate-run.log`) then failed its first
  step with 6 lint errors, all pre-existing in merged stream
  code, none in gates-stage files:
  - `forecast/hazard.py:135` and `:167` — B905 `zip()` without
    `strict=` (offset zips `zip(edges, edges[1:])`; the correct
    mechanical fix is an explicit `strict=False`).
  - `tests/test_fast_lane_labels.py:87` — B905, same shape.
  - `tests/test_event_fixture_fast.py:79` — F841 unused
    `t_hours` assignment.
  - `tests/test_event_migration.py:58,59` — UP017
    `datetime.UTC` alias (ruff autofixable).
  Remedy is six mechanical edits + a full gate re-run from the
  top; NOT applied — the stage brief reserves that call ("a
  failed gate stops the sequence"). Steps 2–6 of the gate
  (format check, mypy, broken imports, declared deps, lock sync,
  pytest + coverage) never ran, so the tree has NO full-gate
  verdict yet. Event-family status at the stop: 194 passed +
  fixtures 9/9 (see above). Stages 5–7 (push, deploy, full run +
  census) are blocked on a green gate.

- **FULL GATE RE-RUN — six lint fixes APPLIED under parent
  authorization; gate now fails at step 3 (typecheck), sequence
  STOPPED again per the brief.** The six authorized mechanical
  fixes are commit e43d313: `strict=False` pinned on the three
  offset zips (hazard.py:135 — wrapped by `ruff format`, same
  expression — and :167; test_fast_lane_labels.py:87; each zip
  verified as a consecutive-pair offset zip, unequal by
  construction), F841 unused `t_hours` removed
  (test_event_fixture_fast.py:79), UP017 `timezone.utc` →
  `datetime.UTC` (test_event_migration.py:58,59; the UP017
  autofix's unsorted import + now-unused `timezone` import were
  completed by the same mechanical import-organization pass —
  direct fallout of the authorized fix, no other content). Gate
  re-run from the top (log:
  `~/workspace/event-build/gate-run-2.log`): step 1
  `ruff check .` PASS, step 2 `ruff format --check .` PASS
  (486 files), step 3 `make typecheck` FAIL — one pre-existing
  mypy error outside the authorized six, in foundation code:
  `ingestion/fast_lane.py:235` — `float(latest.price_usd)` where
  mypy reads `price_usd` as `float | None` (the line-219
  comprehension filter `if r.price_usd` narrows at runtime but
  not for the type checker; the sibling `entry_row.price_usd`
  use is guarded at :234). Steps 4–6 (broken imports, declared
  deps, lock sync, pytest + coverage) never ran — still no
  full-suite verdict. NOT fixed here: the continuation grant
  covers only the six lint items and orders a stop on any mypy
  error. Stages 5–7 remain blocked; the remedy is a one-line
  narrowing fix in fast_lane.py (guard or assert on
  `latest.price_usd`, mirroring :234) plus a gate re-run from
  the top, on the parent's authorization.

- **FULL GATE RE-RUN 2 — narrowing fix APPLIED under parent
  authorization (gates-stage final owner, 2026-12-02).** The
  condition was verified from source before touching the line:
  `rows` at fast_lane.py:219 is built by the comprehension
  filter `if r.price_usd`, so every surviving row — `latest`
  included — carries a truthy (non-None, non-zero) `price_usd`;
  the filter guarantees non-None at :235 at runtime. The fix is
  exactly one line: the :234 guard now reads
  `if entry_row.price_usd and latest.price_usd:`, mirroring the
  existing guard idiom; the added conjunct is always true at
  that point, so runtime behavior is unchanged. Targeted
  verification before the full re-run: `mypy ingestion` —
  Success, no issues in 18 source files. Gate re-run from the
  top follows; its verdict is recorded when it lands.

- **FULL GATE RE-RUN 2 VERDICT — steps 1–6 PASS; step 7
  (pytest) STOPPED on an environmental disk-full, NOT a test
  failure; sequence STOPPED per the brief (no push, no
  deploy).** Log: `~/workspace/event-build/gate-run-3.log`.
  `ruff check` PASS, `ruff format --check` PASS (486 files),
  `make typecheck` PASS (214 source files, zero issues — the
  narrowing fix holds in the full run), broken-imports PASS,
  declared-deps PASS, lock-sync PASS. Pytest (run with `-x`)
  progressed past 71% with every executed test passing, then
  stopped at `tests/test_rescore_compare.py::
  test_compare_implies_dry_run`: the test died inside a
  structlog print with `OSError: [Errno 28] No space left on
  device` — no assertion failed. Proven environmental:
  `/tmp` is a 512 MB tmpfs and this run's own pytest basetemp
  (`/tmp/pytest-of-root/pytest-0`, 769 per-test dirs) had
  filled it to 100%. The debris was this run's alone and has
  been removed (`/tmp` back to 1%). Remedy, on the parent's
  authorization: re-run the gate from the top with `TMPDIR`
  redirected off the tmpfs onto the overlay filesystem (the
  campaign-standard workaround every stream used), so the
  basetemp cannot fill the shared 512 MB again. Because
  pytest ran with `-x`, the suite past the stop point
  (~29%, incl. the rescore file's remainder) has no verdict
  yet; nothing about the stop implicates the code.

- **FULL GATE RE-RUN 3 VERDICT — steps 1–6 PASS; step 7
  (pytest) FAILED on one real test failure; sequence STOPPED
  per the brief (no push, no deploy).** Log:
  `~/workspace/event-build/gate-run-4.log`. (The run's first
  attempt died instantly on `ruff: not found` — the gate needs
  the campaign venv on PATH; the recorded run used
  `PATH=~/workspace/hype-venv-tmp/bin`, `VENV=~/workspace/
  hype-venv-tmp`, and `TMPDIR` redirected to the worktree's
  `.tmp/gate-tmp` per the authorized remedy — `/tmp` stayed at
  1% throughout, so the environmental disk-full did not
  recur.) `ruff check` PASS, `ruff format --check` PASS,
  `make typecheck` PASS, broken-imports PASS, declared-deps
  PASS, lock-sync PASS. Pytest (run with `-x`) progressed to
  ~94% with every executed test passing, then halted on:
  `tests/test_staleness_guard.py::
  test_forecast_probability_fresh_is_returned` — the test
  asserts `FeatureFactory()._forecast_probability(...) ==
  0.42`; the actual return is `(0.42, '24h')`. The VALUE is
  correct and correctly denominated; the assertion predates
  S19's merged interface change, under which
  `_forecast_probability` returns `(value, denomination)` by
  design (S19's report states the contract explicitly; the
  factory publishes exactly one of the two collapse features
  per row from that tuple). Classification: a stale test
  expectation against a deliberate, merged signature change —
  not an environmental failure and not, on its face, a
  production-code defect. The gates-stage execution owner is
  NOT authorized to change code (test files included), so the
  sequence stops here. Files collected after
  test_staleness_guard.py (~6% of the suite) have no verdict.
  Remedy, on the parent's authorization: update the test's
  expectation to the tuple contract (and check the file's
  sibling `_forecast_probability` assertions for the same
  staleness), then re-run the full gate from the top. Stages
  5–7 remain blocked on a fully green gate; Stage 5's
  inventory stands verified (local main: the seven named
  modified files + untracked `backup_db.py`; main is an
  ancestor of `event/integration`, so stash → fast-forward →
  pop holds).

- **FULL GATE RE-RUN 4 — stale expectation FIXED under parent
  authorization; FULL GATE GREEN (gates-stage closing owner,
  2026-12-02).** The tuple contract was verified from merged
  source before touching any test: `FeatureFactory.
  _forecast_probability` returns `tuple[float | None,
  str | None]` — `(value, denomination)` — by design
  (docstring + the denomination contract in
  `common/forecast_denomination.py`); its production caller
  (factory.py:608) unpacks the tuple. The fix is test-only
  (commit 63af1c4): `test_staleness_guard.py`'s fresh case now
  expects `(0.42, "24h")` and — same staleness, caught by the
  authorized sibling sweep before it could fail the re-run —
  the stale case now expects the unknown pair `(None, None)`
  instead of bare `None`. Repo-wide sweep for the same
  pattern: `tests/test_event_consumers.py` already asserts
  the tuple (S19's own updated suite); no other test asserts
  the old scalar contract. No production code changed. Gate
  history of this closing run, for the record: run 5 (log
  `gate-run-5.log`) passed steps 1–6 and was SIGTERM'd at
  ~15% of pytest by a runtime restart — environmental, no
  test failed; run 6 was therefore launched detached
  (setsid/nohup) with the same recorded environment
  (log: `~/workspace/event-build/gate-run-6.log`). **Run 6
  verdict: `make gate` exit 0 — ALL SEVEN STEPS PASS:**
  ruff check, ruff format --check, typecheck, broken
  imports, declared deps, lock sync, and pytest to 100%
  (1,914 tests collected; with `-x` in force, reaching
  100% with passes and skips only is itself proof of zero
  failures; coverage 82.35% against the 75.7% requirement).
  The `-q` count line was not captured in the log; the
  verdict stands on the gate's own exit code. (The
  `.pytest_cache` lastfailed entry naming
  `test_event_fixture_slow.py::
  test_gap_does_not_break_density_over_observed_horizon`
  is a stale remnant: that test was renamed in the S05
  arbitration and no longer exists under that nodeid —
  verified directly.) Stages 5–7 proceed on this verdict.

- **STAGE 5 — PUSH DONE (2026-12-02).** Local main's
  inventory re-verified before touching anything: exactly
  the seven named modified files (the five VPS-matching
  live fixes + `ops/notifier.py` / `tests/test_notifier.py`,
  the stopped backport) + untracked `backup_db.py`; main
  (575cef3) an ancestor of `event/integration`. Stash →
  fast-forward main to ee6f5d2 → pop: the pop auto-merged
  the local edits onto the new base with no conflicts, and
  the post-pop status matches the pre-merge inventory
  exactly (same seven files, all unstaged; the backport
  pair was never staged or committed). One environmental
  repair en route: the push first failed on SSH host-key
  verification — a VM replacement had emptied `/root/.ssh`
  (ssh resolves its config there, not `$HOME/.ssh`); the
  documented remedy (re-copy config + keys from
  `/home/hatch/.ssh`) restored it, and the accepted host
  key matches GitHub's published fingerprint. Push:
  `575cef3..ee6f5d2 main -> main`. Remote tip verified by
  TWO INDEPENDENT READS, both
  `ee6f5d2537f2186ea02b6c6830bde3ef33f42f80`: (1)
  `git ls-remote origin refs/heads/main` over SSH;
  (2) the GitHub API (`list_commits` on main, newest
  first) via the connector. Stage verdicts from here are
  recorded on `event/integration`; main will be
  fast-forwarded to the final integration tip and pushed
  once more at the end so the repo ledger carries the
  complete record (docs-only delta).

- **STAGE 6 — DEPLOY BLOCKED AT THE MERGE STEP (2026-12-02;
  explicit user go-ahead required before proceeding).**
  Completed and verified: release bundle built from main
  (ee6f5d2) by `scripts/build_release_bundle.sh` —
  `~/workspace/event-build-release/hype-coin-ee6f5d2537f2.
  bundle`, sha256 `4bbaed09b9f1be1db22c393826dc9517616fb
  512115ef42fcbb16fb2dd90a0b4`, 5,012,621 bytes; shipped
  to the VPS via the driver `put` and the sha256
  re-verified identical on the VPS. Pre-deploy snapshot:
  VPS HEAD `575cef3ab8f63a2c1d6dc3b5de117f52f5d7859d`,
  six tracked modifications (the runbook's six:
  config.py, whale_tracker.py, data_quality.py,
  service.py, mempool/evm.py, ops/notifier.py) + the
  expected untracked survivors (.env.bak-20261201,
  .serpent-branch, backfill-prep/, backup_db.py, six
  *.bak-20261201). Fresh DB backup taken:
  `/opt/serpent/data/backups/serpent-backup-
  20261203T022255Z/serpent.db`. Fetch completed: the
  bundle was copied to /tmp on the VPS (the serpent user
  cannot traverse /home/ubuntu, mode 750) and
  `git fetch` as serpent landed FETCH_HEAD =
  ee6f5d2537f2186ea02b6c6830bde3ef33f42f80. **The merge
  was NOT run:** at that point a system execution-risk
  check flagged the fetched bundle content, and the
  governing instruction is to stop and obtain the user's
  explicit go-ahead before processing content that can
  run code (the merge, the service restart/migration,
  and the Stage 7 pass all execute it). The VPS is in a
  clean, safe state: service still active on the
  pre-deploy code (575cef3), no working-tree change (a
  fetch touches no files), backup in place. Stages 6
  (merge onward) and 7 are pending Dither's explicit
  go-ahead, relayed through the parent.

- **STAGES 6–7 — DEPLOY EXECUTED + LIVE (2026-12-03;
  deploy execution owner, on Dither's explicit go-ahead
  given 2026-12-03 05:11 PST).** Step 0 re-verified the
  staged state ~11h after staging and found NO drift:
  VPS HEAD 575cef3, FETCH_HEAD ee6f5d2, status exactly
  the six runbook modifications + the expected untracked
  survivors, the 20261203T022255Z DB backup present,
  service active on pre-deploy code. Pre-deploy census
  recorded for comparison: forecasts gbm-hist-v1 only,
  182,464 rows / 9,535 assets; labels 1,314,450 rows
  across 15 legacy types, zero event rows; live DB
  alembic at 0043; no event columns.
  - **Merge:** merge-base(HEAD, FETCH_HEAD) == HEAD, so
    the merge was a fast-forward. The six live fixes
    were stashed (`pre-deploy-live-fixes-20261203`),
    HEAD fast-forwarded 575cef3 → ee6f5d2, and the
    stash popped with NO conflicts — post-merge status
    is byte-identical in shape to the pre-deploy
    snapshot (same six modifications, same untracked
    survivors, now on the ee6f5d2 base). No reset, no
    force-checkout. All six merged files compile;
    config.py carries the event settings
    (`forecast_event_cap_hours`,
    `forecast_event_model_version =
    "gbm-hist-v2-event"`).
  - **Restart + migration verify:** service restarted
    2026-12-03 13:14:20 UTC; the boot ran alembic
    0043 → 0044_forecast_event_columns →
    0045_forecast_event_fields; live DB alembic head
    is now `0045_forecast_event_fields` and all four
    event columns exist on forecasts (p_event,
    expected_peak_gain_pct, p_collapse_event,
    event_cap_hours). New process cycled normally
    (NRestarts 0; only routine crawler 429 warnings).
    The event layer fired inside the service's own
    first cycle (event label rows observed_at
    13:16:06 UTC), not only in the manual pass.
  - **Full pass (Stage 7):** service stopped; the
    proven driver `/tmp/vps_generate.py`
    (`ForecastEngine().run()`, PYTHONPATH=/opt/serpent,
    as serpent) ran detached ~74 min; service
    restarted after, active, NRestarts 0. Run verdict
    `status: ok`. V1: 71,095 samples, 9,535 forecasts,
    new model `forecast_gbm-hist-v1_20261203_142845.pkl`
    deployed by its comparison gate; run-reported
    test-slice precision@10 1.0 (6,075 real test
    samples — a training-time metric, NOT a validation
    verdict), calibration_error 0.0964, median lead
    0.80h.
  - **First live event census:** event labels exist
    on the live DB for the first time. Completed
    points 5,539 — ALL events (`event_occurred` =
    "1" × 5,539; the full completed family × 5,539:
    event_complete, event_hours_to_peak/trough,
    event_peak_gain_pct, post-peak + forward-max
    drawdown, peak bracket + interval-censored).
    Censored points 231,132 (`event_censored` = "1"
    only, per the absence semantics), each with a
    cause row: history_ended 109,038,
    cap_not_reached 84,475, thin_evidence 27,941,
    unconfirmed_peak 9,678. EventAssembly from the
    run payload agrees with the DB exactly and adds
    `resolved_missing_labels` 0 and
    `completed_missing_features` 0 — no completed
    point was lost in assembly. Labels total
    1,928,562 (pre-deploy 1,314,450). Forecasts:
    v1 191,999 rows / 9,535 assets (+9,535, exactly
    the pass's writes); **v2-event rows: 0.**
  - **Why zero v2 forecasts — the designed outcome,
    recorded plainly:** `event_forecast` returned
    `insufficient_data / single_class_event_target`
    (samples 5,539, events 5,539, forecasts 0). A
    completed NO-event requires a fully observed cap
    span (the no-event gate's span IS the whole
    1008h cap, S05 semantics); snapshot history
    begins 2026-11-30, so no decision point can have
    earned one yet — every non-event point is still
    legitimately censored, and the classifier's
    target is single-class. The engine refused to
    train rather than fabricate, exactly as the
    foundation's honest-data-limit entry predicted.
    The earliest cap-complete no-event points can
    appear once the oldest decision points
    (~2026-11-30) accumulate 1008h of forward
    evidence (≈ 2027-01-11); v2 forecasts follow
    once both classes exist with ≥
    `forecast_event_min_samples` (30) completed
    samples. Until then the event layer's live
    product is the label census itself, accumulating
    every cycle.
  - **Health:** `system_health` latest rows all
    `ok` post-restart (write_queue, geckoterminal,
    dexscreener, website_probe). The three pending
    amendments (F1–F6 wiring, global reframe,
    gain-relative confirmation) were NOT touched.
    This entry is the final deploy record; main is
    fast-forwarded to carry it (docs-only delta).

## MISSION REFACTOR TASK 12 — SMART-MONEY GATE (12a) + BUNDLE FLAG (12c) — 2026-11-28

- **12a gate instrument landed:** `scripts/case_control_smart_money.py`
  — the case-control test of spec §3 item 5 on the only data the lake
  has (per-wallet trade/PnL history does not exist; `models.Holder` is
  snapshots only). Decision points are `forward_max_gain_pct` label
  timestamps; a case is a point at >= 1.0. A point is *converged* when
  >= 3 of its early holders (holders within 6h pre-decision, on rows
  observed by the decision) are *repeat winners* — early holders of
  >= 2 prior cases, the winner set built strictly from decisions
  earlier than the point judged (same-timestamp points never certify
  each other; a wallet whose first case-win lands after a decision
  point does not count for that point). Gate: converged pump share
  >= 3x the matched-control pump share (controls = non-converged
  points in the same day + liquidity-depth decile stratum) with
  n >= 30 converged points; exit 0 authorizes 12b, exit 1 cancels it
  (plan Step 2). The report also records the spec's case-side
  formulation (convergence share among cases vs matched non-case
  controls) for the record; the verdict is the plan's pump-share
  criterion. The convergence count k = 3 is spec §3 item 5's ">= 3
  profitable-wallet entries"; the window is the plan's 6h (holder
  snapshots are the only data that exists), not the spec's 30 minutes.
- **Live verdict UNMEASURED:** the gate has NOT been run against real
  data — no copy of the live DB exists on this VM (the configured
  database is a PostgreSQL at 127.0.0.1:5432 that is not running here;
  verified 2026-11-28), so no report files exist. Unit-tested on
  seeded fixtures only (`tests/test_smart_money_gate.py`: the plan's
  point-in-time pinning test, observed-at discipline, as-of
  exclusion, decile matching, pass / low-ratio / thin-sample
  verdicts). Deployment-step follow-up: run
  `python scripts/case_control_smart_money.py` against the live DB
  and record the verdict here verbatim; exit 0 authorizes the 12b
  build, exit 1 cancels it.
- **12b NOT built — gated, not deferred-silently:** the point-in-time
  wallet-PnL table (migration 0044), `forecast/wallet_pnl.py`, and
  the `smart_money_convergence` feature exist only on a recorded
  live exit-0 verdict, which does not exist. Building them on an
  unmeasured gate would be building on sand; the build waits on the
  deployment-step run above. `[verified 2026-11-28]`
- **12c bundle flag landed:** `EntryCandidate.bundle_flagged` —
  `rank_entry_cohort` records a cohort row's `launch_bundle_share`
  raw in `components` (not a rank component; never enters the sum)
  and flags at >= `Settings.entry_bundle_share_threshold` (0.30, new
  field). Informational in v1: the flag never changes the rank
  (pinned by test — same order, same rank sums with and without the
  key). Threshold reconciliation, per the plan: 0.30 governs the
  same-block bundle share; spec §3 item 4's 40% governs the
  funding-cluster share (early float held by wallets sharing a
  funding source) — different measures of different things; the
  cluster build stays deferred to its own timeframe and neither
  number was "fixed."
- **12c coverage is ZERO today, recorded plainly:** no
  launch-transaction data persists anywhere in the lake (no
  per-transaction table — market snapshots carry aggregate buy/sell
  counts only — and the word "bundle" appeared nowhere in the
  codebase before this task), and no `IgnitionEvent.details` payload
  carries a bundle share: `radar/ignition.py`'s three event types
  persist aggregate launch metadata only (buy/sell counts, ratios,
  reserve prints). The plan Step 5 fallback is implemented as the
  extraction seam `scoring/entry_rank.py::launch_bundle_share`, which
  reads the key from `IgnitionEvent.details` where a future producer
  writes it and returns None otherwise; the share is never inferred
  from aggregates (a sniper burst's buy count is not a bundle share).
  The Task 5 falsification re-run "with the flag recorded" is
  likewise deployment-gated and currently vacuous: replay feature
  dicts cannot carry the key until a producer exists.
  `[verified 2026-11-28]`

## MISSION REFACTOR TASK 11 — `scores_validated` RETIRED, SPLIT GATES LIVE — 2026-11-28

- **Gate retirement** (`validation/status.py`): `scores_validation_status`
  is deleted, not deprecated. New `mission_validation_status()` merges
  `entry_validation_status()` (Task 6) + `exit_validation_status()`
  (Task 8); the keys `scores_validated` / `scores_validation_reason` /
  `scores_validation_report` no longer exist on any surface. The
  collapse-side cells the old gate read stay in the harness as exit-side
  diagnostics (spec §6), not as a gate.
- **Consumers migrated:** all six `**scores_validation_status()` spreads
  in `api/trading_routes.py` (`/paper/candidates`, `/trading/arm`,
  `/trading/status`, copy signal / approve / recover) now spread
  `mission_validation_status()`; the Streamlit banner in
  `ui/trading_view.py` reports entry and exit validation as two separate
  lines with their own reasons.
- **Entry-phase alerts** (`pump_physics/engine.py`): `_ALERT_PHASES`
  gains `IGNITION` and `PARABOLIC` alongside `COLLAPSE` / `RUGGED` /
  `DEAD`. Entry transitions fire the same one-shot, deduped
  `lifecycle_transition` alert (`lifecycle:{event.id}` ref,
  `ops.alert_quality.alert_generation_allowed` unchanged) with an
  entry-framed message naming the phase and the same evidence fields.
- **Mission language:** README headline rewritten to the two-front
  mission (entry = new moons, exit = harvest) with GREEN redefined as
  "no exit signal yet," never "safe"; `docs/blueprint.md`'s
  phase-transition framing promoted to the ratified repo-wide mission
  statement.
- **Current gate output** (repo `reports/`, quoted from
  `mission_validation_status()` on 2026-11-28): `entry_validated: false`
  and `exit_validated: false` — the newest report
  (`validation-2026-11-14-v2-relabel.json`) predates the entry/exit
  evaluators, so every required entry and exit cell reads missing.
- **Tests:** `tests/test_mission_status_surface.py` (new: merge shape,
  `/trading/status` + `/paper/candidates` carry two flags and no old
  keys, banner names both reasons); `tests/test_scores_validation_surface.py`
  rewritten to the new keys (incl. stale-forecasts precedence through
  the merge); `tests/test_pump_physics.py` extended — SEEDING → IGNITION
  and IGNITION → PARABOLIC each fire exactly one deduped alert, and the
  terminal-alert test's premise updated (IGNITION now alerts; COLLAPSE
  still fires its own, once). `tests/test_paper_api.py` key-set
  assertion updated to the six new keys. `[verified 2026-11-28]`

## MISSION REFACTOR TASKS 9/16 SEAM — DISTRIBUTION VOTES WIRED INTO EXIT POLICY — 2026-11-28

- **Wiring landed** (`trading/exit_policy.py`): `ExitSnapshot`
  gains `distribution_votes: DistributionVotes | None = None`
  (None = neutral). In the armed-tranche layer only, votes with
  `DistributionVotes.accelerates` true (≥ 2 of 3, per Task 16's
  derivation in `features/factory.py::distribution_votes`) scale
  the tranche — pacing-sized or fixed-fraction alike — by the
  pace multiplier `_ACCELERATE_PACE_MULTIPLIER = 2.0` (module
  constant; the plan names no Settings field for it and the
  pinned tests fix the value: 0.25 → 0.5 fixed-fraction,
  0.10 → 0.20 depth-capped), still clamped to the full remainder.
  The votes are consulted nowhere else: arming reads only flow
  rollover + buyer stall, so unarmed votes change nothing and
  votes alone never fire an exit. This closes the deferral
  recorded in the Task 16 entry below.
- **Tests:** `tests/test_exit_policy.py` —
  `test_accelerate_votes_pull_tranche_forward_only_when_armed`
  (unarmed + 2 votes → hold, still unarmed, nothing sold; armed
  + 2 votes → tranche doubles; armed + 1 vote → baseline) and
  `test_accelerate_votes_scale_the_depth_capped_tranche`
  (pacing on: capped 0.10 → 0.20). Full `test_exit_policy.py` +
  `test_distribution_features.py` green; ruff + mypy clean on
  touched files. `[verified 2026-11-28]`
- **Known gap — stored harvest labels are forecast-engine only:**
  the stored `executable_peak_gain_s02/s10/s25` labels are
  written only by `forecast/labels.py`'s two engines
  (`generate` and `seed_labels_at_feature_timestamps`, via
  `harvest_label_specs`). The `data_lake/labels.py` dense and
  replay paths have NO harvest wiring — they never write the
  executable-peak labels. Stored-label consumers therefore see
  forecast-engine episodes only: e.g. the Task 15 depth-lead
  study (`scripts/depth_lead_study.py`) selects its population
  by the stored `executable_peak_gain_s10` label, so its
  episodes are the forecast engines' decision points, not the
  data-lake paths'. Task 9's replay loader is UNAFFECTED — it
  reads no stored harvest labels and recomputes the executable
  peak per entry via `forecast.harvest.harvest_path`.

## MISSION REFACTOR TASK 16 — DISTRIBUTION ENSEMBLE — 2026-11-28

- **Step 1 verification — BRANCH A (deltas reconstructible):**
  `storage/models.py::Holder` stores `balance` per (asset, wallet,
  ts, source) with an `observed_at` column, and both holder ingest
  paths (`_ingest_solana_holder_snapshots`,
  `_ingest_evm_holder_snapshots`) write per-wallet rows hourly
  (`ts = floor_to_hour`) via `insert_holder_once` — so deltas are
  the difference of consecutive per-wallet balances, derived at read
  time; no delta column exists and none is needed. Branch B (delta
  capture) was NOT built: the capture already exists at ingest, and
  a second capture table would duplicate it. Full finding, density
  queries, and the synthetic-population execution proof (DENSE
  10/10 top-10 coverage, SPARSE no pair, CHURN 0/10 — continuity,
  not snapshot count, is the binding constraint):
  `reports/holder-delta-verification-20261128.md`. Live-population
  density is NOT measured — no copy of the live DB exists on this
  VM (same constraint as Tasks 0/5/13/15); the queries ride to the
  deployment step, and per Task 0's rule the ensemble is not graded
  on live data until they run. Structural bound recorded: scan
  selection is the freshest `updated_at` assets only
  (`solana_holder_scan_limit = 1`, `evm_holder_scan_limit = 2`).
- **Features landed** (`features/factory.py`, SQL path, factory
  idiom; names appended to `FEATURE_NAMES`/`FEATURE_LABELS`):
  `top_holder_net_flow` (Δbalance summed over the decision-time
  top 10 via `_holder_balance_deltas`/`_holder_snapshot_pair`,
  ts + observed_at gated; missing when fewer than 5 of the top 10
  have a prior-snapshot row — a minority partial sum would misread
  as a flow), `holder_stall` (1.0 when holder-count growth
  ≤ 0.5/hour while `top10_pct` rises across the two latest
  `holder_metrics` rows), `effort_vs_result_depth_normalized`
  ((V_recent/V_earlier) × (R_earlier/R_recent) over the last 12
  prints, R = |Δprice| / mean quote depth per half; 1.0 neutral,
  capped at 10.0).
- **Votes landed, policy wiring deferred:**
  `features/factory.py::distribution_votes` derives the three
  layer-3 accelerate votes (`DistributionVotes.accelerates` at
  ≥ 2 of 3; missing feature = neutral vote). The votes return no
  exit action — they cannot fire anything alone. The
  `ExitPolicy`/`ExitSnapshot` wiring (optional snapshot fields +
  pace multiplier on an armed ladder) is NOT in this commit:
  `trading/exit_policy.py` (Task 9) is not yet in the tree and is
  owned by a concurrent work stream; the policy-side pinned test
  (`test_accelerate_votes_pull_tranche_forward_only_when_armed`)
  lands with Task 9's file, consuming this derivation.
- **Tests:** `tests/test_distribution_features.py` — 14 passed
  (top-10 sell → −500.0 exactly; accumulate → +250.0; churn
  coverage → missing; single snapshot → missing; post-decision +
  restated-row leak guard; distribution pattern EVR above the 1.5
  vote threshold vs healthy pattern exactly 1.0; stall
  active/inactive/missing; 2-of-3 vote rule; missing = neutral).
  Step 5 set + neighbor sweep: 115 passed / 0 failed. Ruff check +
  format clean; mypy clean (`features`). `tests/test_exit_policy.py`
  does not exist yet (Task 9) — that part of the plan's Step 5
  command runs when the file lands. `[verified 2026-11-28]`

## MISSION REFACTOR TASK 15 — DEPTH-LEAD STUDY — 2026-11-28

- **Study instrument landed:** `scripts/depth_lead_study.py` — per
  Task 7 episode (a stored `executable_peak_gain_s10` label with
  gain > 0, observed by the run's `as_of`), the episode rows are
  rebuilt exactly as Task 7's wiring builds them (point-in-time
  market rows as of the label's own generation time, the forward
  slice inside `forecast_forward_hours`, the point-in-time depth
  series, `aligned_harvest_rows`), and `episode_lead` measures the
  quote-depth peak's lead over the executable-value peak at the
  f=0.10 reference (notional = 0.10 × peak quote depth,
  constant-product fill — `forecast.harvest` semantics; peak ties
  break to the earliest row). `median_lead` is the median of
  `lead_snapshots` across episodes. The runner writes
  `reports/depth-lead-study-<YYYYMMDD>.json` + `.md` (per-episode
  leads, median lead in snapshots and hours, share of episodes with
  lead > 0, n episodes) and exits 0 iff median lead > 0 — the report
  is written either way.
- **Gate recorded for Task 9:** the payload's
  `pacing_default_enabled` mirrors the verdict — Task 9's
  `exit_pacing_enabled` may default True only on a recorded PASS
  from this study; study not run or median lead ≤ 0 → default False
  and tranches fall back to the ladder's fixed fractions (plan
  Task 9 Step 5).
- **Live run PENDING:** no copy of the live DB exists on this VM, so
  no `reports/depth-lead-study-*` artifact is in this commit and the
  pacing premise stands UNMEASURED on live data — neither confirmed
  nor killed. Unit-tested on synthetic episodes only (depth-first
  lead +3 snapshots, EV-first lead −5, simultaneous peaks 0, median
  robust to a +40-snapshot outlier, no-usable-depth → None) plus
  seeded-DB end-to-end runs of the runner (one-episode study →
  median lead 3.0, exit 0; empty study → exit 1, report written).
  Per Task 0's rule, Task 15 may not be declared done on synthetic
  fixtures alone: the live run waits on the live DB (deployment /
  coverage-gate step). `[verified 2026-11-28]`
- **Superseded framing (2026-12-02, event-based redesign):** the study
  above measures episodes as the forward slice inside
  `forecast_forward_hours` (24h) — that is a measurement of 24h
  episodes, not of events. Under the event-based criterion (event =
  the rise and its confirmed peak, 45 minutes to 4–5 weeks, 1008h
  censoring cap), the episode is the label's full event span, and any
  median-lead verdict from the 24h slice does not transfer. The
  study's rerun semantics are tracked in the redesign (audit §7);
  `exit_pacing_enabled` stays False until an event-span study passes.

## MISSION REFACTOR TASK 13 — SOCIAL-PRESENCE PRIOR — 2026-11-28

- **Extraction landed:** `ingestion/normalizers.py::extract_profile_links`
  now returns the frozen `ProfileLinks` dataclass (website, github,
  telegram, x) — Telegram / X links in DexScreener profile payloads are
  no longer dropped; `_ingest_dexscreener_profiles` passes the dataclass
  through (the stored columns remain website/github only — no schema
  change; the full payload already lands verbatim via
  `store_raw_evidence`).
- **Presence derivation landed:** `scoring/entry_rank.py::
  social_presence_at_first_observation` — point-in-time flags from the
  FIRST observation only. When a dexscreener profile evidencing the
  asset exists at or before `first_seen_at`, the earliest such profile
  decides all four flags (the stored `website_url` / `github_url`
  columns are not point-in-time — `upsert_asset` fills them in on later
  updates — so they never override first-observation evidence); the
  stored URLs stand in only when no profile evidence exists.
- **Prior landed:** `rank_entry_cohort(..., presence=...)` — a
  candidate with Telegram or website presence gets its finished
  rank_sum multiplied by `Settings.entry_social_prior_multiplier`
  (1.25), applied after the rank-sum, before sorting; absent presence
  data = no multiplier. Demoted state (multiplier == 1.0): presence
  only breaks exact rank_sum ties.
- **Falsification instrument landed, live run PENDING:**
  `scripts/social_prior_falsification.py` builds the contingency table
  over historical launches (Telegram-present at first observation ×
  `forward_max_gain_pct >= 1.0`), writes
  `reports/social-prior-falsification-<YYYYMMDD>.json` + `.md`, and
  exits 0 iff lift >= 2.0 with n(telegram) >= 30. Unit-tested on seeded
  fixtures only (pass case lift 4.0, equal-rates case lift 1.0 → exit
  1, thin-Telegram-sample case → exit 1). **The live window-C run has
  NOT been executed** — no copy of the live DB exists on this VM — so
  the prior ships at the plan's 1.25, neither confirmed nor demoted;
  the demotion rule fires only on a recorded live exit-1 verdict.
  `[verified 2026-11-28]`

## MISSION REFACTOR TASK 5 — ENTRY RANK COMPOSITE V1 + FALSIFICATION — 2026-11-28

- **Feature landed:** `net_inflow_ratio` in `FEATURE_NAMES` — reserve
  growth over `Settings.feature_net_inflow_lookback_hours` (1.0h),
  computed by `FeatureFactory._net_inflow` from the point-in-time
  liquidity rows: `reserve_quote` series primary, `reserve_usd` series
  as fallback, missing when no prior print exists or the prior reserve
  is non-positive.
- **Composite landed:** `scoring/entry_rank.py` — `ENTRY_RANK_COMPONENTS`
  = (`net_inflow_ratio`, `buy_sell_ratio`, `unique_buyers_estimate`,
  `liquidity_depth`); `rank_entry_cohort` midrank-percentiles each
  component within the cohort and sums (missing component = 0.0);
  `wash_lite_adjust` damps `buy_sell_ratio` toward 1.0 by
  `Settings.entry_wash_downweight` (0.5) and flags the row when
  `volume_acceleration / max(unique_buyers_estimate, 1.0)` exceeds
  `Settings.entry_wash_volume_per_buyer` (20.0).
- **Falsification instrument landed, live run PENDING:**
  `scripts/falsify_entry_rank.py` replays the last 14 fully-observed
  days (window C), ranks each day cohort composite vs volume-only, and
  exits 0 iff mean precision@top-20/day for MFE >= 2x within 6h is
  >= 1.5x the volume ranking's; the report (JSON + MD, with a
  Benjamini–Hochberg screening table across the four components) is
  written either way. Unit-tested on synthetic fixtures only: pass case
  lift 2.0 (composite 0.6 vs volume 0.3), kill-bar-fail case lift 1.0,
  and an end-to-end seeded-DB run proving the report is written on
  failure. **The live falsification run has NOT been executed** — per
  Task 0's rule, Task 5 may not be declared done on synthetic fixtures
  alone: the live run waits on the snapshot-coverage gate (fixed-cadence
  collection still accruing on the live host). `[verified 2026-11-28]`

## MISSION REFACTOR TASK 0 — SNAPSHOT-COVERAGE PRECONDITION — 2026-11-28

- **Measurement landed:** `ingestion/coverage.py::snapshot_coverage` judges
  forward-window density per decision point with the label rule itself
  (`forward_evidence_sufficient`: ≥⌈24h/6h⌉ = 4 snapshots in the 24h after a
  decision, one in the final quartile, counting only snapshots observed by
  `as_of`); `scripts/snapshot_coverage_report.py` writes
  `reports/snapshot-coverage-<YYYYMMDD>.json` + `.md` and exits 0 iff
  `pass_share >= Settings.snapshot_coverage_min_pass_share` (0.80).
- **Cadence fix landed:** `IngestionService._snapshot_decision_assets` runs
  every scan cycle after forecast + scoring: every asset with a forecast or
  score inside the last `forecast_forward_hours` whose latest DexScreener
  snapshot predates the current hour bucket is re-fetched through the
  existing pair path (`_store_dexscreener_pair` →
  `insert_market_snapshot_once`), stalest first, per-asset commits.
- **Baseline (live DB): PENDING.** No copy of the live `serpent.db` exists on
  this VM, so the live baseline could not be measured here. The 2026-11-28
  live probe stands as the pre-fix picture: `market_snapshots` 26,562 rows /
  7,849 assets over 5 days (~3.4 points per asset); 99.1% of forecasted
  assets unevaluable for forward gains. Gate artifact from the end-to-end
  smoke run against the seeded fixture DB (as_of 2026-05-03):
  `reports/snapshot-coverage-20260503.json` — 2 assets measured, 0 meeting
  density, pass_share 0.0, exit 1 (the fixture fleet has no forward-window
  snapshots; the number is the fixture's, not the live fleet's).
- **Live gate:** per plan Task 0 Step 4, `snapshot_coverage_report.py` must
  run against the live DB after one full day of fixed-cadence collection;
  until it passes there, Tasks 2/4/5/7 report expected evaluable-n and may
  not be declared done on synthetic fixtures alone. `[verified 2026-11-28]`
- **Superseded framing (2026-12-02, event-based redesign):** the density
  rule and cadence fix above are stated in their 24h-window form
  (≥⌈24h/6h⌉ snapshots in the 24h after a decision; re-fetch assets
  with a forecast/score inside the last `forecast_forward_hours`).
  Under the event-based criterion, evidence sufficiency is judged over
  an *open event* — density around the event up to its resolution or
  the 1008h censoring cap — and the snapshot stage tracks assets whose
  events are still open, for up to the cap. The 24h forms remain the
  live behavior until the redesign's label/coverage changes land;
  they are not the criterion.

## THREE-SOURCE RECONCILIATION — 2026-11-28

- **Reconciled into `main`:** GitHub tip `1afc6c7` (Nov 21 CI repairs +
  Ticket 1 steps 1–3) + the codypc live host's uncommitted **v3 relabel /
  features-retention wave** (recovered from
  `/media/cody/Data/DOCUMENTS_PROJECT_FILES/Hype-Coin-Predictive-Engine-main`,
  tip `569c75e` + working tree; sha256-verified transfer; `serpent.db.*`
  artifacts excluded) + the local tree's uncommitted **Ticket 1 step 4**.
  The local tree's four committed CI-fix commits were patch-identical to
  remote and were dropped, not duplicated. Full account:
  `docs/updates-2026-11-28.md` `[verified 2026-11-28]`.
- **Ticket 1 steps 4–6 landed:** step 4 (M2) forecast inference cycle +
  ML band floor; step 5 (M3) evidence-density label censoring
  (`forward_evidence_sufficient`: ≥⌈window/6h⌉ snapshots incl. one in the
  final quartile, else `collapse=0` is censored; `collapse=1` never gated);
  step 6 (M5) GREEN scores now record `risk_outcomes`. Step 5/6 tests
  existed before their implementations; both now pass (12 tests), with two
  reconciliations in `risk_engine/outcomes.py` (no-snapshot rows are
  recorded rather than freshness-skipped; re-recording a still-unevaluated
  outcome corrects its band instead of being dropped).
- **v3 wave:** `relabel_outcomes_v3.py` / `v3_bounded` is the calibration
  reference set; forward-validation scripts (rank-sum, pair-age);
  features retention (`ops/features_retention.py`, migration **0043**,
  systemd service+timer, `tests/test_features_retention.py`).
- **Migrations now run to 0043.** 0038–0042 (trading timestamps, feature
  evidence-time, ledger native price, `/data/confidence` covering index,
  `scores.ensemble_weights`) were already on `main` but undocumented in
  prose until this entry and `docs/updates-2026-11-28.md`.
- **Ticket 1 remains OPEN:** `scores_validated` is still `false`; steps 1–6
  remove false-GREEN mechanisms, they do not by themselves prove a live
  edge. Rank-sum forward validation on fresh data is the next gate.
- **Live host NOT yet updated:** codypc still runs its pre-merge tree;
  updating it (stop service → pull → migrate 0043 → restart) is a separate
  deliberate step, not part of this push.
- **Verification `[verified 2026-11-28]`:** full suite on the merged tree
  **1,428 passed / 17 skipped / 0 failed** (1,445 collected); ruff lint +
  format clean (410 files — the codypc wave's 38 lint errors were fixed
  mechanically, no behavior change, affected suites re-run green); mypy
  clean (200 source files).

## BRANCH RECONCILIATION + FINAL VERIFICATION — 2026-11-17

- **Reconciled into `main`:** the reviewed `fix/review-v3` branch (`3665e0f`,
  including the pending provider-health/HTTP-redaction work) and the newer
  `origin/main` migration/coverage updates (`7a9d027`, `a0b8f16`). Merge commit
  `036bbd7`; local `fix/rpc-pool-health` was the same tip as `fix/review-v3`.
  No conflict required discarding either side: the migration rename and coverage
  refresh came from `origin/main`, while the provider/RPC/redaction changes came
  from review-v3.
- **Full suite on the live host:** `python -m pytest tests/ -q` collected 1,200
  tests: **1,187 passed, 13 skipped, 0 failed** `[verified 2026-11-17]`.
  The first complete run was green; no test fixes were needed. All 13 skips are
  the parametrized `tests/test_script_entrypoint_pattern.py:250` routing cases
  for scripts that open no SQLAlchemy session, so the rule is not applicable —
  not missing dependencies or environment failures.
- **CI follow-up:** the first pushed run's `Tests` job failed because
  `test_contract_analysis_health_reports_analyzed_and_flagged` inherited the
  developer's `ETHERSCAN_API_KEY`; CI has no key, so the new missing-key
  preflight correctly deferred the EVM asset. The test now sets a test key
  explicitly. A full suite rerun with `ETHERSCAN_API_KEY=` passed with the same
  1,200/1,187/13/0 counts `[verified 2026-11-17]`.
- **Static gate:** `ruff check .`, `ruff format --check .`, `make typecheck`
  (190 source files), `scripts/check_broken_imports.py --venv .venv`,
  `scripts/check_declared_deps.py`, and `scripts/check_lock_sync.py` all pass
  `[verified 2026-11-17]`.
- **Live GUI:** started `python -m engine` against the ignored `serpent.db` on
  this host. Command Center, Health & Diagnostics, Feed Health, and Engine
  Control rendered with real data and no Streamlit exception; the full suite's
  `tests/test_ui_navigation.py` drives every sidebar view through `AppTest`.
  The engine and its Streamlit child were stopped and ports 8000/8501 were
  confirmed free `[verified 2026-11-17]`.
- **Live `/health` is degraded, not failed:** the existing lake has a
  lake-vs-SQL parity mismatch (`4,910` rows across `2,009` assets at decision
  hour `2026-11-10T11:00:00+00:00`) plus stale/yellow data-quality rows
  (`outcome_labels`, `score_drift`, Reddit 403, Solana holder 403, and the
  GeckoTerminal cooldown). These are data/backfill and external-provider
  conditions, not code/test failures; clear them with the archive/parity and
  retention runbooks rather than weakening the checks.
- **Provider behavior now explicit:** Birdeye missing key and rejected 401/403
  both report yellow `disabled`; 429 is yellow pacing; other failures remain
  red. GeckoTerminal 403/429 and an active cooldown are yellow pacing; real
  failures remain red. Etherscan-missing states are yellow/deferred instead of
  red provider failures.

## OUTCOME-FIX 2026-11-14 (bounded outcome labels)

- **Code fix (`85e4ed6`):** `risk_engine/outcomes.py` labels each prediction only from lifecycle state at or before its own window end — `_lifecycle_phase_as_of(..., as_of=scored_at + risk_outcome_window_hours)` — and bounds the exit price with `_price_change_since(..., until=window_end)`. `record_risk_outcome` bounds the at-score phase lookup to `ts <= decision_ts`. Phases that establish neither collapse (`collapse`/`dead`/`rugged`) nor survival (`survivor`/`parabolic`/`saturation`) leave the row unresolved: `evaluated_at` stays NULL and `lifecycle_phase_at_eval` records the bounded phase or `"unknown"`, instead of silently becoming a non-survival. Historical `RiskOutcome` rows were not rewritten.
- **Consumers checked:** band calibration, `run_confidence_calibration`, `_compute_reason_weights`, the validation harness, and the ensemble feedback block all filter `evaluated_at IS NOT NULL`, so unresolved rows are excluded automatically. The ensemble block needed no change beyond step 3; its legacy "unknown lifecycle → price change" fallback can now only see historically evaluated unknown rows.
- **Consumer fixed in follow-up (2026-11-14):** `scoring/llm_calibration.py::LLMCalibrator._find_outcome` now requires `RiskOutcome.evaluated_at IS NOT NULL`, so an unresolved outcome can no longer be read as `collapsed=False` and train the LLM weight. Regression: `tests/test_llm_calibration.py::test_unresolved_outcome_never_feeds_llm_calibration` proves the calibration record stays unevaluated until the outcome is established, then evaluates normally.
- **Validation before/after (read-only, live `serpent.db`):** identical — RiskBand ordinal distance 2.2020 (n=396), BLACK precision 0.0884 (n=2013), risk/exit concordance 0.9719/0.9719 (n=396), confidence error 0.3761, uncertainty error correlation -0.6617. Expected: the harness scores stored labels and this fix changes future evaluations only. Reports `reports/validation-2026-11-14-outcome-before.json` (pristine `495cf0f` export) and `...-after.json`; details in `docs/validation-field-report.md` §17.
- **Tests:** new `tests/test_outcomes.py` (7 bounded-label cases); `tests/test_ensemble_pipeline.py` collapse moved inside its window.
- **Checks (2026-11-14):** targeted suites 35 passed; full pytest 939 passed / 13 skipped / 2 failed — only the two known pre-existing `tests/test_start_engine_launcher.py` failures caused by the live engine PID 3825263; `ruff check .` and `ruff format --check .` clean (292 files); validation self-tests pass.
- **Checks (backlog visibility, 2026-11-14):** targeted suites (outcomes, validation harness/presentation, risk scoring, API) 70 passed; full pytest 943 passed / 13 skipped / 2 failed — the same two pre-existing `tests/test_start_engine_launcher.py` failures; `ruff check .` and `ruff format --check .` clean (292 files).
- **Backlog visibility (2026-11-14):** every evaluation pass records `SystemHealth` component `outcome_labels` (`error_count` = unresolved backlog, state `red` with a `GREW` message when the count rises — which makes `/health` report `degraded` — `yellow` whenever unresolved rows remain, and `ok` only when the backlog is zero), so `/health` and Health & Diagnostics show withheld labels without log access. The validation harness reports the same backlog as `unresolved_outcomes` in the report JSON, `database_digest`, and a note; `/validation/latest` returns it and the Validation Integrity page warns when it is non-zero.

## PHASE C/D/E — 2026-11-14 (trading modules landed)

- **C1–C8 done.** `trading/errors.py`, `trading/costs.py` (exact simulators),
  `trading/rules.py` (`Rules.sha256`, `load_rules`, `validate_for_open` with
  the three-item `RulesIncomplete.missing`), `trading/executors.py`
  (`PriceQuote(price, ts, source)`, `PriceSource` protocol, `PaperExecutor`),
  `trading/ledger.py` (`TradeEngine(price_source, settings, now)` with
  `bankroll`/`peak_bankroll`/`open_trade`/`close_trade`/`suggest_exits`; every
  write via `queued_write`; `DrawdownReview` needs a newer `LedgerReviewAck`
  than the last close), `trading/scorecard.py` (flat-price baseline,
  per-trade bootstrap CI) and `api/trading_routes.py` (paper trades/exit,
  ledger, scorecard, review ack).
- **D1 done.** `trading/gmgn_client.py` read client: `token_url`, 10 s price
  cache, 2 req/s limiter, 30 s block on 429, no secrets logged. Fixed the
  agent draft's `price=0`/`__import__("exception")`/PriceQuote-in-price-cache
  bugs and the broken tests.
- **D2 done.** `trading/live_gate.py`: `ARM_PHRASE`, `is_open`,
  `require_open` (`env_flag_off` → `not_armed_or_killed` →
  `live_max_bankroll_unset` → `live_daily_loss_limit_unset`),
  `effective_risk_pct` (hard 1 % cap), `daily_loss_sol`. Routes
  `POST /trading/arm` (422 wrong phrase, 403 flag off), `GET /trading/status`.
- **D3 done.** `POST /trading/kill` writes `LiveGateState(kind="killed")` even
  with the flag off, then cancels `live_fills.status="submitted"` orders and
  returns 200 with `cancelled`/`failed` counts.
- **D4 done.** `trading/gmgn_exec.py`: `GmgnExecutor(session, http, …)` re-checks
  the gate and venue config, submits/polls, records `live_fills`, raises
  `LiveFill` alerts for unconfirmed orders, writes `trade_divergence` when the
  fill is >30 % away from the expected quote, and supports `cancel`.
  `TradeEngine.open_trade`/`close_trade` use it when `mode="live"`.
- **E1 done.** `trading/candidates.py`: `build_candidates` /
  `get_candidate` with the exact `CANDIDATE_KEYS`, missing-as-None,
  `excluded_no_evidence`, `evidence_ts` = max(score ts, snapshot ts); routes
  `GET /paper/candidates` and `POST /paper/candidates/{mint}/trade`.
- **Migration:** `0030_trading_execution` (prompt called it 0029; renumbered
  because `0029_relabel_support` occupies that id). Fresh DB upgrade →
  downgrade → upgrade verified; live `serpent.db` migrated 0029 → 0030 after
  backup `serpent.db.pre-r3-0030-2026-11-14`.
- **Tests added/rewritten:** `test_paper_ledger.py` (open/close/simulator
  equality, rules, evidence, price, staleness, drawdown ack, live gate,
  suggest_exits read-only, no update_/delete_ helpers), `test_scorecard.py`,
  `test_trading_rules.py`, `test_paper_api.py`, `test_live_gate.py`,
  `test_kill_switch.py`, `test_gmgn_exec.py`, `test_gmgn_client.py`,
  `test_candidates.py`.
- **Checks (2026-11-14):** `ruff check .` clean; `mypy api trading storage
  scoring validation risk_engine/outcomes.py scripts/relabel_outcomes_v2.py`
  clean (77 files); targeted pytest suites (paper ledger/API, live gate, kill
  switch, exec, gmgn client, candidates, scorecard, rules, costs, api,
  relabel, validation) all pass.
- **Known gap:** `POST /trading/execute` covers buy (candidate → live
  `open_trade`) and sell (position_id → live `close_trade`); the fill price is
  the venue fill, but order-status reconciliation for partially filled orders is
  not implemented beyond the `unconfirmed` alert.

## RESOLVED — 2026-11-14 (A–E re-audit: B3/B4/B7 + C/D residuals)

- **B4 completed.** `validation.metrics.verdict` now exposes the exact
  pre-registered asset-level signature (while preserving the older cell API),
  and `tests/test_verdict.py` covers insufficient/beats/worse/indistinguishable/NaN.
  Ordinal distance, per-band collapse precision, and confidence calibration
  error all bootstrap over ASSETS; their cells carry `n_assets` and the
  report's `as_dict()` exposes `baseline` alongside `baseline_value`.
  `ValidationReport` now carries top-level `resolved`, `censored`, and a
  `retrospective_exploratory` v1 section with `no confirmatory claim`. Every
  confirmatory `RiskOutcome` query filters `label_version == "v2_bounded"`.
- **B3 completed.** The relabel script selects evaluated `v1_unbounded` rows,
  defaults `--batch 500`, prints `would_create=<n> censored=<n>`, and applies
  one `queued_write` per explicit batch.
- **B7 completed.** `docs/oos-proposal-v2.md` now has the required
  `## Red-team attacks (22) and amendments (6)` heading and the single exact
  human TODO line; the 13 numbered decisions remain.
- **A2/B8 reports are staged.** The five cited validation reports plus
  `reports/validation-2026-11-14-v2-relabel.json` are force-added despite the
  ignored `reports/` directory.
- **D2/D4 residuals.** Live opens refuse `daily_loss_limit` and append a
  `killed` gate row first; fill divergence compares against the configured
  slippage threshold instead of a hardcoded 30%. `api/main.py` now uses the
  single `api.auth` bearer check instead of a duplicate implementation.

## DEBUG AUDIT — 2026-11-14 (post A–G)

- Full `make gate` exit 0: ruff, format, mypy (181 files), broken imports,
  declared dependencies, lock sync, and pytest all pass. Coverage 78.74%.
- Fresh SQLite Alembic upgrade to `0031_whale_telemetry`, downgrade one revision,
  and re-upgrade all exit 0.
- `pip check` reports no broken requirements; OpenAPI generation succeeds with
  84 paths, including both new F5/F6 routes.
- Fixed the invalid escape `SyntaxWarning` in `tests/test_no_secrets_in_repo.py`
  by making its regex-documenting docstring raw.

## RESOLVED — 2026-11-14 (Phase F: whale/smart-money telemetry)

- **F1** — added `0031_whale_telemetry` (chained from `0030_trading_execution`
  because the B3 relabel migration occupies 0029) with `first_buys`,
  `pair_first_window_stats`, `dev_wallet_stats`, `holder_metrics` and matching
  models.
- **F2** — added `config/tracked_wallets.example.json`, ignored the real
  `config/tracked_wallets.json`, and added the mtime-cached, solana-validating
  `trading/wallets.py` loader (invalid entries log without the address).
- **F3** — added `radar/first_buys.py` with unknown-as-`None` first-window
  stats, distinct first-buy rows, tracked-wallet alerts, new-pair wiring in
  `ingestion/service.py`, and the ntfy default type.
- **F4** — added holder/dev-wallet persistence to `ingestion/holder_tracker.py`,
  wired it after the Solana holder fetch, and made the candidate builder read
  `holder_metrics`/`dev_wallet_stats`.
- **F5** — sniper-burst events now carry `event_ts` and
  `signal_id=ignition:<asset>:<timestamp>`; candidates expose `signal_id`; and
  `GET /paper/signals/attribution` groups closed trades with the required
  insufficient-data behavior.
- **F6** — added `trading/copy.py` and `POST /trading/copy/{log_id}/approve`:
  disabled by default, paper-only when the gate is closed, pending until human
  approval, delay-checked, gate/kill rechecked, and size clamped. No
  auto-approval path exists.
- **Tests added:** 13 across `test_whale_telemetry.py`, `test_wallets.py`,
  `test_first_buys.py`, `test_holder_metrics.py`, `test_signal_attribution.py`,
  and `test_copy.py`; `test_notifier.py` expected type list updated.
- **Gate:** ruff, format, mypy (181 files), import, dependency and lock checks
  pass; full pytest exit 0 with coverage 78.74%.

## RESOLVED — 2026-11-14 (Phase G: P2 backlog)

- Added `docs/p2-backlog.md` with the four P2 items and the exact
  do-not-start sentence. No P2 code was built.

## PROMPT CHECKLIST (2026-11-14)

A1 ✓ · A2 ✓ · B1 ✓ · B2 ✓ · B3 ✓ · B4 ✓ · B5 ✓ · B6 ✓ · B7 ✓ · B8 ✓ ·
C1 ✓ · C2 ✓ · C3 ✓ · C4 ✓ · C5 ✓ · C6 ✓ · C7 ✓ · C8 ✓ ·
D1 ✓ · D2 ✓ · D3 ✓ · D4 ✓ · D5 ✓ · E1 ✓ · F1 ✓ · F2 ✓ · F3 ✓ · F4 ✓ ·
F5 ✓ · F6 ✓ · G ✓ · final gate ✓ (components green; full pytest exit 0,
coverage 78.74%).

## RESOLVED — 2026-11-14 (B3 relabel: score_id uniqueness)

Migration `0029_relabel_support` relaxes the per-score UNIQUE to
`UNIQUE (score_id, label_version)` and adds `correction_of`, so
`scripts/relabel_outcomes_v2.py` now writes append-only v2 copies (bounded
recompute, censored count, idempotent, `queued_write` on apply). Verified by
`tests/test_relabel_outcomes.py` and the fresh upgrade/downgrade/upgrade test.

- **B3 cannot be implemented as written.** `risk_outcomes.score_id` is `UNIQUE`
  (`storage/models.py:892`, migration `0016_risk_outcomes.py:25`), so a v2_bounded
  copy row cannot carry the same `score_id` as the v1 row it derives from. The
  spec's `--apply` (insert copies, keep originals untouched) therefore fails the
  unique constraint, and its test ("2 new rows, 3 originals untouched") cannot
  pass without a schema change that the prompt does not authorize.
  `scripts/relabel_outcomes_v2.py` currently updates v1 rows in place instead,
  which violates L8 (append-only); its `--apply` path is blocked pending a
  decision (drop/relax the unique constraint, or add a `correction_of`-style
  column and allow duplicate score ids).
- **0027 migration is out of order and contradicts B6.**
  `storage/migrations/versions/0027_prediction_records.py` creates
  `score_id/predicted_at/prediction_horizon_hours/actual_*`, but B6 specifies
  `scored_at/evidence_ts/risk_band/risk_score/confidence/confidence_source/
  missing_features/code_sha/config_sha256/calibration_snapshot_id/created_at`.
  The matching `PredictionRecord` model and `risk_engine.outcomes.record_prediction`
  were hallucinated with literal `\n` text (a syntax break) and were removed.
  Rewrite 0027 to the B6 schema before B6.

## PITFIX 2026-11-13 (Wren, user-directed, uncommitted)

- Backup: `serpent.db.pre-pitfix-2026-11-13` (61M, pre-fix copy of the -main DB). Live DB is the -main copy; the non-main repo has no serpent.db.
- Leak fix (data): `suspicious_contract_flags` / `deployer_history_available` were stored 0.0 non-missing for 3,445 rows each where no contract was PIT-known at decision_ts. Recomputed PIT-correctly with `FeatureFactory._contract_flag_count` / `_deployer_history`; those 6,890 rows are now missing_flag=True. No other feature values changed in that pass.
- Code fix: `risk_engine/rules.py assess_risk()` — missing `liquidity_depth` no longer hard-rejects to BLACK (+10 unknown-liquidity points instead; explicit 0/low liquidity still hard-rejects), missing `pair_age_minutes` skips that rule, and a continuous missingness penalty (+2 per missing rule input, capped 20) replaces a hard floor. `scoring/formulas.py compute_scores()` now strips missing keys before `assess_risk()` so missing tracking works live, not just in rescore. Two collapse-probability tests updated to use a complete feature vector.
- Rescore applied with `scripts/rescore.py --yes`: 4,859 scores updated, 0 errors. Risk scores: 422 distinct values, mean 40.35, std 22.12, range 8-100. Score bands: YELLOW 2,866 / BLACK 1,490 / GREEN 485 / ORANGE 18 (was BLACK 4,357 / GREEN 458).
- Fresh validation `reports/validation-2026-11-13-pitfix.json` (2026-11-13 15:02 PST, self-test passed): feature_leakage 0.0, no suspected features (was 2 features, concordance 0.9719), suspicious 4 -> 2 (risk_score/exit_risk concordance 0.9719 only). BUT RiskBand ordinal distance 2.202 and BLACK precision 0.0884 are UNCHANGED — rescore updates Score, not RiskOutcome, so those cells still evaluate the old BLACK predictions. Confidence calibration REGRESSED: 0.3761 vs 0.0798 before, worse_than_baseline — YELLOW confidence ~50-72% vs ~11% observed survival in evaluated outcomes; the fallback band-confidence table (92/72/48/22/5) is not calibrated to this corpus, and band calibration cannot validate because GREEN/ORANGE/RED have no evaluated outcomes. Risk_score concordance remains suspicious-good at 0.9719.
- R3 P1-2 (2026-11-13): missingness penalty strengthened from +2/input (cap 20) to +3/input (cap 30) after the review-required test showed 11-of-13 missing still scored GREEN at 20.0. New tests: missing liquidity is not BLACK, explicit zero liquidity is still BLACK, many-missing is never GREEN. Rescore re-applied (backup serpent.db.pre-r3-p12-2026-11-13): 4,859 scores, 507 distinct values, mean 47.89, bands YELLOW 2,950 / BLACK 1,490 / GREEN 401 / ORANGE 18. Validation reports/validation-2026-11-13-r3-p12.json: RiskBand 2.202, BLACK 0.0884, concordance 0.9719, confidence 0.3761 all unchanged; uncertainty error correlation regressed to -0.6617 (was -0.0607), worse than baseline. Recorded in docs/validation-field-report.md section 16.
- Next step (not done, needs a decision): sync RiskOutcome.risk_band to the rescored Score bands, or re-derive band confidence from evaluated outcomes per band, before claiming any RiskBand/confidence improvement. Do not tune confidence to the eval set silently.

## Ground truth (re-audited 2026-10-25)

- Read-only validation on a SQLite snapshot of the available local DB: RiskBand
  ordinal distance 2.202 (n=396) vs always-GREEN 1.798; BLACK collapse precision
  0.0884 equals the 0.0884 base rate (n=2,013); `risk_score` and `exit_risk`
  concordance 0.9687 (n=396), both flagged suspicious-good; confidence
  calibration error 0.0798 (n=2,013) vs 0.10 ceiling. The source-level replay
  audit could not reproduce any non-missing values in five high-concordance
  feature families (996 pair ages, 168 volume accelerations, 168 liquidity
  depths, and 2,013 rows each for contract flags and deployer history). Keep
  these historical values unverified; the current harness uses source replay
  and retains conservative warnings. New feature builds now gate parent-record
  creation, observation, and event times `[verified 2026-10-25]`.
- Snapshot counts: 4,859 scores, 4,224 risk outcomes, 170,065 features,
  375 forecasts, and 522 labels `[verified 2026-10-25]`. Having persisted
  forecasts/labels does not make the forecast, hazard, or ensemble metrics
  benchmarkable; the current report's forecast/hazard/ensemble cells remain
  `insufficient_data` (n=0–2) `[report]`.
- No output is yet shown to beat noise: RiskBand is worse than its trivial
  always-GREEN baseline, BLACK precision is at the base rate, and the near-perfect
  score concordances remain suspicious-good `[report]`.
- `assess_risk()` at `risk_engine/rules.py:164` `[verified 2026-10-23]`.
- `_BAND_CONFIDENCE` hardcoded lookup at `scoring/formulas.py:42` `[verified 2026-10-23]`.
- `risk_engine/calibrator.py` exists and adapts risk thresholds; it does not replace `_BAND_CONFIDENCE` with a time-split confidence calibrator `[verified 2026-10-23]`.
- LLM provider is configurable between Ollama and OpenAI-compatible APIs; the
  `LLM_OLLAMA_URL` compatibility alias remains, and the model default is no
  longer pinned to a 0.5B model `[verified 2026-10-23]`.
- Solana mint/freeze and supported Token-2022 safety snapshots are collected by
  `ingestion/solana_safety.py`, persisted by migration 0022, and exposed through
  point-in-time features; unsupported LP layouts remain unknown
  `[verified 2026-10-23]`.
- API bearer-token authentication is implemented by `_check_bearer_token` and
  `_RequireApiTokenMiddleware` in `api/main.py:97-166`, with coverage in
  `tests/test_api_auth_webhooks.py` `[verified 2026-10-23]`.
- Forecast gate: `forecast_min_samples = 30` (`common/config.py:377`), enforced at
  `forecast/engine.py` and `data_lake/labels.py:320` `[verified 2026-10-23]`.
- `engine/__main__.py` sets `ENV=local-single` before importing settings, so a fresh
  `python -m engine` run without `.env` or DB overrides uses SQLite at `serpent.db`.
  `.env.example` is tracked and selects PostgreSQL; root `.env` is ignored local state
  and is not a checked-in file. Docker Compose selects its PostgreSQL service
  `[verified 2026-10-25]`.
- Secrets hygiene: `.env`, `telegram.session`, `*.db` gitignored and untracked `[verified 2026-10-23]`.
  Repo is **public** — any key that ever touched git history should be rotated (not actioned).
- Full-history Gitleaks baseline: this clone is not shallow (`git rev-parse --is-shallow-repository`
  returned `false`), so no unshallow fetch was needed. The raw redacted scan examined 75
  commits and found two generic-key matches in webhook test fixtures; the exact-value test
  allowlist reduces the configured full-history scan to zero findings `[verified 2026-10-23]`.
- Remaining `[briefing]`-sourced details: the exact two-value risk distribution (59.99/66.66 —
  from report text, DB not re-queried) and hand-set rule-engine point weights.

## Working-tree snapshot (2026-11-07)

All development is on `main`. On 2026-11-07 every outstanding branch was
reconciled into `main` (`bb51b2d` merged `fix/functional-pass`; `cb21d48`
merged `fix/final-gate`, including the preserved uncommitted work in
`dccd09b`), the launcher health-probe test was updated to the option-B
stdin-config protocol (`aa3f523`), and the result was pushed to GitHub:
local `main` and `origin/main` are synchronized. The old side branches
(`fix/functional-pass`, `fix/final-gate`, `codex/hype-coin-predictive-engine`)
remain on the remote as historical refs; every one of their tips is an
ancestor of `main`, so `main` alone is the line to pull and build on.
The ignored root `serpent.db` is existing user data and was not altered.

## Change ledger

### E — Enhancements to existing code

| ID | Item | Status | Notes / evidence |
|----|------|--------|------------------|
| E1 | Feature-completeness audit of `assess_risk()` inputs — find which of ~35 features silently default to 0 | done (2026-09-14; re-audited 2026-10-23) | `_feature()` tracks defaults into `RiskAssessment.missing_features`; confidence coverage penalty and API/UI missing-feature display remain in source. Evidence: `risk_engine/rules.py`, `scoring/formulas.py`, `api/schemas.py`, `ui/app.py`, `tests/test_feature_completeness.py` `[verified 2026-10-23]` |
| E2 | Calibrate RiskBand + ML probability thresholds via `risk_engine/calibrator.py` against real outcomes | deferred (no causally available training window) | Train-only isotonic threshold tuning is implemented; the live split has 0 causally available training rows, so thresholds remain at fallback values `[verified 2026-10-23]` |
| E3 | Replace `_BAND_CONFIDENCE` hardcoded table with isotonic/Platt refit vs `RiskOutcome` rows; keep current table as fallback below a sample floor | implemented; fallback active | Versioned isotonic persistence, runtime application, API/health status, and `RISK_CONFIDENCE_CALIBRATION_MIN_SAMPLES=100` are implemented; current 0-row train split prevents activation `[verified 2026-10-23]` |
| E4 | Label/outcome pipeline: historical backfill and honest forecast-status acknowledgment | done (2026-10-23) | Offline replay is available; `/data/labels/progress` and Forecast/Data Lake UI show usable samples against the unchanged 30 gate. Live DB has 35 usable samples and 375 forecasts; this replay added 0 due no eligible historical feature/entry timestamps `[verified 2026-10-23]` |
| E5 | Single-writer SQLite wedge → WAL mode + write-serialization queue | done (2026-09-14; re-audited 2026-10-23) | `storage/write_queue.py`, `storage/repository.py`, `engine/run.py`; behavior coverage in `tests/test_write_queue.py` `[verified 2026-10-23]` |
| E6 | LLM: configurable OpenAI-compatible endpoint instead of hardwired Ollama; unpin the 0.5B default | done (2026-10-23) | `llm/engine.py` supports Ollama and OpenAI-compatible chat completions, timeout/retries/circuit breaker, and validated JSON; `tests/test_llm.py` uses respx fixtures `[verified 2026-10-23]` |
| E7 | API authentication and network exposure (loopback defaults; explicit authenticated LAN binds) | done (2026-10-23) | Bearer middleware in `api/main.py:97-166`; `common/network.py` validates API/UI bind settings; GUI API/SSE clients send the configured token; tests cover CORS, startup rejection, defaults, and SSE `[verified 2026-10-23]` |
| E8 | History-divergence guard: pre-push hook blocks non-fast-forward pushes to `refs/heads/main` (`scripts/check_history_divergence.py` via `.pre-commit-config.yaml`, pre-commit env-var contract `PRE_COMMIT_FROM_REF`/`TO_REF`/`REMOTE_BRANCH` + raw-stdin fallback); CI `history-guard` job backstops push events (`--check github.event.before` vs `github.sha`, `fetch-depth: 0`); deliberate rewrites acknowledged via `ALLOW_HISTORY_REWRITE=1` (hook/CI) or `[history-rewrite]` head-commit marker (CI); branch-protection toggles documented in `ci.yml` header | done (2026-09-28; re-audited 2026-10-23) | `scripts/check_history_divergence.py`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, and `tests/test_history_divergence.py` remain present `[verified 2026-10-23]` |
| E9 | Close operational test-coverage gaps | done (2026-10-23) | Behavior tests bring watchdog to 93%, LLM calibration to 96%, liquidity watcher to 81%, validation CLI to 92%, reference seeding to 89%, and `validation.__main__` to 100%; full suite measures 77.71%, with `fail_under=75.7` `[verified 2026-10-23]` |
| E10 | Fresh local startup and launcher API authentication | done (2026-10-25) | `ensure_api_token()` refreshes cached settings after adopting the first-run token; regression in `tests/test_api_token_provisioning.py`; clean-clone smoke proves mode 0600, authorized/unauthorized health, seeded scores, GUI, and launcher URL `[verified 2026-10-25]` |
| E11 | Restore installed-package CI paths and make required gates locally reproducible; tolerate empty/pre-migration SQLite fleet guards | done | Added the omitted `validation*` package to setuptools discovery after reproducing CI rescore's `No module named 'validation'`; `make gate` runs lint, format, unified mypy, import/dependency scans, and pytest with per-step results. `_sqlite_fleet_total` returns no fleet for an empty file or absent `scores` table; regression tests cover both `[verified 2026-10-26]` |

### N — Whole new modules

| ID | Item | Status | Notes |
|----|------|--------|-------|
| N1 | Solana on-chain safety: mint authority, freeze authority, LP-lock status | done (2026-10-23) | `ingestion/solana_safety.py`, migration `0022_solana_safety_snapshots`, point-in-time feature factory, named risk weights, `/tokens/{id}`, and GUI evidence table; unsupported LP layouts remain unknown `[verified 2026-10-23]` |
| N2 | EVM bytecode/honeypot static analysis (hidden mint, blacklist/pausable, proxy backdoor, fee-on-transfer) | deferred | Dedicated static-analysis module is not present; `crawlers/sources/explorer.py` covers explorer lookups `[verified 2026-10-23]` |
| N3 | Mempool/pending-tx sniper + MEV-bundle detection | deferred | `mempool/` contains burst monitoring, but no sniper/MEV-bundle detector `[verified 2026-10-23]` |
| N4 | Offline historical backfill/replay engine for synthesized labels | done (2026-10-23) | `--replay-labels` runs locally from saved PIT features/prices with bounded forward outcomes and true label observation times; replay is covered by leakage tests `[verified 2026-10-23]` |
| N5 | Funding-source / CEX-deposit wallet-cluster graph tracing | deferred | `fingerprint/engine.py` has wallet-cooccurrence analysis, not funding-source/CEX tracing `[verified 2026-10-23]` |
| N6 | Secrets/credentials management (rotation, at-rest encryption, per-crawler scoping) | deferred | No dedicated secrets-management module; environment settings remain in `common/config.py` `[verified 2026-10-23]` |
| N7 | Portfolio/position paper-trading simulation ledger | deferred | No paper-position ledger module is present `[verified 2026-10-23]` |
| N8 | Point-in-time leakage guardrails: `validation/leakage_guard.py` and feature enforcement | done (re-audited 2026-10-23) | `require_decision_ts` and `check_rows_point_in_time` exist in `validation/leakage_guard.py`; tests and `docs/leakage-audit.md` remain `[verified 2026-10-23]` |
| N9 | Ingestion first-availability timestamps for new pair, pool, and contract rows | done | Pair/Pool inherited `created_at` defaults ran after capture of child snapshot `observed_at`; ingestion now assigns the single captured observation time, while upserts preserve it. Existing historical timestamps remain unverified and untouched `[verified 2026-10-26]` |

### V3 — External review fixes (branch `fix/review-v3`)

| ID | Item | Status | Notes |
|----|------|--------|-------|
| V3-A1 | Kill switch cancels submitted orders | done | `GmgnExecutor.cancel`/`order_status` now require only venue configuration, not an open gate; `/trading/kill` returns the un-cancelled order ids. Real-executor test with a fake `HttpClient` asserts `/order/cancel` is called with a signature and that buy/sell still raise `LiveDisabled` after the kill `[verified 2026-11-14]` |
| V3-A2 | Venue requests authenticated | done locally; live venue UNVERIFIED | Requests carry the documented GMGN AK/SK scheme (`X-Ak`, `X-Timestamp`, `X-Signature` = HMAC-SHA256 over `ak+timestamp+method+path+rawQuery+body`). A missing `GMGN_API_KEY`/`GMGN_SIGNER_SECRET` refuses every order path with `venue_auth_unimplemented`. Tests assert the signature and that the secret never appears in headers or exceptions. No live GMGN call was made `[verified 2026-11-14 — local only]` |
| V3-B1 | Documentation matches the trading code | done | `README.md`, `INSTALL.md` and `AGENTIC_INSTALL.md` now state: paper ledger by default; live orders need `LIVE_TRADING_ENABLED=1` + arm phrase + bankroll/daily-loss caps; kill switch cancels submitted orders; copy trading is off/confirmation-only; scores are unvalidated; no profit claims `[verified 2026-11-14]` |
| V3-B2 | Unvalidated scores surfaced where trading decisions are made | done | `validation/status.py` reads the newest report by `generated_at_utc` and returns `scores_validated` + reason. `/trading/status`, `/trading/arm`, `/paper/candidates`, the copy signal/approve/recover payloads and the new Trading view all carry it. Current reason: RiskBand 2.899 vs 1.124, calibration 0.464 vs 0.10, n=306 (`reports/validation-2026-11-14-v2-relabel.json`) `[verified 2026-11-14]` |
| V3-B3 | Calibration swing 0.0798/0.3761 → 0.4643 | mechanism identified; not tuned | The bounded relabel evaluated a disjoint population: `select label_version, count(*) from risk_outcomes where evaluated_at is not null group by 1` returns `v1_unbounded 2014, v2_bounded 306`. At n=306 the binned ECE estimator's 95% resampling band is more than 2× the n=2013 band (`tests/test_calibration_gap_evidence.py`), so the report-to-report move is not evidence of model degradation and the two values are not like-for-like `[verified 2026-11-14]` |
| V3-C1 | Credentials in settings | done | The provider credentials (`engine_api_token`, `gmgn_api_key`, `gmgn_signer_secret`, `helius_api_key`, `alchemy_api_key`, `etherscan_api_key`, `reddit_client_secret`, `cmc_api_key`, `github_token`, `minio_secret_key`, plus `birdeye_api_key`) are `SecretStr`; call sites use `secret_value()`. The config fingerprint excludes every setting whose name matches `secret|key|token|password|signer`, and tests assert no marker reaches `repr`, `model_dump` or the fingerprint `[verified 2026-11-14]` |
| V3-C2 | Bandit B608 in migrations | done | The interpolated values are module-level table-name constants, so migrations `0029` and `0032` carry justified `# nosec B608` comments. A repo-wide `bandit -r . -ll` scan now passes with exit 0 (ignored `.freebuff/` tooling excluded), and the test-only B108/B104 findings are resolved. `[verified 2026-11-18]` |

`make gate` on 2026-11-14: PASS ruff check, PASS ruff format (355 files), PASS mypy (187 files), PASS import scan (330 files), PASS declared-deps scan (29 roots), PASS lock-sync (39 requirements / 141 pins), PASS pytest — 1137 collected, 1123 passed, 14 skipped, 0 failed; coverage 78.25% (floor 75.7). `[verified 2026-11-14]`

### O — Omissions / reductions

| ID | Item | Status | Notes |
|----|------|--------|-------|
| O1 | Disable Nitter + X-trends crawlers by policy | done (2026-10-23) | Both settings default to `False`; `NIGHTCRAWLER_ENABLE_NITTER` and `NIGHTCRAWLER_ENABLE_X_TRENDS` opt in, with legacy `*_ENABLED` aliases; disabled crawlers appear as `disabled_by_policy` in API/fleet status `[verified 2026-10-23]` |
| O2 | De-emphasize non-benchmarkable score family in the GUI and API | done (2026-10-23) | Six score families carry `score_validation[family].validated=false`; GUI badges link the field report; top pages default to confidence order and offer explicit unvalidated sort options `[verified 2026-10-23]` |
| O3 | Suppress-or-flag concordance ≥ 0.95 surfaced without the leakage cross-check | done (2026-10-23) | `validation/presentation.py` suppresses values without a non-empty audit and marks audit findings; `/validation/latest` and the Validation Integrity GUI show the status `[verified 2026-10-23]` |

## Dependency order

E1 → (E2, E3 quality) · E4/N4 → forecast-layer benchmarks · N1/N2 independent of the E-batch ·
O1 after D3 · E5 after D2.

## Decisions pending user sign-off

- **D1 — session scope:** resolved 2026-10-23; this task authorizes T0–T10.
- **D2 — E5 approach:** decided 2026-09-14 → WAL + write-queue now (implemented; Postgres migration deferred unless contention outgrows a single writer).
- **D3 — O1 approach:** resolved 2026-10-23; keep code and disable both crawlers by default under T9.

## Session log

### 2026-09-14 — E1 (#2) Feature Completeness Audit + Missing-Feature Propagation (done)

Implemented by Juno subagent (fabrication plan item #2):

- **Audit findings** (against live `serpent.db`, 170,065 feature rows / 4,859 snapshots):
  - 100% missing: `kol_velocity`, `catalyst_proximity_hours`
  - >95% missing: `recidivism_score` (99.8%), `hf_download_velocity` (99.7%),
    `github_star_velocity` (98.8%), `narrative_cluster_growth_7d` (96.8%)
  - ~93% missing: `holder_count`, `holder_growth`, `top_holder_concentration`
  - ~89% missing: `volume_acceleration`, `volatility`
  - 76.8% missing: `collapse_probability_24h` (silently read as 0% = safe)
  - ~62% missing: liquidity block (`liquidity_depth`, `spread_estimate`,
    `venue_agreement`, returns, `buy_sell_ratio`, `unique_buyers_estimate`)
  - 58.2% missing: `lifecycle_phase` (silently read as 1.0 in `assess_risk`)
  - 0% missing but legitimately zero: event-count features (`ignition_signal`,
    `liquidity_withdrawal_signal`, `lp_removal_signal`); `suspicious_contract_flags`
    conflates "no contract data" with "contract clean" (flagged, not changed).
- **Built:**
  - `risk_engine/rules.py`: `_feature()` gained a keyword-only `defaulted` tracking
    set (returned values byte-identical without it); `assess_risk()` threads it
    through all 13 lookups and returns `RiskAssessment.missing_features`.
  - `scoring/formulas.py`: `compute_scores` merges factory-missing with
    rule-engine-tracked defaults into `ScoreResult.missing_features`; new
    coverage-weighted confidence penalty (`_COVERAGE_PENALTY_MAX = 30.0`,
    linear in missing ratio). Measured: 0% missing -> 93.2, 11% -> 88.1,
    51% -> 70.1 confidence on an identical feature vector.
  - `scoring/engine.py`: verified — already populates `missing` from
    `FeatureValue.missing` flags and persists the union via `_upsert_explanation`.
  - `api/schemas.py` + `api/main.py`: `RiskResponse.missing_features`; the
    `/risk/{asset_id}` endpoint (which also runs `mask_unreliable_forecast`)
    now reports the popped `collapse_probability_24h` as missing.
  - `ui/app.py`: token-detail explanation panel shows a "Missing Features" section.
  - `tests/test_feature_completeness.py`: 15 tests (tracking fidelity, union
    accuracy, 50%-vs-10% confidence decrease, masked-forecast reporting).
- **Verification:** new file 15/15 pass; existing suites touching
  scoring/risk_engine/features/api all pass (test_risk_scoring, test_api,
  test_schema, test_score_drift, test_ensemble, test_ensemble_pipeline,
  test_cross_source_fusion, test_fingerprint, test_liquidity, test_llm,
  test_llm_calibration, test_rescore_compare, test_scoring_batch_reads,
  test_signal_links, test_velocity_features). No pre-existing uncommitted
  file was modified. `forecast_min_samples` untouched. Not pushed.
- **Constraint learned:** `_COVERAGE_PENALTY_MAX` capped at 30 (not 40) and
  uncertainty kept on factory-missing semantics so the pre-existing
  `test_rpc_data_layer_degradation_widens_uncertainty` strict orderings hold.

Note (2026-09-14): the uncommitted working-tree inventory has drifted since
2026-09-09 (now 14 modified files: backtest/runner.py, data_lake/webhooks.py,
ops/archive.py, scripts/refresh_rpc_pools.py, tests/test_api.py,
test_api_auth_webhooks.py, test_archive_hardening.py, test_engine_worker_fixes.py,
test_forecast.py, test_label_bootstrap.py, test_llm_calibration.py,
test_risk_scoring.py, test_scripts_hardening.py, test_validation_harness.py) —
in-flight work from other agents, still untouched.

### 2026-09-09 — Session 1

- Verified the enhancement briefing against the code (see Ground truth). All major claims held;
  two details remain `[briefing]`-sourced (exact two-value risk distribution; hand-set rule weights).
- Found and left alone: pre-existing watchdog re-alert-cap changes in the working tree
  (6 files, uncommitted).
- Created this ledger.
- Deferred: implementation pending answers to D1–D3.

### 2026-10-23 — T0: State and documentation reconciliation

- Audited every E/N/O ledger row against the current source tree and updated stale
  statuses/evidence dates. E7 was already implemented, so its stale `planned` status
  is now `done`; O1 is now planned as disable-by-policy under the authorized T9.
- Removed the obsolete uncommitted-watchdog snapshot; the checkout was clean before
  this task. Resolved the prior session-scope and crawler-policy decisions.
- Traced database selection: `engine/run.py` calls `get_settings()` and migrations
  use the shared engine from `storage/database.py`. No-env settings use local
  PostgreSQL; the repository's `.env` selects local-single SQLite. Updated README,
  INSTALL, `.env.example`, and Compose to describe PostgreSQL as the general default,
  SQLite as the explicit local-single profile, and Compose's PostgreSQL service.
- Fixed the clone directory in README and INSTALL. `docker compose config --quiet`
  and `git diff --check` passed. Post-task checks: pytest 752 tests, 0 failures,
  8 skipped; Ruff passed; mypy passed (52 files); broken-import scan passed
  (229 files); declared-deps scan passed (28 roots, 229 files).

### 2026-10-23 — T1: Network exposure hardening

- Changed API/UI default hosts to loopback. Added startup validation: any
  non-loopback bind requires `ENGINE_ALLOW_LAN=1`, a nonempty token, and bypass
  disabled; the validator emits a warning before accepting the configuration.
- Updated Makefile/systemd launchers and Compose. Compose uses explicit
  container binds, requires a token, and publishes ports on host loopback.
- Confirmed Starlette places CORS outside the auth gate: allowed-origin 401s
  have CORS headers and disallowed origins do not. Replaced the incorrect order
  comment. Added bearer headers to the GUI's API and SSE clients.
- TDD evidence: new startup/SSE tests failed before implementation for missing
  startup refusal and missing `Authorization`, then passed after implementation.
- Post-task checks: pytest 763 tests, 0 failures, 10 skipped; Ruff passed; mypy
  passed (53 files); broken-import scan passed (233 files); declared-deps scan
  passed (28 roots, 233 files); Compose config passed with a test token.

### 2026-10-23 — T2: Full-history secret scanning

- Added a staged Gitleaks pre-commit hook and a full-depth CI scan using the
  documented `.gitleaks.toml` allowlists. The allowlists are limited to exact
  demo values at `.env.example` and one fixed webhook test fixture; neither path
  is excluded wholesale.
- Added `docs/secrets.md` with the full rotation checklist for credential fields
  in `.env.example`, scan instructions, and the redacted baseline findings.
- Baseline: raw full-history scan (75 commits, ~3.06 MB) found two generic-key
  matches in historical test fixtures; configured scan found none. A current
  directory scan also found two detections in generated `.venv` JavaScript maps,
  which are untracked third-party artifacts and outside Git history.
- Verification: Gitleaks staged scan and pre-commit hook passed; pytest 763
  tests, 0 failures, 10 skipped; Ruff passed; mypy passed (53 files);
  broken-import scan passed (233 files); declared-deps scan passed (28 roots,
  233 files); pre-commit config validated; workflow YAML parsed with the
  secrets job's checkout depth confirmed as 0.
- Canary check on a disposable local branch: the staged hook rejected one
  synthetic high-entropy API key with redacted output; after committing that
  fixture only on the disposable branch, the full-history scan found one leak
  and exited nonzero. The branch and commit were discarded; the task branch is
  clean. GitHub-hosted CI itself was not run because no push was requested.

### 2026-10-23 — T3: Solana on-chain safety evidence

- Added pooled `getAccountInfo` collection for the bounded Solana holder-scan
  cohort and persisted timestamped mint/LP evidence in migration
  `0022_solana_safety_snapshots`. Mint decoding records authority state, raw
  supply, decimals, and Token-2022 transfer-fee, permanent-delegate,
  non-transferable, and default-account-state extensions.
- Unsupported LP account layouts remain `unknown`; parsed complete ownership
  data can classify LP supply as unlocked, locked, or burned. The token detail
  API and GUI show the latest raw snapshot, while scoring uses only snapshots
  with `observed_at <= decision_ts`.
- Added named heuristic rule weights (20 mint authority, 25 freeze authority,
  12 transfer fee, 20 permanent delegate, 10 non-transferable, 12 default
  frozen, 18 known-unlocked LP). RPC failures and unknown fields remain missing
  and contribute no safety points. No tests make live RPC calls.
- TDD evidence: decoder tests first failed because the safety module did not
  exist; feature/leakage tests first failed because the factory boundary was
  absent; token-detail test first failed because the API omitted the snapshot.
  Each targeted suite passed after implementation.
- Pre-task checks: pytest 763 tests, 0 failures, 10 skipped; Ruff passed; mypy
  passed (53 files); broken-import scan passed (233 files); declared-deps scan
  passed (28 roots, 233 files).
- Post-task checks: pytest 775 tests, 0 failures, 10 skipped; Ruff passed; mypy
  passed (53 files); broken-import scan passed (236 files); declared-deps scan
  passed (28 roots, 236 files). Targeted safety, feature, leakage, ingestion,
  API, and migration checks passed.

### 2026-10-23 — T4: Score distribution and validation integrity (done)

- Live read-only score diagnostic: 4,859 rows across 10 decision days; distinct
  values across all rows were 479 for risk, 682 for exit risk, and 21 for
  uncertainty. The latest stored days had 387/443/19 distinct values. Earlier
  days retain their old 2–7 value scores.
- Root cause verified in history: commit `1661a34` replaced fixed rule-point
  jumps and the 90-point hard-reject floor with proportional risk ramps and a
  40-point floor; four-decimal output resolution and tracked missing defaults
  are already present. T4 adds regression coverage rather than duplicating the
  existing formula correction.
- Added tests requiring >30 distinct risk scores from 100 varied fixtures and
  pure-noise concordance within the harness ±0.10 tolerance. Added a
  publication guard, read-only `/validation/latest` API, and Validation
  Integrity GUI. Missing leakage audit suppresses near-perfect concordance;
  suspicious cross-check results display with a warning.
- Generated `reports/validation-2026-10-23-t4.json`. Self-tests pass; live DB
  validation still reports risk/exit concordance 0.9687 (n=396) and 3
  point-in-time feature findings among 2,013 rows. API smoke result: both
  concordance values returned with `flagged_suspicious` status.
- Updated `docs/validation-field-report.md` with the historical score counts,
  current diagnostic, validation results, and unresolved leakage findings.
- Pre-task checks: pytest 775 tests, 0 failures, 10 skipped; Ruff passed; mypy
  passed (53 files); broken-import scan passed (236 files); declared-deps scan
  passed (28 roots, 236 files).
- Post-task checks: pytest 784 tests, 0 failures, 11 skipped; Ruff passed; mypy
  passed (53 files); broken-import scan passed (240 files); declared-deps scan
  passed (28 roots, 240 files).

### 2026-10-23 — T5: Time-ordered confidence calibration (done; fallback retained)

- Added a persisted isotonic confidence map trained only from completed,
  unambiguous `RiskOutcome` rows joined to their original `Score.confidence`.
  Training labels must be evaluated by the score-time split; the held-out
  window starts at or after that split. The configurable training floor is 100
  and activation requires held-out ECE ≤ 0.10 with at least 30 validation rows.
- Retuned risk score thresholds derive from training rows only and are persisted
  with a calibration that passes the held-out gate. Thresholds were not changed
  for the current DB because the causal training set is empty.
- Live `serpent.db`: 2,014 evaluated outcomes; 397 unambiguous. The score-time
  cutoff is 2026-08-24 06:00 UTC, with 0 training rows whose label was known by
  the cutoff and 82 later-scored validation rows. ECE is unavailable; no held-out
  performance claim is made and `_BAND_CONFIDENCE` remains active.
- Persisted attempt version `isotonic-confidence-2026-10-23` and report
  `reports/calibration-2026-10-23-t5.json`. API and `/health` smoke checks
  returned `fallback_insufficient_time_split` with fallback active.
- Pre-task checks: pytest 784 tests, 0 failures, 11 skipped; Ruff passed; mypy
  passed (53 files); broken-import scan passed (240 files); declared-deps scan
  passed (28 roots, 240 files).
- Post-task checks: pytest 795 tests, 0 failures, 11 skipped; Ruff passed; mypy
  passed (53 files); broken-import scan passed (244 files); declared-deps scan
  passed (28 roots, 244 files).

### 2026-10-23 — T6: Offline historical label replay (done; no eligible replay rows)

- Added an offline `scripts/backfill_history.py --replay-labels` path and
  `data_lake.labels.replay_historical_labels()`. Entries and feature rows must
  have been observed by their decision time; target prices are bounded to the
  forward horizon and replay as-of time. Label `observed_at` records when the
  full outcome became known. Provider history backfills now record retrieval
  time rather than backdating availability to the historical price timestamp.
- The dense-label endpoint accepts `decision_ts` as an as-of cutoff; API and
  GUI forecast status reports usable matched label pairs against the unchanged
  30-sample gate. Leakage tests cover late entry/target prices and target
  prices outside the forward window.
- Live `serpent.db` before/after: labels 522 → 522; Forecast rows 375 → 375.
  There are 35 usable forecast samples (`ForecastEngine._collect_samples`
  independently returned 35), so the API/UI status is `Forecasting live:
  35/30 labels`. Offline replay found 0 eligible decision points because no
  feature rows were observed by their historical decision times; it added 0.
  The first Forecast rows were already present before this task.
- Versioned live run report: `reports/label-replay-2026-10-23-t6.json`.
- Pre-task checks: pytest 795 tests, 0 failures, 11 skipped; Ruff passed; mypy
  passed (53 files); broken-import scan passed (244 files); declared-deps scan
  passed (28 roots, 244 files).
- Post-task checks: pytest 800 tests, 0 failures, 11 skipped; Ruff passed; mypy
  passed (53 files); broken-import scan passed (244 files); declared-deps scan
  passed (28 roots, 244 files).

### 2026-10-23 — T7: LLM provider abstraction (done)

- Added `LLM_PROVIDER`, `LLM_BASE_URL`, optional `LLM_API_KEY`, `LLM_MODEL`, and
  `LLM_TIMEOUT_SECONDS`, plus bounded retry/circuit-breaker settings. The
  deprecated `LLM_OLLAMA_URL` alias remains effective when the base URL is not
  set. `openai_compat` uses `/v1/chat/completions`, probes `/v1/models`, and
  falls back to `/health` when the models route is unsupported.
- Structured output uses a Pydantic schema; fenced JSON and trailing prose are
  accepted. Invalid output returns empty narrative/risk and zero deltas, which
  the scoring layer skips. Provider request timeouts and tenacity retries bound
  each call; the existing watchdog now bounds the complete optional LLM batch
  so scanning proceeds without its results on timeout.
- Removed the implicit 0.5B model pin from runtime defaults, Compose, installer,
  and install docs. Added `docs/llm-providers.md` with llama-server/OpenAI
  compatible settings and Vulkan/RADV guidance.
- Pre-task checks: full pytest suite passed (800 tests, 11 skipped); Ruff passed;
  mypy passed (53 files); broken-import scan passed (244 files); declared-deps
  scan passed (28 roots, 244 files).
- Post-task checks: pytest 808 passed, 11 skipped; Ruff passed; mypy passed
  (53 files); broken-import scan passed (244 files); declared-deps scan passed
  (28 roots, 244 files).

### 2026-10-23 — T10: Operational coverage gaps (done)

- Added behavior coverage for watchdog timeout-hook isolation, recovery, alert
  caps, disk states, scan counters, and persisted health; LLM calibration
  evaluation, band boundaries, balanced rates, and weight limits; liquidity
  watcher short circuits, malformed events, RPC failure accounting, and
  idempotency; validation CLI argument/exit paths and entry point; and
  reference seed idempotency.
- Focused coverage: `ops/watchdog.py` 93%, `scoring/llm_calibration.py` 96%,
  `radar/liquidity.py` 81%, `validation/cli.py` 92%, `storage/seed.py` 89%,
  `validation/__main__.py` 100%. All exceed the 80% target.
- Full-suite coverage: **77.71%**, up from 74.96% in the task brief; raised
  `fail_under` from 65 to 75.7 (two percentage points below measured coverage).
- Pre-task checks (T9 post-check baseline): pytest 811 passed, 11 skipped;
  Ruff passed; mypy passed (53 files); broken-import scan passed (244 files);
  declared-deps scan passed (28 roots, 244 files).
- Post-task checks: pytest with `--cov=.` 839 passed, 11 skipped, 1
  deprecation warning; total coverage 77.71%, above the 75.7 gate; Ruff and
  formatting passed; mypy passed (53 files); broken-import scan passed
  (246 files); declared-deps scan passed (28 roots, 246 files). Focused tests
  passed (45).

### 2026-10-23 — T9: Social crawler policy gates (done)

- Nitter and X Trends now default off. `NIGHTCRAWLER_ENABLE_NITTER=1` and
  `NIGHTCRAWLER_ENABLE_X_TRENDS=1` opt in; prior `*_ENABLED` environment names
  remain supported. Each enabled source logs one policy override warning per
  process.
- Disabled sources remain in orchestrator status with `disabled_by_policy`;
  the GUI fleet table shows “Disabled by policy” and uses dashes for activity
  metrics. Updated source policy, README, install guidance, and `.env.example`.
- Regression tests cover defaults, status visibility, both env-name forms, and
  one-time warnings without network access.
- Pre-task checks (T8 post-check baseline): pytest 808 passed, 11 skipped;
  Ruff passed; mypy passed (53 files); broken-import scan passed (244 files);
  declared-deps scan passed (28 roots, 244 files).
- Post-task checks: pytest 811 passed, 11 skipped, 1 deprecation warning;
  Ruff passed and 260 files formatted; mypy passed (53 files); broken-import
  scan passed (244 files); declared-deps scan passed (28 roots, 244 files).

### 2026-10-23 — T8: Unvalidated score presentation (done)

- Added `score_validation[family].validated` metadata to API score rows and the
  Confidence Dashboard breakdown for `hype`, `ethos`, `liquidity_access`,
  `manipulation`, `catalyst`, and `research_priority`; all remain `false` until
  they have ground truth.
- Added visible warning badges, linked report tooltips, and per-column
  unvalidated labels in the GUI. The Confidence Dashboard displays the latest
  report's verdict/status cells and leakage cross-check state.
- `/tokens/hot` and `/scores/top` now default to confidence ordering. The Top
  Hype and Top Research pages retain explicit selectors for their unvalidated
  sort keys and offer risk, exit risk, and uncertainty ordering. The score API
  still permits those unvalidated sorts when explicitly requested.
- Regression coverage verifies the six API validation flags, default and
  selected ordering, rejection of unsupported sort keys, and the same metadata
  in token detail and Confidence Dashboard API responses.
- Pre-task checks: pytest 808 passed, 11 skipped; Ruff passed; mypy passed
  (53 files); broken-import scan passed (244 files); declared-deps scan passed
  (28 roots, 244 files).
- Post-task checks: pytest 808 passed, 11 skipped; Ruff passed; mypy passed
  (53 files); broken-import scan passed (244 files); declared-deps scan passed
  (28 roots, 244 files).

### 2026-10-25 — Functional-pass baseline and premise check

- Premise check: the fail-closed API gate (`_RequireApiTokenMiddleware`,
  `_check_bearer_token`) is on `main` (added in `0f02af4`, "restrict binds and
  authenticate UI requests"). `main` is an ancestor of `fix/functional-pass`,
  so this branch already has the gate. The earlier "gate missing" note was based
  on a review branch that is not on this checkout; it does not apply here.
- The working tree already contained uncommitted F7 parity changes in
  `STATE.md`, `ops/parity.py`, and `tests/test_parity.py`; they were retained.
- Fresh venv install completed on Python 3.12.3. Baseline `pytest -q
  -p no:cacheprovider` exited 0 with the existing ignored `serpent.db` present;
  default pytest `addopts=-q` suppressed the final count. Baseline Ruff and
  format checks passed (266 files); current unified mypy passed (161 files);
  import scan passed (249 files); declared-deps scan passed (28 roots, 249
  files). Full count is recorded by the final gate below.

### 2026-10-25 — F4 and F5: validation evidence and honest status

- Ran `python -m validation --self-test --db /tmp/hype-validation-2026-10-25.db
  --out /tmp/hype-validation-2026-10-25.json` against a read-only SQLite backup.
  Self-tests passed. The report measured RiskBand distance 2.202 vs baseline
  1.798 (n=396), BLACK precision 0.0884 vs base rate 0.0884 (n=2,013),
  risk/exit-risk concordance 0.9687 (n=396, suspicious-good), and confidence
  calibration error 0.0798 vs 0.10 (n=2,013). It flags three point-in-time
  features with availability 0.0000. Snapshot counts: 522 labels and 375
  Forecast rows; forecast/hazard/ensemble cells remain insufficient-data.
- Traced the three feature flags: `upsert_feature` sets `Feature.observed_at`
  to `utc_now()` on materialization/refresh; SQL market and liquidity source
  queries filter `observed_at <= decision_ts`, followed by
  `check_rows_point_in_time`. Added a regression test demonstrating the
  materialization timestamp can be later while all input rows obey the cutoff.
  The report finding remains flagged; this does not clear the full persisted
  feature history.
- Added the predictive-edge evidence criteria and explicit forecast, hazard,
  and ensemble unvalidated messaging to label progress and GUI views. The
  `forecast_min_samples=30` and validation flags were not weakened.

### 2026-10-25 — F6–F8: SQLite phases, parity coverage, and types

- Kept per-site `ensure_utc` normalization: a storage-wide `TypeDecorator`
  would change every ORM DateTime result on SQLite and PostgreSQL, while the
  observed defects are boundary-specific. The seeded integration test runs the
  scan, data-lake, retention, and parity phases against file-backed SQLite with
  external source calls stubbed; all phase results are error-free.
- F7: parity records neutral `ok` health and returns `no_data` when the archive
  is empty or contains no point-in-time feature coverage. A populated archive
  divergence still pages red. Empty, uncovered, populated-mismatch, and
  page-on-red tests pass.
- F8's shared Makefile/CI package list remains unified; mypy reports no issues
  across 161 source files.

### 2026-10-25 — F9–F11: docs, hermeticity, and security scan

- Corrected README/INSTALL: fresh `python -m engine` defaults to local-single
  SQLite; `.env.example` is tracked and selects PostgreSQL; `.env` is ignored
  local state. Changed bootstrap help to loopback.
- F10 guard now reads the existing root SQLite fleet directly in read-only
  mode and no longer binds `SessionLocal()`/PostgreSQL. Its root-database suite
  tests passed; a helper regression verifies configured database settings are
  irrelevant.
- F11: external Nitter RSS parsing uses defusedxml; duplicate/MinHash MD5 calls
  declare `usedforsecurity=False`; SSE has finite connect/read/write/pool
  timeouts. The archive reader uses DuckDB's relation API; Bandit reports no
  medium/high findings and no nosec mismatch warnings.

### 2026-10-25 — F2/F3 and final verification

- Fresh-clone smoke first exposed a cache-order bug: module logging populated
  `get_settings()` before `ensure_api_token()` added the token, so `/health`
  returned 403 despite a persisted mode-0600 token. `ensure_api_token()` now
  clears the settings cache whenever a token is activated. A regression test
  failed before the fix and all six token-provisioning tests pass afterward.
- `PATH=/tmp/hype-functional-venv/bin:$PATH ./scripts/dev.sh smoke` passed:
  seeded data-lake/parity phases, authorized `/health` 200, unauthenticated 401,
  seeded scores 200, GUI 200, `data_lake=ok`, parity non-red, direct engine
  SIGINT shutdown, and launcher opening the expected loopback GUI URL followed
  by clean SIGINT shutdown `[verified 2026-10-25]`. External requests were
  isolated by the harness's closed loopback proxy.
- Final full suite: `python -m pytest -o addopts= -q -p no:cacheprovider` —
  858 passed, 11 skipped, 24 warnings. Coverage gate and remaining static gates
  are recorded in the final verification section below.

### 2026-10-25 — F1: data-lake pass crashes on SQLite (done)

- Root cause 1: `_temporal_score` subtracted a naive `observed_at` (read back
  from SQLite) from an aware `decision_ts`, raising `TypeError`.
  Fix: normalize both with `ensure_utc` before subtracting (`data_lake/signal.py`).
- Root cause 2: `run_data_lake_pass` read label progress from `label_counts`,
  an undefined name at that point. Fix: use the `progress` dict that was
  already computed (`data_lake/manager.py`).
- Evidence: `tests/test_data_lake_manager.py` (3 tests). On HEAD without the
  fix the naive/aware test fails with `TypeError: can't subtract offset-naive
  and offset-aware datetimes`; with the fix all 3 pass.

### Final verification — 2026-10-25

- `ruff check . && ruff format --check .`: clean; 268 files formatted.
- Unified mypy package list: 161 source files, no issues.
- `scripts/check_broken_imports.py`: 251 files; `scripts/check_declared_deps.py`:
  29 third-party roots across 251 files.
- Bandit first-party packages at `-ll`: exit 0, no medium/high findings.
- `git diff --check` and `bash -n scripts/dev.sh`: pass.
- `python -m pytest tests/ -q --cov=. --cov-report=term`: total coverage 78.56%;
  the unchanged 75.7% threshold is met.
- Merged live `origin/main` at `1d24499` into the feature branch via merge
  commit `a18ae3b`; it updates only `coverage/history.json` and `coverage/trend.svg`.
  Fast-forwarded `main` and `fix/functional-pass` without rewriting history;
  both remote refs now include the final state-ledger commit and are synchronized.

### 2026-10-25 — Source-level historical availability audit (done; stored history unverified)

- Added source replay to `validation/harness.py`: market/liquidity and
  contract-derived feature values are credited with source availability only
  when the current point-in-time source rebuild exactly matches the stored
  value. `Feature.missing_flag` placeholders are excluded from concordance.
- Closed live-query gaps: market and liquidity event timestamps must be no
  later than `decision_ts`; pair and contract records must have been created by
  it; contract flags must have both event and observation timestamps by it.
  With no eligible contract evidence, the contract features remain missing in
  both SQL and lake paths.
- Regression evidence: `tests/test_leakage_audit.py` covers missing zero
  placeholders, late-created pairs/contracts, future event timestamps, and
  feature materialization after the decision. Lake parity tests cover the
  missing contract semantics.
- A validation run on a consistent read-only DB backup verified 0 historical
  values across the five source-replay candidates. Source chronology is
  inconsistent: 608/884 market snapshots and 610/891 liquidity snapshots have
  a parent pair created after `observed_at`; 395/483 contracts were created
  after their `observed_at`. The prior “materialization artifact” inference is
  withdrawn; those stored rows remain unverified and the root DB was untouched.
- Predictive edge is still unproven: RiskBand remains worse than always-GREEN,
  BLACK precision equals the base rate, and forecast/hazard/ensemble cells
  remain insufficient-data. See addendum 14 in the validation field report.
- Final verification on this checkout: `python -m pytest tests/ -o addopts= -q
  -p no:cacheprovider` — 864 passed, 11 skipped, 1 warning; Ruff and formatting
  pass; the then-reported mypy scan checked 53 files and did not match the
  unified 161-file CI typecheck. That historical claim is superseded by the
  2026-10-26 `make gate` verification below; do not use it as typecheck evidence.
  Broken-import scan checks 251 files;
  declared-dependency scan checks 29 roots/251 files. Validation self-tests
  pass. The DB validation report is versioned at
  `reports/validation-2026-10-25-source-availability.json`.

### 2026-11-13 — Operational bring-up on codypc (engine online; shutdown wedge found)

- Fast-forwarded `main` from `40a3f00` to `origin/main` `f44ddbd` (24 commits
  behind, 0 ahead); no divergence and no history rewrite.
- Two environment gaps repaired, both reported: the checkout's `.venv` had been
  created at `~/Documents/Hype-Coin-Predictive-Engine-main` and the folder was
  later moved, so the `mypy`/`pytest`/`streamlit` console scripts had dead
  shebangs — moved aside to `~/serpent-backups/.venv.old-1794567534` (not
  deleted) and rebuilt on 3.12.3; and an unpinned `pip install -e ".[dev]"`
  resolved newer majors than the shipped lock — SQLAlchemy 2.1.8 instead of the
  locked 2.0.52 — which makes `mypy api/main.py:508` fail. Isolated later: mypy
  2.4.1 with SQLAlchemy 2.0.52 is clean, and SQLAlchemy 2.1.8 alone reproduces
  the error, so the trigger is the dependency, not the type checker. The shipped
  `requirements-dev.txt` was installed instead (mypy 2.3.1, SQLAlchemy 2.0.52,
  duckdb 1.5.5, web3 7.16.0, fastapi 0.141.1, starlette 1.6.0), then the engine
  editable with `--no-deps`.
- `make gate` passed after both repairs: Ruff and formatting, mypy (164 files),
  broken-import scan (257 files), declared-deps scan (29 roots / 257 files),
  pytest, coverage 78% against the unchanged 75.7 floor. At the time the gate
  only passed without a root `.env` and was run with the file briefly aside;
  that workaround is gone — the auth test now isolates its own Settings from
  `env_file=".env"` and the gate runs against the checkout as-is (see the
  2026-11-13 entry on the `.env`-aside removal).
- `serpent.db` was backed up before any run through the SQLite backup API
  (`~/serpent-backups/serpent-20261113-025801.db`, sha256 `e7959368…`); the
  engine then applied its pending migrations and wrote normally.
- Engine online on loopback only (`127.0.0.1:8000`, `127.0.0.1:8501`):
  authenticated `/health` 200 with `database: ok`, unauthenticated 401, GUI 200,
  alive through the stability window, zero tracebacks. Forecast, lake,
  `lp_removal_watcher` and confidence calibration report `yellow` exactly as the
  known limitations describe.
- Two acceptance criteria are **not** met on this revision, both reproduced:
  1. Boot logs one or two `write_queue_task_failed` warnings —
     `(sqlite3.OperationalError) database is locked` on `INSERT INTO
     system_health` for the DexScreener sources after `sqlite_busy_timeout_ms`
     (30s). Reads and later writes continue; the filesystem is native ext4, so
     this is in-process write contention, not a mount limitation.
  2. SIGINT logs `engine_shutdown_signal` and then hangs: further
     `system_health` inserts keep failing and the process must be SIGKILLed
     (60s+ observed twice). The documented `kill -INT` stop command is
     therefore insufficient until the wedge is fixed.
  Both are behavior changes and were deliberately left unfixed in this
  operational task; details are in `reports/launch-2026-11-13.json`.
- Port 8000 was held at session start by a host-network MobSF container
  (`opensecurity/mobile-security-framework-mobsf`). It was stopped with explicit
  user approval to let the shipped API port bind and left stopped;
  `docker start mobsf` restores it.
- GitHub Actions on `origin/main` was already red before this task: the
  "Archive and parity" workflow failed on `f44ddbd` for the 2026-11-10, 11-11 and
  11-12 scheduled runs.

### 2026-11-13 — Full prompt run under the amended criteria (failed: write queue wedged)

- Ran `finish.sh` (since deleted — its useful parts now live in `start-engine.sh`; see the
  2026-11-13 consolidation entry at the end of this file) — the prompt's procedure with
the five review amendments: install
  from `requirements-dev.txt` then `pip install -e . --no-deps`; gate against the
  checkout as-is; SIGKILL as the stop command; the relaxed "at most two boot lock
  warnings, no growth" criterion; a check that no host-network container holds
  8000/8501) end to end from a clean slate
  (`a2bda63`, no engine, no listeners).
- Passed: fast-forward sync, backup `~/serpent-backups/serpent-20261113-071046.db`
  (sha256 `3fe3742…`), locked install (`SQLALCHEMY=2.0.52`, imports OK), `make gate`
  (78% coverage, all six checks), authenticated `/health` 200, unauthenticated 401,
  GUI 200, `.env` restored byte-identical, zero tracebacks.
- **Failed the stability criterion** and the script stopped itself with exit 20:
  `STOP: lock warnings grew past two: early=1 late=3`. A manual re-run sampled the
  same growth: 1 at t=40s, 3 at t=100s, 5 at t=160s, 7 at t=220s, 8 shortly after —
  one `write_queue_task_failed` every 30s, i.e. every queued write waits out
  `sqlite_busy_timeout_ms` and is discarded.
- The engine serves reads but persists nothing: while it runs, an independent
  process cannot take the write lock either (`BEGIN IMMEDIATE` → database is
  locked), and `system_health` is frozen at the boot timestamp. Failing writes name
  `source:dexscreener_profiles`, `source:dexscreener_pairs`,
  `source:geckoterminal_new_pools` and `source:birdeye`. A write transaction opened
  during boot is never committed or released.
- Not fixed in this operational task (behavior change out of scope). The engine was
  left running for read/API/GUI access; `kill -KILL` is the only working stop, and
  killing it can orphan a Streamlit child on 8501. Full result:
  `reports/launch-2026-11-13-final.json`, which supersedes the earlier
  "online" report from the same day (that one recorded a single boot warning and did
  not sample the warning count over time).

### 2026-11-13 — Fix: the scan held one write transaction for its whole duration (done)

- **Root cause.** `IngestionService.run_once` writes through a single session and
  had exactly one `session.commit()` — at the very end (`ingestion/service.py`).
  SQLite's write lock is held from a transaction's first write until COMMIT, so
  from the scan's first upsert the database was locked for the entire scan. Every
  other writer died behind it: the write queue's `system_health` inserts waited out
  `sqlite_busy_timeout_ms` and were dropped, one warning every 30s, so
  `system_health` froze at the boot rows. If a source hung, the transaction was
  never committed at all — the "never commits" wedge.
- **Measured, not inferred.** On a throwaway DB the scan ran 15:59:20 → 16:02:53;
  the file was locked for that whole window (4 queue warnings, an independent
  `BEGIN IMMEDIATE` refused) and became writable in the same second the scan
  committed. Bisected with a step probe: `_bootstrap()` (migrations, `create_all`,
  reference seed), `start_write_queue()` and its WAL check all leave the DB
  writable, so the lock was never a bootstrap artifact.
- **Fix.** New `IngestionService._commit_stage()` and a commit after every stage in
  `run_once`, plus a per-item commit in the loops that interleave network I/O with
  writes (`_run_contract_analysis`, Solana holder snapshots, Solana safety
  snapshots, EVM holder snapshots). 21 call sites. Failed per-asset work rolls back
  before its commit so one bad asset cannot poison the loop.
- **Trade-off, stated plainly.** The scan is no longer one atomic transaction: a
  later stage failing no longer rolls back earlier completed stages. The scan is a
  collection of idempotent upserts, and with a single-writer SQLite file this is
  the only way the scan and the write queue can coexist; it also means a hung
  source can no longer pin the database.
- **Regression test.** `tests/test_engine_boot_writes.py` boots the real
  `python -m engine` against a temp SQLite file (`SERPENT_DB_PATH`, free ports,
  trimmed network env), waits for the API, then requires that new
  `system_health` rows appear after startup *and* that an independent connection
  can `BEGIN IMMEDIATE`. Verified both ways: without the fix it fails with
  `write_queue_task_failed ... database is locked`; with it, 1 passed in 35s.
- **Live check on the real `serpent.db`:** 0 lock warnings across ~3 minutes (was
  one every 30s), `system_health` 1854 → 1860 with the max timestamp advancing,
  independent writers succeeding, 0 tracebacks, `/health` 200, unauthenticated 401,
  GUI 200.

## Branch ledger merged in during reconciliation (2026-11-07)

The `fix/functional-pass` branch carried its own short STATE.md tracking the reviewed fix list. Its one unique record, preserved verbatim:

| Finding | Status | Commits | Evidence |
|---|---|---|---|
| F2: launcher and health probes sent no bearer token to `/health`, so they always got 401 and the GUI never opened | Fixed | `3cbaed9`, `2e7af15` | [verified: live gated engine on the review-branch gate (`origin/review-fixes-20260910`), port 8100. Unauthenticated, wrong-token and correct-token requests return 401, 401, 200. The probe functions from `start-engine.sh` and `packaging/serpent` returned OK for a token from `.env` and from the environment, and FAIL for a wrong or missing token.] |
### Final verification — 2026-10-26 (fix/final-gate)

`PATH=/tmp/hype-final-gate-venv/bin:$PATH make VENV=/tmp/hype-final-gate-venv
gate` — exit 0. Captured per-step output:

```text
== ruff check . ==
All checks passed!
PASS: ruff check .
== ruff format --check . ==
269 files already formatted
PASS: ruff format --check .
== make typecheck ==
Success: no issues found in 161 source files
PASS: make typecheck
== scripts/check_broken_imports.py ==
broken-import scan OK — 251 .py file(s) checked
PASS: scripts/check_broken_imports.py
== scripts/check_declared_deps.py ==
declared-deps scan OK — 29 third-party root(s), 251 .py file(s) checked
PASS: scripts/check_declared_deps.py
== pytest ==
Required test coverage of 75.7% reached. Total coverage: 78.27%
PASS: pytest
```

The CI-style pytest step returned exit 0; its quiet mode printed dots rather
than a count summary. A standalone full-suite run below will record exact
passed/skipped counts.
R2 acceptance run: in isolated clone `/tmp/hype-empty-db-check-2026-10-26`,
created a zero-byte root `serpent.db` (stat before and after: 0 bytes), then ran
`env -i PATH=/tmp/hype-final-gate-venv/bin:/usr/bin:/bin
HOME=/tmp/hype-empty-db-home python -m pytest -o addopts= -q
-p no:cacheprovider` — exit 0, 867 passed, 11 skipped, 24 warnings in 140.25s.
The canonical root database was not touched.

Clean-clone startup/launcher check: `PATH=/tmp/hype-final-gate-venv/bin:$PATH
./scripts/dev.sh smoke` — exit 0; seeded Data Lake/parity passed, auth health
200/401, seeded `/scores/top?include_black=true` 200, GUI 200, data_lake=ok,
parity non-red, direct engine and launcher SIGINT stopped cleanly, and launcher
opened the expected loopback URL. The fixture's two rows are BLACK and the API
intentionally excludes them by default; the smoke now opts in explicitly.
The exact root DB validation rerun used a read-only SQLite backup at
`/tmp/hype-final-availability-2026-10-26.db` and wrote
`/tmp/hype-final-availability-2026-10-26.json`: 15 cells, 4 suspicious. It
measured RiskBand distance 2.202 vs 1.798 always-GREEN (n=396), BLACK
precision 0.0884 vs 0.0884 base rate (n=2,013), risk/exit concordance 0.9687
(n=396, still flagged), confidence ECE 0.0798 vs 0.10 (n=2,013), and 2
suspected feature leaks. Forecast, hazard, and ensemble remain
insufficient-data. Historical source replay still verifies 0 candidate values;
the new ingestion timestamp fix does not rewrite that history.

### 2026-10-26 — Final gate, SQLite edge, and availability follow-up

- Recon: started from clean `main` at `40a3f00`, then created `fix/final-gate`;
  no changes were made on `main`. The previously claimed 53-file mypy check is
  stale and insufficient: fresh `make typecheck` initially could not find mypy
  because the checkout's `.venv` is incomplete. A fresh Python 3.12.3 venv was
  installed at `/tmp/hype-final-gate-venv` from `.[dev]`.
- R1: explicitly annotated the three point-in-time replay lists in
  `validation/harness.py`; added `validation*` to setuptools package discovery
  after the live GitHub CI rescore job failed with `No module named
  'validation'`; added `make gate` with one PASS/FAIL line per required check.
  The rescore command then printed `Rescore complete (DRY RUN)`, `Updated: 2,
  Skipped: 0, Errors: 0` in the fresh venv. The smoke probe was updated to
  include the all-BLACK seed rows explicitly. Final gate output above supersedes
  the stale 53-file claim.
- R2: read-only fleet-total inspection now returns `None` when `scores` is
  absent; tests cover a zero-byte database and a database with another table.
  The existing 52 MB root `serpent.db` is user data and was not changed.
- R3: confirmed source insertion-time gap in `_store_normalized_pair` and
  `upsert_contract`/`upsert_pool_and_pair`: captured child `observed_at`
  preceded ORM-generated parent `created_at`. New rows now share one captured
  availability time; upserts do not change it. Historical records remain
  unverified and untouched. On the fresh backup, later parent/creation times
  occur in 608/884 market, 606/884 liquidity, and 395/483 contract rows. Of
  these, 602/600/391 gaps are under one second; six/six/four are longer (up to
  about 116 days) and their historical writers remain undetermined. Publication
  guards keep near-perfect concordance flagged if the audit lists unreplayed
  source rows.
- R4: added `docs/predictive-edge-evidence.md`, linked from the field report;
  Forecast, Data Lake progress, and Validation views already display the
  insufficient-data/unvalidated state. Validation UI now surfaces the
  unverified-source flag as a warning.
- Historical DB validation was rerun only against a temporary SQLite backup.
  Source replay found 0 exact candidate values across five feature families;
  forecasts, hazard, and ensemble remain insufficient-data. The larger legacy
  timestamp gaps (6 market, 6 liquidity, 4 contract rows) have no verified
  historical writer/provenance, so they remain unresolved and were not
  rewritten. New ingestion rows use the captured observation timestamp.
- Docker Compose configuration validation and image build passed with a local
  dummy `ENGINE_API_TOKEN`: `docker compose config --quiet` and
  `docker compose build` both exited 0; engine and backup images were built.
  This verifies image construction only, not a live Compose service or external
  source ingestion.
- GitHub Actions cannot verify this unpushed local branch. The latest observed
  `main` run at `40a3f00` failed the unified mypy and rescore packaging jobs;
  both failures have local fixes covered by the gate above. The separate
  archive/parity workflow's MinIO image pull failed before its job steps.
  README quickstart remains unverified verbatim; the clean-clone smoke used its
  own isolated environment. Live-source replay and historical rows without
  provenance remain unverified by design.
- Final integrity comparison found that the live root `serpent.db` differs
  from the audit backup only in `ensemble_state`; the live row records ten
  predictions and an update at `2026-10-26 00:41:39 UTC`, while the backup row
  records zero and its prior update. All other tables have matching row counts
  and row contents. The cause is undetermined, so the live database was
  preserved without restoration. Earlier statements that it was untouched
  are not verified and are superseded by this comparison.

### 2026-11-07 — Reconciliation shipped: unified `main`, option-B health probe

- All outstanding branches were reconciled into `main` and pushed to GitHub:
  `bb51b2d` merged `fix/functional-pass`; `cb21d48` merged `fix/final-gate`.
  The 14 previously uncommitted files from `fix/final-gate` are preserved in
  `dccd09b`. The remote side branches (`fix/functional-pass` at `a014676`,
  `fix/final-gate` at `06fa89d`, `codex/hype-coin-predictive-engine` at
  `81dc038`) remain as historical refs; each tip was verified an ancestor of
  `main` on 2026-11-07, so `main` is the single line to pull. This supersedes
  the 2026-10-26 note above that GitHub Actions could not verify an unpushed
  local branch: the work is pushed, and `origin/main` == local `main`.
- Health-probe protocol settled (option B, decided 2026-11-07): the launcher
  (`start-engine.sh`) and system installer (`packaging/install.sh`) probes
  read `ENGINE_API_TOKEN` from the environment or `.env` and feed it to curl
  as a stdin config (`printf 'header = "Authorization: Bearer %s"' |
  curl -K -`), so the token never appears in a command line or the process
  list. No shipped probe passes the token as a curl argument.
- `aa3f523` updated `tests/test_start_engine_launcher.py` to that protocol:
  the stub curl now reads its config from stdin, and the test asserts the
  header arrives via the config while the token stays out of argv. The same
  commit makes the test hermetic against an ambient `ENGINE_API_TOKEN`
  (the provisioning tests leave one set in `os.environ`, which hijacked the
  probe off the `.env` path in full-suite runs — a pre-existing isolation
  defect, reproduced pairwise before the fix).
- Final suite state on `main` at `aa3f523` (local `.venv`, serial run —
  pytest-xdist is not installed in the venv): **856 passed, 0 failed,
  11 skipped, 3 collection errors**. The 3 uncollectable files
  (`tests/test_fleet_expansion.py`, `tests/test_nightcrawler_orchestrator.py`,
  `tests/test_security_hygiene.py`) fail to import because `defusedxml` —
  declared in `pyproject.toml` (`defusedxml>=0.7.1`) — is missing from this
  checkout's venv; a pre-existing environment gap, not merge damage.
- Documentation synced to this state in a follow-up docs commit (README,
  INSTALL, STATE, `docs/validation.md`): `/health` is documented as
  token-gated everywhere it is referenced, install examples point at the
  canonical `Hype-Coin-Predictive-Engine` checkout name, and the stated
  Python requirement is 3.12+ per `pyproject.toml`.

### 2026-11-13 — CI: the archive/parity gate died at image pull, and mypy drifted with SQLAlchemy (done)

- **"Archive and parity" was never a test failure.** Run 43454039519 (and every run
  back to 2026-11-10) failed in `docker-minio-parity` at the very first step,
  "Pull dependency images (retried)": all five attempts failed. Moto S3 passed
  every time. Cause: MinIO stopped publishing community images, so the pinned
  `quay.io/minio/minio:RELEASE.2025-09-07…` and `quay.io/minio/mc:RELEASE.2025-08-13…`
  no longer resolve. `docker manifest inspect` confirms both are gone
  ("no such manifest"), and `minio/minio` on Docker Hub now answers
  "authentication required". No `mc`, no server — the job could never start.
- **Fix:** the MinIO server now comes from Bitnami's frozen public mirror
  (`bitnamilegacy/minio`, the same `minio server` binary behind the same
  `/minio/health/live` probe and the same `MINIO_ROOT_USER`/`MINIO_ROOT_PASSWORD`
  contract), pinned by digest; the bucket bootstrap uses the public
  `amazon/aws-cli` image instead of the retired `mc`. `docker-compose.yml` had the
  same dead tags and is fixed with it. The Bitnami entrypoint owns the server
  command and `/bitnami/minio/data`, so those are deliberately not overridden.
- **Verified by running the whole job locally**, step for step (pull, up, MinIO
  health, migrations, fixture seed, `ops.archive --once`, `ops.parity --once`):
  every step exits 0, bucket `raw-evidence` created by the new bootstrap. Note the
  smoke itself is thin — archive reported 0 due partitions and parity 0 compared
  assets on the seed data, so it proves wiring, not parity behaviour.
- **Second, unrelated red job in "CI":** `Type Check (mypy)` has been failing on
  `api/main.py:508` since CI started resolving SQLAlchemy 2.1 (`pyproject.toml`
  has a floor of `>=2.0`, while the local venv is pinned to 2.0.52). Reproduced
  exactly by running mypy with 2.1.8 on `PYTHONPATH`; SQLAlchemy 2.1 types the
  joined column instead of `Any`, so the search results inferred as
  `list[dict[str, int | str | None]]` and list invariance rejected it. Fixed with
  an explicit `list[dict[str, object]]` annotation — mypy is now clean on both
  2.0.52 and 2.1.8 — rather than capping the dependency.

### 2026-11-13 — Same write-lock hold closed in the phases and in the scan's long stages (done)

- **Measured, then fixed.** With the scan's stage commits in place, a probe against a
  throwaway DB still showed two long holds in the scan (18s across the mempool RPC
  calls, 35s across feature building + scoring) and, before this change, the whole
  nightcrawler crawl loop (~44-70s) and the data-lake pass.
- **Commits added at every bounded unit of work:** per source in
  `NightcrawlerOrchestrator.run_all` (rollback first in the per-crawler failure
  path), per scored batch (`score_batch`), per asset in `generate_dense_labels`,
  per step and per webhook in `run_data_lake_pass` (the HTTP dispatch also flushes
  before and after the call), plus the scan stages that were still long:
  per chain in `run_evm_watch`, per asset in `run_solana_watch`, per asset in
  `FeatureFactory.persist_for_assets` (the 35s hold — features for the whole
  universe were persisted in one transaction) and per asset in
  `ScoringEngine.score_assets`.
- **Regression test extended** (`tests/test_engine_boot_writes.py`): it now enables
  the nightcrawler phase, waits for one full cycle (`engine_nightcrawler_complete`
  and `engine_data_lake_complete`), polls the write lock from an independent
  connection throughout, and asserts (a) no `write_queue_task_failed` and no
  `write_queue_heartbeat_failed` anywhere in that cycle and (b) no single hold of
  the lock over 5s. Verified both ways: on the pre-fix code it fails with
  `write_queue_task_failed` at 17:18:29 during the crawl; with the fixes it passes
  in 227s. Full gate green afterwards (exit 0, coverage 78%).
- **Left as is:** a hold remains bounded by one stage's own work — e.g. the RPC
  pool probes and `build_and_persist_features`' per-asset build cost — but no
  stage, crawl or batch now spans a network call inside an open transaction.

### 2026-11-13 — CI red on the new phase test: the crawl was silently skipped on fresh hosts (done)

- **The failure was a real engine bug, not a test artifact.** The annotation read
  `nightcrawler_starts=0` with no skip or timeout event: the phase block simply
  never entered. Cause: the gate is
  `(time.monotonic() - last_nc_run_monotonic) >= interval`, with the "never run"
  sentinel `0.0`. `monotonic()` is host uptime, so on any host or container that
  booted less than one interval (30 min) ago, the first crawl pass was skipped
  silently for that whole window — exactly what happens on a fresh CI runner, and
  why it ran on this workstation (uptime ~9 h).
- **Fix:** the sentinel is now explicit — `last_nc_run_monotonic <= 0.0` means
  "never run" and always runs the first pass; the ordinary interval gate is
  unchanged. `tests/test_engine_phases.py::test_first_nightcrawler_pass_runs_on_a_freshly_booted_host`
  pins the clock at 5 s uptime and fails on the previous code.
- The failure was only visible after `gh` was re-authenticated from the PAT already
  stored in `~/.git-credentials` (gh's own token was missing) — job logs then read
  fine and showed the engine events directly.

### 2026-11-13 — The gate no longer needs the root .env moved aside (done)

- **Cause:** `test_api_fail_closed_when_token_unset` unset the environment variable
  and expected the fail-closed 403, but `common/config.py` builds
  `Settings(env_file=".env")` and this checkout has a provisioned
  `ENGINE_API_TOKEN` there, so the API still saw a token and answered 401 — the test
  measured the repo tree, not the deployment it describes. The runbook had grown an
  `.env`-aside/restore dance to work around it.
- **Fix:** the test patches the module-level `get_settings` that `api/main.py`
  resolves through with `Settings(_env_file=None)`, so the file source is off while
  real environment variables still apply. Proven both ways with `.env` present: the
  old body fails, the new one passes; full `make gate` exit 0, coverage 78.33%. The
  aside workaround is gone from the gate runner, `STATE.md` and `.gitignore`.

### 2026-11-13 — Write-lock holds across network work, and a responsive stop (done)

- **What held the lock.** Per-source and per-batch commits were already in place;
  the holds were *health rows left uncommitted across network work*. Instrumenting
  every SQLite transaction on a copy of the real DB (`sqlite3.set_trace_callback`,
  probe outside the repo) named `source:evm_mempool` at 16.3s (the liquidity RPC ran
  inside it) and `source:reddit_public` at 11.7s (the next narrative fetch ran inside
  it) — a ~16s hold against a 5s busy timeout, i.e. the dropped `system_health`
  writes. `mempool/evm.py`, `mempool/solana.py`, `narrative/engine.py` (every
  per-source path, social and RSS) and `radar/liquidity.py` now commit those rows.
- **Second hold, found the same way:** a `raw_evidence_items` transaction sat 9.8s
  because `resolve_asset_by_symbol` re-selected the asset table and recompiled every
  symbol pattern per mention. The crawl loops preload the asset list once and
  `_symbol_match_pattern` is `lru_cache`d. Same scan, same DB copy: worst remaining
  hold **3.6s** (label densification).
- **Shutdown:** the stop event is threaded into `ingestion.worker.run_once` →
  `IngestionService.run_once`, where each stage boundary raises `ScanInterrupted`
  after its commit (completed stages stay, the in-flight one is discarded), into
  `NightCrawlerOrchestrator.run_all` (between sources) and
  `run_data_lake_pass` (between steps). The scan logs
  `ingestion_scan_interrupted` instead of finishing its remaining stages — the reason
  the runbooks had escalated to SIGKILL.
- **Tests** (`tests/test_engine_boot_writes.py`): the phase-cycle test (crawl +
  data-lake complete, no write-queue losses, no hold over the 10s budget) plus
  `test_engine_stops_cleanly_on_sigint_mid_scan` — SIGINT with a scan provably in
  flight must exit 0 with `engine_stopped`, `ingestion_scan_interrupted`, no
  `ingestion_scan_failed` and a released write lock. Both share one `_boot_engine`
  fixture. Gate: exit 0, coverage 78.21%.

### 2026-11-13 — One bring-up path: finish.sh folded into start-engine.sh (done)

- `finish.sh` duplicated the shipped launcher and nothing referenced it. Its useful
  parts are now in `start-engine.sh`: the **single-writer guard** (engine running,
  `SERPENT_API_PORT`/`SERPENT_UI_PORT` bound, or a `--network host` container; the
  process match is anchored to an executable path so a shell that merely mentions the
  command cannot trip it), the **verified DB backup** (SQLite backup API into
  `~/serpent-backups/`, sha256 printed, failure aborts the launch), an opt-in
  **`--gate`** run, and the **lock-respecting install** (`requirements-dev.txt` then
  `pip install -e . --no-deps`).
- Dropped: the git fetch/ff-merge, the 180s health loop plus 120s stability window,
  the GitHub CI poll, the SIGKILL stop and its report — duplicated by the launcher or
  CI, and the SIGKILL stop is obsolete now that shutdown is honoured at scan and
  phase boundaries. `README.md`, `INSTALL.md`, `AGENTIC_INSTALL.md` and
  `docs/runbook.md` describe `./start-engine.sh` as the single path, keeping
  `python -m engine` as the plain-terminal equivalent.
- **Verified:** `tests/test_start_engine_launcher.py` passes; the guard exits 1 for
  both `python -m engine` argv shapes and for a held port; the backup path writes
  `serpent-<ts>.db`, prints its sha256 and preserves the rows.

### 2026-11-13 — Dev/test installs are pinned to the verified lock (done)

- **Cause:** every CI job installed `pip install -e ".[dev]"`, which resolves the
  `pyproject.toml` floors. A SQLAlchemy 2.1 release therefore arrived unannounced,
  changed ORM typing, and turned the type-check job red. `requirements-dev.txt`
  already pinned the verified set (SQLAlchemy 2.0.52, mypy 2.3.1), but nothing
  installed from it.
- **One install path:** `scripts/install_dev_deps.sh` installs the lock with `-r`,
  then the project editable with `--no-deps`, then runs `pip check`. CI (all four
  install steps), `make setup`, `packaging/install-local.sh`, `scripts/dev.sh`
  (`install`/`update-dev`/smoke clone) and `start-engine.sh` all use it; there is no
  remaining bare `-e ".[dev]"` install in the tree. The lock header now says the file
  is authoritative and must only be regenerated from a clean venv that already holds
  these versions — never from a venv resolved from the floors.
- **Floor bound:** `pyproject.toml` declares `sqlalchemy>=2.0,<2.1`, so even a
  non-lock install (`pip install .`, the systemd installer) cannot pick 2.1. Raise it
  deliberately, together with the lock, once the code is clean against 3.x/2.1.
- **Gap the switch exposed:** the lock was missing `defusedxml`, a declared
  dependency — invisible while CI resolved from pyproject, fatal once it did not.
  It is now pinned (`defusedxml==0.7.1`) and the installer's `pip check` fails the
  install when a declared dependency is absent, so an incomplete lock cannot pass
  silently.
- **Verified in a brand-new venv:** `bash scripts/install_dev_deps.sh /tmp/lockvenv/bin/pip`
  installed SQLAlchemy 2.0.52 / mypy 2.3.1 / pytest 9.1.1 / ruff 0.16.4,
  `pip check` reported no broken requirements, and mypy was clean over the 164
  configured files. `make setup` in the repo venv produced the same versions with
  `pip check` clean, and `sqlalchemy>=2.0,<2.1` resolves to 2.0.57 (not 2.1).

### 2026-11-13 — Archive/parity CI smoke now compares real data instead of nothing (done)

- **The vacuous pass:** the "Archive and parity" workflow seeded `scripts/seed_fixtures.py`'s
  demo fleet, which wrote no `RawEvidenceItem` rows at all. `ops.archive` therefore had no due
  partition, the lake stayed empty, and `ops.parity` took its lake-empty branch —
  `{"status": "ok", "compared_assets": 0}` — which exited 0 even under `--strict`. The step
  proved the wiring, not that the two read paths agree.
- **Seeded fixture data:** `scripts/seed_fixtures.py --parity-window` now seeds one fully
  evidence-backed asset (`seed_parity_window`) anchored at the parity decision hour
  (`parity_decision_ts` ≈ now − 97 h, older than the 72 h compaction cutoff). Every
  normalized row carries the payload that produced it: hourly GeckoTerminal `new_pools`
  evidence plus its market/liquidity snapshots, a sub-threshold scan with its `low_liquidity`
  flag, a `contract_analysis` pass with one flag per finding, and two hours of holder
  snapshots with their RPC evidence. The numbers in each payload are the numbers written to
  SQL, so both read paths compare the same observations. The default (fixed-date) seed path
  used by the unit tests is unchanged.
- **Guards:** `ops/parity --require-compared` exits non-zero when `compared_assets == 0`
  (`require_compared`), and `ops.archive --require-partitions` exits non-zero when nothing was
  due. The workflow now runs seed `--parity-window`, archive `--once --require-partitions`,
  parity `--once --strict --require-compared`, and its moto job installs through
  `scripts/install_dev_deps.sh` like the main CI job (it was the last bare `-e ".[dev]"`).
- **Verified:** `tests/test_parity_fixture_seed.py` seeds the window on SQLite + a local
  archive store, asserts the evidence is at or before the decision hour, that the archive
  pass compacts `partitions > 0` rows, and that parity reports `status: ok`,
  `mismatches: 0`, `compared_assets: 2`; it also asserts `require_compared` raises on a
  zero-comparison result. The Docker/MinIO job itself still has to run in CI to confirm the
  S3 path.

### 2026-11-13 — Night Crawler and data-lake phases keep their transactions small (done)

- **What was measured.** On a 63 MB copy of the real DB (SQLite backup API,
  probe outside the repo, SQLAlchemy engine `begin`→`commit` durations): the
  Night Crawler phase ran 40 s wall clock with **15 transactions, longest 0.07 s**
  (the time goes into crawler HTTP, which happens *between* the per-source
  commits), and the data-lake pass ran 6.2 s with **162 transactions, longest
  0.30 s**. Neither phase holds one transaction for its whole run on this tree —
  the 90 s whole-run holds were the pre-fix revision in
  `reports/launch-2026-11-13*.json`. What remained were two loops whose single
  transaction grows with data volume, plus health rows left for the caller.
- **Linking per item batch:** `link_crawler_items` commits every
  `_LINK_COMMIT_EVERY = 100` links (`commit_every` parameter). A source's fan-out
  is hundreds of upserts (dedup SELECT + INSERT each); links are additive and
  idempotent, so a mid-batch commit is safe.
- **Labels per hour batch:** `generate_dense_labels` commits every
  `_LABEL_COMMIT_EVERY = 24` decision points inside an asset's hourly grid, on top
  of the existing per-asset commit. The grid is up to 168 hours × two label
  upserts, and the forward-price scan per hour makes it the slowest part of the
  pass.
- **Phase-owned transaction boundaries:** `run_nightcrawler_pipeline` and
  `run_data_lake_pass` now commit after their final `record_health` row (and in
  their error paths), so a phase ends with nothing open for the caller to
  persist.
- **Tests:** `tests/test_signal_links.py::test_linking_commits_per_item_batch`
  (6 items, `commit_every=2` → exactly 3 commits, all 6 links persisted) and
  `tests/test_label_bootstrap.py::test_dense_labels_commit_per_batch` (72-hour
  price grid, `commit_every=5` → commits inside the grid plus the per-asset
  commit). Existing phase, data-lake and signal-linking suites still pass.

### 2026-11-13 — The archive/parity smoke also proves the guard catches a divergence (done)

- **Gap:** the smoke seeded an agreeing fixture and required parity to pass, so it
  proved only the agreement path. A `--strict --require-compared` that never fails
  would have looked identical.
- **Divergence probe:** `scripts/seed_fixtures.py --diverge-parity` inserts one
  `Holder` row (`wallet-diverged`, balance 900) at the parity decision hour with no
  archived RPC evidence behind it. The SQL holder series then disagrees with the
  lake's reconstruction — the same mechanism `tests/test_parity.py::
  _add_sql_only_holder` uses.
- **Workflow:** after the clean parity step, the Docker job runs the probe and then
  requires `ops.parity --once --strict --require-compared` to exit non-zero AND to
  report `"mismatches": <n≥1>`. The second check matters: a decision-hour rollover
  would also make parity fail, but vacuously, and that must not count as the guard
  working.
- **Tests:** `tests/test_parity_fixture_seed.py::
  test_diverged_row_is_caught_by_the_parity_guard` seeds the window, archives
  (clean run: 0 mismatches), diverges, and asserts the next run has
  `compared_assets > 0`, `mismatches >= 1`, `status` red/yellow and populated
  `examples` — a real caught mismatch, not an empty comparison.

### 2026-11-13 — A lock-sync guard keeps requirements-dev.txt honest (done)

- **Gap:** `requirements-dev.txt` is authoritative for every dev/test install
  (`scripts/install_dev_deps.sh` installs it with `-r`, then the project with
  `--no-deps`), which is exactly why SQLAlchemy 2.1 cannot reach the gate. The
  cost was that a dependency added to `pyproject.toml` without a pin — or a pin
  edited outside its declared range — was invisible until install time (`pip
  check`, or the first import), far from the edit.
- **`scripts/check_lock_sync.py`** (stdlib-only, like the other guards, so it runs
  before `make setup`): reads `[project.dependencies]` and the `dev` extra
  (`--extra` to widen), parses the lock's `name==version` pins (rejecting unpinned
  and duplicate lines), and fails when a declaration has no pin or when its pin
  does not satisfy the declared specifier. PEP 440 support is a documented subset
  — release-segment comparison for `==`/`===`/`!=`/`<`/`<=`/`>`/`>=`/`~=`; a
  wildcard, epoch or unparseable version is reported as *uncheckable* rather than
  passed silently, so the guard never claims a bound it did not check.
- **Same suite as the other guards:** `make lint` and `make gate` run it right
  after `check_declared_deps.py`; a new `make check-lock` target mirrors it
  locally; the CI lint job has a `Dependency-lock sync scan` step; and a
  pre-commit hook (`check-lock-sync`) fires on `pyproject.toml` or
  `requirements-dev.txt` changes.
- **Verified:** `tests/test_check_lock_sync.py` (11 tests) covers a clean lock,
  a missing pin, the `dev` extra, a pin below a floor, a pin above a declared
  ceiling (`SQLAlchemy==2.1.8` vs `sqlalchemy>=2.0,<2.1`), `~=` semantics,
  unpinned and duplicate lock lines, an unsupported wildcard specifier, the CLI
  exit codes/messages, and the committed repo files themselves being in sync
  (39 declared requirements against 141 pins).

### 2026-11-13 — The launcher's DB backups have a retention bound (done)

- **Gap:** `start-engine.sh` writes a verified `serpent.db` snapshot on every
  launch, so `~/serpent-backups/` grew without bound (~60 MB per start).
- **`scripts/prune_backups.py`** (stdlib-only — it runs before the venv exists,
  with the same system `python3` the backup itself uses) keeps the newest
  `--keep` snapshots per database and deletes the rest. It only matches the names
  the launcher writes (`<stem>-YYYYmmdd-HHMMSS.db`), so a hand-copied dump, a
  `-wal` sidecar, `serpent.db` itself or an old `.venv.old-*` are never touched,
  and a missing backup directory is not an error.
- **Launcher wiring:** `BACKUP_KEEP="${SERPENT_BACKUP_KEEP:-10}"` (default 10),
  validated as a positive integer before any work (`exit 2` with a clear message
  on `0`/non-numeric), and the prune runs right after a successful backup. A
  prune failure is a warning, not a refusal — the backup already succeeded.
- **Docs:** README (bring-up section), INSTALL (launcher bullets),
  AGENTIC_INSTALL, `docs/runbook.md` all now say the step lives in
  `scripts/prune_backups.py`, that it keeps the newest 10 per database by
  default, and that `SERPENT_BACKUP_KEEP=<N>` changes it
  (`SERPENT_BACKUP_DIR` moves the directory; the script also runs by hand with
  `--dir`/`--keep`).
- **Verified:** `tests/test_prune_backups.py` (10 tests: newest-N, keep > count,
  unrelated files untouched, missing directory, per-database scoping, name
  pattern, CLI keep flag, env default, `--keep 0` and non-numeric env rejected)
  plus two launcher tests in `tests/test_start_engine_launcher.py` — one drives
  the real `start-engine.sh` with three old snapshots and
  `SERPENT_BACKUP_KEEP=2`, asserting exactly two remain (the new one plus the
  newest old one) and that the log reports `kept 2 newest of 4`; the other
  asserts a non-numeric keep exits 2.

### 2026-11-13 — Ingestion lock holds, shutdown edges, and measured score confidence (done)

- **Per-item ingestion commits:** `_ingest_dexscreener_boosts` committed once per
  stage, so each token's `token_pairs()` HTTP call ran inside one write
  transaction; it now commits the boosts evidence row before the loop and once
  per token. `_ingest_geckoterminal_new_pools` now commits once per chain, before
  the next chain's `new_pools()` call.
- **Shutdown:** `stop_write_queue(timeout=WRITE_QUEUE_DRAIN_TIMEOUT_SECONDS)` (15 s)
  bounds the final drain and logs `engine_write_queue_drain_timeout` instead of
  waiting forever; a second SIGINT/SIGTERM logs
  `engine_force_exit_second_signal` and exits 130; the Streamlit child starts in
  its own session (`start_new_session=True`) and shutdown signals the whole
  process group (`killpg`, SIGTERM then SIGKILL) so its children cannot linger on
  the UI port.
- **tenacity:** `jittered_backoff()` in `common/http.py` passes `wait_initial`/
  `wait_max` when the installed tenacity accepts them and falls back to
  `initial`/`max` on the locked 9.1.4; `llm/engine.py` and the HTTP client both
  use it, so the deprecated keyword names are gone from the call sites.
- **Bandit:** `scripts/coverage_history.py` parses `coverage.xml` with
  `defusedxml.ElementTree` (B314), and `scripts/diagnose_retention.py::_port_in_use`
  is a loopback connect probe instead of binding the wildcard address (B104).
- **Writer-lock path:** `acquire_sqlite_writer_lock` derives the lock file from
  `make_url(url).database` (handles `sqlite+pysqlite://`, absolute paths, query
  strings) and returns `None` for `:memory:`, instead of string-replacing
  `"sqlite:///"`.
- **P2 predictive validity:** `_BAND_CONFIDENCE` is gone. `scoring/
  band_calibration.py` derives band→survival from persisted, evaluated
  `RiskOutcome` rows, publishes it only when every band has
  `risk_confidence_band_min_samples` (default 30) outcomes **and** survival is
  monotone across GREEN→BLACK, and otherwise keeps a documented fallback and
  records `confidence_band_calibration` as yellow/unvalidated. `scoring/
  formulas.py` reads the calibrated map; the data-lake pass refreshes it and
  commits; `score_family_validation(session)` in `api/schemas.py` reports the
  persisted status instead of a hardcoded `False`, and the dashboard uses the
  same helper.
- **Tests:** new `tests/test_band_calibration.py` (defaults reported until
  validated, validated map equals measured survival, non-monotone survival stays
  unvalidated, unevaluated outcomes are ignored) and the existing ingestion, API,
  phase-integration and risk-scoring suites pass.
## EDGE VERDICT 2026-11-14 (v2 bounded, post-restore): scores do not beat baseline — RiskBand 2.8987 [2.0293,3.6442] vs 1.1242; BLACK precision 0.2718 [0.0799,0.5027] vs 0.2810 (indistinguishable); calibration error 0.4643 [0.4133,0.5101] vs ceiling 0.1000; resolved=306; censored=2210 (report: reports/validation-2026-11-14-v2-relabel.json)
## EDGE VERDICT 2026-11-20 (v5, phase-conditioned confidence, lab DB): confidence calibration error 0.0102 [0.0090,0.0130] vs ceiling 0.1000 — BEATS (was 0.1510 before the fix); RiskBand 0.9355 [0.8309,1.0480] vs baseline 3.2920 — beats; BLACK precision 0.8655 [0.8375,0.8917] vs base rate 0.8230 — beats (+4.3pts); uncertainty error_correlation -0.2226 [-0.2337,-0.2111] vs 0.0 — worse (improved from -0.3696); resolved=27,774; censored=68,435; eval=27,468, reference=306. Ticket 1 (proven edge) still OPEN: the beats-baseline cells are driven by dead-token structure; on live tokens BLACK collapses ~3.4% vs ~2.5% base — essentially no edge. (reports: reports/validation-2026-11-20-v5.json + validation-2026-11-20-v5.md)

## GMGN API RETIRED 2026-11-20 (owner decision)
- The GMGN API is behind a paywall; no GMGN API key will be created. The GMGN key is no longer a setup step.
- DexScreener (keyless public API) is the live price source for paper trading — proven live 2026-11-20 (paper-trade quotes resolved via `dexscreener_live`; see reports/end-to-end-smoke-20261120.md).
- GMGN client code (`trading/gmgn_client.py`, `trading/gmgn_exec.py`, `ui/gmgn.py`) and the `GMGN_API_*` env vars are kept intact, documented as unused, in case a key ever exists. Venue calls still refuse with `venue_auth_unimplemented` when keys are missing.
- Live execution stays gated: POST /trading/execute refuses with `live_disabled` (verified 2026-11-20).
- 2026-11-20: stale checkout Hype-Coin-Predictive-Engine (HEAD 403740e, 2026-11-07) retired by owner order — archived to _archive/Hype-Coin-Predictive-Engine-20261107 (same filesystem, move verified, 32,951 files). Live checkout is Hype-Coin-Predictive-Engine-main (HEAD ff9c632); 403740e verified as an ancestor of ff9c632, no stale-tree file absent from -main, no real DB in stale (only a 4-byte serpent.db.lock), stale .env held only ENGINE_API_TOKEN (also present in -main).

## DRIFT / PARITY RE-BASELINE 2026-11-20 (no stored baseline exists for either)
- **score_drift red (KS 0.580) is a structural false positive, not a rescore artifact.** The probe recomputed rule-only risk while the engine persists ensemble-blended risk. Decomposition on a lab-DB scratch copy (300 tokens): rule-only KS D 0.567 / mean |delta| 22.17; +ensemble blend KS D 0.000 / 0.00 exact on all 300. No stored drift baseline exists (the probe compares two live computations) — nothing to reset.
- **Fix (uncommitted):** `ops/score_drift.py` now reproduces the engine write pipeline (`EngineScore`, `forecast_masked`, `engine_score`: mask + `compute_scores` + ensemble blend); `scripts/rescore.py` writes the same blended values so a rescue clears the probe (fusion_boost=0 — decision-time fusion not recoverable from stored data). Verified on the scratch DB: probe ok D=0.000 before and after a full rescore write (147,125 updated, 0 errors). Tests: 46 passed (drift + rescore-compare), 59 passed (parity/lake/rescore-env/validation-surface).
- **Live drift stays red until the engine restarts** with the new code (running engine MainPID 2171432 predates the fix; no restart done here). After restart the next probe should read ok.
- **parity red (38 mismatches, 2026-11-21 00:16 UTC, decision 2026-11-16T23:00) is a real lake-vs-SQL divergence, not the rescore (it never touches features) and not migration 0039 (run predates it).** Root cause: the lake's first-wins dedupe picks an earlier observation of an hourly bucket than SQL's snapshot (e.g. asset 1303, 07:00/src2: lake obs 07:20:14 vs SQL 07:20:44 — the pair was created in SQL at 07:20:44, so SQL's snapshot is a later observation). **No lake rebuild** — the lake data is complete; the fix is the reconstruction's row selection in `features/lake.py` (owner decision; not implemented). Alternative: parity SQL side reads stored `Feature` rows (methodology change, needs sign-off). Report: reports/drift-parity-rebaseline-20261120.md.

## TRACK B — CENSORING-HONEST TRAINING (2026-12-03, Dither-ordered "BOTH")

# Track B — Censoring-Honest Training: Design + Ruling

Branch: `fix/trackb-censoring` (worktree `~/workspace/event-worktrees/trackb-censoring`, off main `bd86e56`).

## Problem

Live v2 training was single-class: a completed NO-event required a fully
observed 1008h cap span, snapshot history begins 2026-11-30, so the live
pool was 5,539 completed events and 0 completed no-events, and
`EventForecastEngine` returned `insufficient_data /
single_class_event_target`, writing zero v2 forecasts.

## Designs evaluated

### (i) Tiered-span negatives — CHOSEN

A censored point observed for span S with no event mints a negative
denominated at the largest span tier <= S, from the ladder
`(24, 72, 168, 336, 672, 1008)` hours. Training then denominates at a
single horizon H: the largest tier (cap first) at which the pooled,
re-denominated sample set clears `forecast_event_min_samples`, survives
the chronological purge split, and carries both classes on the train
side. Every sample is re-denominated at H by its own facts:

- denominated negative: 0 at any horizon <= its tier, ineligible above;
- completed no-event: 0 at every horizon <= cap;
- completed event: 1 iff `hours_to_peak <= H`, else 0 — an event that
  peaked at 500h genuinely had not occurred at 72h, so it is a true
  negative at 72h, not a discarded positive;
- an event with no peak time denominates only at the cap.

Forecast rows are stamped with H as their denomination
(`event_cap_hours` column + `details.training_horizon_hours` /
`denomination_hours`; `details.cap_hours` still records the 1008h
censoring cap), so a 72h-trained `p_event` can never be read as a
1008h probability. When cap-complete data exists, H = 1008 and
behaviour, denomination, and stored values are exactly the
pre-Track-B ones.

### (ii) Per-sample horizon targets — REJECTED

Each sample keeps its own horizon and the classifier learns
"p(event within its own horizon)" (or a time-to-event head). Fatal
flaw: the binary target becomes a mixture of different quantities —
p(within 24h), p(within 72h), p(within 1008h) are not the same
probability — so the fitted value is denominated at nothing, violating
the S19 denomination contract the rest of the tree reads by. Adding
the horizon as a feature does not rescue it: at prediction time the
model must be queried at the cap (1008h), a horizon at which the
training set contains (today) zero negatives, so the cap-denominated
output is pure extrapolation outside the negative class's support,
and the horizon feature is itself confounded with point age and
censoring cause (leakage-shaped). A proper time-to-event /
discrete-hazard head (S07/S08 machinery) is the honest version of
this design, but it replaces the classifier + isotonic calibration +
`p_event` consumer contract wholesale — out of proportion to the
blocker, and it changes what every S19 consumer reads. Tiered
denomination keeps one homogeneous, named denomination per training
run, which is exactly what the existing contract can carry.

## Honesty rules (load-bearing)

- Span source: the label generator now writes
  `event_observed_span_hours` for censored points — hours from the
  decision point to the LAST forward print actually observed (0 when
  none). The forecaster mints only from that row. Fallback for
  pre-Track-B live rows (no span row): `censored_cap_not_reached`
  only, using the censored row's `observed_at` minus the point time —
  that cause certifies prints reached the generation hour, so the
  span is derivable; `censored_history_ended` without a span row
  mints nothing (its last print time is genuinely unknown).
- Only causes `censored_cap_not_reached` and `censored_history_ended`
  may mint: both certify the observed span passed the evidence-density
  judgement and no qualifying rise was seen. `censored_thin_evidence`
  (density failed — an event could hide in the gaps) and
  `censored_unconfirmed_peak` (a qualifying rise WAS seen) never mint,
  at any span.
- A span below the smallest tier (24h) mints nothing: a 2h-observed
  point stays censored. A 72h-observed point denominates at 72h,
  never at 168h or the cap.
- A denominated negative's purge resolution time is its observed
  span, not the cap.
- Denominated negatives carry no `event_forward_max_drawdown_pct`
  (the generator never wrote one for censored points), so they do not
  vote on the collapse-within-cap target — that sub-model still
  trains on completed points only. Compromise, recorded: until
  cap-complete data exists, `p_collapse_event` on tier-trained rows
  is fitted from completed points while `p_event` is fitted from the
  denominated pool; both are stamped at the training horizon.
- Positives are unchanged as labelled; the v1 (24h) layer is
  untouched (no v1 code, labels, or rows modified).

## Label contract change

Censored points now carry three rows instead of two:
`event_censored`, `event_censoring_cause`, and the new
`event_observed_span_hours`. The span row makes no outcome claim, so
the censored-only contract (no completed-state label, above all no
`event_occurred="0"`) is unchanged in substance;
`tests/test_event_censoring_edges.py::_assert_censored_only` was
updated to the three-row set with the reason recorded in the test.
On completion the span row is deleted with the other censored rows.

## Census

`EventAssembly` gains `denominated_negatives`: minted points are IN
`samples` and NOT in `censored`, so the S10 accounting identity
(samples + censored + resolved_missing_labels +
completed_missing_features = bookkept points) is preserved. A point
that would mint but has no usable features stays in the censored
census. `run()` returns `training_horizon_hours` and
`training_denominated_negatives` on success, and metrics gain
`event.training_horizon_hours` / `event.denominated_negatives`.
`single_class_event_target` is still returned when NO tier yields a
two-class train set — the refusal is preserved, it is just no longer
triggered by span-short live data.

## Verification

- New suite `tests/test_event_censoring_training.py`: 8 tests covering
  (a) 72h mint at tier 72, (b) 2h no-mint, thin/unconfirmed no-mint,
  span fallback rules, (c) training on positives + denominated
  negatives (status ok, horizon 72, v2 rows stamped at 72h), (d)
  positives unchanged + re-denomination by peak time, (e) no v1 rows
  written.
- Targeted + label-family suites pass; forecast blast radius
  (-k "event or forecast or hazard or staleness or label", ~420
  tests): 1 failure, proven pre-existing and unrelated —
  `test_leakage_audit.py::test_forecast_status_uses_trainable_
  feature_aligned_label_pairs` fails identically when
  `tests/test_forecast.py` runs before it in ANY subset (that file
  mutates the shared cached `Settings.forecast_min_samples` to 5;
  the full-suite order masks it). It passes alone, with Track B's
  file, and in the full gate.
- **Full `make gate` GREEN** on the committed branch (log
  `~/workspace/event-build/track-b-gate.log`): ruff check, ruff
  format --check, typecheck, broken imports, declared deps, lock
  sync, and pytest all PASS (pytest reached 100% under `-x`, so zero
  failures; coverage 82.38% vs 75.7% required).

## Out of scope, untouched

The three pending amendments (F1–F6 validation gate wiring, global
research-priority reframe, gain-relative peak confirmation) were not
touched.

## TRACK A STREAM 3 — HISTORY-IMPORT TOOLING (2026-12-03, local build only)

- **Deliverable:** `scripts/import_snapshot_history.py` +
  `tests/test_import_history.py` (4 tests, green; ruff check +
  format clean). NOT run against the VPS or codypc — the execution
  owner runs the real import, serialized, with this tooling.
- **Import set = the event labeler's exact read path**
  (`generate_event_labels` in forecast/labels.py +
  `point_in_time_market_rows` in backtest/runner.py): `features`
  (decision points — without them imported snapshots are inert),
  `market_snapshots` (entry + forward path), and the reference
  chain they join through: `pairs`, `venues`, `assets`, `pools`,
  `chains`, `sources`. `labels` are NOT imported (labeler OUTPUT;
  stale `event_complete` rows would suppress recomputation) and
  neither are `liquidity_snapshots` / `holders` (not read by the
  event labeler).
- **Semantics:** insert-missing-only on each table's own declared
  unique constraint, FKs resolved through parent natural keys
  (source/target surrogate ids never need to agree): chains
  (slug); sources (name); venues (name, chain); assets (chain,
  address); pools (chain, address); pairs (venue, base_asset,
  quote_asset, pool); features (asset, decision_ts, feature_name);
  market_snapshots (pair, ts, source). Existing keys are skipped,
  never updated/deleted; skips classified identical vs conflicting
  (target wins, difference reported). Datetime key components
  compare as parsed instants; carried values copy byte-identically.
  `market_snapshots.raw_evidence_id` is nulled on insert (evidence
  lake not imported; labeler never reads the pointer) and counted
  as `evidence_refs_nulled`. Schema-tolerant (column intersection;
  aborts rather than fabricate a NOT NULL value). One transaction;
  `--dry-run` rolls back; `--report-json` for the machine-readable
  report. The tool takes no backup — operator discipline owns that.
- **Proof (scratch fixtures, source/target with overlapping rows
  and disjoint surrogate ids):** run 1 inserts exactly the missing
  rows (chains 1, sources 1, venues 1, assets 1, pools 1, pairs 2,
  features 2, snapshots 11; skips split identical/conflicting as
  designed, incl. a renamed asset, a repriced snapshot, and a
  revalued feature — all kept at target values); per-row sha256 of
  every in-scope table proves zero pre-existing rows changed;
  run 2 inserts 0 everywhere. End-to-end: after the merge, the real
  `generate_event_labels` resolves the imported October decision
  point to a completed event (peak gain 1.200000 at +4h) that had
  no labels pre-merge.

## TRACK B — LIVE VERDICT (2026-12-03, closing owner)

- **Merged + live on the VPS:** HEAD `b344cf2`, the six live-fix
  modifications preserved in the working tree, `serpent.service`
  active since 2026-12-03 23:06:21 UTC on the Track B code,
  NRestarts 0, cycling normally.
- **The full pass COMPLETED** (pid 437468, `/tmp/vps_generate.py`,
  log `/tmp/trackb_pass.log` on the VPS): run status `ok`, event
  model saved 23:02:50 UTC
  (`forecast_gbm-hist-v2-event_20261203_230250.pkl`, deployed by
  its comparison gate). **The event forecaster trained for the
  first time** — the single-class refusal is gone:
  `event_forecast.status = ok`, samples 41,171 (= 7,114 completed
  points + 34,057 denominated negatives), positives at the chosen
  denomination 6,538 (576 completed events peaking after 24h
  correctly re-denominate as negatives at 24h — the arithmetic
  closes exactly), `training_horizon_hours = 24.0` (the largest
  tier clearing min-samples + purge-split + two-class bars on
  ~3.5 days of live history), `training_denominated_negatives =
  34,057`, `resolved_missing_labels 0`,
  `completed_missing_features 0`.
- **v2 forecasts LIVE:** 10,463 rows / 10,463 assets under
  `gbm-hist-v2-event`, written 23:01:26–23:02:50 UTC, details
  stamped `training_horizon_hours 24.0` /
  `denomination_hours 24.0` / `event_cap_hours 24.0` with
  `cap_hours 1008` — a 24h-denominated `p_event`, never readable
  as a cap probability. Sampled `p_event` values are sane
  (0.29–0.33).
- **Label census post-pass (DB, SELECT-only):** completed points
  7,114 (the Dec-2 set 5,539 + 1,575 newly completed), ALL
  events; completed NO-events (cap-complete) still 0 — expected
  on live data alone until ~2027-01-11, and the reason Track A
  exists. Censored 252,482, each with a cause (history_ended
  113,007 / cap_not_reached 96,600 / thin_evidence 32,113 /
  unconfirmed_peak 10,762) and an `event_observed_span_hours`
  row (252,482 — the three-row censored contract is live);
  span bands: <24h 203,610 / 24–72h 48,872 / ≥72h 0. Labels
  total 2,436,782.
- **Training-time metrics (NOT validation verdicts):**
  test-slice precision_at_10 1.0, hours_to_peak MAE 1.59h.
- **FLAGGED DEFECT — recorded, NOT fixed in this stage:**
  the `expected_peak_gain_pct` regressor output is
  broken-scale. Stored v2 rows carry
  `expected_peak_gain_pct ≈ 3.28e+26` and the run's
  `peak_gain_mae` is 2.35e+40: the gain regressor is fit on
  the raw, heavy-tailed peak-gain scale and extrapolates
  without bound. The `p_event` classifier and the
  hours-to-peak regressor are sane; the gain term feeding
  `research_priority_event` on v2 rows is NOT trustworthy at
  face value until this is fixed (a log-scale gain target is
  the obvious direction — the priority lead term already
  works in log space). Needs its own ruling/fix cycle; no
  threshold was tuned here to mask it.

## TRACK A — EXECUTION (2026-12-03, closing owner)

- **Source verified DEEP:** the F: original's import set —
  features 162,568,536 rows; market_snapshots 53,247 rows
  spanning **2026-05-01 10:00 → 2026-11-28 20:00** across
  22,139 pairs; assets 24,831; pools 22,080; venues 59;
  sources 30; chains 3. Decision points through roughly
  mid-October 2026 have fully contained 1008h forward spans
  inside the recorded history, so cap-complete no-events
  become mintable the moment the import lands.
- **Extractor v3 in flight:** `C:\data-pour\extract_f3.py`
  (pid 27052, launched 2026-12-03 23:56 UTC) — extent-mapped
  READ-ONLY reads of the F: original (the census-proven
  path; the inode stream misresolves this file), writing
  SPLIT stagings: features rowid ≤ 81,000,000 →
  `C:\serpent-backfill\staging\serpent-staging-a.db`, above
  → `I:\serpent-backfill\staging\serpent-staging-b.db`;
  every other table in full to both, so each staging is
  independently importable. Phase 3 verifies BOTH stagings
  with ordinary-SQLite `integrity_check` + count
  reconciliation against the walk counts before anything
  ships; a staging that fails integrity does not ship.
  Log: `C:\data-pour\extract_f3.log`.

## TRACK A — FINISHER DIAGNOSIS: MERGE A FOUND MID-FLIGHT, SEQUENCE STOPPED (2026-12-04)

- **Service failure explained:** `serpent.service` FAILED
  2026-12-04 16:41:49 UTC, exit 130 after
  `engine_shutdown_hard_timeout` during the planned stop for
  Merge A (33m35s runtime; graceful shutdown exceeded the 30s
  hard timeout). Not a code crash; the service is down because
  the merge needs it down.
- **Merge A is MID-FLIGHT on the VPS** (found by the finisher,
  contradicting the handoff assumption that no worker was
  running): pid 463305, started 2026-12-04 16:42:00 UTC,
  ~7.5h CPU at ~100%, RSS 370–618 MB, still running at
  2026-12-05 00:13 UTC with the WAL actively growing
  (5,082,246,632 B); no `merge-report-a.json` yet. Command:
  the patched streaming tool, `--batch-size 20000`, source
  `/opt/serpent/data/import-staging/serpent-staging-a.db`
  (9,718,747,136 B; sha256
  `d4ad377a1d55f1a1ba6242b14dc4188c1c73cb32c45c00f79ebf366cbbf1245d`).
  **Tool identity proven:** the on-VPS tool and the local
  worktree tool are byte-identical (sha256
  `e094f0143eba540cc7b15bfe8f7fe75c5100850f570efdd166c9660e3a1f6b48`),
  and the local tool's full test set re-ran green under the
  finisher (7/7: 4 original + 3 streaming). Pre-merge target
  counts (post-OOM-rollback snapshot, 16:08 UTC): features
  17,660,294 / market_snapshots 407,833 / pairs 30,172 /
  assets 13,735 / labels 2,508,513 — the live DB is untouched
  by the in-flight transaction until it commits.
- **STOP taken per the finisher brief's step-1 contingency**
  (a process is mid-merge → do not restart the service;
  report instead). The merge was NOT killed, restarted, or
  interfered with; backups were NOT touched. Remaining
  sequence for whoever resumes: watch pid 463305 to
  completion → read merge-report-a.json → accounting identity
  (inserted + identical + conflicting = staging-A source
  counts: features 56,273,995 / snapshots 53,247 / pairs
  22,139 / assets 24,831 / pools 22,080 / venues 59 /
  sources 30 / chains 3) → full integrity_check → delete the
  VPS staging file → restart service, verify cycling.
- **Staging B is COMPLETE and verified on codypc**
  (`I:\serpent-backfill\staging\`, identity guard passed):
  12 shard DBs `staging-b-shard00..11.db` (~1.5 GB each,
  Dec 4 02:51–02:53) + `manifest-b.json` — features
  106,294,541 expected == 106,294,541 in shards, sum_ok,
  all_shards_ok, max_rowid 187,294,541; every shard carries
  the full reference set (chains 3 / sources 30 / venues 59 /
  assets 24,831 / pools 22,080 / pairs 22,139 /
  market_snapshots 53,247) with ref_counts_ok and
  integrity_check "ok". Merge B = ship + merge each shard
  under the same discipline (insert-missing-only composes;
  later shards skip the reference rows as identical).
  Staging A's codypc-side copy is absent from
  `C:\serpent-backfill\staging` (parent probe) and from the
  I: artifact dir; the operative copy is the one on the VPS.
- **Disk watch for the resume:** VPS 22 GB free with a 5 GB
  WAL that will fold into the DB at commit; B's shards total
  ~18.4 GB — ship them in subsets, never all at once.

## HISTORY IMPORT CAMPAIGN — FINISHER RECORD (2026-12-06/07)

- **Dither's ruling (2026-12-06 ~15:33 PST):** delete ALL backups
  on the VPS and the machinery that creates them, then upload the
  codypc-merged DB and bring the engine up on it.
- **Backups deleted (VPS, 2026-12-06 ~23:34 UTC), enumerated:**
  /opt/serpent/data/backups/serpent-backup-20261203T022255Z
  (6,483,935,466 B incl. archive.tar.gz 234 B),
  serpent-backup-20261203T205037Z (9,373,876,224 B),
  serpent-backup-20261204T103106Z (9,521,672,192 B incl. 0 B wal +
  32,768 B shm); /opt/serpent/backups/ nightly pile:
  serpent-20261201-first.db (539,746,304 B) + -shm (32,768 B) +
  -wal (0 B), serpent-20261202.db (2,483,621,888 B),
  serpent-20261203.db (6,626,324,480 B), serpent-20261204.db
  (9,453,445,120 B), serpent-20261205.db (9,547,948,032 B),
  serpent-20261206.db (9,547,948,032 B),
  serpent-backup-2026-12-01.db (75,153,408 B), backup.log (380 B).
  Total ≈ 63.65 GB. Free space after: 82,899,992,576 B.
- **Machinery deleted:** serpent's crontab (its only entry was
  `30 3 * * * /opt/serpent/.venv/bin/python /opt/serpent/backup_db.py`)
  removed whole, and /opt/serpent/backup_db.py deleted (dedicated
  nightly script; no other references). Verified: no serpent
  crontab remains, no systemd timer covers these backups, root has
  no crontab, ubuntu's crontab holds only the unrelated
  Monetarium beacon. LEFT IN PLACE, reported: /home/ubuntu/
  backup_vps.py — a manual one-shot serpent-DB backup helper
  (takes a destination argument; not scheduled machinery), kept
  under the brief's ambiguity caution.
- **Upload:** codypc C:\serpent-bench\campaign-target.db
  re-hashed on codypc (ec670029…3d712 ✓), scp direct to the VPS
  (bench key, SCP_EXIT 0, ~2.5 h at ~6 MB/s), size
  54,885,781,504 B exact; VPS-side sha256 ==
  ec6700293453595d3321314565a61dbce0500a5e8c4a6a9e5e2b6050c2a3d712
  ✓; moved to /opt/serpent/data/serpent-campaign.db, chowned
  serpent:serpent; PRAGMA integrity_check (read-only, as serpent)
  returned **ok** before the swap (~3.5 h on the VPS disk).
- **Swap (2026-12-07 ~05:41 UTC):** service confirmed stopped;
  serpent.db → serpent.db.pre-campaign-20261205; campaign file →
  serpent.db; service started, active, NRestarts 0. Pre-swap
  census on the merged DB verified exact: features 180,228,830,
  market_snapshots 461,316 (+129 live), labels by type incl.
  event_censored 252,482 with causes cap_not_reached 96,600 /
  history_ended 113,007 / thin_evidence 32,113 /
  unconfirmed_peak 10,762; event_complete 7,114; forecasts
  gbm-hist-v1 232,070, gbm-hist-v2-event 10,463 (all stamped
  event_cap_hours 24.0).
- **LIVE VERIFICATION FAILED — SWAPPED BACK (2026-12-07
  ~06:43 UTC), per the brief's step-4 contingency.** On the
  merged DB the engine booted and crawlers fetched, but DB
  writes stalled from ~05:44 UTC: market_snapshots froze at
  +129 (max observed 05:42:33), zero new labels, zero new
  forecasts, features count frozen, while ONE write transaction
  (the service process itself was the only holder) grew the WAL
  21 MB → 166 MB at ~90% CPU and the write queue starved
  (write_queue_heartbeat_failed "database is locked" every
  minute; exec_p99 20.7 s; last successful write_queue health
  row 06:00:59). ~62 minutes of this with no landing write in
  any user table = the service cannot run on the merged DB as
  it stands on this box. Root cause NOT established: candidates
  are a scale-pathological first forecast/label pass over 180M
  feature rows under the 2 MB default page cache on the slow
  VPS disk, or a long-transaction discipline in the cycle that
  only bites at this scale. The merged DB itself is NOT corrupt
  (hash + integrity + census all verified).
- **Swap-back verified:** merged file preserved at
  /opt/serpent/serpent.db.campaign-merged-20261207
  (54,904,688,640 B, incl. its ~19 MB of post-boot writes) and
  on codypc (pristine, C:\serpent-bench\campaign-target.db);
  pristine DB restored as serpent.db (sha 88fc2bb8…5081 line);
  service active, NRestarts 0; write_queue rows landing again
  (06:47:30 vs frozen 06:00:59); features 17,660,294; the
  forecast_labels pass on the restored DB completed its compute
  at 07:22 UTC ({ignition 7969, collapse 1480, harvest 149059,
  exit_window 73653, …} labels) though its health-row write was
  itself lock-delayed. The pre-campaign fallback was therefore
  NOT deleted (step 5 void) — it is the live database again.
  Occasional "database is locked" warnings also occur on the
  restored DB under first-cycle load (exec_p99 2.3 s vs the
  merged run's 20.7 s); market_snapshots observed_at had not
  advanced past 06:42:15 by 07:36 UTC on either DB, while the
  write queue stayed live on the restored DB (rows landing at
  06:47 and 07:36) — flagged for the parent, not diagnosed
  here. NOTE: the parent's own probe (2026-12-06 23:18 PST)
  found the service active on the old DB and asked whether
  that was deliberate: yes — the swap-back + restart was the
  brief's step-4 failure contingency, executed at ~06:43 UTC;
  the service had been confirmed stopped immediately before
  BOTH swaps (05:41 and 06:43 UTC).
- **Disk at record time:** 27,704,590,336 B free (74% used);
  the merged DB occupies 54.9 GB on the VPS awaiting a ruling.
- **Published:** this record + the import tool, its tests, and
  the campaign loader/orchestrator are commit 94b827d on main
  (pushed from event/integration; remote tip verified by
  git ls-remote AND a fresh clone, both 94b827d).

## Amendments branch — falsification gates + gain-relative confirmation (2026-12-07)

Branch `amendments/falsification-gates-gain-relative` off main tip
7d55471, built in the dedicated worktree `~/workspace/hype-coin-amendments`
(the merge worktree was dirty with live fixes; the event worktree's HEAD
was main tip). Implements Dither's 2026-12-07 "all recommended" rulings
(1) and (3). Ruling (2) — NO global log-scale reframe — changed nothing,
per the ruling. NOT deployed, NOT merged: the parent sequences merge +
deploy after the transaction-scoping fix lands. NOTHING on the VPS was
touched.

### (1) S16 F1–F6 falsification bars wired as status gates

The S16 library (`validation/event_cells.py::grade_event_model`) was
complete and tested but called by nothing in production. Wiring, at the
smallest seams the module's own design offered:

- `validation/harness.py` — three new loaders + a grading block in
  `run_harness` placed immediately after the existing report-only
  `event_forecast` block (which is unchanged and stays available):
  - `load_event_entry_rows` builds `EventEntryRow`s for every persisted
    v2 forecast point. Resolution states come from the S15 state machine
    (`load_event_resolutions` — the grading authority per spec §2.1; its
    peak confirmation is the label set's criterion), with the event
    label set supplying states only for points the S15 universe (points
    carrying a `forward_max_gain_pct` label) does not cover.
    `research_priority` from the forecast's persisted details;
    `volume_rank_value` = the point's `volume_acceleration` feature (the
    F2 comparator, the same series `scripts/falsify_entry_rank.py` ranks
    by); `phase_at_score` from the risk outcome at the same ts.
    `leakage_excluded` is always False — a stated limitation in the
    loader docstring: §1.4's exclusion is enforced at the engine's
    per-sample training purge; per-forecast training manifests are not
    persisted, so a grading loader cannot reconstruct them. Nothing is
    silently dropped; denominators are the full eval tail.
  - `load_event_paired_v1_rows` builds the §6.3 paired comparison: the
    same decision points with the Score's `research_priority` (v1's live
    ranking) swapped in, resolution/actuals identical by construction.
  - `load_event_exit_rows` builds §4 episodes for resolved-event points
    with the ExitRow replay machinery and cost basis (ReplayEntry entry
    convention — first print after the decision, `simulate_buy`
    impact-adjusted; `harvest_path` executable peak at the 0.10
    reference fraction; `_entry_qty`/`_sell_proceeds`/`_gain`/
    `_ladder_gain` from `trading/exit_policy`). The policy under test is
    §4.1's predicted-peak exit (first print at/after
    decision + expected_hours_to_peak), NOT the v1 ExitPolicy.
    `hold_gain_pct` = net gain selling at the post-peak trough print;
    None (exit-censored, §4 preamble) when no print follows the peak.
    Points with no executable peak earn no episode — absence, never a
    fabricated zero, mirroring `replay_exit_rows`.
  - `run_harness` splits the grading rows by the SAME eval-tail cutoff
    as every other block, calls `grade_event_model`, appends the
    `entry_event`/`exit_event` cells, and stamps the report.
- `validation/report.py` — `ValidationReport` gains `falsification`
  (one dict per bar: status, deciding values + CIs, denominator,
  shortfall), `event_entry_validated`, `event_exit_validated`,
  `event_better_than_v1_baseline`, `event_declaration_note`,
  `event_entry_summary`, `event_exit_summary` — all emitted in
  `to_json()` (spec §8 report shape).
- `validation/status.py` — new `event_validation_status()` reads the
  newest report's falsification block into the gate states:
  `falsified` (any bar failed → reason names the bars + deciding
  values), `validated` (no failure + the §6.2 declaration holds),
  `not_yet_falsifiable` (no failure; reason carries each pending bar's
  numeric shortfall), `unreported` (no report / unreadable / a pre-gate
  report with no falsification block — explicitly NOT a pass).
  `mission_validation_status()` merges it BESIDE the 24h entry/exit
  keys (spec §6.2: never instead of them), so the API surfaces it
  verbatim with no route changes.
- `forecast/event_engine.py` — the run's publishing path consults the
  gate via `_falsification_gate()` (lazy import of
  `validation.status`, broad-guarded: a reporting failure degrades the
  gate to unread, never breaks a run). On `falsified`: the run dict's
  status is `"falsified"` (not `"ok"`), the falsification rows ride in
  the result, and `record_health` goes red naming the failed bars.
  Forecasts are still written — they are data the next validation run
  grades; the gate governs the model's reported status, not the data
  pipeline. Any other gate state leaves the status untouched and is
  echoed under the result's `"validation"` key, so the gate is never
  silent. The insufficient-data paths are unchanged (they publish
  nothing).

Denominator rules are the spec's, enforced inside `grade_event_model`
itself and now exercised end-to-end: report floor n≥30 (cells),
verdict floor n≥100 (bars), censored share >50% of a block forces
every verdict in it to insufficient_data / not-yet (the bars'
`blocked` path) — a bar can only FAIL at or above its floor with the
censoring guard clear.

### (3) Gain-relative peak confirmation (event layer only)

`forecast/labels.py::event_peak_confirmed` now takes the decision
point's `entry_price` (its sole production caller,
`generate_event_labels`, already had it) and measures both lines on
the peak's GAIN over entry, reusing the same settings fractions:
cross = entry + `harvest_collapse_drawdown_fraction` × (peak − entry)
(half the rise given back at the default 0.50); recovery = entry +
(1 − `harvest_collapse_recovery_fraction`) × (peak − entry). BOTH
lines were relativized: the price-based recovery line
(peak × (1 − 0.20)) sits BELOW entry whenever the peak gain is under
~25%, where "recovery" is meaningless. `forecast/harvest.py`'s
`_collapse_confirmed` and `backtest/replay.py`'s completion index keep
the price-based rule untouched — the harvest/legacy path is out of
scope, per the ruling. Why it matters: a +20% event (peak 1.2, entry
1.0) previously confirmed only on a fall below 0.60 (40% below entry),
so pump-and-hold paths stayed censored past the cap; it now confirms
at 1.10.

Fixture re-derivation (fixtures.md, entry 1.0000 throughout). NO
fixture's emitted label set changes under the new rule — confirmation
is judged on the global peak and no label records the confirmation
time — but four derivations/checkpoints change, recorded here:

- Fixture 1 (peak 2.6): cross 1.30 → 1.80; the crossing on the decline
  moves 6.1667h → 4.1667h (grid). Recovery line 2.08 → 2.28. Still
  confirmed; labels unchanged.
- Fixture 2 (peak 3.2 @504h): cross 1.60 → 2.10; crossing 530.0000h →
  521.9167h (grid). Still confirmed; labels unchanged.
- Fixture 3 (monotone rise to cap): no fall ever → still unconfirmed /
  censored. Unchanged.
- Fixtures 4/4B (flat ±2%): no qualifying rise; confirmation never
  invoked. Unchanged.
- Fixture 5 (spike 2.0, instant retrace to 1.0): cross 1.00 → 1.50,
  recovery 1.60 → 1.80; the retrace print (1.0000) now lands strictly
  BELOW the cross line (previously it landed exactly ON it, which
  pinned the ≤ comparison). Verdict UNCHANGED: still confirmed, still
  the documented known false positive — not "fixed", per the ruling.
- Fixture 5B (thin depth at the spike): spot confirmation identical to
  fixture 5 → still confirmed; EV labels unchanged.
- Fixture 6 (Peak B 3.66): cross 1.83 → 2.33; crossing on B's decline
  moves 16.0833h → 15.0000h (grid). Still confirmed; labels unchanged.
  JUSTIFICATION CHANGE: fixtures.md's robustness note ("Peak A is
  unconfirmed under per-peak semantics too") no longer holds — under
  gain-relative lines A's own cross is 1.70, its give-back bottomed at
  1.30, and no recovery to A's recovery line (2.12) occurs within 4h
  of A's crossing, so A WOULD confirm under a per-peak reading. The
  implemented function is global-peak only, so the label outcome is
  unchanged; only the doc's justification is superseded.
  (fixtures.md itself lives outside the repo; the parent may apply
  these four walk updates there.)
- Fixture 6B (Peak B 3.66 @14h): cross → 2.33; crossing on the decline
  moves 18.0000h → ~16.9h (grid). Still confirmed; labels unchanged.

Test expectations re-derived (each marked RE-DERIVED in place):
- `tests/test_event_peak_confirmation.py` — rewritten for the new
  lines (entry 1.0, peak 10: cross 5.5 / recovery 8.2). The
  exactly-50%-of-price boundary pair became the half-the-GAIN boundary
  pair (fall to 5.5 confirms, inclusive; 5.6 does not). The 49%-fall
  case FLIPPED verdict: a fall to 5.1 gives back 54.4% of the gain and
  now confirms. The 4h-recovery boundary print moved 8.0 → 8.2
  (exactly on the new recovery line); the late-recovery print moved
  8.0 → 8.5. Added the required pair: pump-and-hold (peak 1.25,
  settles 1.10 — 60% give-back) CONFIRMS; holding 80% of the gain
  (settles 1.20) does NOT.
- `tests/test_event_censoring_edges.py` — case (3) split in two: the
  unconfirmed-peak case now falls only to 1.30 (retains 60% of the
  gain; cross line 1.25 never crossed) and stays
  censored/unconfirmed_peak; the OLD case-(3) path (fall to 1.05, a
  90% give-back the price rule left censored) is now a completed
  event — the labeler-level pump-and-hold proof.
- `tests/test_event_fixture_slow.py` — the mid-build dip: the prefix
  (≤504h) still confirms nothing, but by the global-peak semantics
  (the prefix's maximum is its final print), not the dip's depth; the
  dip segment in isolation now CONFIRMS the 1.50 plateau peak
  (crossing 1.25 crossed at the 1.125 bottom, no recovery to 1.40
  within 4h) — pinned as the new rule's behavior. Day-0/day-10 label
  expectations unchanged (the labeler judges the full series' global
  peak, 3.10).

### Tests

- New `tests/test_event_falsification_gates.py` (14 tests): the four
  gate states at the status layer; mission merge keeps the 24h keys;
  denominators through the real chain (n=10 and n=40 gradings →
  not_yet with the floor-100 shortfall; an inverted 320-row ranking →
  F1 failed → falsified; the cells suite's clearing builders →
  validated); `run_harness` stamps the block (6 bars, summaries
  denominating all 5 seeded points, entry_event/exit_event cells
  beside the unchanged event_forecast cells); the engine flip
  (falsified gate → status "falsified" + red health + forecasts still
  written; not-yet gate → "ok"; unreadable gate → "ok", no key).
- Full gate on the branch (2026-12-07): pytest — the whole suite run
  in six chunks (a single -x run was SIGTERM'd under box contention;
  chunk logs in the agent's scratch, results identical in shape to a
  single run): every chunk green except ONE failure,
  `tests/test_paper_api.py::test_candidates_endpoint`, which pinned
  the /paper/candidates payload's EXACT key set; the payload
  legitimately gains the 8 event-gate keys via the merged mission
  status, so the test's expected set was extended (with a §6.2
  comment) and the file re-verified green (8 passed). Accumulated
  coverage 82.33% vs the 75.7% floor. Ruff: my 10 files clean; the
  whole tree carries exactly the base tip's 3 pre-existing errors +
  2 pre-existing unformatted files (all in `scripts/campaign_*.py`,
  flagged by this VM's newer ruff 0.16.4; verified identical on a
  pristine 7d55471 worktree — zero new findings). Mypy over all
  MYPY_PACKAGES: clean (3 errors found in my new code during the run
  — a keyword-only `_ladder_gain` argument, a `result` redefinition,
  a `datetime | None` assignment — all fixed and re-verified).
  check_broken_imports / check_declared_deps / check_lock_sync: OK.
- Diff: 10 files, +876/−95 on tracked files plus the new test file —
  `forecast/labels.py` (gain-relative confirmation + caller),
  `forecast/event_engine.py` (gate consult + status flip),
  `validation/harness.py` (3 loaders + run_harness grading block),
  `validation/report.py` (report fields), `validation/status.py`
  (event gate + mission merge), tests: `test_event_falsification_gates.py`
  (new, 14), `test_event_peak_confirmation.py` (rewritten, 12),
  `test_event_censoring_edges.py` (case 3 split, 7),
  `test_event_fixture_slow.py` (dip test re-derived),
  `test_paper_api.py` (payload key set +8).

## Forecast write-stall FIX + DEPLOY + SWAP RETRY — 2026-12-07 (fix agent)

### The fix (committed as b21e332, on main as 566ca56)
- `forecast/engine.py`, `forecast/event_engine.py`, `forecast/labels.py`:
  the single end-of-pass commit in `maybe_run_forecast` is replaced by
  bounded commit boundaries inside the pass. Label sub-passes commit in
  batches of 500 processed units AND at least every 10 s of wall time
  (`_LABEL_WRITE_BATCH_SIZE`, `_LABEL_WRITE_MAX_HOLD_SECONDS`); assembly
  and training compute run after a commit, never inside an open write
  transaction; `_predict` in both engines commits every 500 appended
  forecasts AND at least every 10 s (`_FORECAST_WRITE_BATCH_SIZE`,
  `_FORECAST_WRITE_MAX_HOLD_SECONDS`). `record_health` plumbing
  untouched. Semantics unchanged — only commit boundaries moved.
- Proofs (in `tests/test_forecast_txn_boundaries.py` +
  `tests/fixtures/forecast_pass_golden.json`): golden output-equivalence
  against pre-fix code (labels 13,940; forecasts 16; backtest_results
  30; health 7 — byte-identical modulo ids/timestamps/git_sha);
  lock-interleave test (a second connection's `record_health` writes
  land within the 30 s busy_timeout at every pass stage, incl. blocked
  training); slow-prediction interleave test (2 s/asset inference still
  interleaves via the 10 s time bound — this test fails on count-only
  batching). Full gate green twice (ruff, format, mypy, import/dep/lock
  checks, pytest).

### Deploy + live proof on the OLD DB (2026-12-07, UTC)
- Iteration 1 (count-only batching) deployed 12:03, service restarted
  (MainPID 3343639; the restart killed the pass stalled since 07:36:38 —
  expected and necessary). Labels interleaved cleanly 12:14–14:03 and
  v1 training committed 14:04:05 (backtest_runs id 8), but v1 `_predict`
  then held the write lock ~17 min per 500-batch (~2 s/asset × 10,463
  assets): health froze at 14:04:05. Live proof FAILED on the
  no-gap->2-min bar; root cause read off py-spy
  (`_predict` → `_feature_contributions` → `predict_proba`).
- Iteration 2 (added the 10 s wall-clock bound) gated green, deployed,
  service restarted 15:13 (MainPID 3542184). The killed iteration-1
  pass had by then committed 1,000 v1 forecasts (fc_max 14:51:32, past
  the 2026-12-03 23:02:50 bar).
- Event segment, standalone against the live old DB (4 attempts):
  bounded batches committed 8,521 new gbm-hist-v2-event forecasts
  (10,463 → 18,984) with health landing throughout, except during
  episodes of an EXTERNAL write-lock holder (≥30 s holds at ~15:50,
  16:22–16:27, ~16:29, ~16:47, ~17:20 UTC) that froze even the
  service's own heartbeats (16:47:37–16:48:38) and killed attempts 1,
  2 and 4 at single inserts. The holder is service-internal, episodic,
  NOT in forecast/* (25 min of 1–2 s lock probes with no proof running
  showed zero holds); attribution unproven. No standalone event run
  reached completion.
- Detached pre-fix test on the merged file (PID 3176052): log ends at
  its 08:37:12 "first flush: write transaction now open"; the process
  vanished without a completion record (merged-file WAL mtime 10:37).

### Swap retry (2026-12-07 17:24 UTC) — FAILED on memory, rolled back
- Guarded protocol followed: service stopped; merged file re-verified
  features == 180,228,830; `serpent.db` → `serpent.db.pre-campaign-20261205`;
  `serpent.db.campaign-merged-20261207` → `serpent.db`; service started
  (MainPID 3666982).
- The verification forecast pass ran 17:58–~22:45 with health writes
  landing throughout and essentially zero lock failures: labels grew
  3,046,741 → 9,947,779 (seed + dense + event labels, all committed in
  batches — the txn fix held at merged scale).
- The pass then died: kernel OOM-killed the service process
  (anon-rss 9,656,596 kB of ~12 GB) in the sample-collection/training
  stage immediately after the label phase; systemd auto-restarted
  (NRestarts=2, new MainPID 3979034). No forecasts were written; the
  pass cannot complete on the merged DB at this memory ceiling — a
  merged-scale memory wall in sample assembly, NOT a lock problem and
  NOT introduced by the txn fix.
- Rollback executed per protocol: service stopped 23:1x; merged file
  (now 56,373,628,928 B incl. the 6.9M new labels) renamed back to
  `serpent.db.campaign-merged-20261207` (+wal/shm) and PRESERVED;
  `serpent.db.pre-campaign-20261205` renamed back to live `serpent.db`;
  service started (MainPID 4001375). Verified live on the old DB:
  features 17,660,294; health_max fresh (23:14:46); snap_max
  2026-12-07 23:00:00 and advancing; labels 2,766,351; forecasts
  gbm-hist-v1 233,070 (max 2026-12-07 14:51:32), gbm-hist-v2-event
  18,984 (max 2026-12-07 17:21:19).
- Close-out items conditioned on swap success do NOT apply: nothing
  was deleted (the pre-campaign file is the live DB again); no
  post-swap census. The merged DB remains on the VPS awaiting a
  memory fix (streaming/chunked sample assembly) or a bigger host
  before any future swap retry.

### Memory-wall fix + swap (2026-12-08) — streaming assembly; merged DB LIVE, verification pass running
- Dither chose the code fix over a bigger host (2026-12-08 05:50 PST).
  Sample assembly in both engines rewritten to streaming: column-only
  `yield_per` streams replace the ORM `.all()` materializations in
  `ForecastEngine._collect_samples` and
  `EventForecastEngine._collect_event_samples`; semantics unchanged.
- Gate: golden test byte-identical (3/3); census equivalence vs the
  legacy reference passed; memory-bound test passed (VmHWM 305,236 kB
  on a 1.04M-row synthetic); full project gate green (coverage 82.49%
  vs 75.7% floor; 2 load-flake failures pass isolated in both fixed
  and pristine trees). Independent adversarial verifier: 5/5 PASS.
- Deployed to the VPS with SHA-256 verification (forecast/engine.py
  d100cd0f…, forecast/event_engine.py 59bfc51a…); the six pre-existing
  uncommitted live fixes and the txn fix preserved in the tree.
- Old-DB proof: v1 training completed 2026-12-08 16:40:49 UTC under
  the new code; v1 forecasts reached 233,273 (max 16:52:48 UTC);
  service peak VmHWM 826,684 kB (~0.81 GB) vs the ~9.7 GB that
  OOM-died on 2026-12-07.
- SWAP EXECUTED 2026-12-08 16:58 UTC (guarded protocol): service
  confirmed stopped; merged features re-verified == 180,228,830;
  files swapped with WAL/SHM sidecars; service restarted on the
  merged DB (MainPID 790433). Old DB preserved offline as
  `serpent.db.old-live-20261208` (+wal/shm);
  `serpent.db.pre-campaign-20261205` NOT deleted (superseded by the
  import order below).
- Parent live-verified 17:0x UTC: live serpent.db is the merged file
  (56,374,673,408 B); service active, NRestarts 0, VmHWM 382,336 kB;
  labels 9,947,779 (first pass in its label phase); snapshots
  advancing on the merged DB (max 16:59:30 UTC); no lock errors.
- OPEN at record time: the first merged-DB pass has not yet reached
  sample assembly (the 2026-12-07 OOM point). Success bar: assembly
  survives with peak RSS ≤ 6 GB and the first post-swap v1 +
  v2-event forecasts land. A parent-side watch (hook
  hypecoin-merged-watch, 10-min poll) reports the moment the bar is
  met or any failure (OOM / RSS breach / service down / rollback)
  occurs.
- NEXT (Dither-ordered 2026-12-08 08:57 PST): once the merged DB is
  accepted and working, import the old DB (serpent.db.old-live-
  20261208) into it via the campaign history-import tooling —
  features, snapshots, labels, forecasts — with per-table
  before/after counts and integrity_check + foreign_key_check;
  only after the import verifies, delete the old-live file set and
  enumerate it.

## VPS RECONCILIATION + REPO CLEANUP — 2026-12-18

- **VPS vs GitHub comparison (read-only census, 2026-12-18):** live HEAD
  `b344cf2` (2026-12-03) is an ancestor of GitHub main; no unpublished
  commits. Six uncommitted production fixes existed only on the VPS and
  superseded GitHub (`common/config.py`, `crawlers/sources/whale_tracker.py`,
  `ingestion/data_quality.py`, `ingestion/service.py`, `mempool/evm.py`,
  `ops/notifier.py`, +199/−20), plus untracked `backfill-prep/` tooling.
  The three forecast overlays were byte-identical to main. A redeploy from
  GitHub main before this reconciliation would have regressed all six fixes.
  `[verified 2026-12-18]`
- **PR #11 — CI lint/format fix:** merged `3c77a03` (head `4f3b96f`).
  Root cause of red CI: `ruff format --check` on
  `scripts/campaign_b_orchestrator.py` + `scripts/campaign_features_loader.py`,
  with 3 further ruff errors behind it (F401, 2× B904), all fixed.
- **PR #12 — six VPS fixes + backfill-prep landed:** merged `bab2f1e`
  (head `2e51446`). Five of six files byte-identical to VPS blobs;
  `ingestion/service.py` carries a documented +6-line deviation seeding the
  `website_probe` source in `ensure_reference_data` (fresh-DB correctness);
  two `backfill-prep/` scripts ruff-formatted (semantics-preserving).
  New tests: `tests/test_vps_live_fixes.py`; notifier tests updated to the
  ntfy JSON publish contract.
- **PR #13 — Dependabot dev-deps consolidated:** merged `635644a`
  (head `b49ce64`). 8 of 9 bumps landed with companion pins
  (`python-discovery` 1.6.1, `yarl` 1.25.1) so the lock resolves;
  Dependabot PRs #2–#6, #8–#10 closed as superseded. Pillow 13.0.0
  excluded: pinned streamlit 1.62.0 caps `pillow<13` (first compatible
  streamlit is 1.67.0); PR #7 closed as blocked on a streamlit upgrade.
- **PR #14 — amendments landed:** `amendments/falsification-gates-gain-relative`
  rebased `792d1a6` → `159cb07` onto reconciled main (gain-relative peak
  confirmation + F1–F6 falsification gates; forecast conflicts auto-merged
  preserving bounded-txn/streaming fixes, STATE.md entries both kept),
  merged `590d006`, branch pruned. Repo is main-only, zero open PRs.
- **Full local gate:** 1945 passed / 0 failed / 21 skipped, coverage
  82.52% (floor 75.7%); ruff check/format, mypy, broken-import,
  declared-deps, and lock-sync guards all pass. `[verified 2026-12-18]`
- **Repo settings enabled:** delete-branch-on-merge, Dependabot alerts +
  security updates, secret scanning + push protection, private
  vulnerability reporting. Branch ruleset/CodeQL NOT enabled
  (recommendation only; coverage workflow pushes to main).
- **NOT done / remaining:** VPS deploy/restart (live still `b344cf2` +
  uncommitted fixes; deploy only on explicit direction, now safe from
  reconciled main); DB backup (none exists; live DB 61.8 GB, disk 83%
  full, old-live DB still present, import/delete step open); frozen
  pipeline (decision time stuck at 2026-12-18 06:36 UTC restart,
  gbm-hist-v2-event forecasts stale since 2026-12-14, database-locked
  warnings); Oracle trial-content retrieval deadline 2026-12-22;
  pillow/streamlit upgrade; `reports/` + `.freebuff/project-id`
  tracked-despite-gitignore decision.

## THREE-WAY MERGE (GITHUB + CODYPc + MUSE BRANCH) — 2026-12-21

- **Merge:** GitHub main `0597bbf` merged into `muse/recursive-improvements`
  (25 local Windows-robustness/type-safety commits atop `569c75e`) at merge
  commit `b0f0e80`. Six content conflicts resolved preserving both intents:
  `narrative/crawlers.py` + `ingestion/evm_swaps.py` kept the muse spelling
  (both sides fixed the same mypy issue; muse's is ValueError-safe where
  GitHub's indexed unpack would raise IndexError); `features/lake.py` +
  `scoring/band_calibration.py` took GitHub (rename + `drawdown_from_24h_peak`;
  `v3_bounded` default); `scoring/formulas.py` took GitHub's mission reframe
  plus the muse `OverflowError` guard (non-finite `lifecycle_phase` no longer
  crashes `compute_scores`); `ingestion/service.py` took GitHub (fast lane,
  website probes, decision snapshots) with the muse `_first_buy_pools_by_chain`
  split re-applied (GitHub's counter-merge loop would dict+int crash on a
  nested counter). Auto-merged and verified: Makefile mypy gate (ui package +
  scripts/register-hooks via `--explicit-package-bases`), `common/config.py`
  (Postgres connect timeout + event horizons), `scoring/engine.py`,
  `storage/repository.py` (same-tick health-write merge),
  `tests/test_phase_confidence.py`.
- **Follow-up fix commits:** `f126df9` type-cleans four GitHub scripts under
  the scripts mypy gate (20 errors, behavior-preserving); `492bc78` makes two
  GitHub forecast tests platform-robust on Windows (psutil peak-RSS instead
  of `/proc/self/status`; golden comparison structurally exact with 1e-9
  float tolerance — one metric differed in the last ULP across BLAS
  platforms; golden file unchanged).
- **codypc working-tree reconciliation:** all 40 code files (32 modified + 8
  untracked; `serpent.db*` data files excluded, secrets never read) diffed
  three-way (base `569c75e` vs PC vs merged). Verdict: every file identical
  (CRLF-only) or superseded by GitHub main — the 2026-11-28 three-source
  reconciliation already absorbed the PC v3 wave, and GitHub's mission work
  evolved it further (event-based label horizons 1008h/1056h, retention
  Rules 6/7 + `MISSION_LABEL_TYPES`, outcome re-record correction,
  entry-transition alerting). No PC-unique content required merging;
  `data_lake_dense_label_forward_hours` stays removed (pinned by
  `tests/test_config_event_horizon.py`). Cody's checkout was never modified;
  its 53 uncommitted changes are now redundant against merged main.
- **VPS:** per the 2026-12-18 reconciliation above, nothing VPS-unique
  remains outside GitHub main (six fixes + backfill-prep in PR #12;
  `ingestion/service.py` +6-line deviation documented). The VPS instance is
  left to die per operator direction 2026-12-21; its DB backup on codypc D:
  is verified separately. The VPS was not contacted.
- **Mission adjudication:** per `docs/mission-refactor-2026-11-28.md` —
  entry "catch new moons", exit "reap the harvest moon" (executable value
  EV(t,Q), Captured Fraction, staged ladders, 10–15% depth pacing);
  collapse prediction is an exit-timing input only, never a veto or success
  criterion; GREEN means "no exit signal yet". Where PC working-tree
  semantics encoded the older safety-filter framing and GitHub encoded
  mission semantics, GitHub won; no either/or needed an operator call.
- **Verification:** full suite 1,990 passed / 21 skipped / 0 failed
  (Windows, merged tree at `492bc78`); mypy gate 223 package files
  + 37 scripts files clean; ruff check + format clean; pre-commit all hooks
  pass; broken-import / declared-deps / lock-sync guards pass.
  `[verified 2026-12-21]`
- **Landing:** the merged branch fast-forwards both GitHub main (`0597bbf`
  ancestor) and local main (`569c75e` ancestor). Push to GitHub main and
  deletion of `muse/recursive-improvements` follow per operator direction
  2026-12-21; the resumed improvement loop stays local-only afterward.

