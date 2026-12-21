# Event-Based Build — Deploy Runbook (2026-12-02)

Rehearsed procedure for deploying the event-based forecasting build
(model version `gbm-hist-v2-event`, migration `0044`) to the production
VPS. Follow it in order; every step names its verify. Do not improvise
around the merge step — the VPS tree is not a clean checkout.

Design reference: `docs/event-based-forecasting-2026-12-02.md`.

---

## 0. Topology — the facts this runbook is built on

| Fact | Value |
|---|---|
| Source repo (this VM) | `~/workspace/hype-coin-merge` (working worktree for this build: `~/workspace/hype-coin-event`) |
| GitHub remote | `git@github.com:kingcinder/Hype-Coin-Predictive-Engine.git`, branch `main` |
| Push path | Direct from this VM, via the repo deploy key (`~/.ssh/id_ed25519_github_hypecoin`). No codypc relay. |
| VPS | `141.148.152.198` (Oracle, user `ubuntu`) |
| VPS code | `/opt/serpent` |
| VPS git origin | **A local bundle file** — `/home/ubuntu/hype-coin-575cef3.bundle`. The VPS does **not** pull from GitHub. Updates ship as a *new bundle*. |
| VPS access | **Only** via the vps.py driver (stock ssh gets RST through the egress proxy): `~/workspace/vps-measure-venv/bin/python ~/workspace/vps-tools/vps.py run '<cmd>' <timeout>` — plus its `put`/`get` subcommands for file transfer. |
| VPS service | `serpent.service` (systemd) |
| VPS database | SQLite at `/opt/serpent/serpent.db` |
| New model version | `gbm-hist-v2-event` (v1 `gbm-hist-v1` is untouched throughout) |
| New migration | `0044_forecast_event_columns` — adds nullable `forecasts.p_event` + `forecasts.expected_peak_gain_pct`. Additive only; no backfill. |

Every VPS command below is run through the driver, abbreviated as:

```bash
VPS() { ~/workspace/vps-measure-venv/bin/python ~/workspace/vps-tools/vps.py run "$1" "${2:-120}"; }
```

---

## 1. Pre-flight (this VM)

1. The build is committed and the gate/tests for the event build pass
   locally.
2. Tracked tree clean in the worktree you are releasing from:

   ```bash
   cd ~/workspace/hype-coin-event && git status --porcelain --untracked-files=no
   # expect: no output
   ```

3. Push `main` to GitHub from the VM repo (deploy key):

   ```bash
   cd ~/workspace/hype-coin-merge && git push origin main
   git rev-parse HEAD   # record this SHA — it is the release SHA
   ```

## 2. Build the release bundle (this VM)

```bash
cd ~/workspace/hype-coin-event
bash scripts/build_release_bundle.sh main
```

The script (committed in this repo):

- resolves the ref (default `main`) and **warns** if tracked files have
  uncommitted changes (a bundle ships committed history only);
- writes `~/workspace/event-build-release/hype-coin-<shortsha>.bundle`
  via `git bundle create` — outside the worktree on purpose; **never
  commit a bundle**;
- runs `git bundle verify` + `git bundle list-heads`;
- prints the bundle's **sha256** and **size**.

It does **not** push or copy anything anywhere. Record the printed
sha256 — you will check it again on the VPS after transfer.

## 3. Ship the bundle to the VPS

Copy the bundle to the VPS with the driver's `put` (the only sanctioned
transfer path):

```bash
~/workspace/vps-measure-venv/bin/python ~/workspace/vps-tools/vps.py \
  put ~/workspace/event-build-release/hype-coin-<shortsha>.bundle \
      /home/ubuntu/hype-coin-<shortsha>.bundle
```

Verify the copy landed intact:

```bash
VPS "sha256sum /home/ubuntu/hype-coin-<shortsha>.bundle && ls -l /home/ubuntu/hype-coin-<shortsha>.bundle"
# sha256 MUST equal the value printed by build_release_bundle.sh
```

## 4. Merge on the VPS — NEVER checkout / reset

### Why merge-only

The VPS working tree at `/opt/serpent` carries **live local
modifications** that are not in GitHub and must survive every deploy:

- Modified (tracked): `common/config.py`,
  `crawlers/sources/whale_tracker.py`, `ingestion/data_quality.py`,
  `ingestion/service.py`, `mempool/evm.py`, `ops/notifier.py`
- Untracked: `backup_db.py`, `backfill-prep/`, `.env.bak-*`

A `git checkout`, `git reset --hard`, or a fresh clone over the tree
would destroy those operational fixes. The deploy is a **fetch +
merge**, and conflicts are resolved **by hand, preserving the VPS
operational fixes**.

> ⚠️ **Do NOT run `deploy/update.sh` on the VPS.** As shipped it does
> `git fetch origin` + `git checkout` + `git pull --ff-only` — all three
> contradict this topology (bundle origin, merge-only). It is written
> for a clean GitHub-tracking checkout, which the VPS is not.

### Steps

1. Snapshot the pre-deploy state (so rollback in §8 is mechanical):

   ```bash
   VPS "cd /opt/serpent && git -c safe.directory=/opt/serpent status --porcelain && git -c safe.directory=/opt/serpent rev-parse HEAD"
   # save this output; the HEAD SHA is the pre-deploy SHA
   ```

2. Take a DB backup before anything touches the schema (SQLite backup
   API, not a bare `cp` of a live DB):

   ```bash
   VPS "cd /opt/serpent && sudo -u serpent .venv/bin/python scripts/backup.py" 300
   # or the start-engine.sh snapshot path; confirm a fresh file exists under the backup dir
   ```

3. Fetch the new bundle into the VPS repo (this changes no files):

   ```bash
   VPS "cd /opt/serpent && git -c safe.directory=/opt/serpent fetch /home/ubuntu/hype-coin-<shortsha>.bundle main"
   ```

   (`-c safe.directory=/opt/serpent` is required — the tree is owned by
   the `serpent` service user and git otherwise refuses with a
   dubious-ownership error.)

4. Merge the fetched head:

   ```bash
   VPS "cd /opt/serpent && git -c safe.directory=/opt/serpent merge FETCH_HEAD"
   ```

5. **Conflicts:** expected where the event build and the VPS local fixes
   touch the same files (most likely `common/config.py`,
   `ingestion/service.py`, `ingestion/data_quality.py`). Resolve each
   one by hand:
   - Keep the VPS operational fix **and** apply the incoming change —
     never take one side wholesale (`--ours`/`--theirs` on a whole file
     is forbidden for the six locally-modified files above).
   - `git -c safe.directory=/opt/serpent add <file>` each resolved file,
     then complete the merge commit.
   - After the merge, re-check the survivors:

     ```bash
     VPS "cd /opt/serpent && git -c safe.directory=/opt/serpent status --porcelain && ls backup_db.py backfill-prep/ && ls .env.bak-* | head"
     # the six modified files' local fixes present in the merged tree;
     # untracked backup_db.py, backfill-prep/, .env.bak-* all still there
     ```

## 5. Migration 0044 — how it is applied on the VPS

**What the repo actually does (verified in source):** migrations are
applied **automatically at boot**. `storage/database.py::run_migrations()`
runs `alembic upgrade head` (config `storage/alembic.ini`), and it is
called from both boot paths — `engine/run.py::_bootstrap()` (combined
engine, `python -m engine`) and `ingestion/worker.py::main()`. It is
existence-guarded and idempotent, and a migration failure logs a warning
rather than blocking boot — which is exactly why the explicit verify in
step 3 below is mandatory, not optional. The shipped deploy scripts
(`deploy/install.sh`, `deploy/update.sh`, `Makefile` migrate target)
also run the equivalent CLI form:
`"$PREFIX/.venv/bin/alembic" -c storage/alembic.ini upgrade head`.

**Procedure:**

1. Restart the service — boot applies 0044:

   ```bash
   VPS "sudo systemctl restart serpent.service && sleep 5 && sudo systemctl is-active serpent.service"
   # expect: active
   ```

2. If the verify in step 3 shows the migration did **not** land (boot
   warning swallowed it), apply it manually — the explicit step:

   ```bash
   VPS "cd /opt/serpent && sudo -u serpent .venv/bin/alembic -c storage/alembic.ini upgrade head" 300
   ```

   (Bare form without the config path, run from `/opt/serpent`, is the
   same command the task sheet records: `cd /opt/serpent && .venv/bin/alembic upgrade head`.
   Prefer the `-c storage/alembic.ini` form above — it is the repo's own
   deploy-script form and does not depend on cwd discovery.)

3. **Verify** — the alembic stamp and both new columns must be present:

   ```bash
   VPS "cd /opt/serpent && sudo -u serpent sqlite3 serpent.db \"SELECT version_num FROM alembic_version; PRAGMA table_info(forecasts);\""
   # expect: version_num = 0044_forecast_event_columns
   #         forecasts columns include p_event and expected_peak_gain_pct (both nullable)
   ```

   Do not proceed to §6 until this verify passes.

## 6. Full forecast pass (proven procedure)

The one-shot full pass runs `ForecastEngine().run()` directly via
`/tmp/vps_generate.py` (already staged on the VPS; it opens a
`SessionLocal`, runs the engine, commits, and prints the result JSON).
`ForecastEngine.run` also invokes the event layer additively, so this
one pass produces both v1 and v2 (`gbm-hist-v2-event`) rows.

> ⚠️ **Known trap:** the bare form without `PYTHONPATH` —
> `sudo -u serpent /opt/serpent/.venv/bin/python /tmp/vps_generate.py` —
> **dies on a `pump_physics` import**. The working form sets
> `PYTHONPATH=/opt/serpent` explicitly. Do not "simplify" it away.

```bash
# 1. Stop the service first — the pass is a writer; never run it against a live engine.
VPS "sudo systemctl stop serpent.service && sudo systemctl is-active serpent.service || true"
# expect: inactive

# 2. The pass (long — give it a generous driver timeout).
VPS "cd /opt/serpent && sudo -u serpent env PYTHONPATH=/opt/serpent /opt/serpent/.venv/bin/python /tmp/vps_generate.py" 1800
# expect: FORECAST RUN RESULT JSON printed; note the forecast counts

# 3. Start the service again and confirm health.
VPS "sudo systemctl start serpent.service && sleep 5 && sudo systemctl is-active serpent.service"
# expect: active
```

If step 2 fails, **still run step 3** — never leave the service stopped
— then diagnose from the error output.

**Honest expectation at first deploy:** the VPS has only collected
snapshots since 2026-11-30, so most event decision points are still
censored and the v2 gate (`forecast_event_min_samples` = 30 completed
samples) may legitimately report `insufficient_data` and write **zero**
v2 forecasts, with the `forecast_event` health row saying so. That is
the machinery working under censoring, not a deploy failure. What must
NOT happen: an exception, a missing health row, or v1 forecasts
regressing.

## 7. Post-deploy census (verify before declaring done)

Run against the VPS DB:

```bash
VPS "cd /opt/serpent && sudo -u serpent sqlite3 -header -column serpent.db \"<QUERY>\""
```

1. **Forecasts by model version** — v1 still present, v2 present (or
   legitimately zero per §6's gate note, with the health row to prove
   it):

   ```sql
   SELECT model_version, COUNT(*) AS rows, MIN(decision_ts) AS first_ts,
          MAX(decision_ts) AS last_ts,
          SUM(p_event IS NOT NULL) AS with_p_event,
          SUM(expected_peak_gain_pct IS NOT NULL) AS with_peak_gain
   FROM forecasts GROUP BY model_version ORDER BY model_version;
   ```

2. **Event label census** — completed events vs completed no-events vs
   censored (mirrors `validation.harness.load_event_label_census`):

   ```sql
   SELECT label_type, label_value, COUNT(*) AS n
   FROM labels
   WHERE label_type IN ('event_complete', 'event_censored', 'event_occurred')
   GROUP BY label_type, label_value ORDER BY label_type, label_value;
   ```

   Read as: `event_complete=1` points split by `event_occurred` into
   completed events (`1`) and completed no-events (`0`);
   `event_censored=1` is the still-open population. At first deploy,
   censored ≫ completed is expected and correct.

3. **Health rows** — the latest `forecast` (v1) and `forecast_event`
   (v2) rows from the pass:

   ```sql
   SELECT component, ts, state, error_count, message
   FROM system_health
   WHERE component IN ('forecast', 'forecast_event')
   ORDER BY ts DESC LIMIT 10;
   ```

   Expect fresh rows timestamped at the §6 pass; `forecast_event` state
   `ok`, or a state/message that explicitly says `insufficient_data`
   with the completed-sample count.

Deploy is **done** only when: service active, §5 verify passed, §6
result JSON seen, and all three census queries return sane rows.

## 8. Rollback

The v2 layer is additive and version-separated, so rollback never has
to touch v1.

1. **Code:** revert the deploy merge on the VPS:

   ```bash
   VPS "cd /opt/serpent && git -c safe.directory=/opt/serpent revert -m 1 <deploy-merge-sha>"
   ```

   (Use the merge commit created in §4. If the merge is not yet
   committed / is mid-conflict: `git -c safe.directory=/opt/serpent merge --abort`
   instead.) The six VPS-local files keep their operational fixes —
   a revert of the merge does not remove pre-merge local state; verify
   with `git status --porcelain` and the untracked-file check from §4
   step 5. **Never** `reset --hard` to the pre-deploy SHA as a shortcut:
   that would silently discard any local change made after the snapshot.

2. **Data:** delete only the v2 rows:

   ```sql
   DELETE FROM forecasts WHERE model_version = 'gbm-hist-v2-event';
   -- optional, if event labels should also go:
   DELETE FROM labels WHERE label_type LIKE 'event\_%' ESCAPE '\';
   ```

3. **Schema:** downgrade 0044 (drops the two nullable columns; v1 rows
   never wrote them, so nothing v1 is lost):

   ```bash
   VPS "cd /opt/serpent && sudo -u serpent .venv/bin/alembic -c storage/alembic.ini downgrade 0043_features_retention_runs" 300
   VPS "cd /opt/serpent && sudo -u serpent sqlite3 serpent.db \"SELECT version_num FROM alembic_version;\""
   # expect: 0043_features_retention_runs
   ```

   The §4 step-2 DB backup is the fallback if any of the above behaves
   unexpectedly — restore it only with the service stopped.

4. Restart and re-verify:

   ```bash
   VPS "sudo systemctl restart serpent.service && sleep 5 && sudo systemctl is-active serpent.service"
   ```

   Re-run census query 1: only `gbm-hist-v1` rows remain, counts
   unchanged from pre-deploy. **v1 is untouched throughout rollback** —
   its rows, labels, metrics, and model files were never modified by
   the v2 deploy in the first place.

---

## Appendix — one-page checklist

- [ ] Gate/tests pass locally; tracked tree clean
- [ ] `git push origin main` from `~/workspace/hype-coin-merge`; release SHA recorded
- [ ] `scripts/build_release_bundle.sh main` → bundle path + sha256 + size recorded
- [ ] Bundle `put` to `/home/ubuntu/` on the VPS; sha256 re-verified there
- [ ] Pre-deploy `git status` + HEAD SHA snapshotted; DB backup taken
- [ ] `git fetch <bundle> main` + `git merge FETCH_HEAD` (safe.directory set)
- [ ] Conflicts hand-resolved preserving VPS fixes; untracked survivors checked
- [ ] Service restarted; alembic stamp = `0044_forecast_event_columns`; both columns present
- [ ] Full pass: stop → `PYTHONPATH=/opt/serpent … /tmp/vps_generate.py` → start
- [ ] Census: forecasts by version · event labels · `forecast`/`forecast_event` health rows
