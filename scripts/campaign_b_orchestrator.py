"""Merge B orchestrator: shards 01..11, gated per shard.

Per shard: doctored copy (features emptied) -> official tool run for
refs+snapshots (accounting identity asserted from its report JSON) ->
features_loader run (inserted asserted == manifest count). Any failure
aborts the loop with a named reason; nothing is skipped silently.
"""

import json
import sqlite3
import subprocess
import time

PY = r"C:\Program Files\Python312\python.exe"
BENCH = r"C:\serpent-bench"
TARGET = BENCH + r"\campaign-target.db"
STAGING = r"I:\serpent-backfill\staging"

MANIFEST = {
    1: 8857890,
    2: 8857879,
    3: 8857879,
    4: 8857881,
    5: 8857861,
    6: 8857895,
    7: 8857872,
    8: 8857884,
    9: 8857879,
    10: 8857872,
    11: 8857851,
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, timeout, label):
    log(f"RUN {label}")
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"{label} exit {p.returncode}: {p.stdout[-1500:]} {p.stderr[-1500:]}")
    return p.stdout


def main():
    for nn, expected_features in MANIFEST.items():
        tag = f"b{nn:02d}"
        shard = STAGING + rf"\staging-b-shard{nn:02d}.db"
        doctored = BENCH + rf"\shard{nn:02d}-nofeatures.db"
        t0 = time.time()

        out = run([PY, BENCH + r"\mkdoctored.py", shard, doctored], 1200, f"{tag} mkdoctored")
        if "features=0" not in out:
            raise RuntimeError(f"{tag} doctored copy wrong: {out}")

        refs_json = BENCH + rf"\campaign-report-{tag}-refs.json"
        run(
            [
                PY,
                BENCH + r"\import_snapshot_history.py",
                "--source",
                doctored,
                "--target",
                TARGET,
                "--cache-gb",
                "20",
                "--report-json",
                refs_json,
            ],
            2400,
            f"{tag} refs tool run",
        )
        rep = json.load(open(refs_json))
        if rep["foreign_key_violations"] != 0:
            raise RuntimeError(f"{tag} refs FK violations: {rep['foreign_key_violations']}")
        for tname, t in rep["tables"].items():
            ident = t["inserted"] + t["skipped_identical"] + t["skipped_conflicting"]
            if ident != t["source_rows"]:
                raise RuntimeError(f"{tag} refs accounting identity FAIL on {tname}: {t}")
            if tname != "features" and t["inserted"] != 0:
                raise RuntimeError(f"{tag} refs unexpected insert in {tname}: {t}")
        if rep["tables"]["features"]["source_rows"] != 0:
            raise RuntimeError(f"{tag} doctored source features not empty")

        feat_json = BENCH + rf"\campaign-report-{tag}-features.json"
        run(
            [
                PY,
                BENCH + r"\features_loader.py",
                "--source",
                shard,
                "--target",
                TARGET,
                "--cache-gb",
                "20",
                "--report-json",
                feat_json,
            ],
            3600,
            f"{tag} features loader",
        )
        frep = json.load(open(feat_json))
        ft = frep["tables"]["features"]
        if ft["inserted"] != expected_features or ft["source_rows"] != expected_features:
            raise RuntimeError(f"{tag} features count mismatch: {ft} expected {expected_features}")
        log(
            f"SHARD {tag} OK features_inserted={ft['inserted']} "
            f"target_total={frep['target_features_total']} elapsed={time.time() - t0:.0f}s"
        )

    c = sqlite3.connect(f"file:///{TARGET.replace(chr(92), '/')}?mode=ro", uri=True)
    total = c.execute("SELECT COUNT(*) FROM features").fetchone()[0]
    log(f"B_LOOP_DONE features_total={total}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"B_LOOP_ABORT: {exc}", flush=True)
        raise SystemExit(3) from None
