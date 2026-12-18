#!/usr/bin/env bash
# Fresh Hype-Coin validation report — ready-to-fire, staged 2026-12-01.
# Runs the canonical producer: validation/cli.py via `python -m validation`.
# Read-only against engine tables (SELECT-only harness; see cli.py/harness.py).
# Default output: reports/validation-<generated_at_utc, ':' stripped, '+'->'_'>.json
# Extra args pass through, e.g. run-validation.sh --min-samples 30
set -euo pipefail
cd /opt/serpent
out="$(/opt/serpent/.venv/bin/python -m validation --db /opt/serpent/serpent.db "$@")"
echo "$out"
echo "NEWEST_REPORT: $(ls -t reports/validation-*.json | head -n 1)"
