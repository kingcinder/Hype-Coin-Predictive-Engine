#!/usr/bin/env bash
# Build a release bundle for shipping this repo to the VPS.
#
# The VPS checkout at /opt/serpent has a LOCAL BUNDLE FILE as its git
# origin (/home/ubuntu/hype-coin-575cef3.bundle), not GitHub — so a
# release is a new bundle file, created from the pushed ref, copied to
# the VPS, and MERGED there (never checkout/reset; the VPS tree carries
# live local modifications that must survive). See
# docs/event-deploy-runbook-2026-12-02.md for the full procedure.
#
# This script ONLY creates and verifies the bundle locally. It does not
# push, copy, or contact any other machine.
#
# Usage:
#   scripts/build_release_bundle.sh [ref]        # default ref: main
#
# Output:
#   ~/workspace/event-build-release/hype-coin-<shortsha>.bundle
#   (outside the worktree on purpose — bundles are artifacts, not source)
set -euo pipefail

REF="${1:-main}"
OUT_DIR="${EVENT_RELEASE_DIR:-$HOME/workspace/event-build-release}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# The ref must resolve before we do anything else.
if ! git rev-parse --verify --quiet "$REF^{commit}" >/dev/null; then
    echo "error: ref '$REF' does not resolve to a commit in $REPO_ROOT" >&2
    exit 1
fi
SHORTSHA="$(git rev-parse --short=12 "$REF")"
FULLSHA="$(git rev-parse "$REF")"

# Tracked-tree cleanliness: a bundle captures committed history only, so
# uncommitted tracked changes would silently NOT ship. Warn loudly (the
# operator may be bundling a ref other than the working tree on purpose),
# but do not refuse — untracked files never block.
DIRTY="$(git status --porcelain --untracked-files=no)"
if [ -n "$DIRTY" ]; then
    echo "WARNING: tracked files have uncommitted changes — they are NOT in this bundle:" >&2
    echo "$DIRTY" >&2
    echo "WARNING: bundle contains committed history at $REF ($FULLSHA) only." >&2
else
    echo "Tracked tree: clean."
fi

mkdir -p "$OUT_DIR"
OUT="$OUT_DIR/hype-coin-$SHORTSHA.bundle"

echo "Creating bundle: $OUT"
echo "  ref: $REF ($FULLSHA)"
git bundle create "$OUT" "$REF"

echo "Verifying bundle..."
git bundle verify "$OUT"
echo "Bundle heads:"
git bundle list-heads "$OUT"

SHA256="$(sha256sum "$OUT" | awk '{print $1}')"
SIZE_BYTES="$(stat -c %s "$OUT")"
SIZE_HUMAN="$(du -h "$OUT" | awk '{print $1}')"

echo ""
echo "Release bundle ready:"
echo "  path:   $OUT"
echo "  ref:    $REF"
echo "  commit: $FULLSHA"
echo "  sha256: $SHA256"
echo "  size:   $SIZE_BYTES bytes ($SIZE_HUMAN)"
echo ""
echo "Next steps (manual, per docs/event-deploy-runbook-2026-12-02.md):"
echo "  1. Confirm $REF is pushed to GitHub main (deploy-key push from the VM repo)."
echo "  2. Copy this bundle to the VPS and MERGE it — never checkout/reset."
