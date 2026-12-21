"""Keep only the newest N snapshots per database in the launcher's backup dir.

``start-engine.sh`` writes a verified ``sqlite3`` backup of ``serpent.db`` into
``~/serpent-backups/`` before every launch (or ``SERPENT_BACKUP_DIR``). That is
the right safety net before a migration, but nothing bounded the directory, so
every launch added another ~60 MB snapshot forever.

This is that bound: after each successful backup the launcher calls

    python3 scripts/prune_backups.py --dir "$BACKUP_DIR" --database serpent.db

which keeps the newest ``--keep`` snapshots of that database (default
``SERPENT_BACKUP_KEEP``, else 10) and deletes the rest. It only ever touches
files the launcher itself wrote — ``<stem>-YYYYmmdd-HHMMSS.db``, where ``<stem>``
is the database's basename without ``.db`` — so unrelated files in the directory
(an older ``.venv.old-*``, a hand-copied dump with another name) are left alone.

Stdlib-only on purpose: it runs before the venv exists, with the system
``python3`` the launcher already uses for the backup itself.

A stale snapshot that cannot be deleted (locked on Windows, an antivirus
scan) never aborts the prune: the rest are still deleted, the stuck ones are
reported on stderr, and the exit code is 1 — which the launcher already
turns into a warning rather than a refused launch.

Usage:
    python scripts/prune_backups.py --dir ~/serpent-backups
    python scripts/prune_backups.py --dir ~/serpent-backups --keep 3
    SERPENT_BACKUP_KEEP=5 python scripts/prune_backups.py --dir ~/serpent-backups
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple

#: Snapshots kept per database when neither ``--keep`` nor the environment says.
DEFAULT_KEEP = 10

#: Environment override shared with ``start-engine.sh``.
KEEP_ENV_VAR = "SERPENT_BACKUP_KEEP"


def snapshot_regex(database: str) -> re.Pattern[str]:
    """Pattern for the launcher's snapshots of ``database``.

    ``serpent.db`` -> ``serpent-YYYYmmdd-HHMMSS.db``. The timestamp is fixed
    width, so sorting the names sorts them chronologically.
    """
    stem = re.escape(Path(database).stem)
    return re.compile(rf"^{stem}-\d{{8}}-\d{{6}}\.db$")


def list_snapshots(directory: Path, database: str) -> list[Path]:
    """Snapshots of ``database`` in ``directory``, newest first.

    An absent directory means no backup has been taken yet — not an error.
    """
    if not directory.is_dir():
        return []
    pattern = snapshot_regex(database)
    return sorted(
        (path for path in directory.iterdir() if path.is_file() and pattern.match(path.name)),
        key=lambda path: path.name,
        reverse=True,
    )


class PruneOutcome(NamedTuple):
    """Result of a prune: snapshots kept, deleted, and not deletable."""

    kept: list[Path]
    removed: list[Path]
    #: ``(path, error)`` for stale snapshots whose deletion failed.
    failed: list[tuple[Path, OSError]]


def prune(directory: Path, *, database: str, keep: int) -> PruneOutcome:
    """Keep the newest ``keep`` snapshots of ``database``; delete the rest.

    A stale snapshot that cannot be deleted (locked by another process on
    Windows, an antivirus scan, a permission change) does not stop the
    prune: it is collected in ``failed`` and the remaining snapshots are
    still deleted, so one stuck file cannot let the directory grow forever.
    A snapshot that vanishes between the scan and its deletion already
    satisfies the retention bound and counts as removed.
    """
    if keep < 1:
        raise ValueError(f"keep must be at least 1 (got {keep})")
    snapshots = list_snapshots(directory, database)
    kept = snapshots[:keep]
    removed: list[Path] = []
    failed: list[tuple[Path, OSError]] = []
    for stale in snapshots[keep:]:
        try:
            stale.unlink()
        except FileNotFoundError:
            removed.append(stale)
        except OSError as exc:
            failed.append((stale, exc))
        else:
            removed.append(stale)
    return PruneOutcome(kept, removed, failed)


def _keep_from_args(value: int | None) -> int:
    """``--keep`` wins, then ``SERPENT_BACKUP_KEEP``, then the default."""
    if value is not None:
        return value
    raw = os.environ.get(KEEP_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_KEEP
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"{KEEP_ENV_VAR} must be a positive integer (got {raw!r})") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Keep the newest N start-engine.sh snapshots per database and delete the older ones"
        )
    )
    parser.add_argument(
        "--dir",
        default=str(Path.home() / "serpent-backups"),
        metavar="PATH",
        help="backup directory (default: ~/serpent-backups, the launcher's default)",
    )
    parser.add_argument(
        "--database",
        default="serpent.db",
        metavar="NAME",
        help="database whose snapshots to prune (default: serpent.db)",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=None,
        metavar="N",
        help=(f"newest snapshots to keep (default: $SERPENT_BACKUP_KEEP, else {DEFAULT_KEEP})"),
    )
    args = parser.parse_args(argv)

    keep = _keep_from_args(args.keep)
    if keep < 1:
        parser.error(f"--keep must be at least 1 (got {keep})")

    directory = Path(args.dir).expanduser()
    try:
        kept, removed, failed = prune(directory, database=args.database, keep=keep)
    except OSError as exc:
        # The directory exists but cannot be scanned (permissions, a path
        # that stopped being a directory mid-run): report it the way the
        # launcher expects — a clean nonzero exit it turns into a warning —
        # instead of a traceback.
        print(f"error: could not prune backups in {directory}: {exc}", file=sys.stderr)
        return 1
    if not kept and not removed and not failed:
        print(f"no {args.database} snapshots to prune in {directory}")
        return 0
    print(
        f"backups: kept {len(kept)} newest of {len(kept) + len(removed) + len(failed)} "
        f"{args.database} snapshot(s) in {directory} (keep={keep}), "
        f"removed {len(removed)}"
    )
    for stale in removed:
        print(f"  removed {stale.name}")
    for stale, error in failed:
        print(f"  could not remove {stale.name}: {error}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
