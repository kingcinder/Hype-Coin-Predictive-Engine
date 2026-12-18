#!/usr/bin/env python3
"""import_backfill.py — merge a historical-backfill extract into a serpent DB.

Usage:
    import_backfill.py --target /path/to/target.db --extract /path/to/extract.db

Implements the backfill import spec:
  * Dimension tables (chains, sources, venues, assets, pools, pairs) are
    merged by natural key, in FK order; existing rows reuse target ids,
    missing rows are inserted (never updated):
        chains  by slug
        sources by name
        venues  by (name, chain_id)
        assets  by (chain_id, address)
        pools   by (chain_id, address)
        pairs   by (venue_id, base_asset_id, quote_asset_id, pool_id)
    FK columns inside dimension rows are remapped through the maps built
    for the preceding dimensions; nullable FKs match with IS semantics.
  * Fact tables (features, market_snapshots, liquidity_snapshots) are
    inserted WITHOUT ids via INSERT OR IGNORE, FKs remapped through the
    maps. All timestamps and payloads are copied column-to-column in SQL
    with the extract ATTACHed — never round-tripped through Python.
  * market/liquidity raw_evidence_id is set NULL: raw_evidence_items is
    not part of the extract and is never read by the label/forecast paths.
  * Single transaction. Before commit, the script asserts that every
    extract dimension row was mapped and that the import introduced no
    NEW foreign-key violations (pre-existing ones are reported, not
    treated as import failures). On any error the target is untouched.
Prints a JSON object: {"inserted": {table: n, ...}, "skipped_facts": {...}}.
"""

import argparse
import json
import os
import sqlite3
import sys

TABLES = (
    "chains",
    "sources",
    "venues",
    "assets",
    "pools",
    "pairs",
    "features",
    "market_snapshots",
    "liquidity_snapshots",
)


def fk_violations(con):
    return set(con.execute("PRAGMA foreign_key_check").fetchall())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--extract", required=True)
    args = ap.parse_args()
    if os.path.abspath(args.target) == os.path.abspath(args.extract):
        print("error: target and extract are the same file", file=sys.stderr)
        return 2

    con = sqlite3.connect(args.target)
    try:
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("ATTACH ? AS ext", (args.extract,))
        have = {r[0] for r in con.execute("SELECT name FROM ext.sqlite_master WHERE type='table'")}
        missing = [t for t in TABLES if t not in have]
        if missing:
            print(f"error: extract is missing tables: {missing}", file=sys.stderr)
            return 2

        pre_violations = fk_violations(con)
        counts: dict[str, int] = {}
        cur = con.cursor()
        con.execute("BEGIN IMMEDIATE")
        try:
            # ---- chains: natural key slug ----
            cur.execute("""
                INSERT INTO chains (slug, name, vm_type, native_symbol,
                                    finality_profile, created_at, updated_at)
                SELECT e.slug, e.name, e.vm_type, e.native_symbol,
                       e.finality_profile, e.created_at, e.updated_at
                FROM ext.chains e
                WHERE NOT EXISTS (SELECT 1 FROM chains t WHERE t.slug = e.slug)
            """)
            counts["chains"] = cur.rowcount
            cur.execute("""
                CREATE TEMP TABLE map_chain AS
                SELECT e.id AS old_id, t.id AS new_id
                FROM ext.chains e JOIN chains t ON t.slug = e.slug
            """)

            # ---- sources: natural key name ----
            cur.execute("""
                INSERT INTO sources (name, source_type, tier, base_url,
                                     enabled, created_at, updated_at)
                SELECT e.name, e.source_type, e.tier, e.base_url,
                       e.enabled, e.created_at, e.updated_at
                FROM ext.sources e
                WHERE NOT EXISTS (SELECT 1 FROM sources t WHERE t.name = e.name)
            """)
            counts["sources"] = cur.rowcount
            cur.execute("""
                CREATE TEMP TABLE map_source AS
                SELECT e.id AS old_id, t.id AS new_id
                FROM ext.sources e JOIN sources t ON t.name = e.name
            """)

            # ---- venues: natural key (name, chain_id); chain_id nullable ----
            cur.execute("""
                INSERT INTO venues (venue_type, name, chain_id, official_url,
                                    created_at, updated_at)
                SELECT e.venue_type, e.name, mc.new_id, e.official_url,
                       e.created_at, e.updated_at
                FROM ext.venues e
                LEFT JOIN map_chain mc ON mc.old_id = e.chain_id
                WHERE NOT EXISTS (SELECT 1 FROM venues t
                                  WHERE t.name = e.name
                                    AND t.chain_id IS mc.new_id)
            """)
            counts["venues"] = cur.rowcount
            cur.execute("""
                CREATE TEMP TABLE map_venue AS
                SELECT e.id AS old_id, t.id AS new_id
                FROM ext.venues e
                LEFT JOIN map_chain mc ON mc.old_id = e.chain_id
                JOIN venues t ON t.name = e.name AND t.chain_id IS mc.new_id
            """)

            # ---- assets: natural key (chain_id, address) ----
            cur.execute("""
                INSERT INTO assets (chain_id, address, symbol, name, asset_type,
                                    first_seen_at, status, identity_confidence,
                                    website_url, github_url, created_at, updated_at)
                SELECT mc.new_id, e.address, e.symbol, e.name, e.asset_type,
                       e.first_seen_at, e.status, e.identity_confidence,
                       e.website_url, e.github_url, e.created_at, e.updated_at
                FROM ext.assets e
                JOIN map_chain mc ON mc.old_id = e.chain_id
                WHERE NOT EXISTS (SELECT 1 FROM assets t
                                  WHERE t.chain_id = mc.new_id
                                    AND t.address = e.address)
            """)
            counts["assets"] = cur.rowcount
            cur.execute("""
                CREATE TEMP TABLE map_asset AS
                SELECT e.id AS old_id, t.id AS new_id
                FROM ext.assets e
                JOIN map_chain mc ON mc.old_id = e.chain_id
                JOIN assets t ON t.chain_id = mc.new_id AND t.address = e.address
            """)

            # ---- pools: natural key (chain_id, address); chain_id nullable ----
            cur.execute("""
                INSERT INTO pools (chain_id, address, dex_id, base_asset_id,
                                   quote_asset_id, created_at_source,
                                   created_at, updated_at)
                SELECT mc.new_id, e.address, e.dex_id, ma1.new_id, ma2.new_id,
                       e.created_at_source, e.created_at, e.updated_at
                FROM ext.pools e
                LEFT JOIN map_chain mc ON mc.old_id = e.chain_id
                JOIN map_asset ma1 ON ma1.old_id = e.base_asset_id
                LEFT JOIN map_asset ma2 ON ma2.old_id = e.quote_asset_id
                WHERE NOT EXISTS (SELECT 1 FROM pools t
                                  WHERE t.chain_id IS mc.new_id
                                    AND t.address = e.address)
            """)
            counts["pools"] = cur.rowcount
            cur.execute("""
                CREATE TEMP TABLE map_pool AS
                SELECT e.id AS old_id, t.id AS new_id
                FROM ext.pools e
                LEFT JOIN map_chain mc ON mc.old_id = e.chain_id
                JOIN pools t ON t.chain_id IS mc.new_id AND t.address = e.address
            """)

            # ---- pairs: natural key (venue_id, base_asset_id, quote_asset_id, pool_id) ----
            cur.execute("""
                INSERT INTO pairs (venue_id, chain_id, base_asset_id,
                                   quote_asset_id, pool_id, created_at_source,
                                   created_at, updated_at)
                SELECT mv.new_id, mc.new_id, ma1.new_id, ma2.new_id, mp.new_id,
                       e.created_at_source, e.created_at, e.updated_at
                FROM ext.pairs e
                JOIN map_venue mv ON mv.old_id = e.venue_id
                JOIN map_chain mc ON mc.old_id = e.chain_id
                JOIN map_asset ma1 ON ma1.old_id = e.base_asset_id
                LEFT JOIN map_asset ma2 ON ma2.old_id = e.quote_asset_id
                LEFT JOIN map_pool mp ON mp.old_id = e.pool_id
                WHERE NOT EXISTS (SELECT 1 FROM pairs t
                                  WHERE t.venue_id = mv.new_id
                                    AND t.chain_id = mc.new_id
                                    AND t.base_asset_id = ma1.new_id
                                    AND t.quote_asset_id IS ma2.new_id
                                    AND t.pool_id IS mp.new_id)
            """)
            counts["pairs"] = cur.rowcount
            cur.execute("""
                CREATE TEMP TABLE map_pair AS
                SELECT e.id AS old_id, t.id AS new_id
                FROM ext.pairs e
                JOIN map_venue mv ON mv.old_id = e.venue_id
                JOIN map_chain mc ON mc.old_id = e.chain_id
                JOIN map_asset ma1 ON ma1.old_id = e.base_asset_id
                LEFT JOIN map_asset ma2 ON ma2.old_id = e.quote_asset_id
                LEFT JOIN map_pool mp ON mp.old_id = e.pool_id
                JOIN pairs t ON t.venue_id = mv.new_id
                    AND t.chain_id = mc.new_id
                    AND t.base_asset_id = ma1.new_id
                    AND t.quote_asset_id IS ma2.new_id
                    AND t.pool_id IS mp.new_id
            """)

            # ---- map coverage: every extract dimension row must be mapped ----
            for tbl, mapt in (
                ("chains", "map_chain"),
                ("sources", "map_source"),
                ("venues", "map_venue"),
                ("assets", "map_asset"),
                ("pools", "map_pool"),
                ("pairs", "map_pair"),
            ):
                n_ext = cur.execute(f"SELECT COUNT(*) FROM ext.{tbl}").fetchone()[0]
                n_map = cur.execute(f"SELECT COUNT(*) FROM {mapt}").fetchone()[0]
                if n_ext != n_map:
                    raise RuntimeError(
                        f"map coverage failure for {tbl}: extract rows={n_ext} mapped={n_map}"
                    )

            # ---- facts: features ----
            joined = cur.execute("""
                SELECT COUNT(*) FROM ext.features f
                JOIN map_asset ma ON ma.old_id = f.asset_id
            """).fetchone()[0]
            cur.execute("""
                INSERT OR IGNORE INTO features
                    (asset_id, decision_ts, observed_at, feature_name,
                     feature_value, source_count, freshness_score,
                     missing_flag, source_refs)
                SELECT ma.new_id, f.decision_ts, f.observed_at, f.feature_name,
                       f.feature_value, f.source_count, f.freshness_score,
                       f.missing_flag, f.source_refs
                FROM ext.features f
                JOIN map_asset ma ON ma.old_id = f.asset_id
            """)
            counts["features"] = cur.rowcount
            skipped_features = joined - cur.rowcount

            # ---- facts: market_snapshots (raw_evidence_id -> NULL) ----
            joined = cur.execute("""
                SELECT COUNT(*) FROM ext.market_snapshots s
                JOIN map_pair mp ON mp.old_id = s.pair_id
                JOIN map_source ms ON ms.old_id = s.source_id
            """).fetchone()[0]
            cur.execute("""
                INSERT OR IGNORE INTO market_snapshots
                    (pair_id, source_id, ts, observed_at, open, high, low,
                     close, price_usd, volume_usd, buys, sells, trades,
                     raw_evidence_id)
                SELECT mp.new_id, ms.new_id, s.ts, s.observed_at, s.open,
                       s.high, s.low, s.close, s.price_usd, s.volume_usd,
                       s.buys, s.sells, s.trades, NULL
                FROM ext.market_snapshots s
                JOIN map_pair mp ON mp.old_id = s.pair_id
                JOIN map_source ms ON ms.old_id = s.source_id
            """)
            counts["market_snapshots"] = cur.rowcount
            skipped_market = joined - cur.rowcount

            # ---- facts: liquidity_snapshots (raw_evidence_id -> NULL) ----
            joined = cur.execute("""
                SELECT COUNT(*) FROM ext.liquidity_snapshots s
                JOIN map_pool mp ON mp.old_id = s.pool_id
                JOIN map_source ms ON ms.old_id = s.source_id
            """).fetchone()[0]
            cur.execute("""
                INSERT OR IGNORE INTO liquidity_snapshots
                    (pool_id, source_id, ts, observed_at, reserve_base,
                     reserve_quote, reserve_usd, lp_concentration_hhi,
                     raw_evidence_id)
                SELECT mp.new_id, ms.new_id, s.ts, s.observed_at,
                       s.reserve_base, s.reserve_quote, s.reserve_usd,
                       s.lp_concentration_hhi, NULL
                FROM ext.liquidity_snapshots s
                JOIN map_pool mp ON mp.old_id = s.pool_id
                JOIN map_source ms ON ms.old_id = s.source_id
            """)
            counts["liquidity_snapshots"] = cur.rowcount
            skipped_liquidity = joined - cur.rowcount

            # ---- no NEW foreign-key violations ----
            new_violations = fk_violations(con) - pre_violations
            if new_violations:
                raise RuntimeError(
                    f"import introduced {len(new_violations)} new FK violations: "
                    f"{sorted(new_violations)[:5]}"
                )

            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise

        print(
            json.dumps(
                {
                    "inserted": counts,
                    "skipped_facts": {
                        "features": skipped_features,
                        "market_snapshots": skipped_market,
                        "liquidity_snapshots": skipped_liquidity,
                    },
                    "preexisting_fk_violations": len(pre_violations),
                }
            )
        )
        return 0
    finally:
        con.close()


if __name__ == "__main__":
    sys.exit(main())
