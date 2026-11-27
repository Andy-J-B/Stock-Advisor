"""m001 — create the v2 ledger schema and derived views.

If a v1 database is present, the legacy tables are renamed to ``legacy_*``
first.  They are intentionally kept for one release so the backfill and a
manual rollback remain possible.
"""

from __future__ import annotations

import logging

VERSION = 1
DESCRIPTION = "create v2 ledger schema and derived views"

log = logging.getLogger(__name__)

LEGACY_TABLES = [
    "account",
    "holding",
    "transaction",
    "positionlot",
    "pricebar",
    "corporateaction",
    "dividend",
    "realizedpnl",
    "positionperformancedaily",
    "networthsnapshot",
    "fxrate",
    "watchlist",
    "setting",
    "cacheentry",
    "recommendation",
]

VIEWS = {
    "v_position": """
        CREATE VIEW IF NOT EXISTS v_position AS
        SELECT
            l.account_id,
            l.instrument_id,
            SUM(l.remaining_quantity_micros) AS shares_micros,
            SUM(l.remaining_cost_basis_account_cents) AS cost_basis_account_cents,
            CASE
                WHEN SUM(l.remaining_quantity_micros) > 0
                THEN CAST(
                    SUM(l.remaining_cost_basis_account_cents) * 1000000
                    / SUM(l.remaining_quantity_micros)
                    AS INTEGER
                )
                ELSE 0
            END AS avg_cost_account_cents,
            COUNT(*) AS open_lot_count
        FROM lot l
        WHERE l.remaining_quantity_micros > 0
        GROUP BY l.account_id, l.instrument_id
    """,
    "v_account_cash": """
        CREATE VIEW IF NOT EXISTS v_account_cash AS
        SELECT
            a.id AS account_id,
            COALESCE(SUM(t.cash_delta_cents), 0) AS cash_cents
        FROM account a
        LEFT JOIN txn t ON t.account_id = a.id
        GROUP BY a.id
    """,
    "v_net_contributions": """
        CREATE VIEW IF NOT EXISTS v_net_contributions AS
        SELECT
            t.account_id,
            COALESCE(SUM(t.cash_delta_cents), 0) AS contributions_cents
        FROM txn t
        WHERE t.type IN ('opening', 'deposit', 'withdrawal', 'transfer_in', 'transfer_out')
        GROUP BY t.account_id
    """,
}


def _table_names(db) -> set[str]:
    rows = db.execute_sql("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {row[0] for row in rows}


def _column_names(db, table: str) -> set[str]:
    rows = db.execute_sql(f'PRAGMA table_info("{table}")').fetchall()
    return {row[1] for row in rows}


def up(db) -> None:
    tables = _table_names(db)
    # v1 databases have an `account` table with `cash` and no `kind` column.
    is_v1 = "account" in tables and "kind" not in _column_names(db, "account")
    if is_v1:
        log.info("Detected v1 schema; renaming legacy tables")
        for table in LEGACY_TABLES:
            if table in tables:
                db.execute_sql(f'ALTER TABLE "{table}" RENAME TO "legacy_{table}"')

    from src.database import ALL_MODELS

    db.create_tables(ALL_MODELS, safe=True)

    for name, sql in VIEWS.items():
        db.execute_sql(f"DROP VIEW IF EXISTS {name}")
        db.execute_sql(sql)

    # SQLite treats NULLs as distinct in UNIQUE constraints.
    db.execute_sql(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_portfolio_snapshot_aggregate"
        " ON portfolio_snapshot (snapshot_date) WHERE account_id IS NULL"
    )
    db.execute_sql(
        "CREATE INDEX IF NOT EXISTS idx_instrument_symbol ON instrument (symbol)"
    )
    db.execute_sql("CREATE INDEX IF NOT EXISTS idx_price_bar_date ON price_bar (date)")
    db.execute_sql(
        "CREATE INDEX IF NOT EXISTS idx_disposal_instrument_date"
        " ON lot_disposal (instrument_id, realized_at)"
    )
    db.execute_sql(
        "CREATE INDEX IF NOT EXISTS idx_dividend_account_date ON dividend (account_id, pay_date)"
    )


def down(db) -> None:
    for name in VIEWS:
        db.execute_sql(f"DROP VIEW IF EXISTS {name}")
    from src.database import ALL_MODELS

    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
