"""Tests for the versioned migration runner and v1 -> v2 backfill."""

from __future__ import annotations

import sqlite3
from decimal import Decimal

import pytest

from src.database import (
    Account,
    AlertRule,
    Lot,
    PaperCompareSnapshot,
    PortfolioSnapshot,
    db,
    init_db,
)
from src.ledger import Ledger
from src.migrations import runner


V1_SCHEMA = """
CREATE TABLE account (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name VARCHAR(32) UNIQUE NOT NULL,
    cash REAL NOT NULL DEFAULT 0,
    initial_cash REAL NOT NULL DEFAULT 0,
    currency VARCHAR(3) NOT NULL DEFAULT 'CAD'
);
CREATE TABLE holding (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER NOT NULL,
    ticker VARCHAR(32) NOT NULL,
    shares REAL NOT NULL DEFAULT 0,
    avg_price REAL NOT NULL DEFAULT 0,
    UNIQUE (account_id, ticker)
);
CREATE TABLE positionlot (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER NOT NULL,
    holding_id INTEGER,
    ticker VARCHAR(32) NOT NULL,
    quantity REAL NOT NULL,
    remaining_quantity REAL NOT NULL,
    cost_price REAL NOT NULL,
    cost_currency VARCHAR(3) NOT NULL DEFAULT 'CAD',
    acquired_at TEXT
);
CREATE TABLE pricebar (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker VARCHAR(32) NOT NULL,
    date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, adj_close REAL, volume REAL,
    source VARCHAR(20) DEFAULT 'yfinance',
    UNIQUE (ticker, date)
);
CREATE TABLE networthsnapshot (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL UNIQUE,
    value REAL NOT NULL DEFAULT 0,
    invested REAL NOT NULL DEFAULT 0,
    cash REAL NOT NULL DEFAULT 0,
    cost_basis REAL NOT NULL DEFAULT 0,
    day_change REAL NOT NULL DEFAULT 0,
    fx_usd_cad REAL NOT NULL DEFAULT 1.0
);
CREATE TABLE watchlist (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker VARCHAR(32) UNIQUE NOT NULL,
    added_at TEXT
);
CREATE TABLE setting (
    key VARCHAR(80) PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE cacheentry (
    key VARCHAR(256) PRIMARY KEY,
    value TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
"""


def _make_v1_database(path) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(V1_SCHEMA)
        conn.execute(
            "INSERT INTO account (id, name, cash, initial_cash, currency)"
            " VALUES (1, 'CAD', 2500.0, 5000.0, 'CAD')"
        )
        conn.execute(
            "INSERT INTO account (id, name, cash, initial_cash, currency)"
            " VALUES (2, 'USD', 100.0, 1000.0, 'CAD')"
        )
        conn.execute(
            "INSERT INTO holding (id, account_id, ticker, shares, avg_price)"
            " VALUES (1, 1, 'VFV.TO', 10.0, 100.0)"
        )
        conn.execute(
            "INSERT INTO holding (id, account_id, ticker, shares, avg_price)"
            " VALUES (2, 2, 'AAPL', 2.0, 50.0)"
        )
        conn.execute(
            "INSERT INTO positionlot"
            " (account_id, holding_id, ticker, quantity, remaining_quantity,"
            "  cost_price, cost_currency, acquired_at)"
            " VALUES (1, 1, 'VFV.TO', 10.0, 10.0, 100.0, 'CAD', '2025-06-01')"
        )
        conn.execute(
            "INSERT INTO networthsnapshot (date, value, invested, cash, cost_basis,"
            " day_change, fx_usd_cad) VALUES ('2025-12-31', 3600.0, 1000.0, 2600.0, 1000.0, 0.0, 1.4)"
        )
        conn.execute("INSERT INTO watchlist (ticker, added_at) VALUES ('NVDA', '2025-01-01')")
        conn.execute("INSERT INTO setting (key, value) VALUES ('risk_allocation', '{}')")
        conn.commit()
    finally:
        conn.close()


@pytest.fixture
def file_db(tmp_path, monkeypatch):
    """Point the global db at a throwaway file and restore it afterwards."""
    monkeypatch.setattr(runner, "BACKUP_DIR", tmp_path / "backups")
    original = db.database
    path = tmp_path / "portfolio.db"
    if not db.is_closed():
        db.close()
    db.init(str(path))
    yield path
    if not db.is_closed():
        db.close()
    db.init(original)


def test_fresh_database_is_at_latest_version(file_db):
    init_db(skip_migration=True)
    version = db.execute_sql("SELECT MAX(version) FROM schema_version").fetchone()[0]
    assert version == 7
    assert Account.table_exists()
    assert Lot.table_exists()
    assert db.execute_sql(
        "SELECT name FROM sqlite_master WHERE type='view' AND name='v_position'"
    ).fetchone()


def test_migration_is_idempotent(file_db):
    init_db(skip_migration=True)
    init_db(skip_migration=True)
    versions = [
        row[0] for row in db.execute_sql("SELECT version FROM schema_version ORDER BY version")
    ]
    assert versions == [1, 2, 3, 4, 5, 6, 7]
    assert Account.select().count() == 0


def test_v1_to_v2_backfill_reconciles(file_db):
    if not db.is_closed():
        db.close()
    _make_v1_database(file_db)

    init_db(skip_migration=True)

    assert db.execute_sql("SELECT MAX(version) FROM schema_version").fetchone()[0] == 7
    assert AlertRule.table_exists()
    assert PaperCompareSnapshot.table_exists()
    accounts = {a.name: a for a in Account.select()}
    assert set(accounts) == {"CAD", "USD"}
    # Legacy account names override the stale currency column.
    assert accounts["USD"].currency == "USD"
    assert accounts["CAD"].currency == "CAD"

    ledger = Ledger()
    assert ledger.get_cash(accounts["CAD"]) == Decimal("2500.00")
    assert ledger.get_cash(accounts["USD"]) == Decimal("100.00")

    positions = {(p.account, p.symbol): p for p in ledger.get_positions()}
    assert positions[("CAD", "VFV.TO")].shares == Decimal("10")
    assert positions[("CAD", "VFV.TO")].avg_cost == Decimal("100.00")
    assert positions[("USD", "AAPL")].shares == Decimal("2")
    assert positions[("USD", "AAPL")].avg_cost == Decimal("50.00")

    assert ledger.reconcile() == []

    # Legacy tables are preserved for one release.
    legacy = {
        row[0]
        for row in db.execute_sql(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'legacy_%'"
        )
    }
    assert {"legacy_account", "legacy_holding", "legacy_positionlot"} <= legacy

    # Non-portfolio data is carried over.
    assert PortfolioSnapshot.select().count() == 1
    assert db.execute_sql("SELECT COUNT(*) FROM watchlist").fetchone()[0] == 1


def test_v1_backfill_creates_backup(file_db):
    if not db.is_closed():
        db.close()
    _make_v1_database(file_db)
    init_db(skip_migration=True)
    backups = list((file_db.parent / "backups").glob("*.db"))
    assert len(backups) == 1


def test_drop_legacy_tables_handles_foreign_keys(file_db):
    init_db(skip_migration=True)
    db.execute_sql("PRAGMA foreign_keys = ON")
    db.execute_sql("CREATE TABLE legacy_account (id INTEGER PRIMARY KEY)")
    db.execute_sql(
        "CREATE TABLE legacy_holding ("
        "id INTEGER PRIMARY KEY, account_id INTEGER REFERENCES legacy_account(id))"
    )
    db.execute_sql("INSERT INTO legacy_account (id) VALUES (1)")
    db.execute_sql("INSERT INTO legacy_holding (id, account_id) VALUES (1, 1)")

    dropped = runner.drop_legacy_tables(db)

    assert set(dropped) == {"legacy_account", "legacy_holding"}
    assert runner.legacy_tables(db) == []
    assert db.execute_sql("PRAGMA foreign_keys").fetchone()[0] == 1


def test_failed_migration_restores_backup(file_db, monkeypatch):
    if not db.is_closed():
        db.close()
    _make_v1_database(file_db)

    class FailingMigration:
        VERSION = 1
        DESCRIPTION = "intentional failure"

        @staticmethod
        def up(database):
            database.execute_sql("CREATE TABLE should_not_survive (id INTEGER)")
            raise RuntimeError("boom")

    monkeypatch.setattr(runner, "MIGRATIONS", [FailingMigration])

    with pytest.raises(RuntimeError, match="boom"):
        runner.apply_pending(db)

    # The v1 database is intact and still at version 0.
    assert runner.current_version(db) == 0
    assert (
        db.execute_sql(
            "SELECT name FROM sqlite_master"
            " WHERE type='table' AND name='should_not_survive'"
        ).fetchone()
        is None
    )
    assert db.execute_sql("SELECT COUNT(*) FROM account").fetchone()[0] == 2
    assert len(list((file_db.parent / "backups").glob("*.db"))) == 1


def test_legacy_lot_is_reused_when_it_reconciles(file_db):
    if not db.is_closed():
        db.close()
    _make_v1_database(file_db)
    init_db(skip_migration=True)

    lot = Lot.select().join(Account).where(Account.name == "CAD").first()
    assert lot is not None
    assert lot.is_estimated is False
    assert lot.acquired_date == "2025-06-01"
    assert lot.source == "migration"


def _index_columns(name: str) -> list[str]:
    return [row[2] for row in db.execute_sql(f'PRAGMA index_info("{name}")').fetchall()]


def test_m005_adds_predictor_dimension_and_prediction_table(file_db):
    from src.database import Prediction

    init_db(skip_migration=True)

    columns = {
        row[1] for row in db.execute_sql("PRAGMA table_info('signal_outcome')").fetchall()
    }
    assert {"predictor", "score", "probability_up", "tier", "model_id", "direction"} <= columns
    assert Prediction.table_exists()

    unique = [
        row[1]
        for row in db.execute_sql("PRAGMA index_list('signal_outcome')").fetchall()
        if row[2] == 1
    ]
    assert any(
        _index_columns(name)
        == ["run_date", "ticker", "horizon_days", "predictor", "benchmark"]
        for name in unique
    )


def test_m005_upgrades_old_signal_outcome_key(file_db):
    from src.database import Prediction
    from src.migrations import m005_predictor_dimension as m005

    db.execute_sql(
        """
        CREATE TABLE signal_outcome (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date TEXT NOT NULL,
            ticker TEXT NOT NULL,
            horizon_days INTEGER NOT NULL,
            benchmark TEXT NOT NULL
        )
        """
    )
    db.execute_sql(
        "CREATE UNIQUE INDEX idx_signal_outcome_unique"
        " ON signal_outcome (run_date, ticker, horizon_days, benchmark)"
    )

    m005.up(db)

    columns = {
        row[1] for row in db.execute_sql("PRAGMA table_info('signal_outcome')").fetchall()
    }
    assert {"predictor", "score", "probability_up", "tier", "model_id", "direction"} <= columns
    assert Prediction.table_exists()

    unique = [
        row[1]
        for row in db.execute_sql("PRAGMA index_list('signal_outcome')").fetchall()
        if row[2] == 1
    ]
    # The old four-column key is gone; the five-column key exists.
    assert "idx_signal_outcome_unique" not in unique
    assert any(
        _index_columns(name)
        == ["run_date", "ticker", "horizon_days", "predictor", "benchmark"]
        for name in unique
    )
