"""Tests for the Supabase date-purge maintenance helpers (hermetic)."""

from __future__ import annotations

from datetime import date

import pytest
from typer.testing import CliRunner

from main import app, console
from src import supabase_maintenance
from src.database import ALL_MODELS, db, init_db


class _FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, sql, params=None):
        self.conn.executed.append((sql, params))
        self.rowcount = 4

    def fetchone(self):
        return (7,)


class _FakeConnection:
    def __init__(self):
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def cursor(self):
        return _FakeCursor(self)


def test_purge_plan_orders_children_before_parents():
    tables = [t for t, _, _ in supabase_maintenance.purge_plan(date(2026, 12, 25))]
    assert tables.index("portfolio_snapshot_items") < tables.index("portfolio_snapshots")
    assert tables.index("portfolio_snapshots") < tables.index("brief_runs")
    assert tables.index("ticker_scores") < tables.index("brief_runs")
    assert tables.index("recommendations") < tables.index("brief_runs")
    assert tables.index("trade_plans") < tables.index("brief_runs")
    assert tables.index("top_buys_picks") < tables.index("top_buys_runs")
    assert tables.index("stock_status_rows") < tables.index("stock_status_runs")
    for table in (
        "brief_runs",
        "trade_plans",
        "market_overview",
        "signal_outcomes",
        "predictions",
        "price_bars_daily",
        "position_performance_daily",
    ):
        assert table in tables
    for untouched in (
        "portfolio_holdings",
        "portfolio_accounts",
        "ledger_transactions",
        "ledger_lots",
        "ledger_disposals",
        "ledger_dividends",
        "watchlist",
    ):
        assert untouched not in tables


def test_purge_dry_run_only_counts(monkeypatch):
    fake = _FakeConnection()
    seen = {}

    def fake_connect(dsn, **kwargs):
        seen["dsn"] = dsn
        return fake

    monkeypatch.setattr(supabase_maintenance.psycopg, "connect", fake_connect)

    counts = supabase_maintenance.purge_run_date(
        "2026-12-25", dsn="postgresql://example/db", dry_run=True
    )

    assert seen["dsn"] == "postgresql://example/db"
    assert counts["brief_runs"] == 7
    assert all(sql.startswith("SELECT COUNT(*)") for sql, _ in fake.executed)
    assert all(params and set(params) == {"2026-12-25"} for _, params in fake.executed)


def test_purge_executes_deletes_with_iso_date(monkeypatch):
    fake = _FakeConnection()
    monkeypatch.setattr(
        supabase_maintenance.psycopg,
        "connect",
        lambda dsn, **kwargs: fake,
    )

    counts = supabase_maintenance.purge_run_date(
        "2026-12-25", dsn="postgresql://example/db"
    )

    assert counts["signal_outcomes"] == 4
    assert all(sql.startswith("DELETE FROM ") for sql, _ in fake.executed)
    assert all(params and set(params) == {"2026-12-25"} for _, params in fake.executed)


def test_purge_requires_dsn(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_DB_URL", raising=False)
    with pytest.raises(supabase_maintenance.SupabaseMaintenanceError):
        supabase_maintenance.purge_run_date("2026-12-25")


def test_purge_rejects_bad_date():
    with pytest.raises(ValueError):
        supabase_maintenance.purge_run_date("25/12/2026", dsn="postgresql://x/y")


@pytest.fixture
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    monkeypatch.setattr(console, "_width", 200)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def test_cli_purge_date_dry_run(memory_db, monkeypatch):
    monkeypatch.setattr(
        supabase_maintenance,
        "purge_run_date",
        lambda day, **kwargs: {"brief_runs": 1, "signal_outcomes": 2}
        if kwargs.get("dry_run")
        else {},
    )
    result = CliRunner().invoke(app, ["purge-date", "2026-12-25", "--dry-run"])
    assert result.exit_code == 0
    assert "brief_runs" in result.output
    assert "Dry run" in result.output


def test_cli_purge_date_aborts_without_confirmation(memory_db, monkeypatch):
    calls = []

    def fake_purge(day, **kwargs):
        calls.append(kwargs)
        return {"brief_runs": 1}

    monkeypatch.setattr(supabase_maintenance, "purge_run_date", fake_purge)
    monkeypatch.setattr("main._confirm", lambda _msg: False)
    result = CliRunner().invoke(app, ["purge-date", "2026-12-25"])
    assert "Aborted" in result.output
    assert calls == [{"dry_run": True}]


def test_cli_purge_date_yes_skips_confirmation(memory_db, monkeypatch):
    calls = []

    def fake_purge(day, **kwargs):
        calls.append(kwargs)
        return {"brief_runs": 1} if kwargs.get("dry_run") else {"brief_runs": 1}

    monkeypatch.setattr(supabase_maintenance, "purge_run_date", fake_purge)
    monkeypatch.setattr("main._confirm", lambda _msg: pytest.fail("should not prompt"))
    result = CliRunner().invoke(app, ["purge-date", "2026-12-25", "--yes"])
    assert result.exit_code == 0
    assert "Deleted 1 Supabase row(s)" in result.output
    assert calls[-1] == {"dry_run": False}
