"""Tests for the ledger-aware CLI commands."""

import pytest
from typer.testing import CliRunner

from main import app, console
from src.database import ALL_MODELS, Account, Lot, Transaction, db, init_db
from src.ledger import Ledger


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    monkeypatch.setattr("src.portfolio._auto_sync_portfolio", lambda: None)
    monkeypatch.setattr("src.data_client.get_usd_to_cad", lambda: 1.25)
    # Wide terminal so table columns (dates, symbols) are not truncated.
    monkeypatch.setattr(console, "_width", 220)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def seeded():
    ledger = Ledger()
    usd = ledger.ensure_account("USD", "USD")
    ledger.record_deposit(usd, 5000, "USD", "2026-01-01")
    ledger.record_buy(usd, "AAPL", 10, 100, currency="USD", trade_date="2026-01-02")
    return ledger


def test_history_lists_transactions(runner, seeded):
    result = runner.invoke(app, ["history", "--account", "USD"])
    assert result.exit_code == 0
    assert "buy" in result.output
    assert "deposit" in result.output
    assert "AAPL" in result.output


def test_lots_shows_open_lots(runner, seeded):
    result = runner.invoke(app, ["lots", "--account", "USD"])
    assert result.exit_code == 0
    assert "AAPL" in result.output
    assert "2026-01-02" in result.output


def test_lots_edit_corrects_estimated_lot(runner, seeded):
    lot = Lot.get()
    lot.is_estimated = True
    lot.save()

    result = runner.invoke(
        app,
        [
            "lots",
            "edit",
            str(lot.id),
            "--date",
            "2025-12-31",
            "--cost",
            "120",
            "--yes",
        ],
    )
    assert result.exit_code == 0
    assert "Updated lot" in result.output

    corrected = Lot.get_by_id(lot.id)
    assert corrected.acquired_date == "2025-12-31"
    assert corrected.original_cost_basis_cents == 120_000
    assert corrected.is_estimated is False
    assert Transaction.select().where(Transaction.type == "lot_adjustment").count() == 1


def test_lots_edit_rejects_unknown_lot(runner, seeded):
    result = runner.invoke(app, ["lots", "edit", "9999", "--cost", "120", "--yes"])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_sell_stock_prints_realized_pnl(runner, seeded):
    result = runner.invoke(
        app,
        [
            "sell-stock",
            "AAPL",
            "4",
            "150",
            "--account",
            "USD",
            "--date",
            "2026-02-01",
        ],
        input="y\n",
    )
    assert result.exit_code == 0
    assert "Realized P&L" in result.output
    assert "Remaining: 6.0 shares" in result.output
    assert seeded.get_cash(Account.get(Account.name == "USD")).__str__() == "4600.00"


def test_realized_reports_disposal(runner, seeded):
    seeded.record_sell("USD", "AAPL", 4, 150, currency="USD", trade_date="2026-02-01")
    result = runner.invoke(app, ["realized", "--account", "USD", "--year", "2026"])
    assert result.exit_code == 0
    assert "AAPL" in result.output
    assert "+200.00" in result.output


def test_dividend_add_and_list(runner, seeded):
    add = runner.invoke(
        app,
        [
            "dividend",
            "add",
            "AAPL",
            "10",
            "0.5",
            "--account",
            "USD",
            "--pay-date",
            "2026-03-01",
        ],
    )
    assert add.exit_code == 0
    assert "Recorded" in add.output

    listing = runner.invoke(app, ["dividend", "list", "--account", "USD"])
    assert listing.exit_code == 0
    assert "AAPL" in listing.output
    assert "2026-03-01" in listing.output


def test_transfer_moves_cash_with_fx(runner):
    ledger = Ledger()
    cad = ledger.ensure_account("CAD", "CAD")
    ledger.ensure_account("USD", "USD")
    ledger.record_deposit(cad, 1000, "CAD", "2026-01-01")

    result = runner.invoke(
        app,
        ["transfer", "100", "--from", "CAD", "--to", "USD", "--date", "2026-01-02"],
    )
    assert result.exit_code == 0
    assert ledger.get_cash("CAD").__str__() == "900.00"
    assert ledger.get_cash("USD").__str__() == "80.00"


def test_reconcile_passes(runner, seeded):
    result = runner.invoke(app, ["reconcile"])
    assert result.exit_code == 0
    assert "passed" in result.output


def test_export_transactions(runner, seeded):
    result = runner.invoke(app, ["export", "--transactions", "--account", "USD"])
    assert result.exit_code == 0
    assert "Cash Delta" in result.output
    assert "buy" in result.output


def test_import_csv_is_idempotent(runner, tmp_path):
    csv_path = tmp_path / "trades.csv"
    csv_path.write_text(
        "date,type,account,symbol,quantity,price,currency,external_id\n"
        "2026-01-02,buy,USD,AAPL,10,100,USD,b1\n"
        "2026-02-01,sell,USD,AAPL,4,150,USD,s1\n",
        encoding="utf-8",
    )
    first = runner.invoke(app, ["import-csv", str(csv_path)])
    assert first.exit_code == 0
    assert "Processed 2 row(s)" in first.output
    assert Transaction.select().count() == 2

    second = runner.invoke(app, ["import-csv", str(csv_path)])
    assert second.exit_code == 0
    assert Transaction.select().count() == 2
    assert Ledger().get_cash("USD").__str__() == "-400.00"


def test_import_csv_reports_bad_rows(runner, tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text(
        "date,type,account,symbol,quantity,price\n"
        "2026-01-02,unknown,USD,AAPL,10,100\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["import-csv", str(csv_path)])
    assert result.exit_code == 1
    assert "unsupported type" in result.output


def test_migrate_db_reports_version(runner):
    result = runner.invoke(app, ["migrate-db"])
    assert result.exit_code == 0
    assert "schema version: 5" in result.output
