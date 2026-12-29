"""Tests for the SQLite repositories and portfolio service over the ledger."""

import pytest

from src.database import ALL_MODELS, db, init_db
from src.ledger import Ledger
from src.repositories.sqlite_repo import SqlitePortfolioRepo
from src.services.portfolio_service import PortfolioService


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
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


@pytest.fixture
def seeded():
    ledger = Ledger()
    usd = ledger.ensure_account("USD", "USD")
    ledger.record_deposit(usd, 5000, "USD", "2026-01-01")
    ledger.record_buy(usd, "AAPL", 10, 100, currency="USD", trade_date="2026-01-02")
    ledger.record_sell("USD", "AAPL", 4, 150, currency="USD", trade_date="2026-02-01")
    ledger.record_dividend(
        "USD", "AAPL", 6, 0.5, currency="USD", pay_date="2026-03-01"
    )
    return ledger


def test_repo_accounts_and_holdings(seeded):
    repo = SqlitePortfolioRepo()
    accounts = repo.get_accounts()
    assert accounts == [
        {"name": "USD", "cash": 4603.0, "initial_cash": 0.0, "currency": "USD"}
    ]

    holdings = repo.get_holdings("USD")
    assert len(holdings) == 1
    assert holdings[0]["ticker"] == "AAPL"
    assert holdings[0]["shares"] == 6.0
    assert holdings[0]["avg_price"] == 100.0
    assert holdings[0]["cost_basis"] == 600.0
    assert repo.get_cash("USD") == 4603.0


def test_repo_transactions_and_filters(seeded):
    repo = SqlitePortfolioRepo()
    rows = repo.get_transactions("USD")
    assert [r["type"] for r in rows] == ["deposit", "buy", "sell", "dividend"]
    assert rows[1]["ticker"] == "AAPL"
    assert rows[1]["quantity"] == 10.0 and rows[1]["cash_delta"] == -1000.0

    february = repo.get_transactions("USD", start="2026-02-01", end="2026-02-28")
    assert [r["type"] for r in february] == ["sell"]

    aapl = repo.get_transactions("USD", symbol="aapl")
    assert {r["type"] for r in aapl} == {"buy", "sell", "dividend"}


def test_repo_lots_and_cost_basis(seeded):
    repo = SqlitePortfolioRepo()
    lots = repo.get_lots("USD", symbol="AAPL")
    assert len(lots) == 1
    assert lots[0]["original_quantity"] == 10.0
    assert lots[0]["remaining_quantity"] == 6.0
    assert lots[0]["remaining_cost_basis"] == 600.0
    assert repo.get_cost_basis("USD", "AAPL") == 600.0


def test_repo_realized_and_dividends(seeded):
    repo = SqlitePortfolioRepo()
    disposals = repo.get_realized_pnl("USD", start="2026-01-01", end="2026-12-31")
    assert len(disposals) == 1
    assert disposals[0]["realized_pnl"] == 200.0
    assert disposals[0]["proceeds"] == 600.0

    dividends = repo.get_dividends("USD")
    assert len(dividends) == 1
    assert dividends[0]["net"] == 3.0
    assert dividends[0]["pay_date"] == "2026-03-01"


def test_service_delegates_ledger_queries(seeded):
    service = PortfolioService()
    assert service.get_transactions("USD")[0]["type"] == "deposit"
    assert service.get_lots("USD")[0]["ticker"] == "AAPL"
    assert service.get_realized_pnl("USD")[0]["realized_pnl"] == 200.0
    assert service.get_dividends("USD")[0]["ticker"] == "AAPL"
    assert service.get_cost_basis("USD", "AAPL") == 600.0


def test_ensure_price_bars_persists_us_fallback_for_sparse_cdr(monkeypatch):
    import pandas as pd

    from src import data_client

    dates = pd.bdate_range("2025-01-02", periods=40)
    full = pd.DataFrame(
        {
            "Open": [100.0 + i for i in range(40)],
            "High": [101.0 + i for i in range(40)],
            "Low": [99.0 + i for i in range(40)],
            "Close": [100.5 + i for i in range(40)],
            "Volume": [1_000 + i for i in range(40)],
        },
        index=dates,
    )
    sparse = full.iloc[:2]
    calls = []

    def fake_history(ticker, period="1y"):
        calls.append(ticker)
        if ticker == "NVDA.NE":
            return sparse
        if ticker == "NVDA":
            return full
        return pd.DataFrame()

    monkeypatch.setattr(data_client, "get_price_history", fake_history)
    service = PortfolioService()
    written = service.ensure_price_bars(["NVDA.NE"], period="1y")

    assert calls == ["NVDA.NE", "NVDA"]
    assert written == len(sparse) + len(full)
    assert len(service.market_repo.get_price_bars("NVDA.NE")) == len(sparse)
    assert len(service.market_repo.get_price_bars("NVDA")) == len(full)


def test_repositories_exclude_paper_accounts_by_default(seeded):
    ledger = Ledger()
    paper_acc = ledger.ensure_account("PAPER", "CAD", kind="paper")
    ledger.record_deposit(paper_acc, 1_000, "CAD", trade_date="2026-01-01")
    ledger.record_buy(
        paper_acc, "AAA.TO", 10, 50, currency="CAD", trade_date="2026-01-02"
    )
    ledger.record_sell(
        paper_acc, "AAA.TO", 4, 60, currency="CAD", trade_date="2026-02-01"
    )
    ledger.record_dividend(
        paper_acc, "AAA.TO", 6, 1, currency="CAD", pay_date="2026-03-01"
    )

    repo = SqlitePortfolioRepo()
    assert [a["name"] for a in repo.get_accounts()] == ["USD"]
    assert [h["account"] for h in repo.get_holdings()] == ["USD"]
    assert {t["account"] for t in repo.get_transactions()} == {"USD"}
    assert {lot["account"] for lot in repo.get_lots()} == {"USD"}
    assert {d["account"] for d in repo.get_realized_pnl()} == {"USD"}
    assert {d["account"] for d in repo.get_dividends()} == {"USD"}

    assert "PAPER" in [a["name"] for a in repo.get_accounts(include_paper=True)]
    assert [h["ticker"] for h in repo.get_holdings("PAPER")] == ["AAA.TO"]
    assert {h["account"] for h in repo.get_holdings(include_paper=True)} == {
        "USD",
        "PAPER",
    }
    assert "PAPER" in {
        t["account"] for t in repo.get_transactions(include_paper=True)
    }
    assert "PAPER" in {
        lot["account"] for lot in repo.get_lots(include_paper=True)
    }
    assert "PAPER" in {
        d["account"] for d in repo.get_realized_pnl(include_paper=True)
    }
    assert "PAPER" in {
        d["account"] for d in repo.get_dividends(include_paper=True)
    }

    service = PortfolioService()
    assert [a["name"] for a in service.get_accounts()] == ["USD"]
    assert [a["name"] for a in service.get_accounts(include_paper=True)] == [
        "PAPER",
        "USD",
    ]
    assert {h["account"] for h in service.get_holdings()} == {"USD"}
    assert [h["ticker"] for h in service.get_holdings("PAPER")] == ["AAA.TO"]
    assert {t["account"] for t in service.get_transactions()} == {"USD"}
    assert "PAPER" in {
        t["account"] for t in service.get_transactions(include_paper=True)
    }
    assert {lot["account"] for lot in service.get_lots()} == {"USD"}
    assert {d["account"] for d in service.get_realized_pnl()} == {"USD"}
    assert {d["account"] for d in service.get_dividends()} == {"USD"}
