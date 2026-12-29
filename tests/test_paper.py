"""Tests for paper trading / shadow portfolio (P2.2)."""

from __future__ import annotations

from datetime import date

import pytest

from src import paper
from src import performance_report as report
from src import portfolio
from src.database import ALL_MODELS, Account, PortfolioSnapshot, db, init_db
from src.ledger import Ledger


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    monkeypatch.setattr("src.data_client.get_usd_to_cad", lambda: 1.35)
    monkeypatch.setattr("src.portfolio._auto_sync_portfolio", lambda: None)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _prices(tickers):
    return {t: (100.0, 99.0) for t in tickers}


def _seed_paper_account(ledger: Ledger, name: str = "PAPER", cash: float = 10_000.0):
    acc = ledger.ensure_account(name, "CAD", kind="paper")
    ledger.record_deposit(acc, cash, "CAD", trade_date=date(2026, 1, 2))
    ledger.record_buy(
        acc,
        "AAA.TO",
        10,
        50.0,
        currency="CAD",
        trade_date=date(2026, 1, 3),
    )
    return acc


# ---------------------------------------------------------------------------
# Account kind helpers
# ---------------------------------------------------------------------------


def test_account_kind_helpers():
    ledger = Ledger()
    paper_acc = _seed_paper_account(ledger)
    real = ledger.ensure_account("CAD", "CAD")

    assert paper.is_paper_account(paper_acc) is True
    assert paper.is_paper_account("paper") is True
    assert paper.is_paper_account(real) is False
    assert paper.is_paper_account("missing") is False
    assert paper.is_paper_account(None) is False
    assert [a.name for a in paper.paper_accounts()] == ["PAPER"]
    assert [a.name for a in paper.real_accounts()] == ["CAD"]
    assert paper.get_paper_account().name == "PAPER"
    assert paper.get_paper_account("CAD") is None


# ---------------------------------------------------------------------------
# Portfolio facade exclusion
# ---------------------------------------------------------------------------


def test_load_excludes_paper_by_default():
    ledger = Ledger()
    _seed_paper_account(ledger)
    real = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(real, 1_000.0, "CAD", trade_date=date(2026, 1, 2))

    load = portfolio.load()
    assert "PAPER" not in load["accounts"]
    assert load["accounts"]["CAD"]["cash"] == 1_000.0

    all_load = portfolio.load(include_paper=True)
    assert "PAPER" in all_load["accounts"]
    assert all_load["accounts"]["PAPER"]["holdings"]["AAA.TO"]["shares"] == 10.0


def test_snapshot_excludes_paper_from_real_net_worth(monkeypatch):
    ledger = Ledger()
    _seed_paper_account(ledger)
    real = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(real, 1_000.0, "CAD", trade_date=date(2026, 1, 2))

    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch", lambda tickers: _prices(tickers)
    )
    real_snap = portfolio.snapshot()
    assert real_snap["net_worth"] == pytest.approx(1_000.0)
    assert all(row["account"] != "PAPER" for row in real_snap["rows"])

    paper_snap = portfolio.snapshot(account_kind="paper")
    # 10_000 deposit - 500 cost = 9_500 cash + 10 * 100 price = 1_000 value
    assert paper_snap["net_worth"] == pytest.approx(10_500.0)
    assert paper_snap["cash"] == pytest.approx(9_500.0)
    assert len(paper_snap["rows"]) == 1
    assert paper_snap["rows"][0]["account"] == "PAPER"

    all_snap = portfolio.snapshot(account_kind="all")
    assert all_snap["net_worth"] == pytest.approx(11_500.0)


def test_log_net_worth_keeps_paper_out_of_aggregate(monkeypatch):
    ledger = Ledger()
    _seed_paper_account(ledger)
    real = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(real, 2_000.0, "CAD", trade_date=date(2026, 1, 2))

    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch", lambda tickers: _prices(tickers)
    )
    portfolio.log_net_worth()

    aggregate = PortfolioSnapshot.get(
        (PortfolioSnapshot.account.is_null(True))
        & (PortfolioSnapshot.snapshot_date == date.today().isoformat())
    )
    assert aggregate.net_worth_cents == 200_000
    paper_row = PortfolioSnapshot.get(
        (PortfolioSnapshot.account == Account.get(Account.name == "PAPER"))
        & (PortfolioSnapshot.snapshot_date == date.today().isoformat())
    )
    assert paper_row.net_worth_cents == 1_050_000
    real_row = PortfolioSnapshot.get(
        (PortfolioSnapshot.account == Account.get(Account.name == "CAD"))
        & (PortfolioSnapshot.snapshot_date == date.today().isoformat())
    )
    assert real_row.net_worth_cents == 200_000


def test_log_daily_snapshot_paper_only_never_writes_aggregate(monkeypatch):
    ledger = Ledger()
    _seed_paper_account(ledger)
    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch", lambda tickers: _prices(tickers)
    )

    assert portfolio.log_daily_snapshot() is None
    assert PortfolioSnapshot.select().where(PortfolioSnapshot.account.is_null(True)).count() == 0
    assert (
        PortfolioSnapshot.select()
        .where(PortfolioSnapshot.account == Account.get(Account.name == "PAPER"))
        .count()
        == 1
    )


def test_paper_writes_do_not_trigger_auto_sync(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "src.portfolio._auto_sync_portfolio", lambda: calls.append("sync")
    )
    ledger = Ledger()
    _seed_paper_account(ledger)

    portfolio.add_position("PAPER", "BBB.TO", 5, 20.0)
    portfolio.deposit_cash(100.0, "CAD", account="PAPER")
    portfolio.sell_position("PAPER", "BBB.TO", 5, 25.0)
    assert calls == []

    portfolio.add_position("CAD", "CCC.TO", 1, 10.0)
    assert calls == ["sync"]


# ---------------------------------------------------------------------------
# Performance / reporting exclusion
# ---------------------------------------------------------------------------


def test_load_external_flows_excludes_paper_deposits():
    ledger = Ledger()
    _seed_paper_account(ledger)
    real = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(real, 1_000.0, "CAD", trade_date=date(2026, 1, 2))

    flows = report.load_external_flows(fx_lookup=lambda d: 1.0)
    assert all(flow["account"] != "PAPER" for flow in flows)
    assert [flow["account"] for flow in flows] == ["CAD"]
    assert flows[0]["amount_cad"] == pytest.approx(1_000.0)


def test_load_pnl_components_excludes_paper_activity():
    ledger = Ledger()
    paper_acc = ledger.ensure_account("PAPER", "CAD", kind="paper")
    ledger.record_deposit(paper_acc, 10_000.0, "CAD", trade_date=date(2026, 1, 2))
    ledger.record_buy(
        paper_acc,
        "AAA.TO",
        10,
        50.0,
        currency="CAD",
        trade_date=date(2026, 1, 3),
        fee=5.0,
    )
    ledger.record_sell(
        paper_acc,
        "AAA.TO",
        5,
        60.0,
        currency="CAD",
        trade_date=date(2026, 2, 3),
        fee=4.0,
    )
    ledger.record_dividend(
        paper_acc,
        "AAA.TO",
        5,
        2.0,
        currency="CAD",
        pay_date=date(2026, 3, 1),
    )

    real = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(real, 5_000.0, "CAD", trade_date=date(2026, 1, 2))

    snap = {
        "rows": [],
        "net_worth": 5_000.0,
        "cash": 5_000.0,
        "fx_usd_cad": 1.35,
    }
    pnl = report.load_pnl_components(snap=snap, fx=1.35)
    assert pnl["realized_pnl_cad"] == pytest.approx(0.0)
    assert pnl["unrealized_pnl_cad"] == pytest.approx(0.0)
    assert pnl["dividends_cad"] == pytest.approx(0.0)
    assert pnl["fees_cad"] == pytest.approx(0.0)


def test_currency_exposure_treats_paper_cash_as_real_only():
    ledger = Ledger()
    usd_paper = ledger.ensure_account("PAPER_USD", "USD", kind="paper")
    ledger.record_deposit(usd_paper, 10_000.0, "USD", trade_date=date(2026, 1, 2))
    usd_real = ledger.ensure_account("USD", "USD")
    ledger.record_deposit(usd_real, 100.0, "USD", trade_date=date(2026, 1, 2))

    snap = {
        "rows": [],
        "net_worth": 270.0,
        "cash": 270.0,
        "fx_usd_cad": 1.35,
    }
    exposure = report.currency_exposure_from_snap(snap, fx=1.35)
    # Only the real 100 USD * 1.35 = 135 CAD of cash is USD exposure.
    assert exposure["USD"] == pytest.approx(135.0 / 270.0)
    assert exposure["CAD"] == pytest.approx(135.0 / 270.0)


def test_brief_ledger_mirror_excludes_paper_accounts(monkeypatch):
    ledger = Ledger()
    _seed_paper_account(ledger)
    real = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(real, 1_000.0, "CAD", trade_date=date(2026, 1, 2))
    ledger.record_buy(
        real,
        "BBB.TO",
        5,
        10.0,
        currency="CAD",
        trade_date=date(2026, 1, 3),
    )

    from src import brief

    pushed: dict[str, list] = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

    class FakeClient:
        def post(self, url, json=None, headers=None):
            table = url.split("?")[0].rsplit("/", 1)[-1]
            pushed.setdefault(table, []).extend(json or [])
            return FakeResponse()

    brief._upsert_ledger(
        FakeClient(),
        "https://example.test/rest/v1",
        {},
        {"fx_usd_cad": 1.35},
    )
    for rows in pushed.values():
        assert all(row["account"] != "PAPER" for row in rows)
    assert any(row["account"] == "CAD" for row in pushed.get("ledger_transactions", []))
