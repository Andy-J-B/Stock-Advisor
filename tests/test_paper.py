"""Tests for paper trading / shadow portfolio (P2.2)."""

from __future__ import annotations

from datetime import date

import pytest

from src import market_calendar, paper
from src import performance_report as report
from src import portfolio
from src.database import (
    ALL_MODELS,
    Account,
    PaperCompareSnapshot,
    PortfolioSnapshot,
    db,
    init_db,
)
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
        & (PortfolioSnapshot.snapshot_date == market_calendar.market_today().isoformat())
    )
    assert aggregate.net_worth_cents == 200_000
    paper_row = PortfolioSnapshot.get(
        (PortfolioSnapshot.account == Account.get(Account.name == "PAPER"))
        & (PortfolioSnapshot.snapshot_date == market_calendar.market_today().isoformat())
    )
    assert paper_row.net_worth_cents == 1_050_000
    real_row = PortfolioSnapshot.get(
        (PortfolioSnapshot.account == Account.get(Account.name == "CAD"))
        & (PortfolioSnapshot.snapshot_date == market_calendar.market_today().isoformat())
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


# ---------------------------------------------------------------------------
# Planning context and lots
# ---------------------------------------------------------------------------


def test_build_context_scopes_to_paper_account(monkeypatch):
    from src import planning

    ledger = Ledger()
    _seed_paper_account(ledger, cash=10_000.0)
    real = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(real, 2_000.0, "CAD", trade_date=date(2026, 1, 2))
    ledger.record_buy(
        real, "BBB.TO", 5, 100.0, currency="CAD", trade_date=date(2026, 1, 3)
    )

    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch", lambda tickers: _prices(tickers)
    )

    real_ctx = planning.build_context(sector_lookup={})
    assert real_ctx.account is None
    assert real_ctx.net_worth_cad == pytest.approx(2_000.0)
    assert "AAA.TO" not in real_ctx.holdings
    assert "BBB.TO" in real_ctx.holdings

    paper_ctx = planning.build_context(account="PAPER", sector_lookup={})
    assert paper_ctx.account == "PAPER"
    assert paper_ctx.net_worth_cad == pytest.approx(10_500.0)
    assert paper_ctx.cash_cad == pytest.approx(9_500.0)
    assert paper_ctx.holdings["AAA.TO"]["shares"] == pytest.approx(10.0)
    assert "BBB.TO" not in paper_ctx.holdings


def test_default_lots_are_scoped_to_account_kind():
    from src import planning

    ledger = Ledger()
    paper_acc = ledger.ensure_account("PAPER", "CAD", kind="paper")
    ledger.record_deposit(paper_acc, 1_000.0, "CAD", trade_date=date(2026, 1, 2))
    ledger.record_buy(
        paper_acc, "AAA.TO", 10, 50.0, currency="CAD", trade_date=date(2026, 1, 3)
    )
    real = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(real, 1_000.0, "CAD", trade_date=date(2026, 1, 2))
    ledger.record_buy(
        real, "AAA.TO", 4, 40.0, currency="CAD", trade_date=date(2026, 1, 4)
    )

    paper_lots = planning._default_lots("AAA.TO", account="PAPER")
    assert len(paper_lots) == 1
    assert paper_lots[0]["remaining_quantity"] == pytest.approx(10.0)
    assert paper_lots[0]["cost_per_share"] == pytest.approx(50.0)

    real_lots = planning._default_lots("AAA.TO")
    assert len(real_lots) == 1
    assert real_lots[0]["remaining_quantity"] == pytest.approx(4.0)
    assert real_lots[0]["cost_per_share"] == pytest.approx(40.0)

    bad = Account.get(Account.name == "PAPER")
    bad.kind = paper.ARCHIVED_PAPER_KIND
    bad.save()
    assert planning._default_lots("AAA.TO") == real_lots


# ---------------------------------------------------------------------------
# Init / reset
# ---------------------------------------------------------------------------


def test_paper_default_dates_use_market_clock(monkeypatch):
    monkeypatch.setattr(
        market_calendar, "market_today", lambda now=None: date(2026, 12, 31)
    )
    assert paper._trade_date_iso() == "2026-12-31"
    assert paper._coerce_capture_date(None) == date(2026, 12, 31)
    result = paper.init_paper(cash=1_000.0)
    assert result["created"] is True
    from src.database import Transaction

    deposit = Transaction.get(Transaction.external_id == "paper-init:PAPER")
    assert deposit.trade_date == "2026-12-31"


def test_init_paper_is_idempotent():
    first = paper.init_paper(cash=5_000.0, currency="CAD", benchmark="XEQT.TO")
    assert first["created"] is True
    assert first["virtual_cash"] == 5_000.0
    assert first["benchmark"] == "XEQT.TO"
    acc = Account.get(Account.name == "PAPER")
    assert acc.kind == paper.PAPER_KIND
    assert acc.currency == "CAD"
    assert portfolio.load(include_paper=True)["accounts"]["PAPER"]["cash"] == 5_000.0

    second = paper.init_paper(cash=999.0)
    assert second["created"] is False
    assert second["virtual_cash"] == 999.0
    # No duplicate deposit was written.
    from src.ledger import Ledger

    assert float(Ledger().get_cash(acc)) == pytest.approx(5_000.0)


def test_init_paper_reset_archives_old_account():
    paper.init_paper(cash=5_000.0)
    result = paper.init_paper(cash=2_500.0, reset=True)
    assert result["created"] is True
    assert result["archived"] and result["archived"].startswith("PAPER_ARCHIVED_")

    active = Account.get(Account.name == "PAPER")
    assert active.kind == paper.PAPER_KIND
    archived = Account.get(Account.name == result["archived"])
    assert archived.kind == paper.ARCHIVED_PAPER_KIND

    from src.ledger import Ledger

    ledger = Ledger()
    assert float(ledger.get_cash(active)) == pytest.approx(2_500.0)
    assert float(ledger.get_cash(archived)) == pytest.approx(5_000.0)
    # Archived paper accounts are neither real accounts nor active paper.
    assert [a.name for a in paper.real_accounts()] == []
    assert [a.name for a in paper.paper_accounts()] == ["PAPER"]
    assert "PAPER" not in portfolio.load(include_paper=True)["accounts"] or (
        portfolio.load(include_paper=True)["accounts"]["PAPER"]["cash"] == 2_500.0
    )


def test_init_paper_refuses_existing_real_account():
    ledger = Ledger()
    ledger.ensure_account("PAPER", "CAD")
    with pytest.raises(ValueError, match="not a paper account"):
        paper.init_paper()


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


class _DummyPlan:
    def __init__(
        self,
        ticker,
        action,
        price,
        shares,
        *,
        currency="CAD",
        accepted=True,
    ):
        self.ticker = ticker
        self.action = action
        self.price = price
        self.suggested_shares = shares
        self.currency = currency
        self.accepted = accepted

    def to_dict(self):
        return {
            "ticker": self.ticker,
            "action": self.action,
            "price": self.price,
            "suggested_shares": self.suggested_shares,
            "currency": self.currency,
            "accepted": self.accepted,
        }


def test_execute_plans_buy_applies_costs_and_is_idempotent():
    paper.init_paper(cash=10_000.0)
    plans = [_DummyPlan("AAA.TO", "Buy", 100.0, 10)]

    results = paper.execute_plans(
        plans,
        trade_date=date(2026, 2, 2),
        settings={"paper_commission_bps": 10.0, "paper_slippage_bps": 5.0},
    )
    assert len(results) == 1
    res = results[0]
    assert res["status"] == "executed"
    assert res["side"] == "buy"
    assert res["shares"] == 10
    assert res["price"] == pytest.approx(100.0 * 1.0005)
    assert res["notional_account"] == pytest.approx(10 * 100.0 * 1.0005)
    assert res["fee"] == pytest.approx(10 * 100.0 * 1.0005 * 0.001)
    assert res["txn_id"] is not None

    from src.ledger import Ledger

    ledger = Ledger()
    acc = Account.get(Account.name == "PAPER")
    cash = float(ledger.get_cash(acc))
    assert cash == pytest.approx(10_000.0 - res["notional_account"] - res["fee"])
    pos = ledger.get_positions(acc)
    assert [(p.symbol, float(p.shares)) for p in pos] == [("AAA.TO", 10.0)]

    again = paper.execute_plans(plans, trade_date=date(2026, 2, 2))
    assert again[0]["status"] == "duplicate"
    assert again[0]["txn_id"] == res["txn_id"]
    assert float(ledger.get_cash(acc)) == pytest.approx(cash)
    assert len(ledger.get_transactions(acc)) == 2  # deposit + buy


def test_execute_plans_trim_sells_and_caps_at_holding():
    paper.init_paper(cash=10_000.0)
    paper.execute_plans(
        [_DummyPlan("AAA.TO", "Buy", 100.0, 10)],
        trade_date=date(2026, 2, 2),
        settings={"paper_commission_bps": 0.0, "paper_slippage_bps": 0.0},
    )
    res = paper.execute_plans(
        [_DummyPlan("AAA.TO", "Trim", 120.0, 15)],
        trade_date=date(2026, 2, 3),
        settings={"paper_commission_bps": 0.0, "paper_slippage_bps": 0.0},
    )[0]
    assert res["status"] == "executed"
    assert res["side"] == "sell"
    assert res["shares"] == 10  # capped at holding
    assert res["realized_pnl"] == pytest.approx(200.0)

    from src.ledger import Ledger

    ledger = Ledger()
    acc = Account.get(Account.name == "PAPER")
    assert ledger.get_positions(acc) == []

    missing = paper.execute_plans(
        [_DummyPlan("AAA.TO", "Trim", 120.0, 5)],
        trade_date=date(2026, 2, 4),
    )[0]
    assert missing["status"] == "skipped"
    assert "Not held" in missing["reason"]


def test_execute_plans_skips_unaccepted_insufficient_and_dry_run():
    paper.init_paper(cash=500.0)
    unaccepted = paper.execute_plans(
        [_DummyPlan("AAA.TO", "Buy", 100.0, 1, accepted=False)],
        trade_date=date(2026, 2, 2),
    )[0]
    assert unaccepted["status"] == "skipped"
    assert "not accepted" in unaccepted["reason"].lower()

    too_big = paper.execute_plans(
        [_DummyPlan("AAA.TO", "Buy", 100.0, 10)],
        trade_date=date(2026, 2, 2),
    )[0]
    assert too_big["status"] == "skipped"
    assert "Insufficient paper cash" in too_big["reason"]

    dry = paper.execute_plans(
        [_DummyPlan("AAA.TO", "Buy", 10.0, 5)],
        trade_date=date(2026, 2, 2),
        dry_run=True,
    )[0]
    assert dry["status"] == "would_execute"
    assert dry["txn_id"] is None
    from src.ledger import Ledger

    acc = Account.get(Account.name == "PAPER")
    assert float(Ledger().get_cash(acc)) == pytest.approx(500.0)

    ignored = paper.execute_plans(
        [_DummyPlan("AAA.TO", "Hold", 10.0, 0)], trade_date=date(2026, 2, 2)
    )
    assert ignored[0]["status"] == "ignored"


def test_execute_plans_requires_paper_account():
    with pytest.raises(ValueError, match="No paper account"):
        paper.execute_plans([_DummyPlan("AAA.TO", "Buy", 10.0, 1)])


def test_run_paper_plans_and_logs_shadow_snapshot(monkeypatch):
    from src import planning

    paper.init_paper(cash=10_000.0)
    captured = {}

    def fake_build_context(*args, **kwargs):
        captured["context_kwargs"] = kwargs
        return planning.PlanContext(
            net_worth_cad=10_000.0,
            cash_cad=10_000.0,
            fx_usd_cad=1.35,
            holdings={},
            account=kwargs.get("account"),
        )

    def fake_plan_tickers(tickers, *, context=None, **kwargs):
        captured["tickers"] = tickers
        captured["plan_account"] = context.account
        return [_DummyPlan("AAA.TO", "Buy", 50.0, 2)]

    monkeypatch.setattr(planning, "build_context", fake_build_context)
    monkeypatch.setattr(planning, "plan_tickers", fake_plan_tickers)
    monkeypatch.setattr("src.database.get_watchlist", lambda: ["W1.TO"])
    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch", lambda tickers: _prices(tickers)
    )

    report = paper.run_paper(trade_date=date(2026, 2, 5), ignore_earnings=True)

    assert captured["context_kwargs"] == {"account": "PAPER"}
    assert captured["tickers"] == ["W1.TO"]
    assert captured["plan_account"] == "PAPER"
    assert report["account"] == "PAPER"
    assert report["trade_date"] == "2026-02-05"
    assert report["plans"][0]["ticker"] == "AAA.TO"
    assert report["executions"][0]["status"] == "executed"
    # Post-trade snapshot values the 2 shares at 100 while paying ~50 each.
    assert report["snapshot"]["net_worth"] == pytest.approx(10_099.84, abs=0.5)
    assert PortfolioSnapshot.select().where(
        PortfolioSnapshot.account.is_null(True)
    ).count() == 0
    paper_row = PortfolioSnapshot.get(
        PortfolioSnapshot.account == Account.get(Account.name == "PAPER")
    )
    assert paper_row.snapshot_date == "2026-02-05"
    assert paper_row.net_worth_cents == round(
        report["snapshot"]["net_worth"] * 100
    )


def test_log_paper_snapshots_scopes_account_and_date(monkeypatch):
    ledger = Ledger()
    acc1 = _seed_paper_account(ledger, name="PAPER", cash=1_000.0)
    _seed_paper_account(ledger, name="PAPER2", cash=500.0)
    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch",
        lambda tickers: _prices(tickers),
    )

    snap = portfolio.snapshot(account_kind="paper", account="PAPER")
    portfolio.log_paper_snapshots(
        snap, account="PAPER", snapshot_date=date(2026, 2, 5)
    )
    rows = list(
        PortfolioSnapshot.select().where(PortfolioSnapshot.account.is_null(False))
    )
    assert len(rows) == 1
    assert rows[0].account_id == acc1.id
    assert rows[0].snapshot_date == "2026-02-05"
    assert PortfolioSnapshot.select().where(
        PortfolioSnapshot.account.is_null(True)
    ).count() == 0

    # Unknown or real account names are ignored rather than falling back to all.
    assert portfolio.log_paper_snapshots(account="NOPE") is None
    assert portfolio.log_paper_snapshots(account="CAD") is None


def test_log_paper_snapshots_isolates_multiple_paper_accounts(monkeypatch):
    ledger = Ledger()
    paper_acc = ledger.ensure_account("PAPER", "CAD", kind="paper")
    ledger.record_deposit(paper_acc, 1_000.0, "CAD", trade_date=date(2026, 1, 2))
    plan_acc = ledger.ensure_account("TRADE_PLAN", "CAD", kind="paper")
    ledger.record_deposit(plan_acc, 2_000.0, "CAD", trade_date=date(2026, 1, 2))
    ledger.record_buy(
        plan_acc, "AAA.TO", 10, 50.0, currency="CAD", trade_date=date(2026, 1, 3)
    )
    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch",
        lambda tickers: _prices(tickers),
    )

    portfolio.log_paper_snapshots(snapshot_date=date(2026, 2, 5))

    rows = {
        row.account_id: row
        for row in PortfolioSnapshot.select().where(
            PortfolioSnapshot.snapshot_date == "2026-02-05",
            PortfolioSnapshot.account.is_null(False),
        )
    }
    assert set(rows) == {paper_acc.id, plan_acc.id}
    assert rows[paper_acc.id].net_worth_cents == 100_000
    assert rows[plan_acc.id].net_worth_cents == 250_000
    assert PortfolioSnapshot.select().where(
        PortfolioSnapshot.account.is_null(True)
    ).count() == 0


def test_run_paper_dry_run_does_not_execute_or_log(monkeypatch):
    from src import planning

    paper.init_paper(cash=1_000.0)
    monkeypatch.setattr(
        planning,
        "build_context",
        lambda **kwargs: planning.PlanContext(
            net_worth_cad=1_000.0,
            cash_cad=1_000.0,
            holdings={},
            account=kwargs.get("account"),
        ),
    )
    monkeypatch.setattr(
        planning,
        "plan_tickers",
        lambda tickers, **kwargs: [_DummyPlan("AAA.TO", "Buy", 10.0, 1)],
    )
    report = paper.run_paper(
        tickers=["AAA.TO"], dry_run=True, trade_date=date(2026, 2, 5)
    )
    assert report["executions"][0]["status"] == "would_execute"
    assert report["snapshot"] is None
    assert PortfolioSnapshot.select().count() == 0


# ---------------------------------------------------------------------------
# Paper-scoped performance data
# ---------------------------------------------------------------------------


def test_snapshot_curve_scopes_to_paper_accounts():
    ledger = Ledger()
    paper_acc = ledger.ensure_account("PAPER", "CAD", kind="paper")
    real = ledger.ensure_account("CAD", "CAD")
    PortfolioSnapshot.create(
        snapshot_date="2026-01-02",
        account=None,
        net_worth_cents=200_000,
        invested_cents=100_000,
        cash_cents=100_000,
        fx_rate_e8=135_000_000,
    )
    PortfolioSnapshot.create(
        snapshot_date="2026-01-02",
        account=real,
        net_worth_cents=200_000,
        invested_cents=100_000,
        cash_cents=100_000,
        fx_rate_e8=135_000_000,
    )
    PortfolioSnapshot.create(
        snapshot_date="2026-01-02",
        account=paper_acc,
        net_worth_cents=100_000,
        invested_cents=50_000,
        cash_cents=50_000,
        fx_rate_e8=135_000_000,
    )
    PortfolioSnapshot.create(
        snapshot_date="2026-01-03",
        account=paper_acc,
        net_worth_cents=105_000,
        invested_cents=50_000,
        cash_cents=55_000,
        fx_rate_e8=135_000_000,
    )

    from src import performance_report as report

    real_curve = report.load_snapshot_curve()
    assert [row["net_worth"] for row in real_curve] == [2_000.0]

    paper_curve = report.load_snapshot_curve(
        account_kind="paper", account="PAPER"
    )
    assert [row["date"] for row in paper_curve] == [
        date(2026, 1, 2),
        date(2026, 1, 3),
    ]
    assert [row["net_worth"] for row in paper_curve] == [1_000.0, 1_050.0]
    assert [row["cash"] for row in paper_curve] == [500.0, 550.0]


def test_external_flows_and_pnl_scope_to_paper():
    from src import performance_report as report

    ledger = Ledger()
    paper_acc = ledger.ensure_account("PAPER", "CAD", kind="paper")
    ledger.record_deposit(paper_acc, 1_000.0, "CAD", trade_date=date(2026, 1, 2))
    ledger.record_buy(
        paper_acc,
        "AAA.TO",
        10,
        50.0,
        currency="CAD",
        trade_date=date(2026, 1, 3),
        fee=2.0,
    )
    ledger.record_sell(
        paper_acc,
        "AAA.TO",
        5,
        60.0,
        currency="CAD",
        trade_date=date(2026, 2, 3),
        fee=1.0,
    )
    real = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(real, 5_000.0, "CAD", trade_date=date(2026, 1, 2))

    paper_flows = report.load_external_flows(
        fx_lookup=lambda d: 1.0, account_kind="paper", account="PAPER"
    )
    assert [f["account"] for f in paper_flows] == ["PAPER"]
    assert paper_flows[0]["amount_cad"] == pytest.approx(1_000.0)

    paper_pnl = report.load_pnl_components(
        snap={"rows": [], "net_worth": 1_000.0, "cash": 1_000.0, "fx_usd_cad": 1.35},
        fx=1.35,
        account_kind="paper",
        account="PAPER",
    )
    assert paper_pnl["realized_pnl_cad"] == pytest.approx(48.0)
    assert paper_pnl["fees_cad"] == pytest.approx(3.0)
    assert paper_pnl["dividends_cad"] == pytest.approx(0.0)
    assert paper_pnl["reconciles"] is True


# ---------------------------------------------------------------------------
# Status / comparison
# ---------------------------------------------------------------------------


def test_paper_status_tracks_days_and_promotion_eligibility(monkeypatch):
    paper.init_paper(cash=1_000.0, trade_date=date(2026, 1, 2))
    paper.execute_plans(
        [_DummyPlan("AAA.TO", "Buy", 50.0, 10)],
        trade_date=date(2026, 1, 2),
        settings={"paper_commission_bps": 0.0, "paper_slippage_bps": 0.0},
    )
    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch", lambda tickers: _prices(tickers)
    )
    status = paper.paper_status(today=date(2026, 4, 5))
    assert status["exists"] is True
    assert status["account"] == "PAPER"
    assert status["start_date"] == "2026-01-02"
    assert status["days"] == 93
    assert status["min_days"] == 90
    # 10 shares bought at 50, marked at 100 => +50% on 1,000.
    assert status["net_worth_cad"] == pytest.approx(1_500.0)
    assert status["total_return_pct"] == pytest.approx(50.0)
    assert status["days_gate_met"] is True
    assert status["return_gate_met"] is True
    assert status["days_remaining"] == 0
    assert status["eligible"] is True
    assert status["pnl"]["reconciles"] is True

    early = paper.paper_status(today=date(2026, 2, 1))
    assert early["days"] == 30
    assert early["days_gate_met"] is False
    assert early["return_gate_met"] is True
    assert early["days_remaining"] == 60
    assert early["eligible"] is False

    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch",
        lambda tickers: {t: (10.0, 9.0) for t in tickers},
    )
    losing = paper.paper_status(today=date(2026, 4, 5))
    assert losing["days_gate_met"] is True
    assert losing["return_gate_met"] is False
    assert losing["eligible"] is False

    missing = paper.paper_status(account="NOPE")
    assert missing["exists"] is False


def test_compare_paper_aligns_real_paper_and_benchmark():
    ledger = Ledger()
    paper.init_paper(cash=1_000.0, trade_date=date(2026, 1, 2))
    paper_acc = Account.get(Account.name == "PAPER")
    real = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(real, 1_000.0, "CAD", trade_date=date(2026, 1, 2))

    PortfolioSnapshot.create(
        snapshot_date="2026-01-02",
        account=None,
        net_worth_cents=100_000,
        invested_cents=100_000,
        cash_cents=0,
        fx_rate_e8=135_000_000,
    )
    PortfolioSnapshot.create(
        snapshot_date="2026-01-04",
        account=None,
        net_worth_cents=110_000,
        invested_cents=110_000,
        cash_cents=0,
        fx_rate_e8=135_000_000,
    )
    PortfolioSnapshot.create(
        snapshot_date="2026-01-02",
        account=paper_acc,
        net_worth_cents=100_000,
        invested_cents=0,
        cash_cents=100_000,
        fx_rate_e8=135_000_000,
    )
    PortfolioSnapshot.create(
        snapshot_date="2026-01-04",
        account=paper_acc,
        net_worth_cents=105_000,
        invested_cents=0,
        cash_cents=105_000,
        fx_rate_e8=135_000_000,
    )

    def price_loader(ticker, start, end):
        assert ticker == "VFV.TO"
        return [
            (date(2026, 1, 2), 100.0),
            (date(2026, 1, 4), 110.0),
        ]

    def fx_loader(start, end):
        return []

    result = paper.compare_paper(
        since=date(2026, 1, 2),
        benchmark="VFV.TO",
        price_loader=price_loader,
        fx_loader=fx_loader,
        today=date(2026, 1, 5),
    )
    comp = result["comparison"]
    assert result["start"] == "2026-01-02"
    assert result["end"] == "2026-01-04"
    assert comp["paper_twr"] == pytest.approx(0.05)
    assert comp["real_twr"] == pytest.approx(0.10)
    assert comp["benchmark_total_return"] == pytest.approx(0.10)
    assert comp["paper_excess_return"] == pytest.approx(-0.05)
    assert comp["real_excess_return"] == pytest.approx(0.0)
    assert comp["paper_vs_real"] == pytest.approx(-0.05)
    assert result["paper"]["benchmark"]["symbols"] == ["VFV.TO"]
    assert result["real"]["benchmark"]["symbols"] == ["VFV.TO"]
    # Paper flows only include the virtual cash deposit.
    assert [f["account"] for f in result["paper"]["cash_flows"]] == ["PAPER"]
    assert [f["account"] for f in result["real"]["cash_flows"]] == ["CAD"]


def test_compare_strategies_includes_paper_trade_plan_and_predictions():
    for name in ("PAPER", "TRADE_PLAN", "PREDICTIONS"):
        paper.init_paper(
            account=name,
            cash=1_000.0,
            trade_date=date(2026, 1, 1),
        )
    account_values = {
        "PAPER": 102_000,
        "TRADE_PLAN": 103_000,
        "PREDICTIONS": 104_000,
    }
    for snap_date, real_cents in (("2026-01-02", 100_000), ("2026-01-04", 110_000)):
        PortfolioSnapshot.create(
            snapshot_date=snap_date,
            account=None,
            net_worth_cents=real_cents,
            invested_cents=real_cents,
            cash_cents=0,
            fx_rate_e8=135_000_000,
        )
        for name, end_cents in account_values.items():
            cents = 100_000 if snap_date == "2026-01-02" else end_cents
            PortfolioSnapshot.create(
                snapshot_date=snap_date,
                account=Account.get(Account.name == name),
                net_worth_cents=cents,
                invested_cents=0,
                cash_cents=cents,
                fx_rate_e8=135_000_000,
            )

    def price_loader(ticker, start, end):
        assert ticker == "VFV.TO"
        return [
            (date(2026, 1, 2), 100.0),
            (date(2026, 1, 4), 105.0),
        ]

    result = paper.compare_strategies(
        sync=False,
        since=date(2026, 1, 2),
        period=None,
        benchmark="VFV.TO",
        price_loader=price_loader,
        fx_loader=lambda start, end: [],
        today=date(2026, 1, 5),
    )
    assert result["available"] is True
    by_key = {row["key"]: row for row in result["strategies"]}
    assert set(by_key) == {"REAL", "PAPER", "TRADE_PLAN", "PREDICTIONS"}
    assert by_key["PAPER"]["total_return"] == pytest.approx(0.02)
    assert by_key["TRADE_PLAN"]["total_return"] == pytest.approx(0.03)
    assert by_key["PREDICTIONS"]["total_return"] == pytest.approx(0.04)
    assert by_key["REAL"]["total_return"] == pytest.approx(0.10)
    assert result["leader_key"] == "REAL"
    assert result["benchmark"]["total_return"] == pytest.approx(0.05)

    filtered = paper.compare_strategies(
        sync=False,
        accounts="PAPER,PREDICTIONS",
        since=date(2026, 1, 2),
        period=None,
        benchmark="VFV.TO",
        price_loader=price_loader,
        fx_loader=lambda start, end: [],
        today=date(2026, 1, 5),
    )
    assert {
        row["key"] for row in filtered["strategies"]
    } == {"REAL", "PAPER", "PREDICTIONS"}


def test_compare_paper_captures_daily_snapshot_and_reports_diff(monkeypatch):
    ledger = Ledger()
    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch", lambda tickers: _prices(tickers)
    )
    paper.init_paper(cash=1_000.0, trade_date=date(2026, 1, 2))
    paper_acc = Account.get(Account.name == "PAPER")
    real = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(real, 1_000.0, "CAD", trade_date=date(2026, 1, 2))
    ledger.record_buy(
        paper_acc, "AAA.TO", 10, 50.0, currency="CAD", trade_date=date(2026, 1, 3)
    )
    ledger.record_buy(
        real, "BBB.TO", 4, 25.0, currency="CAD", trade_date=date(2026, 1, 3)
    )

    def add_snaps(day: str, paper_cents: int, real_cents: int):
        PortfolioSnapshot.create(
            snapshot_date=day,
            account=None,
            net_worth_cents=real_cents,
            invested_cents=real_cents,
            cash_cents=0,
            fx_rate_e8=135_000_000,
        )
        PortfolioSnapshot.create(
            snapshot_date=day,
            account=paper_acc,
            net_worth_cents=paper_cents,
            invested_cents=0,
            cash_cents=paper_cents,
            fx_rate_e8=135_000_000,
        )

    add_snaps("2026-01-02", 100_000, 100_000)
    add_snaps("2026-01-04", 105_000, 110_000)

    def price_loader(ticker, start, end):
        assert ticker == "VFV.TO"
        return [
            (date(2026, 1, 2), 100.0),
            (date(2026, 1, 4), 110.0),
            (date(2026, 1, 6), 120.0),
        ]

    def fx_loader(start, end):
        return []

    first = paper.compare_paper(
        since=date(2026, 1, 2),
        benchmark="VFV.TO",
        price_loader=price_loader,
        fx_loader=fx_loader,
        today=date(2026, 1, 5),
        captured_on=date(2026, 1, 5),
    )
    assert first["capture"] == {
        "captured": True,
        "saved": True,
        "captured_on": "2026-01-05",
    }
    assert first["diff"]["has_previous"] is False
    assert first["diff"]["current_captured_on"] == "2026-01-05"
    assert PaperCompareSnapshot.select().count() == 1
    baseline = PaperCompareSnapshot.get()
    assert baseline.account == "PAPER"
    assert baseline.captured_on == "2026-01-05"
    assert baseline.payload

    # Next trading day: new snapshots, changed holdings and an added ticker.
    add_snaps("2026-01-06", 110_250, 115_500)
    ledger.record_buy(
        paper_acc, "AAA.TO", 5, 50.0, currency="CAD", trade_date=date(2026, 1, 5)
    )
    ledger.record_buy(
        paper_acc, "CCC.TO", 2, 25.0, currency="CAD", trade_date=date(2026, 1, 5)
    )
    ledger.record_buy(
        real, "BBB.TO", 6, 20.0, currency="CAD", trade_date=date(2026, 1, 5)
    )
    ledger.record_buy(
        real, "DDD.TO", 1, 10.0, currency="CAD", trade_date=date(2026, 1, 5)
    )

    second = paper.compare_paper(
        since=date(2026, 1, 2),
        benchmark="VFV.TO",
        price_loader=price_loader,
        fx_loader=fx_loader,
        today=date(2026, 1, 7),
        captured_on=date(2026, 1, 7),
    )
    assert second["capture"]["saved"] is True
    assert PaperCompareSnapshot.select().count() == 2
    diff = second["diff"]
    assert diff["has_previous"] is True
    assert diff["previous_captured_on"] == "2026-01-05"
    assert diff["current_captured_on"] == "2026-01-07"
    assert diff["days_between"] == 2
    paper_twr = diff["metrics"]["paper_twr"]
    assert paper_twr["previous"] == pytest.approx(0.05)
    assert paper_twr["current"] == pytest.approx(0.1025)
    assert paper_twr["delta"] == pytest.approx(0.0525)
    benchmark = diff["metrics"]["benchmark_total_return"]
    assert benchmark["previous"] == pytest.approx(0.10)
    assert benchmark["current"] == pytest.approx(0.20)
    assert benchmark["delta"] == pytest.approx(0.10)

    paper_holdings = diff["holdings"]["paper"]
    assert [item["ticker"] for item in paper_holdings["added"]] == ["CCC.TO"]
    assert paper_holdings["added"][0]["shares"] == pytest.approx(2.0)
    assert paper_holdings["changed"] == [
        {
            "ticker": "AAA.TO",
            "previous_shares": 10.0,
            "current_shares": 15.0,
            "delta_shares": 5.0,
        }
    ]
    real_holdings = diff["holdings"]["real"]
    assert [item["ticker"] for item in real_holdings["added"]] == ["DDD.TO"]
    assert real_holdings["changed"] == [
        {
            "ticker": "BBB.TO",
            "previous_shares": 4.0,
            "current_shares": 10.0,
            "delta_shares": 6.0,
        }
    ]

    # A repeat capture on the same day updates in place and never self-diffs.
    same_day = paper.compare_paper(
        since=date(2026, 1, 2),
        benchmark="VFV.TO",
        price_loader=price_loader,
        fx_loader=fx_loader,
        today=date(2026, 1, 7),
        captured_on=date(2026, 1, 7),
    )
    assert PaperCompareSnapshot.select().count() == 2
    assert same_day["diff"]["previous_captured_on"] == "2026-01-05"

    # --no-capture computes the diff against the previous stored capture only.
    diff_only = paper.compare_paper(
        since=date(2026, 1, 2),
        benchmark="VFV.TO",
        price_loader=price_loader,
        fx_loader=fx_loader,
        today=date(2026, 1, 8),
        captured_on=date(2026, 1, 8),
        capture=False,
    )
    assert diff_only["capture"] == {
        "captured": False,
        "saved": False,
        "captured_on": "2026-01-08",
    }
    assert diff_only["diff"]["previous_captured_on"] == "2026-01-07"
    assert PaperCompareSnapshot.select().count() == 2


def test_load_daily_trade_plans_delegates_to_brief(monkeypatch):
    seen = {}

    def fake_fetch(day):
        seen["day"] = day
        return [{"ticker": "AAA.TO", "action": "Buy"}]

    monkeypatch.setattr("src.brief.fetch_trade_plans", fake_fetch)
    plans = paper.load_daily_trade_plans(date(2026, 2, 5))
    assert seen["day"] == date(2026, 2, 5)
    assert plans == [{"ticker": "AAA.TO", "action": "Buy"}]

    injected = paper.load_daily_trade_plans(
        date(2026, 2, 6), fetcher=lambda day: [{"ticker": "LOCAL", "day": day}]
    )
    assert injected == [{"ticker": "LOCAL", "day": date(2026, 2, 6)}]


def test_run_paper_trade_plan_source_tracks_daily_plans(monkeypatch):
    from src import planning
    from src.database import Transaction

    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch", lambda tickers: _prices(tickers)
    )
    paper.init_paper(
        account="TRADE_PLAN", cash=10_000.0, trade_date=date(2026, 1, 2)
    )
    calls = {}

    def fake_build_context(**kwargs):
        calls["context_kwargs"] = kwargs
        return planning.PlanContext(
            net_worth_cad=10_000.0,
            cash_cad=10_000.0,
            fx_usd_cad=1.35,
            holdings={},
            account=kwargs.get("account"),
        )

    def fail_technical(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("technical planner must not run for trade-plan source")

    monkeypatch.setattr(planning, "build_context", fake_build_context)
    monkeypatch.setattr(planning, "plan_tickers", fail_technical)

    loaded = {}

    def plan_loader(day):
        loaded["day"] = day
        return [
            {
                "ticker": "AAA.TO",
                "action": "Buy",
                "price": 50.0,
                "suggested_shares": 10,
                "currency": "CAD",
                "accepted": True,
            },
            {"ticker": "BBB.TO", "action": "Hold", "price": 20.0, "suggested_shares": 0},
            {"ticker": "CCC.TO", "action": "Trim", "price": 10.0, "suggested_shares": 5},
        ]

    report = paper.run_paper(
        source="trade-plan",
        trade_date=date(2026, 2, 5),
        plan_loader=plan_loader,
    )

    assert loaded["day"] == date(2026, 2, 5)
    assert calls["context_kwargs"] == {"account": "TRADE_PLAN"}
    assert report["account"] == "TRADE_PLAN"
    assert report["source"] == "trade_plan"
    assert report["plan_date"] == "2026-02-05"
    assert report["tickers"] == ["AAA.TO", "BBB.TO", "CCC.TO"]
    statuses = {item["ticker"]: item["status"] for item in report["executions"]}
    assert statuses == {
        "AAA.TO": "executed",
        "BBB.TO": "ignored",
        "CCC.TO": "skipped",
    }
    buy = report["executions"][0]
    assert buy["external_id"] == "paper-plan:2026-02-05:AAA.TO:buy"
    assert report["snapshot"]["net_worth"] > 0
    assert Account.get_or_none(Account.name == "PAPER") is None

    acc = Account.get(Account.name == "TRADE_PLAN")
    ledger = Ledger()
    positions = ledger.get_positions(acc)
    assert [(p.symbol, float(p.shares)) for p in positions] == [("AAA.TO", 10.0)]
    txn = Transaction.get_by_id(buy["txn_id"])
    assert txn.note == "Trade-plan paper Buy"
    snap = PortfolioSnapshot.get(
        (PortfolioSnapshot.account == acc)
        & (PortfolioSnapshot.snapshot_date == "2026-02-05")
    )
    assert snap.net_worth_cents > 0
    assert PortfolioSnapshot.select().where(
        PortfolioSnapshot.account.is_null(True)
    ).count() == 0

    again = paper.run_paper(
        source="trade_plan",
        trade_date=date(2026, 2, 5),
        plan_loader=plan_loader,
    )
    assert again["executions"][0]["status"] == "duplicate"
    assert again["executions"][0]["txn_id"] == buy["txn_id"]


def test_run_paper_trade_plan_requires_plan_account_and_empty_is_warned(monkeypatch):
    from src import planning

    with pytest.raises(ValueError, match="paper init --account TRADE_PLAN"):
        paper.run_paper(source="trade-plan", trade_date=date(2026, 2, 5))

    paper.init_paper(cash=1_000.0)
    with pytest.raises(ValueError, match="Unknown paper run source"):
        paper.run_paper(source="not-a-source")

    paper.init_paper(account="TRADE_PLAN", cash=1_000.0)
    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch",
        lambda tickers: _prices(tickers),
    )
    monkeypatch.setattr(
        planning,
        "build_context",
        lambda **kwargs: planning.PlanContext(
            net_worth_cad=1_000.0,
            cash_cad=1_000.0,
            holdings={},
            account=kwargs.get("account"),
        ),
    )
    empty = paper.run_paper(
        source="trade-plan",
        trade_date=date(2026, 2, 6),
        plan_loader=lambda day: [],
    )
    assert empty["plans"] == []
    assert empty["executions"] == []
    assert empty["warnings"] == ["No daily trade plans found for 2026-02-06."]
    assert empty["snapshot"]["net_worth"] == pytest.approx(1_000.0)


def test_aggregate_predictions_builds_deterministic_consensus():
    rows = [
        {"ticker": "bbb", "direction": 1, "tier": "research", "horizon_days": 1, "predictor": "p2"},
        {"ticker": "AAA", "direction": 1, "tier": "research", "horizon_days": 1, "predictor": "p1"},
        {"ticker": "AAA", "direction": 1, "tier": "validated", "horizon_days": 7, "predictor": "p2"},
        {"ticker": "AAA", "direction": -1, "tier": "research", "horizon_days": 1, "predictor": "p3"},
        {"ticker": "CCC", "direction": 1, "tier": "stale", "horizon_days": 1, "predictor": "p1"},
        {"ticker": "DDD", "direction": 1, "tier": "research", "horizon_days": 1, "predictor": "p1"},
        {"ticker": "DDD", "direction": -1, "tier": "research", "horizon_days": 1, "predictor": "p2"},
        {"ticker": "EEE", "direction": 0, "tier": "research", "horizon_days": 1, "predictor": "p1"},
        {"ticker": "FFF", "direction": -1, "tier": "research", "horizon_days": 7, "predictor": "p1"},
    ]

    consensus = paper.aggregate_predictions(rows)

    assert [item["ticker"] for item in consensus] == ["BBB", "FFF", "AAA"]
    by_ticker = {item["ticker"]: item for item in consensus}
    assert by_ticker["AAA"]["direction"] == 1
    assert by_ticker["AAA"]["conviction"] == pytest.approx(33.33)
    assert by_ticker["AAA"]["bullish"] == 2
    assert by_ticker["AAA"]["bearish"] == 1
    assert by_ticker["AAA"]["horizons"] == [1, 7]
    assert by_ticker["AAA"]["tiers"] == ["research", "validated"]
    assert by_ticker["FFF"]["conviction"] == pytest.approx(-100.0)
    assert "CCC" not in by_ticker  # stale only
    assert "DDD" not in by_ticker  # tie
    assert "EEE" not in by_ticker  # no-call only


def test_load_daily_predictions_delegates_to_predictions(monkeypatch):
    seen = {}

    def fake_rows(day, *, source="auto"):
        seen["day"] = day
        seen["source"] = source
        return [{"ticker": "AAA.TO", "direction": 1, "tier": "research"}]

    monkeypatch.setattr("src.predictions.prediction_rows_for_date", fake_rows)
    rows = paper.load_daily_predictions(date(2026, 2, 5))
    assert seen == {"day": date(2026, 2, 5), "source": "auto"}
    assert rows == [{"ticker": "AAA.TO", "direction": 1, "tier": "research"}]

    injected = paper.load_daily_predictions(
        date(2026, 2, 6), fetcher=lambda day: [{"ticker": "LOCAL", "day": day}]
    )
    assert injected == [{"ticker": "LOCAL", "day": date(2026, 2, 6)}]


def test_run_paper_predictions_source_tracks_consensus(monkeypatch):
    from src import planning
    from src.database import Transaction

    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch",
        lambda tickers: {t: (50.0, 49.0) for t in tickers},
    )
    paper.init_paper(
        account="PREDICTIONS", cash=10_000.0, trade_date=date(2026, 1, 2)
    )

    def fake_build_context(**kwargs):
        snap = portfolio.snapshot(
            account_kind="paper", account=kwargs.get("account")
        )
        holdings: dict[str, dict[str, float]] = {}
        for row in snap.get("rows") or []:
            ticker = str(row.get("ticker") or "").upper()
            item = holdings.setdefault(
                ticker, {"shares": 0.0, "value_cad": 0.0}
            )
            item["shares"] += float(row.get("shares") or 0.0)
            item["value_cad"] += float(row.get("value_cad") or 0.0)
        return planning.PlanContext(
            net_worth_cad=float(snap.get("net_worth") or 0.0),
            cash_cad=float(snap.get("cash") or 0.0),
            fx_usd_cad=float(snap.get("fx_usd_cad") or 1.35),
            holdings=holdings,
            account=kwargs.get("account"),
        )

    calls = []

    def fake_plan_ticker(symbol, **kwargs):
        calls.append(
            {
                "symbol": symbol,
                "conviction": kwargs.get("conviction"),
                "recommendation": kwargs.get("recommendation"),
                "account": kwargs.get("context").account,
            }
        )
        ctx = kwargs["context"]
        holding = ctx.holdings.get(symbol) or {}
        return planning.build_trade_plan(
            symbol,
            price=50.0,
            currency="CAD",
            fx_to_cad=1.0,
            net_worth_cad=ctx.net_worth_cad,
            cash_cad=ctx.cash_cad,
            current_shares=holding.get("shares", 0.0),
            current_value_cad=holding.get("value_cad", 0.0),
            sector="Tech",
            sector_exposure_cad=0.0,
            conviction=kwargs.get("conviction"),
            recommendation=kwargs.get("recommendation"),
            risk=ctx.risk,
            today=kwargs.get("today"),
        )

    monkeypatch.setattr(planning, "build_context", fake_build_context)
    monkeypatch.setattr(planning, "plan_ticker", fake_plan_ticker)

    day_one_rows = [
        {"run_date": "2026-02-05", "ticker": "AAA.TO", "horizon_days": 1,
         "predictor": "p1", "direction": 1, "tier": "research"},
        {"run_date": "2026-02-05", "ticker": "AAA.TO", "horizon_days": 7,
         "predictor": "p2", "direction": 1, "tier": "validated"},
        {"run_date": "2026-02-05", "ticker": "BBB.TO", "horizon_days": 1,
         "predictor": "p1", "direction": 1, "tier": "research"},
        {"run_date": "2026-02-05", "ticker": "BBB.TO", "horizon_days": 1,
         "predictor": "p2", "direction": -1, "tier": "research"},
        {"run_date": "2026-02-05", "ticker": "CCC.TO", "horizon_days": 1,
         "predictor": "p1", "direction": -1, "tier": "research"},
    ]
    report = paper.run_paper(
        source="predictions",
        trade_date=date(2026, 2, 5),
        prediction_loader=lambda day: day_one_rows,
    )

    assert report["account"] == "PREDICTIONS"
    assert report["source"] == "predictions"
    assert report["prediction_date"] == "2026-02-05"
    assert report["plan_date"] is None
    assert report["tickers"] == ["AAA.TO", "CCC.TO"]
    assert report["warnings"] == []
    assert calls == [
        {
            "symbol": "AAA.TO",
            "conviction": 100.0,
            "recommendation": "Add / accumulate",
            "account": "PREDICTIONS",
        },
        {
            "symbol": "CCC.TO",
            "conviction": -100.0,
            "recommendation": "Reduce / consider trimming",
            "account": "PREDICTIONS",
        },
    ]
    plans = {p["ticker"]: p for p in report["plans"]}
    assert plans["AAA.TO"]["action"] == "Buy"
    assert plans["AAA.TO"]["suggested_shares"] == 20
    assert any(
        "Prediction consensus +100" in note for note in plans["AAA.TO"]["notes"]
    )
    assert plans["CCC.TO"]["action"] == "Avoid"
    executions = {e["ticker"]: e for e in report["executions"]}
    assert executions["AAA.TO"]["status"] == "executed"
    assert executions["AAA.TO"]["external_id"] == (
        "paper-pred:2026-02-05:AAA.TO:buy"
    )
    assert executions["CCC.TO"]["status"] == "ignored"
    buy = executions["AAA.TO"]

    acc = Account.get(Account.name == "PREDICTIONS")
    ledger = Ledger()
    positions = ledger.get_positions(acc)
    assert [(p.symbol, float(p.shares)) for p in positions] == [("AAA.TO", 20.0)]
    txn = Transaction.get_by_id(buy["txn_id"])
    assert txn.note == "Prediction paper Buy"
    snap = PortfolioSnapshot.get(
        (PortfolioSnapshot.account == acc)
        & (PortfolioSnapshot.snapshot_date == "2026-02-05")
    )
    assert snap.net_worth_cents > 0
    assert PortfolioSnapshot.select().where(
        PortfolioSnapshot.account.is_null(True)
    ).count() == 0
    assert Account.get_or_none(Account.name == "PAPER") is None

    again = paper.run_paper(
        source="predictions",
        trade_date=date(2026, 2, 5),
        prediction_loader=lambda day: day_one_rows,
    )
    assert again["executions"][0]["status"] == "duplicate"
    assert again["executions"][0]["txn_id"] == buy["txn_id"]

    day_two_rows = [
        {"run_date": "2026-02-06", "ticker": "AAA.TO", "horizon_days": 1,
         "predictor": "p1", "direction": -1, "tier": "research"},
    ]
    bearish = paper.run_paper(
        source="predictions",
        trade_date=date(2026, 2, 6),
        prediction_loader=lambda day: day_two_rows,
    )
    assert bearish["plans"][0]["action"] == "Trim"
    assert bearish["plans"][0]["suggested_shares"] == 5
    sell = bearish["executions"][0]
    assert sell["status"] == "executed"
    assert sell["side"] == "sell"
    assert sell["external_id"] == "paper-pred:2026-02-06:AAA.TO:trim"
    positions = ledger.get_positions(acc)
    assert [(p.symbol, float(p.shares)) for p in positions] == [("AAA.TO", 15.0)]


def test_run_paper_predictions_requires_account_and_warns_empty(monkeypatch):
    from src import planning

    with pytest.raises(ValueError, match="paper init --account PREDICTIONS"):
        paper.run_paper(source="predictions", trade_date=date(2026, 2, 5))

    paper.init_paper(account="PREDICTIONS", cash=1_000.0)
    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch",
        lambda tickers: _prices(tickers),
    )
    monkeypatch.setattr(
        planning,
        "build_context",
        lambda **kwargs: planning.PlanContext(
            net_worth_cad=1_000.0,
            cash_cad=1_000.0,
            holdings={},
            account=kwargs.get("account"),
        ),
    )
    empty = paper.run_paper(
        source="predictions",
        trade_date=date(2026, 2, 6),
        prediction_loader=lambda day: [],
    )
    assert empty["plans"] == []
    assert empty["executions"] == []
    assert empty["warnings"] == ["No predictions found for 2026-02-06."]
    assert empty["snapshot"]["net_worth"] == pytest.approx(1_000.0)

    neutral = paper.run_paper(
        source="predictions",
        trade_date=date(2026, 2, 7),
        prediction_loader=lambda day: [
            {"ticker": "AAA.TO", "direction": 0, "tier": "research",
             "horizon_days": 1, "predictor": "p1"}
        ],
    )
    assert neutral["plans"] == []
    assert neutral["warnings"] == [
        "No directional prediction consensus for 2026-02-07."
    ]


def test_run_paper_remote_watchlist_is_opt_in(monkeypatch):
    from src import planning

    paper.init_paper(cash=1_000.0)
    captured = {}

    monkeypatch.setattr(
        planning,
        "build_context",
        lambda **kwargs: planning.PlanContext(
            net_worth_cad=1_000.0,
            cash_cad=1_000.0,
            holdings={},
            account=kwargs.get("account"),
        ),
    )
    def fake_plan_tickers(tickers, **kwargs):
        captured["tickers"] = tickers
        return []

    monkeypatch.setattr(planning, "plan_tickers", fake_plan_tickers)
    monkeypatch.setattr("src.database.get_watchlist", lambda: ["LOCAL.TO"])
    monkeypatch.setattr(
        "src.brief.fetch_brief_watchlist", lambda: ["REMOTE.TO"]
    )

    paper.run_paper(dry_run=True)
    assert captured["tickers"] == ["LOCAL.TO"]

    captured.clear()
    paper.run_paper(dry_run=True, remote_watchlist=True)
    assert captured["tickers"] == ["LOCAL.TO", "REMOTE.TO"]


# ---------------------------------------------------------------------------
# Paper alerts (same rules, paper portfolio/equity/plan inputs, no writes)
# ---------------------------------------------------------------------------


def test_paper_alerts_uses_paper_snapshot_equity_and_plan_without_persisting(
    monkeypatch,
):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from src import alerts, planning
    from src.database import AlertEvent, AlertRule

    ledger = Ledger()
    acc = _seed_paper_account(ledger, cash=1_000.0)
    # 10 shares bought at 50, marked at 100 => value 1,000 vs net worth 1,500.
    # Add two paper snapshots with a 30% drawdown to exercise equity_fn.
    PortfolioSnapshot.create(
        snapshot_date="2026-01-02",
        account=acc,
        net_worth_cents=100_000,
        invested_cents=0,
        cash_cents=100_000,
        fx_rate_e8=135_000_000,
    )
    PortfolioSnapshot.create(
        snapshot_date="2026-01-03",
        account=acc,
        net_worth_cents=70_000,
        invested_cents=0,
        cash_cents=70_000,
        fx_rate_e8=135_000_000,
    )
    # A real aggregate curve that would not breach either threshold.
    PortfolioSnapshot.create(
        snapshot_date="2026-01-02",
        account=None,
        net_worth_cents=1_000_000,
        invested_cents=0,
        cash_cents=1_000_000,
        fx_rate_e8=135_000_000,
    )
    PortfolioSnapshot.create(
        snapshot_date="2026-01-03",
        account=None,
        net_worth_cents=990_000,
        invested_cents=0,
        cash_cents=990_000,
        fx_rate_e8=135_000_000,
    )
    concentration = alerts.create_rule(
        kind="concentration_breach",
        threshold=10.0,
        cooldown_minutes=60,
        mirror=False,
    )
    drawdown = alerts.create_rule(
        kind="drawdown_breach",
        threshold=20.0,
        cooldown_minutes=60,
        mirror=False,
    )

    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch",
        lambda tickers: {t: (100.0, 99.0) for t in tickers},
    )
    delivered = []
    monkeypatch.setattr(
        "src.alerts.deliver_alert",
        lambda *a, **k: delivered.append((a, k)) or True,
    )

    report_data = paper.paper_alerts(
        now=datetime(2026, 6, 15, 15, 0, tzinfo=timezone.utc),
        market_open_fn=lambda ticker, now: True,
    )
    assert report_data["scope"] == "paper"
    assert report_data["account"] == "PAPER"
    assert report_data["dry_run"] is True
    assert report_data["snapshot"]["net_worth_cad"] == pytest.approx(1_500.0)
    fired_ids = {item["rule_id"] for item in report_data["would_fire"]}
    assert fired_ids == {concentration.id, drawdown.id}
    messages = " ".join(item["message"] for item in report_data["would_fire"])
    assert "AAA.TO" in messages
    assert "drawdown 30.0%" in messages

    # Dry run only: no events, no cooldown writes and no delivery attempt.
    assert AlertEvent.select().count() == 0
    assert AlertRule.get_by_id(concentration.id).last_fired_at is None
    assert AlertRule.get_by_id(drawdown.id).last_fired_at is None
    assert delivered == []

    calls = []

    def fake_plan_ticker(ticker, **kwargs):
        calls.append((ticker, kwargs))
        return SimpleNamespace(
            entry_low=95.0,
            entry_high=105.0,
            stop=90.0,
            target_1=120.0,
            target_2=140.0,
            rr=2.5,
            action="Buy",
        )

    monkeypatch.setattr(planning, "plan_ticker", fake_plan_ticker)
    zone = alerts.create_rule(
        kind="entry_zone",
        ticker="AAA.TO",
        cooldown_minutes=60,
        mirror=False,
    )
    zone_report = paper.paper_alerts(
        now=datetime(2026, 6, 15, 15, 0, tzinfo=timezone.utc),
        quote_fn=lambda ticker: (100.0, 99.0),
        market_open_fn=lambda ticker, now: True,
    )
    zone_hits = [
        item for item in zone_report["would_fire"] if item["rule_id"] == zone.id
    ]
    assert len(zone_hits) == 1
    assert "entered buy zone" in zone_hits[0]["message"]
    assert calls
    assert calls[0] == ("AAA.TO", {"account": "PAPER", "fetch_lots": False})


def test_paper_alerts_requires_paper_account():
    with pytest.raises(ValueError, match="No paper account"):
        paper.paper_alerts(account="NOPE")


def test_execute_plans_applies_fx_spread_only_on_cross_currency_trades():
    paper.init_paper(cash=10_000.0)
    costs = {
        "paper_commission_bps": 0.0,
        "paper_slippage_bps": 5.0,
        "paper_fx_spread_bps": 10.0,
    }
    usd_buy = paper.execute_plans(
        [_DummyPlan("AAPL", "Buy", 100.0, 10, currency="USD")],
        trade_date=date(2026, 2, 2),
        settings=costs,
        fx_usd_cad=1.35,
    )[0]
    assert usd_buy["status"] == "executed"
    assert usd_buy["price"] == pytest.approx(100.0 * (1 + 0.0005 + 0.0010))
    assert usd_buy["notional_account"] == pytest.approx(
        round(10 * usd_buy["price"] * 1.35, 2)
    )

    cad_buy = paper.execute_plans(
        [_DummyPlan("AAA.TO", "Buy", 100.0, 1, currency="CAD")],
        trade_date=date(2026, 2, 2),
        settings=costs,
        fx_usd_cad=1.35,
    )[0]
    assert cad_buy["price"] == pytest.approx(100.0 * 1.0005)

    usd_sell = paper.execute_plans(
        [_DummyPlan("AAPL", "Trim", 110.0, 4, currency="USD")],
        trade_date=date(2026, 2, 3),
        settings=costs,
        fx_usd_cad=1.35,
    )[0]
    assert usd_sell["status"] == "executed"
    assert usd_sell["price"] == pytest.approx(110.0 * (1 - 0.0005 - 0.0010))
    assert usd_sell["notional_account"] == pytest.approx(
        round(4 * usd_sell["price"] * 1.35, 2)
    )


def test_paper_cost_settings_defaults_match_backtest_and_validate():
    settings = paper.load_paper_settings()
    assert settings["paper_commission_bps"] == 10.0
    assert settings["paper_slippage_bps"] == 5.0
    assert settings["paper_fx_spread_bps"] == 10.0

    updated = paper.update_paper_settings({"paper_fx_spread_bps": 12.5})
    assert updated["paper_fx_spread_bps"] == 12.5
    with pytest.raises(ValueError, match="paper_fx_spread_bps"):
        paper.update_paper_settings({"paper_fx_spread_bps": -1})
    with pytest.raises(ValueError, match="paper_fx_spread_bps"):
        paper.update_paper_settings({"paper_fx_spread_bps": 1001})
