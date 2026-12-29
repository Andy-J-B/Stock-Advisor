"""Tests for the append-only ledger and lot accounting."""

from decimal import Decimal
from unittest.mock import patch

import pytest

from src.database import ALL_MODELS, Dividend, Lot, db, init_db
from src.ledger import Ledger
from src.money import from_cents


@pytest.fixture(autouse=True)
def memory_db():
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


@pytest.fixture
def ledger():
    return Ledger()


@pytest.fixture
def usd_account(ledger):
    return ledger.ensure_account("USD", "USD")


@pytest.fixture
def cad_account(ledger):
    return ledger.ensure_account("CAD", "CAD")


# ---------------------------------------------------------------------------
# Cash events
# ---------------------------------------------------------------------------


def test_deposit_and_withdraw(ledger, cad_account):
    ledger.record_deposit(cad_account, 1000, "CAD")
    ledger.record_withdrawal(cad_account, 250, "CAD")
    assert ledger.get_cash(cad_account) == Decimal("750.00")


def test_deposit_converts_usd_to_cad(ledger, cad_account):
    with patch("src.data_client.get_usd_to_cad", return_value=1.4):
        _, final, rate = ledger.record_deposit(cad_account, 100, "USD")
    assert final == Decimal("140.00")
    assert rate == Decimal("1.4")
    assert ledger.get_cash(cad_account) == Decimal("140.00")


def test_deposit_is_idempotent(ledger, cad_account):
    ledger.record_deposit(cad_account, 100, "CAD", external_id="dep-1")
    ledger.record_deposit(cad_account, 100, "CAD", external_id="dep-1")
    assert ledger.get_cash(cad_account) == Decimal("100.00")


def test_transfer_between_accounts(ledger, cad_account, usd_account):
    ledger.record_deposit(cad_account, 1000, "CAD")
    with patch("src.data_client.get_usd_to_cad", return_value=1.25):
        out_txn, in_txn = ledger.transfer(cad_account, usd_account, 100, "2026-01-05")
    assert out_txn.cash_delta_cents == -10_000
    assert in_txn.cash_delta_cents == 8_000
    assert out_txn.transfer_group_id == in_txn.transfer_group_id
    assert ledger.get_cash(cad_account) == Decimal("900.00")
    assert ledger.get_cash(usd_account) == Decimal("80.00")


def test_adjust_cash_writes_only_the_delta(ledger, cad_account):
    ledger.adjust_cash(cad_account, 500)
    ledger.adjust_cash(cad_account, 200)
    assert ledger.get_cash(cad_account) == Decimal("200.00")
    assert len(ledger.get_transactions(cad_account)) == 2


# ---------------------------------------------------------------------------
# Buys
# ---------------------------------------------------------------------------


def test_buy_creates_lot_and_debits_cash(ledger, usd_account):
    ledger.record_deposit(usd_account, 5000, "USD")
    txn, lot = ledger.record_buy(usd_account, "AAPL", 10, 150, currency="USD")
    assert txn.type == "buy"
    assert txn.cash_delta_cents == -150_000
    assert lot.remaining_quantity_micros == 10_000_000
    assert lot.remaining_cost_basis_account_cents == 150_000
    assert ledger.get_cash(usd_account) == Decimal("3500.00")


def test_buy_with_fee_adds_to_cost_basis(ledger, usd_account):
    ledger.record_deposit(usd_account, 5000, "USD")
    _, lot = ledger.record_buy(usd_account, "AAPL", 10, 150, currency="USD", fee=5)
    assert lot.remaining_cost_basis_account_cents == 150_500
    assert ledger.get_cash(usd_account) == Decimal("3495.00")


def test_buy_is_idempotent(ledger, usd_account):
    ledger.record_deposit(usd_account, 5000, "USD")
    first = ledger.record_buy(usd_account, "AAPL", 10, 150, currency="USD", external_id="t1")
    second = ledger.record_buy(usd_account, "AAPL", 10, 150, currency="USD", external_id="t1")
    assert first[0].id == second[0].id
    assert Lot.select().count() == 1
    assert ledger.get_cash(usd_account) == Decimal("3500.00")


def test_average_cost_across_lots(ledger, usd_account):
    ledger.record_deposit(usd_account, 5000, "USD")
    ledger.record_buy(usd_account, "AAPL", 10, 100, currency="USD")
    ledger.record_buy(usd_account, "AAPL", 10, 200, currency="USD")
    position = ledger.get_positions(usd_account)[0]
    assert position.shares == Decimal("20")
    assert position.avg_cost == Decimal("150.00")
    assert position.cost_basis == Decimal("3000.00")


# ---------------------------------------------------------------------------
# Sells
# ---------------------------------------------------------------------------


def test_fifo_partial_sell(ledger, usd_account):
    ledger.record_deposit(usd_account, 10_000, "USD")
    ledger.record_buy(usd_account, "AAPL", 10, 100, currency="USD", trade_date="2026-01-01")
    ledger.record_buy(usd_account, "AAPL", 10, 200, currency="USD", trade_date="2026-02-01")

    result = ledger.record_sell(
        usd_account, "AAPL", 15, 250, currency="USD", trade_date="2026-03-01"
    )
    # FIFO: 10 shares from the $100 lot, 5 from the $200 lot.
    assert result["cost_basis"] == Decimal("2000.00")
    assert result["proceeds"] == Decimal("3750.00")
    assert result["realized_pnl"] == Decimal("1750.00")

    position = ledger.get_positions(usd_account)[0]
    assert position.shares == Decimal("5")
    assert position.cost_basis == Decimal("1000.00")
    assert position.avg_cost == Decimal("200.00")
    assert ledger.reconcile() == []


def test_lifo_sell(ledger, usd_account):
    ledger.record_deposit(usd_account, 10_000, "USD")
    ledger.record_buy(usd_account, "AAPL", 10, 100, currency="USD")
    ledger.record_buy(usd_account, "AAPL", 10, 200, currency="USD")
    result = ledger.record_sell(usd_account, "AAPL", 5, 250, currency="USD", method="lifo")
    assert result["cost_basis"] == Decimal("1000.00")
    assert result["realized_pnl"] == Decimal("250.00")


def test_average_sell(ledger, usd_account):
    ledger.record_deposit(usd_account, 10_000, "USD")
    ledger.record_buy(usd_account, "AAPL", 10, 100, currency="USD")
    ledger.record_buy(usd_account, "AAPL", 10, 200, currency="USD")
    result = ledger.record_sell(usd_account, "AAPL", 10, 250, currency="USD", method="average")
    assert result["cost_basis"] == Decimal("1500.00")
    assert result["realized_pnl"] == Decimal("1000.00")
    assert ledger.reconcile() == []


def test_sell_all_liquidates_lots(ledger, usd_account):
    ledger.record_deposit(usd_account, 10_000, "USD")
    ledger.record_buy(usd_account, "AAPL", 10, 100, currency="USD")
    ledger.record_buy(usd_account, "AAPL", 10, 200, currency="USD")
    ledger.record_sell(usd_account, "AAPL", 20, 250, currency="USD")
    assert ledger.get_positions(usd_account) == []
    assert ledger.reconcile() == []


def test_sell_insufficient_raises(ledger, usd_account):
    ledger.record_buy(usd_account, "AAPL", 1, 100, currency="USD")
    with pytest.raises(ValueError, match="Insufficient"):
        ledger.record_sell(usd_account, "AAPL", 2, 100, currency="USD")


def test_sell_unknown_instrument_raises(ledger, usd_account):
    with pytest.raises(ValueError, match="not found"):
        ledger.record_sell(usd_account, "NOPE", 1, 100)


def test_sell_proceeds_stay_in_account_currency(ledger, cad_account):
    ledger.record_deposit(cad_account, 10_000, "CAD")
    ledger.record_buy(cad_account, "VFV.TO", 10, 50, currency="CAD")
    ledger.record_sell(cad_account, "VFV.TO", 10, 55, currency="CAD")
    # 10000 - 500 + 550
    assert ledger.get_cash(cad_account) == Decimal("10050.00")


# ---------------------------------------------------------------------------
# FX
# ---------------------------------------------------------------------------


def test_fx_buy_and_sell_worked_example(ledger, cad_account):
    """USD-priced shares in a CAD account convert at trade-time FX."""
    ledger.record_deposit(cad_account, 10_000, "CAD")
    with patch("src.data_client.get_usd_to_cad", return_value=1.35):
        _, lot = ledger.record_buy(
            cad_account, "AAPL", 10, 100, currency="USD", fee=5, trade_date="2026-01-01"
        )
    assert lot.remaining_cost_basis_account_cents == 135_500
    assert lot.fx_rate_e8 == 135_000_000
    assert ledger.get_cash(cad_account) == Decimal("8645.00")

    with patch("src.data_client.get_usd_to_cad", return_value=1.30):
        result = ledger.record_sell(
            cad_account, "AAPL", 10, 110, currency="USD", fee=5, trade_date="2026-02-01"
        )
    assert result["proceeds"] == Decimal("1425.00")
    assert result["cost_basis"] == Decimal("1355.00")
    assert result["realized_pnl"] == Decimal("70.00")
    assert ledger.reconcile() == []


# ---------------------------------------------------------------------------
# Dividends and corporate actions
# ---------------------------------------------------------------------------


def test_dividend_credits_net_cash(ledger, usd_account):
    ledger.record_deposit(usd_account, 1000, "USD")
    ledger.record_buy(usd_account, "AAPL", 10, 100, currency="USD")
    txn, dividend = ledger.record_dividend(
        usd_account,
        "AAPL",
        shares=10,
        amount_per_share=0.5,
        currency="USD",
        withholding=1,
        pay_date="2026-03-01",
    )
    assert isinstance(dividend, Dividend)
    assert dividend.gross_cents == 500
    assert dividend.net_cents == 400
    assert txn.cash_delta_cents == 400
    assert ledger.get_cash(usd_account) == Decimal("4.00")


def test_split_doubles_shares_and_halves_cost(ledger, usd_account):
    ledger.record_buy(usd_account, "AAPL", 10, 150, currency="USD")
    ledger.record_split("AAPL", 2.0, "2026-04-01")
    position = ledger.get_positions(usd_account)[0]
    assert position.shares == Decimal("20")
    assert position.avg_cost == Decimal("75.00")
    assert position.cost_basis == Decimal("1500.00")
    assert ledger.reconcile() == []


def test_split_is_idempotent(ledger, usd_account):
    ledger.record_buy(usd_account, "AAPL", 10, 150, currency="USD")
    ledger.record_split("AAPL", 2.0, "2026-04-01")
    ledger.record_split("AAPL", 2.0, "2026-04-01")
    position = ledger.get_positions(usd_account)[0]
    assert position.shares == Decimal("20")


# ---------------------------------------------------------------------------
# Write-off and history
# ---------------------------------------------------------------------------


def test_write_off_removes_shares_without_cash(ledger, usd_account):
    ledger.record_deposit(usd_account, 1000, "USD")
    ledger.record_buy(usd_account, "AAPL", 10, 100, currency="USD")
    result = ledger.record_write_off(usd_account, "AAPL", 4, "2026-05-01")
    assert result["proceeds"] == Decimal("0.00")
    assert ledger.get_cash(usd_account) == Decimal("0.00")
    assert ledger.get_positions(usd_account)[0].shares == Decimal("6")
    assert ledger.reconcile() == []


def test_positions_as_of_date(ledger, usd_account):
    ledger.record_buy(
        usd_account, "AAPL", 10, 100, currency="USD", trade_date="2026-01-01"
    )
    ledger.record_sell(
        usd_account, "AAPL", 4, 120, currency="USD", trade_date="2026-02-01"
    )
    before = ledger.get_positions(usd_account, as_of="2026-01-15")
    after = ledger.get_positions(usd_account, as_of="2026-02-15")
    assert before[0].shares == Decimal("10")
    assert after[0].shares == Decimal("6")


def test_reconcile_flags_invalid_lot(ledger, usd_account):
    _, lot = ledger.record_buy(usd_account, "AAPL", 10, 100, currency="USD")
    db.execute_sql(
        "UPDATE lot SET remaining_quantity_micros = original_quantity_micros + 1 WHERE id = ?",
        (lot.id,),
    )
    problems = ledger.reconcile()
    assert any(p["type"] == "invalid_lot" for p in problems)


# ---------------------------------------------------------------------------
# Lot corrections
# ---------------------------------------------------------------------------


def test_update_lot_corrects_date_and_cost(ledger, usd_account):
    _, lot = ledger.record_buy(
        usd_account, "AAPL", 10, 100, currency="USD", trade_date="2026-01-02"
    )
    lot.is_estimated = True
    lot.save()

    updated = ledger.update_lot(
        lot.id, acquired_date="2025-12-15", cost_per_share=120
    )

    assert updated.acquired_date == "2025-12-15"
    assert updated.original_cost_basis_cents == 120_000
    assert updated.remaining_cost_basis_cents == 120_000
    assert updated.cost_per_share_cents == 12_000
    assert updated.is_estimated is False
    assert ledger.get_positions(usd_account)[0].cost_basis == Decimal("1200.00")

    adjustments = [
        txn
        for txn in ledger.get_transactions(usd_account)
        if txn.type == "lot_adjustment"
    ]
    assert len(adjustments) == 1
    assert "date" in adjustments[0].note
    assert "cost basis" in adjustments[0].note


def test_update_lot_reprices_disposals(ledger, usd_account):
    ledger.record_buy(
        usd_account, "AAPL", 10, 100, currency="USD", trade_date="2026-01-01"
    )
    ledger.record_sell(
        usd_account, "AAPL", 4, 150, currency="USD", trade_date="2026-02-01"
    )
    lot = Lot.get()

    ledger.update_lot(lot.id, total_cost=1200)

    disposal = ledger.get_realized_pnl(usd_account)[0]
    assert disposal.cost_basis_cents == 48_000
    assert disposal.realized_pnl_cents == 12_000
    position = ledger.get_positions(usd_account)[0]
    assert position.shares == Decimal("6")
    assert position.cost_basis == Decimal("720.00")
    assert position.avg_cost == Decimal("120.00")
    assert ledger.reconcile() == []


def test_update_lot_can_correct_fx_rate(ledger, cad_account):
    from unittest.mock import patch

    with patch("src.data_client.get_usd_to_cad", return_value=1.35):
        _, lot = ledger.record_buy(
            cad_account, "AAPL", 10, 100, currency="USD", trade_date="2026-01-01"
        )

    updated = ledger.update_lot(lot.id, fx_rate=1.30)

    assert updated.fx_rate_e8 == 130_000_000
    assert updated.original_cost_basis_account_cents == 130_000
    assert updated.remaining_cost_basis_account_cents == 130_000


def test_update_lot_rejects_date_after_disposal(ledger, usd_account):
    ledger.record_buy(
        usd_account, "AAPL", 10, 100, currency="USD", trade_date="2026-01-01"
    )
    lot = Lot.get()
    ledger.record_sell(
        usd_account, "AAPL", 4, 150, currency="USD", trade_date="2026-02-01"
    )

    with pytest.raises(ValueError, match="after disposal"):
        ledger.update_lot(lot.id, acquired_date="2026-03-01")


def test_update_lot_rejects_ambiguous_cost_inputs(ledger, usd_account):
    _, lot = ledger.record_buy(usd_account, "AAPL", 10, 100, currency="USD")
    with pytest.raises(ValueError, match="either"):
        ledger.update_lot(lot.id, cost_per_share=120, total_cost=1200)


def test_update_lot_unknown_id_raises(ledger):
    with pytest.raises(ValueError, match="not found"):
        ledger.update_lot(9999, total_cost=100)


# ---------------------------------------------------------------------------
# Instruments
# ---------------------------------------------------------------------------


def test_instrument_exchange_is_part_of_identity(ledger, usd_account, cad_account):
    a = ledger.get_or_create_instrument("AAPL")
    b = ledger.get_or_create_instrument("AAPL.TO")
    assert a.id != b.id
    assert a.currency == "USD"
    assert b.currency == "CAD"


def test_account_names_are_uppercased(ledger):
    acc = ledger.ensure_account("usd", "CAD")
    assert acc.name == "USD"
    assert acc.currency == "USD"


def test_cash_view_matches_ledger(ledger, usd_account):
    ledger.record_deposit(usd_account, 123.45, "USD")
    raw = db.execute_sql(
        "SELECT SUM(cash_delta_cents) FROM txn WHERE account_id = ?", (usd_account.id,)
    ).fetchone()[0]
    view = db.execute_sql(
        "SELECT cash_cents FROM v_account_cash WHERE account_id = ?", (usd_account.id,)
    ).fetchone()[0]
    assert from_cents(raw) == from_cents(view)


def test_ledger_queries_exclude_paper_accounts_by_default(ledger, cad_account):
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

    ledger.record_deposit(cad_account, 500, "CAD", trade_date="2026-01-01")
    ledger.record_buy(
        cad_account, "BBB.TO", 5, 10, currency="CAD", trade_date="2026-01-02"
    )

    # Default "all" queries are the real portfolio of record.
    assert [p.account for p in ledger.get_positions()] == ["CAD"]
    assert [p.account for p in ledger.get_positions(as_of="2026-01-31")] == ["CAD"]
    assert {t.account.name for t in ledger.get_transactions()} == {"CAD"}
    assert {lot.account.name for lot in ledger.get_lots(open_only=False)} == {"CAD"}
    assert ledger.get_realized_pnl() == []
    assert ledger.get_dividends() == []

    # Explicit paper access and include_paper=True opt in.
    assert [p.account for p in ledger.get_positions(paper_acc)] == ["PAPER"]
    assert {p.account for p in ledger.get_positions(include_paper=True)} == {
        "CAD",
        "PAPER",
    }
    assert {
        p.account for p in ledger.get_positions(as_of="2026-01-31", include_paper=True)
    } == {"CAD", "PAPER"}
    assert {t.account.name for t in ledger.get_transactions(paper_acc)} == {"PAPER"}
    assert {
        t.account.name for t in ledger.get_transactions(include_paper=True)
    } == {"CAD", "PAPER"}
    assert {lot.account.name for lot in ledger.get_lots(paper_acc, open_only=False)} == {
        "PAPER"
    }
    assert {
        lot.account.name
        for lot in ledger.get_lots(open_only=False, include_paper=True)
    } == {"CAD", "PAPER"}
    assert len(ledger.get_realized_pnl(paper_acc)) == 1
    assert len(ledger.get_realized_pnl(include_paper=True)) == 1
    assert len(ledger.get_dividends(paper_acc)) == 1
    assert len(ledger.get_dividends(include_paper=True)) == 1
    assert ledger.reconcile() == []


def test_ledger_queries_exclude_archived_paper_accounts_by_default(ledger):
    archived = ledger.ensure_account(
        "PAPER_ARCHIVED_20260101", "CAD", kind="paper_archived"
    )
    ledger.record_deposit(archived, 500, "CAD", trade_date="2026-01-01")
    ledger.record_buy(
        archived, "AAA.TO", 2, 50, currency="CAD", trade_date="2026-01-02"
    )

    assert ledger.get_transactions() == []
    assert ledger.get_lots(open_only=False) == []
    assert ledger.get_positions() == []
    assert len(ledger.get_transactions(archived)) == 2
    assert {t.account.name for t in ledger.get_transactions(archived)} == {
        "PAPER_ARCHIVED_20260101"
    }
    assert len(ledger.get_transactions(include_paper=True)) == 2
