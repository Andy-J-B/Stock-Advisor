"""Tests for the v2 database models and helpers."""

import pytest

from src.database import (
    ALL_MODELS,
    Account,
    Instrument,
    Lot,
    PortfolioSnapshot,
    Setting,
    Transaction,
    Watchlist,
    add_to_watchlist,
    db,
    get_watchlist,
    init_db,
    remove_from_watchlist,
)


@pytest.fixture(autouse=True)
def memory_db():
    """Set up a fresh in-memory database for each test."""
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


def test_tables_created():
    assert Account.table_exists()
    assert Instrument.table_exists()
    assert Transaction.table_exists()
    assert Lot.table_exists()
    assert PortfolioSnapshot.table_exists()
    assert Setting.table_exists()
    assert Watchlist.table_exists()


def test_init_db_idempotent():
    init_db(skip_migration=True)
    init_db(skip_migration=True)
    assert Account.table_exists()


def test_account_create_and_retrieve():
    acc = Account.create(
        name="TEST",
        currency="CAD",
        initial_cash_cents=50_000,
    )
    assert acc.name == "TEST"
    assert acc.currency == "CAD"
    assert acc.initial_cash_cents == 50_000
    assert acc.cost_basis_method == "fifo"


def test_account_unique_name():
    Account.create(name="UNIQUE", currency="CAD")
    with pytest.raises(Exception):
        Account.create(name="UNIQUE", currency="USD")


def test_instrument_unique_symbol_exchange():
    Instrument.create(symbol="AAPL", exchange="", currency="USD")
    with pytest.raises(Exception):
        Instrument.create(symbol="AAPL", exchange="", currency="USD")


def test_same_symbol_different_exchange():
    Instrument.create(symbol="AAPL", exchange="", currency="USD")
    Instrument.create(symbol="AAPL", exchange="TO", currency="CAD")
    assert Instrument.select().where(Instrument.symbol == "AAPL").count() == 2


def test_transaction_and_lot_relation():
    acc = Account.create(name="HOLD_TEST", currency="USD")
    inst = Instrument.create(symbol="AAPL", exchange="", currency="USD")
    txn = Transaction.create(
        account=acc,
        instrument=inst,
        type="buy",
        trade_date="2026-01-02",
        quantity_micros=10_000_000,
        price_cents=15_000,
        gross_cents=150_000,
        currency="USD",
        cash_delta_cents=-150_000,
    )
    lot = Lot.create(
        account=acc,
        instrument=inst,
        open_txn=txn,
        acquired_date="2026-01-02",
        original_quantity_micros=10_000_000,
        remaining_quantity_micros=10_000_000,
        cost_per_share_cents=15_000,
        cost_currency="USD",
        original_cost_basis_cents=150_000,
        remaining_cost_basis_cents=150_000,
        original_cost_basis_account_cents=150_000,
        remaining_cost_basis_account_cents=150_000,
    )
    assert lot.open_txn.id == txn.id
    assert lot.account.name == "HOLD_TEST"
    assert Lot.get(Lot.open_txn == txn).id == lot.id


def test_lot_one_per_open_txn():
    acc = Account.create(name="ONE_LOT", currency="USD")
    inst = Instrument.create(symbol="MSFT", exchange="", currency="USD")
    txn = Transaction.create(
        account=acc,
        instrument=inst,
        type="buy",
        trade_date="2026-01-02",
        quantity_micros=1_000_000,
        currency="USD",
    )
    kwargs = {
        "account": acc,
        "instrument": inst,
        "open_txn": txn,
        "acquired_date": "2026-01-02",
        "original_quantity_micros": 1_000_000,
        "remaining_quantity_micros": 1_000_000,
        "cost_currency": "USD",
    }
    Lot.create(**kwargs)
    with pytest.raises(Exception):
        Lot.create(**kwargs)


def test_net_worth_snapshot():
    ns = PortfolioSnapshot.create(
        snapshot_date="2026-01-02",
        net_worth_cents=5_000_000,
        account=None,
    )
    assert ns.net_worth_cents == 5_000_000


def test_setting_create():
    s = Setting.create(key="test_key", value="test_value")
    assert s.key == "test_key"
    assert s.value == "test_value"


def test_setting_unique_key():
    Setting.create(key="dup", value="v1")
    with pytest.raises(Exception):
        Setting.create(key="dup", value="v2")


# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------


def test_watchlist_add():
    assert add_to_watchlist("AAPL") is True
    assert get_watchlist() == ["AAPL"]


def test_watchlist_add_uppercases():
    add_to_watchlist("msft")
    assert get_watchlist() == ["MSFT"]


def test_watchlist_add_duplicate():
    add_to_watchlist("AAPL")
    assert add_to_watchlist("aapl") is False
    assert len(get_watchlist()) == 1


def test_watchlist_remove():
    add_to_watchlist("NVDA")
    assert remove_from_watchlist("nvda") is True
    assert get_watchlist() == []


def test_watchlist_remove_missing():
    assert remove_from_watchlist("TSLA") is False
