"""SQLite models for the lot-level ledger (schema v2).

Money is stored as integer cents, share quantities as integer micro-shares and
FX rates as integer e-8 values.  See :mod:`src.money` for the conversion
helpers.  ``Account.cash`` and ``Holding`` are intentionally gone: cash and
positions are derived from the append-only ``txn`` / ``lot`` ledger.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from peewee import (
    AutoField,
    BigIntegerField,
    BooleanField,
    CharField,
    CompositeKey,
    FloatField,
    ForeignKeyField,
    IntegerField,
    Model,
    SqliteDatabase,
    TextField,
)

from src.instruments import infer_currency, infer_exchange, normalise_symbol
from src.money import utc_now_iso

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = Path(os.environ.get("STOCK_ADVISOR_DB", DATA_DIR / "portfolio.db"))

db = SqliteDatabase(str(DB_PATH))


class BaseModel(Model):
    class Meta:
        database = db


class SchemaVersion(BaseModel):
    version = IntegerField(primary_key=True)
    applied_at = TextField()
    description = TextField()
    checksum = TextField(null=True)

    class Meta:
        table_name = "schema_version"


class Account(BaseModel):
    id = AutoField()
    name = CharField(unique=True, max_length=32)
    currency = CharField(max_length=3, default="CAD")
    kind = CharField(max_length=20, default="brokerage")
    cost_basis_method = CharField(max_length=20, default="fifo")
    initial_cash_cents = BigIntegerField(default=0)
    opened_at = TextField(null=True)
    is_active = BooleanField(default=True)
    created_at = TextField(default=utc_now_iso)

    class Meta:
        table_name = "account"


class Instrument(BaseModel):
    id = AutoField()
    symbol = CharField(max_length=32)
    exchange = CharField(max_length=16, default="")
    currency = CharField(max_length=3)
    name = TextField(null=True)
    asset_type = CharField(max_length=20, default="equity")
    us_equivalent_symbol = CharField(max_length=32, null=True)
    is_active = BooleanField(default=True)
    created_at = TextField(default=utc_now_iso)

    class Meta:
        table_name = "instrument"
        indexes = ((("symbol", "exchange"), True),)


class Transaction(BaseModel):
    id = AutoField()
    account = ForeignKeyField(Account, backref="transactions")
    instrument = ForeignKeyField(Instrument, backref="transactions", null=True)
    type = CharField(max_length=20)
    trade_date = TextField()
    settle_date = TextField(null=True)
    quantity_micros = BigIntegerField(default=0)
    price_cents = BigIntegerField(default=0)
    gross_cents = BigIntegerField(default=0)
    fee_cents = BigIntegerField(default=0)
    currency = CharField(max_length=3)
    fx_rate_e8 = BigIntegerField(default=100_000_000)
    cash_delta_cents = BigIntegerField(default=0)
    transfer_group_id = TextField(null=True)
    external_id = TextField(null=True)
    note = TextField(null=True)
    created_at = TextField(default=utc_now_iso)

    class Meta:
        table_name = "txn"
        indexes = (
            (("account", "external_id"), True),
            (("account", "trade_date"), False),
            (("instrument", "trade_date"), False),
            (("type", "trade_date"), False),
        )


class Lot(BaseModel):
    id = AutoField()
    account = ForeignKeyField(Account, backref="lots")
    instrument = ForeignKeyField(Instrument, backref="lots")
    open_txn = ForeignKeyField(Transaction, unique=True, backref="lot")
    acquired_date = TextField()
    original_quantity_micros = BigIntegerField()
    remaining_quantity_micros = BigIntegerField()
    cost_per_share_cents = BigIntegerField(default=0)
    cost_currency = CharField(max_length=3)
    original_cost_basis_cents = BigIntegerField(default=0)
    remaining_cost_basis_cents = BigIntegerField(default=0)
    original_cost_basis_account_cents = BigIntegerField(default=0)
    remaining_cost_basis_account_cents = BigIntegerField(default=0)
    fx_rate_e8 = BigIntegerField(default=100_000_000)
    fee_cents_account = BigIntegerField(default=0)
    source = CharField(max_length=20, default="buy")
    is_estimated = BooleanField(default=False)
    closed_at = TextField(null=True)

    class Meta:
        table_name = "lot"
        indexes = (
            (("account", "instrument", "remaining_quantity_micros"), False),
            (("account", "instrument", "acquired_date"), False),
        )


class LotDisposal(BaseModel):
    id = AutoField()
    lot = ForeignKeyField(Lot, backref="disposals")
    sell_txn = ForeignKeyField(Transaction, backref="disposals")
    account = ForeignKeyField(Account, backref="disposals")
    instrument = ForeignKeyField(Instrument, backref="disposals")
    quantity_micros = BigIntegerField()
    proceeds_cents = BigIntegerField(default=0)
    cost_basis_cents = BigIntegerField(default=0)
    realized_pnl_cents = BigIntegerField(default=0)
    proceeds_instrument_cents = BigIntegerField(default=0)
    cost_basis_instrument_cents = BigIntegerField(default=0)
    realized_pnl_instrument_cents = BigIntegerField(default=0)
    currency = CharField(max_length=3)
    fx_rate_e8 = BigIntegerField(default=100_000_000)
    realized_at = TextField()

    class Meta:
        table_name = "lot_disposal"
        indexes = (
            (("lot", "sell_txn"), True),
            (("sell_txn",), False),
            (("instrument", "realized_at"), False),
        )


class Dividend(BaseModel):
    id = AutoField()
    account = ForeignKeyField(Account, backref="dividends")
    instrument = ForeignKeyField(Instrument, backref="dividends")
    txn = ForeignKeyField(Transaction, unique=True, backref="dividend")
    ex_date = TextField(null=True)
    pay_date = TextField()
    shares_micros = BigIntegerField(default=0)
    amount_per_share_cents = BigIntegerField(default=0)
    gross_cents = BigIntegerField(default=0)
    withholding_cents = BigIntegerField(default=0)
    net_cents = BigIntegerField(default=0)
    currency = CharField(max_length=3)
    fx_rate_e8 = BigIntegerField(default=100_000_000)
    created_at = TextField(default=utc_now_iso)

    class Meta:
        table_name = "dividend"
        indexes = ((("account", "pay_date"), False),)


class CorporateAction(BaseModel):
    id = AutoField()
    instrument = ForeignKeyField(Instrument, backref="corporate_actions")
    type = CharField(max_length=20)
    effective_date = TextField()
    ratio_e8 = BigIntegerField(null=True)
    cash_per_share_cents = BigIntegerField(null=True)
    from_symbol = CharField(max_length=32, null=True)
    to_symbol = CharField(max_length=32, null=True)
    processed_at = TextField(null=True)
    note = TextField(null=True)

    class Meta:
        table_name = "corporate_action"
        indexes = ((("instrument", "type", "effective_date"), True),)


class PriceBar(BaseModel):
    instrument = ForeignKeyField(Instrument, backref="price_bars")
    date = TextField()
    open = FloatField(null=True)
    high = FloatField(null=True)
    low = FloatField(null=True)
    close = FloatField(null=True)
    adj_close = FloatField(null=True)
    volume = FloatField(null=True)
    source = CharField(max_length=20, default="yfinance")

    class Meta:
        table_name = "price_bar"
        primary_key = CompositeKey("instrument", "date")
        indexes = ((("date",), False),)


class FxRate(BaseModel):
    date = TextField()
    base = CharField(max_length=3)
    quote = CharField(max_length=3)
    rate_e8 = BigIntegerField()
    source = CharField(max_length=20, null=True)

    class Meta:
        table_name = "fx_rate"
        primary_key = CompositeKey("date", "base", "quote")


class Watchlist(BaseModel):
    instrument = ForeignKeyField(Instrument, primary_key=True, backref="watchlist")
    added_at = TextField(default=utc_now_iso)

    class Meta:
        table_name = "watchlist"


class Setting(BaseModel):
    key = CharField(primary_key=True, max_length=80)
    value = TextField()

    class Meta:
        table_name = "setting"


class CacheEntry(BaseModel):
    key = CharField(primary_key=True, max_length=256)
    value = TextField()
    fetched_at = TextField(default=utc_now_iso)

    class Meta:
        table_name = "cache_entry"


class PortfolioSnapshot(BaseModel):
    id = AutoField()
    snapshot_date = TextField()
    account = ForeignKeyField(Account, backref="snapshots", null=True)
    net_worth_cents = BigIntegerField(default=0)
    invested_cents = BigIntegerField(default=0)
    cash_cents = BigIntegerField(default=0)
    cost_basis_cents = BigIntegerField(default=0)
    day_change_cents = BigIntegerField(default=0)
    fx_rate_e8 = BigIntegerField(default=100_000_000)
    created_at = TextField(default=utc_now_iso)

    class Meta:
        table_name = "portfolio_snapshot"
        indexes = ((("snapshot_date", "account"), True),)


class PositionSnapshot(BaseModel):
    id = AutoField()
    snapshot = ForeignKeyField(PortfolioSnapshot, backref="positions")
    account = ForeignKeyField(Account, backref="position_snapshots")
    instrument = ForeignKeyField(Instrument, backref="position_snapshots")
    shares_micros = BigIntegerField(default=0)
    price_cents = BigIntegerField(null=True)
    value_cents = BigIntegerField(null=True)
    cost_basis_cents = BigIntegerField(null=True)
    unrealized_pnl_cents = BigIntegerField(null=True)
    realized_pnl_cents = BigIntegerField(default=0)
    weight_e6 = BigIntegerField(default=0)

    class Meta:
        table_name = "position_snapshot"
        indexes = ((("snapshot", "account", "instrument"), True),)


class Recommendation(BaseModel):
    ticker = CharField(max_length=32)
    run_date = TextField()
    action = CharField(max_length=20)
    score = FloatField(default=0.0)
    rationale = TextField()
    constraints = TextField(null=True)
    executed = BooleanField(default=False)
    outcome_1d = TextField(null=True)
    outcome_7d = TextField(null=True)
    outcome_30d = TextField(null=True)
    instrument = ForeignKeyField(Instrument, backref="recommendations", null=True)
    created_at = TextField(default=utc_now_iso)

    class Meta:
        table_name = "recommendation"


class SignalOutcome(BaseModel):
    """Forward outcome of one conviction signal at one horizon.

    Mirrors the Supabase ``signal_outcomes`` table so the track record can be
    evaluated locally (and reconciled) without a network round-trip.

    ``predictor`` makes the outcome table multi-source: the composite score and
    every imported model prediction are evaluated independently. Existing rows
    migrate as ``composite``. ``score`` is the generic signal score used for IC
    (``composite`` is kept for backward compatibility); ``tier`` records
    ``composite`` / ``validated`` / ``research`` / ``stale``.
    """

    run_date = TextField()
    ticker = CharField(max_length=32)
    action = CharField(max_length=20, null=True)
    composite = FloatField(default=0.0)
    horizon_days = IntegerField()
    entry_date = TextField(null=True)
    exit_date = TextField(null=True)
    entry_price = FloatField(null=True)
    exit_price = FloatField(null=True)
    return_pct = FloatField(null=True)
    benchmark_return_pct = FloatField(null=True)
    excess_return_pct = FloatField(null=True)
    max_adverse_excursion_pct = FloatField(null=True)
    hit = BooleanField(null=True)
    benchmark = CharField(max_length=20, default="SPY")
    sentiment = FloatField(null=True)
    technical = FloatField(null=True)
    ml_pred = FloatField(null=True)
    analyst = FloatField(null=True)
    # ``pending`` rows have no exit yet; ``bars_elapsed`` powers the
    # "7d in progress, day 3/7" view in the dashboard.
    status = CharField(max_length=12, default="complete")
    bars_elapsed = IntegerField(default=0)
    # Multi-source dimension (m005).
    predictor = CharField(max_length=64, default="composite")
    score = FloatField(null=True)
    probability_up = FloatField(null=True)
    tier = CharField(max_length=16, default="composite")
    model_id = CharField(max_length=128, null=True)
    # Explicit direction: -1/0/+1. ``0`` is a no-call, not a miss.
    direction = IntegerField(null=True)
    created_at = TextField(default=utc_now_iso)

    class Meta:
        table_name = "signal_outcome"
        indexes = (
            (("run_date", "ticker", "horizon_days", "predictor", "benchmark"), True),
        )


class Prediction(BaseModel):
    """One imported prediction, before its forward outcome is known.

    This is the local mirror of the quant-alg prediction snapshot. It is the
    durable record of *what was predicted*, so the track record can evaluate
    ``direction == 0`` as a no-call and can recompute an outcome if a price bar
    is corrected later.
    """

    run_date = TextField()
    ticker = CharField(max_length=32)
    horizon_days = IntegerField()
    predictor = CharField(max_length=64)
    direction = IntegerField(default=0)
    probability_up = FloatField(null=True)
    confidence = FloatField(null=True)
    score = FloatField(null=True)
    validated_edge = BooleanField(default=False)
    tier = CharField(max_length=16, default="research")
    model_id = CharField(max_length=128, null=True)
    feature_fingerprint = CharField(max_length=64, null=True)
    snapshot_id = CharField(max_length=128, null=True)
    created_at = TextField(default=utc_now_iso)

    class Meta:
        table_name = "prediction"
        indexes = ((("run_date", "ticker", "horizon_days", "predictor"), True),)


class AlertRule(BaseModel):
    """User-configured alert rule evaluated by ``main.py alerts check``."""

    ticker = CharField(max_length=32, null=True)
    kind = CharField(max_length=32)
    threshold = FloatField(null=True)
    severity = CharField(max_length=16, default="warning")
    cooldown_minutes = IntegerField(default=60)
    enabled = BooleanField(default=True)
    note = TextField(null=True)
    # JSON object for rule-specific extras (direction, source, etc.).
    params = TextField(null=True)
    # Corresponding ``alert_rules.id`` in Supabase when mirrored.
    remote_id = BigIntegerField(null=True)
    created_at = TextField(default=utc_now_iso)
    last_fired_at = TextField(null=True)

    class Meta:
        table_name = "alert_rule"
        indexes = ((("enabled", "ticker"), False),)


class AlertEvent(BaseModel):
    """One persisted alert firing (or dry-run-able evaluation result)."""

    rule = ForeignKeyField(AlertRule, backref="events", null=True)
    ticker = CharField(max_length=32, null=True)
    kind = CharField(max_length=32)
    fired_at = TextField(default=utc_now_iso)
    severity = CharField(max_length=16, default="warning")
    price = FloatField(null=True)
    message = TextField()
    delivered = BooleanField(default=False)
    channels = TextField(null=True)
    details = TextField(null=True)
    # Corresponding ``alert_events.id`` in Supabase when mirrored/pulled.
    remote_id = BigIntegerField(null=True)

    class Meta:
        table_name = "alert_event"
        indexes = (
            (("rule", "fired_at"), False),
            (("fired_at",), False),
        )


class PaperCompareSnapshot(BaseModel):
    """Daily paper-vs-real-vs-benchmark capture used for compare diffs (P2.2).

    One row per paper account per capture date.  ``payload`` is a JSON blob
    holding the scalar comparison metrics and current share holdings so later
    ``paper compare`` runs can report what changed since this capture.
    """

    account = CharField(max_length=32)
    captured_on = TextField()
    report_end = TextField(null=True)
    benchmark = CharField(max_length=32, null=True)
    payload = TextField()
    captured_at = TextField(default=utc_now_iso)

    class Meta:
        table_name = "paper_compare_snapshot"
        indexes = ((("account", "captured_on"), True),)


ALL_MODELS = [
    Account,
    Instrument,
    Transaction,
    Lot,
    LotDisposal,
    Dividend,
    CorporateAction,
    PriceBar,
    FxRate,
    Watchlist,
    Setting,
    CacheEntry,
    PortfolioSnapshot,
    PositionSnapshot,
    Recommendation,
    SignalOutcome,
    Prediction,
    AlertRule,
    AlertEvent,
    PaperCompareSnapshot,
]


def init_db(skip_migration: bool = False):
    """Connect, apply pending migrations and optionally import legacy JSON."""
    if db.is_closed():
        db.connect()
    db.execute_sql("PRAGMA foreign_keys = ON")
    if str(db.database) != ":memory:":
        try:
            db.execute_sql("PRAGMA journal_mode = WAL")
        except Exception:
            pass

    from src.migrations.runner import apply_pending

    apply_pending(db)
    if not skip_migration:
        _migrate_from_json()


def _migrate_from_json():
    """One-time import of legacy ``data/portfolio.json`` on a fresh v2 database."""
    if str(db.database) != str(DB_PATH):
        return
    if Account.select().count() > 0:
        return

    portfolio_file = DATA_DIR / "portfolio.json"
    settings_file = DATA_DIR / "settings.json"
    if not portfolio_file.exists():
        return

    try:
        from src.ledger import Ledger
        from src.money import to_cents

        ledger = Ledger()
        with open(portfolio_file) as f:
            data = json.load(f)
        migration_date = datetime.now().date().isoformat()
        for acc_name, acc_data in data.get("accounts", {}).items():
            account = ledger.ensure_account(
                acc_name.upper(),
                currency=acc_name.upper() if acc_name.upper() in ("USD", "CAD") else "CAD",
            )
            cash = float(acc_data.get("cash", 0.0))
            initial = float(acc_data.get("initial_cash", 0.0))
            if initial:
                account.initial_cash_cents = to_cents(initial)
                account.save()
            if cash:
                ledger.record_opening(account, cash, migration_date, note="Imported from portfolio.json")
            for ticker, h in acc_data.get("holdings", {}).items():
                ledger.record_buy(
                    account,
                    ticker,
                    float(h.get("shares", 0.0)),
                    float(h.get("avg_price", 0.0)),
                    currency=account.currency,
                    trade_date=migration_date,
                    note="Imported from portfolio.json",
                )
        if settings_file.exists():
            with open(settings_file) as f:
                settings = json.load(f)
            for key, val in settings.items():
                Setting.get_or_create(
                    key=key,
                    defaults={"value": json.dumps(val) if isinstance(val, dict) else str(val)},
                )
        log.info("Imported legacy portfolio.json into the v2 ledger")
    except Exception as exc:
        log.warning("Could not import legacy portfolio.json: %s", exc)


# ---------------------------------------------------------------------------
# Watchlist helpers (instrument-backed, symbol-facing)
# ---------------------------------------------------------------------------


def _instrument_for_symbol(symbol: str) -> Optional[Instrument]:
    text = normalise_symbol(symbol)
    try:
        return (
            Instrument.select()
            .where(Instrument.symbol == text)
            .order_by(Instrument.id)
            .first()
        )
    except Exception:
        return None


def get_watchlist() -> list[str]:
    """Return watchlist symbols ordered by when they were added."""
    query = (
        Watchlist.select(Watchlist, Instrument)
        .join(Instrument)
        .order_by(Watchlist.added_at, Instrument.symbol)
    )
    return [w.instrument.symbol for w in query]


def add_to_watchlist(ticker: str) -> bool:
    """Add a ticker to the watchlist. Returns True if newly added."""
    symbol = normalise_symbol(ticker)
    if not symbol:
        return False
    instrument = _instrument_for_symbol(symbol)
    if instrument is None:
        instrument = Instrument.create(
            symbol=symbol,
            exchange=infer_exchange(symbol),
            currency=infer_currency(symbol),
        )
    _, created = Watchlist.get_or_create(instrument=instrument)
    return created


def remove_from_watchlist(ticker: str) -> bool:
    """Remove a ticker from the watchlist. Returns True if removed."""
    instrument = _instrument_for_symbol(ticker)
    if instrument is None:
        return False
    deleted = Watchlist.delete().where(Watchlist.instrument == instrument).execute()
    return bool(deleted)


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------


def cache_get(key: str, ttl_seconds: int) -> Optional[Any]:
    """Return cached value if fresh, else None."""
    try:
        entry = CacheEntry.get(CacheEntry.key == key)
        fetched = entry.fetched_at
        if isinstance(fetched, str):
            fetched = datetime.fromisoformat(fetched.replace("Z", ""))
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        age = (now - fetched).total_seconds()
        if age < ttl_seconds:
            return json.loads(entry.value)
    except (CacheEntry.DoesNotExist, json.JSONDecodeError, ValueError, TypeError):
        pass
    return None


def cache_set(key: str, value: Any) -> None:
    """Store a JSON-serializable value in the cache (upsert)."""
    serialized = json.dumps(value)
    now = utc_now_iso()
    entry, created = CacheEntry.get_or_create(
        key=key,
        defaults={"value": serialized, "fetched_at": now},
    )
    if not created:
        entry.value = serialized
        entry.fetched_at = now
        entry.save()


def backup_db() -> Optional[Path]:
    """Back up the local database file (used by ``migrate-db``)."""
    from src.migrations.runner import backup_db as _backup

    return _backup(db)


def reconcile(account: str | None = None) -> list[dict]:
    """Compatibility wrapper around :meth:`src.ledger.Ledger.reconcile`."""
    from src.ledger import Ledger

    return Ledger().reconcile(account)
