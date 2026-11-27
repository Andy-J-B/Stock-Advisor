"""m002 — backfill a v1 database into the v2 ledger.

The legacy tables were renamed to ``legacy_*`` by m001.  Current cash becomes
one opening transaction per account; current positions become one estimated
lot per holding (or the legacy lots when they reconcile exactly).
"""

from __future__ import annotations

import logging
from datetime import date
from decimal import Decimal

from src.instruments import infer_currency, infer_exchange, normalise_symbol
from src.money import (
    divide_cents,
    to_cents,
    to_e8,
    to_iso_date,
    to_micros,
    utc_now_iso,
)

VERSION = 2
DESCRIPTION = "backfill legacy holdings into opening lots"

log = logging.getLogger(__name__)


def _table_names(db) -> set[str]:
    rows = db.execute_sql("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {row[0] for row in rows}


def _fetch(db, sql: str, params: tuple = ()) -> list[dict]:
    cursor = db.execute_sql(sql, params)
    columns = [d[0] for d in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def _account_currency(name: str, legacy_currency: str | None) -> str:
    # Legacy rows often left the currency column at its CAD default even for
    # the account named USD.  The account name was the effective currency.
    upper = (name or "").upper()
    if upper in ("USD", "CAD"):
        return upper
    return (legacy_currency or "CAD").upper()


def _get_instrument(symbol: str, currency: str | None = None):
    from src.database import Instrument

    text = normalise_symbol(symbol)
    exchange = infer_exchange(text)
    instrument = (
        Instrument.select()
        .where((Instrument.symbol == text) & (Instrument.exchange == exchange))
        .first()
    )
    if instrument is None:
        instrument = Instrument.create(
            symbol=text,
            exchange=exchange,
            currency=(currency or infer_currency(text)).upper(),
        )
    return instrument


def up(db) -> None:
    tables = _table_names(db)
    if "legacy_account" not in tables:
        log.info("No legacy tables found; nothing to backfill")
        return

    from src.database import (
        Account,
        CacheEntry,
        CorporateAction,
        Lot,
        PortfolioSnapshot,
        PriceBar,
        Setting,
        Transaction,
        Watchlist,
    )

    migration_date = date.today().isoformat()
    now = utc_now_iso()

    # -- Accounts + opening cash -------------------------------------------
    legacy_accounts = _fetch(db, "SELECT * FROM legacy_account")
    account_map: dict[int, Account] = {}
    for row in legacy_accounts:
        name = (row.get("name") or "").upper()
        currency = _account_currency(name, row.get("currency"))
        account, created = Account.get_or_create(
            name=name,
            defaults={
                "currency": currency,
                "kind": "brokerage",
                "cost_basis_method": "fifo",
                "initial_cash_cents": to_cents(row.get("initial_cash") or 0),
                "opened_at": migration_date,
                "created_at": now,
            },
        )
        if not created:
            account.currency = account.currency or currency
            if not account.initial_cash_cents and row.get("initial_cash"):
                account.initial_cash_cents = to_cents(row["initial_cash"])
                account.save()
        account_map[row["id"]] = account

        external_id = f"legacy:account:{row['id']}:opening"
        Transaction.get_or_create(
            account=account,
            external_id=external_id,
            defaults={
                "type": "opening",
                "trade_date": migration_date,
                "currency": account.currency,
                "fx_rate_e8": 100_000_000,
                "cash_delta_cents": to_cents(row.get("cash") or 0),
                "note": "Migrated opening cash balance",
                "created_at": now,
            },
        )

    # -- Holdings -> buy txn + lot -----------------------------------------
    legacy_lots = _fetch(db, "SELECT * FROM legacy_positionlot") if "legacy_positionlot" in tables else []
    lots_by_position: dict[tuple, list[dict]] = {}
    for lot in legacy_lots:
        lots_by_position.setdefault((lot["account_id"], lot["ticker"]), []).append(lot)

    legacy_holdings = _fetch(db, "SELECT * FROM legacy_holding") if "legacy_holding" in tables else []
    for holding in legacy_holdings:
        account = account_map.get(holding["account_id"])
        if account is None:
            continue
        symbol = normalise_symbol(holding["ticker"])
        if not symbol:
            continue
        instrument = _get_instrument(symbol)
        shares = float(holding.get("shares") or 0.0)
        if shares <= 0:
            continue
        avg_price = float(holding.get("avg_price") or 0.0)

        candidates = lots_by_position.get((holding["account_id"], holding["ticker"]), [])
        candidate_total = sum(float(c.get("remaining_quantity") or 0.0) for c in candidates)
        use_legacy_lots = bool(candidates) and abs(candidate_total - shares) < 1e-6

        if use_legacy_lots:
            lot_specs = [
                {
                    "legacy_lot_id": c.get("id"),
                    "quantity": float(c.get("remaining_quantity") or 0.0),
                    "cost_price": float(c.get("cost_price") or 0.0),
                    "acquired_date": to_iso_date(c.get("acquired_at") or migration_date),
                    "is_estimated": 0,
                }
                for c in candidates
                if float(c.get("remaining_quantity") or 0.0) > 0
            ]
        else:
            lot_specs = [
                {
                    "legacy_lot_id": None,
                    "quantity": shares,
                    "cost_price": avg_price,
                    "acquired_date": migration_date,
                    "is_estimated": 1,
                }
            ]

        for index, spec in enumerate(lot_specs):
            quantity = spec["quantity"]
            cost_price = spec["cost_price"]
            quantity_micros = to_micros(quantity)
            if quantity_micros <= 0:
                continue
            gross_cents = to_cents(Decimal(str(cost_price)) * Decimal(str(quantity)))
            external_id = (
                f"legacy:lot:{spec['legacy_lot_id']}"
                if spec["legacy_lot_id"] is not None
                else f"legacy:holding:{holding['id']}:{index}"
            )
            txn, created = Transaction.get_or_create(
                account=account,
                external_id=external_id,
                defaults={
                    "instrument": instrument,
                    "type": "buy",
                    "trade_date": spec["acquired_date"],
                    "quantity_micros": quantity_micros,
                    "price_cents": to_cents(cost_price),
                    "gross_cents": gross_cents,
                    "fee_cents": 0,
                    "currency": account.currency,
                    "fx_rate_e8": 100_000_000,
                    "cash_delta_cents": 0,
                    "note": "Legacy aggregate position; cash represented by opening balance",
                    "created_at": now,
                },
            )
            if not created:
                continue
            Lot.create(
                account=account,
                instrument=instrument,
                open_txn=txn,
                acquired_date=spec["acquired_date"],
                original_quantity_micros=quantity_micros,
                remaining_quantity_micros=quantity_micros,
                cost_per_share_cents=divide_cents(gross_cents, quantity_micros),
                cost_currency=account.currency,
                original_cost_basis_cents=gross_cents,
                remaining_cost_basis_cents=gross_cents,
                original_cost_basis_account_cents=gross_cents,
                remaining_cost_basis_account_cents=gross_cents,
                fx_rate_e8=100_000_000,
                fee_cents_account=0,
                source="migration",
                is_estimated=bool(spec["is_estimated"]),
            )

    # -- Price bars ---------------------------------------------------------
    if "legacy_pricebar" in tables:
        for row in _fetch(db, "SELECT * FROM legacy_pricebar"):
            symbol = normalise_symbol(row.get("ticker") or "")
            if not symbol:
                continue
            instrument = _get_instrument(symbol)
            PriceBar.replace(
                instrument=instrument,
                date=to_iso_date(row.get("date")),
                open=row.get("open"),
                high=row.get("high"),
                low=row.get("low"),
                close=row.get("close"),
                adj_close=row.get("adj_close"),
                volume=row.get("volume"),
                source=row.get("source") or "yfinance",
            ).execute()

    # -- FX rates -----------------------------------------------------------
    if "legacy_fxrate" in tables:
        from src.database import FxRate

        for row in _fetch(db, "SELECT * FROM legacy_fxrate"):
            pair = (row.get("pair") or "").upper()
            if len(pair) < 6:
                continue
            FxRate.replace(
                date=to_iso_date(row.get("date")),
                base=pair[:3],
                quote=pair[3:6],
                rate_e8=to_e8(row.get("rate") or 1),
                source=None,
            ).execute()

    # -- Net-worth history --------------------------------------------------
    if "legacy_networthsnapshot" in tables:
        for row in _fetch(db, "SELECT * FROM legacy_networthsnapshot"):
            snapshot_date = to_iso_date(row.get("date"))
            PortfolioSnapshot.get_or_create(
                snapshot_date=snapshot_date,
                account=None,
                defaults={
                    "net_worth_cents": to_cents(row.get("value") or 0),
                    "invested_cents": to_cents(row.get("invested") or 0),
                    "cash_cents": to_cents(row.get("cash") or 0),
                    "cost_basis_cents": to_cents(row.get("cost_basis") or 0),
                    "day_change_cents": to_cents(row.get("day_change") or 0),
                    "fx_rate_e8": to_e8(row.get("fx_usd_cad") or 1),
                    "created_at": now,
                },
            )

    # -- Watchlist ----------------------------------------------------------
    if "legacy_watchlist" in tables:
        for row in _fetch(db, "SELECT * FROM legacy_watchlist"):
            symbol = normalise_symbol(row.get("ticker") or "")
            if not symbol:
                continue
            instrument = _get_instrument(symbol)
            Watchlist.get_or_create(
                instrument=instrument,
                defaults={"added_at": str(row.get("added_at") or now)},
            )

    # -- Settings and cache -------------------------------------------------
    if "legacy_setting" in tables:
        for row in _fetch(db, "SELECT * FROM legacy_setting"):
            Setting.get_or_create(
                key=row["key"], defaults={"value": row.get("value") or ""}
            )
    if "legacy_cacheentry" in tables:
        for row in _fetch(db, "SELECT * FROM legacy_cacheentry"):
            CacheEntry.get_or_create(
                key=row["key"],
                defaults={
                    "value": row.get("value") or "",
                    "fetched_at": str(row.get("fetched_at") or now),
                },
            )

    # -- Corporate actions --------------------------------------------------
    if "legacy_corporateaction" in tables:
        for row in _fetch(db, "SELECT * FROM legacy_corporateaction"):
            symbol = normalise_symbol(row.get("ticker") or "")
            if not symbol:
                continue
            instrument = _get_instrument(symbol)
            effective_date = to_iso_date(row.get("ex_date") or migration_date)
            CorporateAction.get_or_create(
                instrument=instrument,
                type=(row.get("type") or "split"),
                effective_date=effective_date,
                defaults={
                    "ratio_e8": to_e8(row["ratio"]) if row.get("ratio") is not None else None,
                    "cash_per_share_cents": to_cents(row["amount"])
                    if row.get("amount") is not None
                    else None,
                    "processed_at": now if row.get("processed") else None,
                    "note": "Migrated from v1 corporate_action",
                },
            )

    # Legacy transaction/dividend/realizedpnl/positionperformancedaily rows are
    # kept as legacy_* audit history.  Copying them would double-count cash:
    # the opening transaction already represents the current balance.

    _reconcile(db, account_map, legacy_accounts, legacy_holdings)


def _reconcile(db, account_map, legacy_accounts, legacy_holdings) -> None:
    from src.database import Account, Lot

    problems: list[str] = []
    for row in legacy_accounts:
        account = account_map.get(row["id"])
        if account is None:
            continue
        expected = to_cents(row.get("cash") or 0)
        actual = db.execute_sql(
            "SELECT COALESCE(SUM(cash_delta_cents), 0) FROM txn WHERE account_id = ?",
            (account.id,),
        ).fetchone()[0]
        if int(actual) != expected:
            problems.append(
                f"cash mismatch for {account.name}: ledger={actual} legacy={expected}"
            )

    for holding in legacy_holdings:
        account = account_map.get(holding["account_id"])
        if account is None:
            continue
        from src.instruments import normalise_symbol

        symbol = normalise_symbol(holding["ticker"])
        instrument = (
            db.execute_sql(
                "SELECT id FROM instrument WHERE symbol = ? ORDER BY id LIMIT 1",
                (symbol,),
            ).fetchone()
        )
        if instrument is None:
            continue
        row = db.execute_sql(
            "SELECT COALESCE(SUM(remaining_quantity_micros), 0),"
            " COALESCE(SUM(remaining_cost_basis_account_cents), 0)"
            " FROM lot WHERE account_id = ? AND instrument_id = ?"
            " AND remaining_quantity_micros > 0",
            (account.id, instrument[0]),
        ).fetchone()
        actual_qty, actual_cost = int(row[0]), int(row[1])
        expected_qty = to_micros(float(holding.get("shares") or 0.0))
        if actual_qty != expected_qty:
            problems.append(
                f"shares mismatch for {account.name}/{symbol}:"
                f" ledger={actual_qty} legacy={expected_qty}"
            )
        if actual_qty > 0:
            actual_avg = divide_cents(actual_cost, actual_qty)
            expected_avg = to_cents(float(holding.get("avg_price") or 0.0))
            if abs(actual_avg - expected_avg) > 1:
                problems.append(
                    f"avg cost mismatch for {account.name}/{symbol}:"
                    f" ledger={actual_avg} legacy={expected_avg}"
                )

    bad_lots = Lot.select().where(
        (Lot.remaining_quantity_micros < 0)
        | (Lot.remaining_quantity_micros > Lot.original_quantity_micros)
    )
    for lot in bad_lots:
        problems.append(f"invalid lot {lot.id}: remaining={lot.remaining_quantity_micros}")

    if problems:
        raise RuntimeError("v1 -> v2 reconciliation failed: " + "; ".join(problems))
    log.info(
        "Backfill reconciled: %d accounts, %d holdings",
        Account.select().count(),
        len(legacy_holdings),
    )


def down(db) -> None:
    from src.database import (
        Account,
        CacheEntry,
        CorporateAction,
        Dividend,
        FxRate,
        Instrument,
        Lot,
        LotDisposal,
        PortfolioSnapshot,
        PositionSnapshot,
        PriceBar,
        Setting,
        Transaction,
        Watchlist,
    )

    for model in (
        PositionSnapshot,
        PortfolioSnapshot,
        Dividend,
        LotDisposal,
        Lot,
        Transaction,
        CorporateAction,
        FxRate,
        PriceBar,
        Watchlist,
        CacheEntry,
        Setting,
        Instrument,
        Account,
    ):
        model.delete().execute()
