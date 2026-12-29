"""Append-only transaction ledger and FIFO lot accounting.

Every cash or trade event is written here, inside ``db.atomic()``.  Cash and
positions are derived from the ledger; nothing mutates an account balance or a
holding aggregate directly.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from src.database import (
    Account,
    CorporateAction,
    Dividend,
    FxRate,
    Instrument,
    Lot,
    LotDisposal,
    Transaction,
    db,
)
from src.instruments import infer_currency, infer_exchange, normalise_symbol
from src.paper import PAPER_KINDS
from src.money import (
    convert_cents,
    divide_cents,
    from_cents,
    from_e8,
    from_micros,
    prorate_cents,
    quantity_price_to_cents,
    to_cents,
    to_e8,
    to_iso_date,
    to_micros,
    utc_now_iso,
)

log = logging.getLogger(__name__)

ONE_E8 = 100_000_000


@dataclass
class Position:
    account_id: int
    account: str
    instrument_id: int
    symbol: str
    currency: str
    shares_micros: int
    cost_basis_account_cents: int
    avg_cost_account_cents: int
    lot_count: int

    @property
    def shares(self) -> Decimal:
        return from_micros(self.shares_micros)

    @property
    def cost_basis(self) -> Decimal:
        return from_cents(self.cost_basis_account_cents)

    @property
    def avg_cost(self) -> Decimal:
        return from_cents(self.avg_cost_account_cents)


class Ledger:
    # ------------------------------------------------------------------
    # Accounts / instruments
    # ------------------------------------------------------------------
    def ensure_account(
        self,
        name: str,
        currency: str = "CAD",
        kind: str = "brokerage",
        cost_basis_method: str = "fifo",
    ) -> Account:
        upper = (name or "").upper()
        if upper in ("USD", "CAD"):
            currency = upper
        account, created = Account.get_or_create(
            name=upper,
            defaults={
                "currency": (currency or "CAD").upper(),
                "kind": kind,
                "cost_basis_method": cost_basis_method,
                "opened_at": date.today().isoformat(),
                "created_at": utc_now_iso(),
            },
        )
        if not created and not account.currency:
            account.currency = (currency or "CAD").upper()
            account.save()
        return account

    def _account(self, account: Account | str) -> Account:
        if isinstance(account, Account):
            return account
        try:
            return Account.get(Account.name == str(account).upper())
        except Account.DoesNotExist:
            raise ValueError(f"Account '{str(account).upper()}' not found.") from None

    def get_or_create_instrument(
        self,
        symbol: str,
        currency: str | None = None,
        exchange: str = "",
        name: str | None = None,
    ) -> Instrument:
        text = normalise_symbol(symbol)
        exchange = (exchange or infer_exchange(text)).upper()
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
                name=name,
            )
        elif name and not instrument.name:
            instrument.name = name
            instrument.save()
        return instrument

    def _resolve_fx(
        self,
        account: Account,
        instrument_currency: str,
        fx_rate: float | Decimal | None = None,
    ) -> int:
        if fx_rate is not None:
            return to_e8(fx_rate)
        source = (instrument_currency or account.currency).upper()
        target = account.currency.upper()
        if source == target:
            return ONE_E8
        # Prefer a persisted historical rate, then the live USD/CAD rate.
        row = (
            FxRate.select()
            .where((FxRate.base == source) & (FxRate.quote == target))
            .order_by(FxRate.date.desc())
            .first()
        )
        if row:
            return int(row.rate_e8)
        row = (
            FxRate.select()
            .where((FxRate.base == target) & (FxRate.quote == source))
            .order_by(FxRate.date.desc())
            .first()
        )
        if row and row.rate_e8:
            return to_e8(Decimal(ONE_E8) / Decimal(row.rate_e8))
        if {source, target} == {"USD", "CAD"}:
            from src import data_client

            try:
                usd_cad = Decimal(str(data_client.get_usd_to_cad()))
            except Exception:
                usd_cad = Decimal("1")
            rate = usd_cad if (target == "CAD" and source == "USD") else Decimal(1) / usd_cad
            return to_e8(rate)
        log.warning("No FX rate for %s/%s; assuming 1.0", source, target)
        return ONE_E8

    # ------------------------------------------------------------------
    # Cash events
    # ------------------------------------------------------------------
    def record_opening(
        self,
        account: Account | str,
        amount: float | Decimal,
        trade_date: Any = None,
        note: str | None = None,
        external_id: str | None = None,
    ) -> Transaction:
        acc = self._account(account) if not isinstance(account, str) else self.ensure_account(account)
        with db.atomic():
            return Transaction.create(
                account=acc,
                type="opening",
                trade_date=to_iso_date(trade_date),
                currency=acc.currency,
                fx_rate_e8=ONE_E8,
                cash_delta_cents=to_cents(amount),
                external_id=external_id,
                note=note,
                created_at=utc_now_iso(),
            )

    def _record_cash_transfer_event(
        self,
        account: Account,
        amount: float | Decimal,
        currency: str,
        trade_date: Any,
        txn_type: str,
        note: str | None,
        external_id: str | None,
        sign: int,
    ) -> tuple[Transaction, Decimal, Decimal]:
        acc = account
        dep_ccy = (currency or acc.currency).upper()
        amount_dec = Decimal(str(amount))
        if dep_ccy == acc.currency.upper():
            final = amount_dec
            fx_e8 = ONE_E8
            display_rate = Decimal("1")
        else:
            from src import data_client

            try:
                usd_cad = Decimal(str(data_client.get_usd_to_cad()))
            except Exception:
                usd_cad = Decimal("1")
            if {dep_ccy, acc.currency.upper()} == {"USD", "CAD"}:
                if acc.currency.upper() == "CAD" and dep_ccy == "USD":
                    display_rate = usd_cad
                    final = amount_dec * usd_cad
                    fx_e8 = to_e8(usd_cad)
                else:
                    display_rate = usd_cad
                    final = amount_dec / usd_cad
                    fx_e8 = to_e8(Decimal(1) / usd_cad)
            else:
                display_rate = Decimal("1")
                final = amount_dec
                fx_e8 = ONE_E8

        if external_id:
            existing = Transaction.get_or_none(
                (Transaction.account == acc) & (Transaction.external_id == external_id)
            )
            if existing:
                return existing, from_cents(abs(existing.cash_delta_cents)), from_e8(existing.fx_rate_e8)

        with db.atomic():
            txn = Transaction.create(
                account=acc,
                type=txn_type,
                trade_date=to_iso_date(trade_date),
                currency=dep_ccy,
                fx_rate_e8=fx_e8,
                cash_delta_cents=sign * to_cents(final),
                external_id=external_id,
                note=note,
                created_at=utc_now_iso(),
            )
        return txn, final, display_rate

    def record_deposit(
        self,
        account: Account | str,
        amount: float | Decimal,
        currency: str,
        trade_date: Any = None,
        fx_rate: float | None = None,
        note: str | None = None,
        external_id: str | None = None,
    ) -> tuple[Transaction, Decimal, Decimal]:
        acc = self._account(account) if not isinstance(account, str) else self.ensure_account(account)
        if fx_rate is not None:
            # Explicit rate is account-per-deposit-currency.
            fx_e8 = to_e8(fx_rate)
            final = Decimal(str(amount)) * from_e8(fx_e8)
            with db.atomic():
                txn = Transaction.create(
                    account=acc,
                    type="deposit",
                    trade_date=to_iso_date(trade_date),
                    currency=(currency or acc.currency).upper(),
                    fx_rate_e8=fx_e8,
                    cash_delta_cents=to_cents(final),
                    external_id=external_id,
                    note=note,
                    created_at=utc_now_iso(),
                )
            return txn, final, from_e8(fx_e8)
        return self._record_cash_transfer_event(
            acc, amount, currency, trade_date, "deposit", note, external_id, sign=1
        )

    def record_withdrawal(
        self,
        account: Account | str,
        amount: float | Decimal,
        currency: str,
        trade_date: Any = None,
        fx_rate: float | None = None,
        note: str | None = None,
        external_id: str | None = None,
    ) -> tuple[Transaction, Decimal, Decimal]:
        acc = self._account(account) if not isinstance(account, str) else self.ensure_account(account)
        if fx_rate is not None:
            fx_e8 = to_e8(fx_rate)
            final = Decimal(str(amount)) * from_e8(fx_e8)
            with db.atomic():
                txn = Transaction.create(
                    account=acc,
                    type="withdrawal",
                    trade_date=to_iso_date(trade_date),
                    currency=(currency or acc.currency).upper(),
                    fx_rate_e8=fx_e8,
                    cash_delta_cents=-to_cents(final),
                    external_id=external_id,
                    note=note,
                    created_at=utc_now_iso(),
                )
            return txn, final, from_e8(fx_e8)
        return self._record_cash_transfer_event(
            acc, amount, currency, trade_date, "withdrawal", note, external_id, sign=-1
        )

    def adjust_cash(
        self,
        account: Account | str,
        target_amount: float | Decimal,
        trade_date: Any = None,
        note: str | None = None,
    ) -> Transaction | None:
        acc = self._account(account) if not isinstance(account, str) else self.ensure_account(account)
        current = self.get_cash(acc)
        delta = Decimal(str(target_amount)) - current
        if delta == 0:
            return None
        with db.atomic():
            return Transaction.create(
                account=acc,
                type="adjustment",
                trade_date=to_iso_date(trade_date),
                currency=acc.currency,
                fx_rate_e8=ONE_E8,
                cash_delta_cents=to_cents(delta),
                note=note or f"Cash adjustment to {target_amount}",
                created_at=utc_now_iso(),
            )

    def transfer(
        self,
        account_from: Account | str,
        account_to: Account | str,
        amount: float | Decimal,
        trade_date: Any = None,
        note: str | None = None,
    ) -> tuple[Transaction, Transaction]:
        source = self._account(account_from)
        target = self._account(account_to)
        amount_dec = Decimal(str(amount))
        group = uuid.uuid4().hex
        fx_e8 = self._resolve_fx(target, source.currency)
        converted = from_cents(convert_cents(to_cents(amount_dec), fx_e8))
        with db.atomic():
            out_txn = Transaction.create(
                account=source,
                type="transfer_out",
                trade_date=to_iso_date(trade_date),
                currency=source.currency,
                fx_rate_e8=ONE_E8,
                cash_delta_cents=-to_cents(amount_dec),
                transfer_group_id=group,
                note=note,
                created_at=utc_now_iso(),
            )
            in_txn = Transaction.create(
                account=target,
                type="transfer_in",
                trade_date=to_iso_date(trade_date),
                currency=target.currency,
                fx_rate_e8=fx_e8,
                cash_delta_cents=to_cents(converted),
                transfer_group_id=group,
                note=note,
                created_at=utc_now_iso(),
            )
        return out_txn, in_txn

    # ------------------------------------------------------------------
    # Trades
    # ------------------------------------------------------------------
    def record_buy(
        self,
        account: Account | str,
        symbol: str,
        quantity: float | Decimal,
        price: float | Decimal,
        currency: str | None = None,
        trade_date: Any = None,
        fee: float | Decimal = 0,
        fx_rate: float | None = None,
        external_id: str | None = None,
        note: str | None = None,
        exchange: str = "",
    ) -> tuple[Transaction, Lot]:
        acc = self._account(account) if not isinstance(account, str) else self.ensure_account(account)
        if external_id:
            existing = Transaction.get_or_none(
                (Transaction.account == acc) & (Transaction.external_id == external_id)
            )
            if existing:
                lot = Lot.get_or_none(Lot.open_txn == existing)
                if lot:
                    return existing, lot

        instrument = self.get_or_create_instrument(symbol, currency=currency, exchange=exchange)
        quantity_micros = to_micros(quantity)
        if quantity_micros <= 0:
            raise ValueError("Buy quantity must be positive.")
        price_cents = to_cents(price)
        fee_cents = to_cents(fee)
        fx_e8 = self._resolve_fx(acc, instrument.currency, fx_rate)
        gross_instrument = quantity_price_to_cents(quantity_micros, price_cents)
        gross_account = convert_cents(gross_instrument, fx_e8)
        cost_basis_account = gross_account + fee_cents
        cash_delta = -(gross_account + fee_cents)
        trade = to_iso_date(trade_date)

        with db.atomic():
            txn = Transaction.create(
                account=acc,
                instrument=instrument,
                type="buy",
                trade_date=trade,
                quantity_micros=quantity_micros,
                price_cents=price_cents,
                gross_cents=gross_instrument,
                fee_cents=fee_cents,
                currency=instrument.currency,
                fx_rate_e8=fx_e8,
                cash_delta_cents=cash_delta,
                external_id=external_id,
                note=note,
                created_at=utc_now_iso(),
            )
            lot = Lot.create(
                account=acc,
                instrument=instrument,
                open_txn=txn,
                acquired_date=trade,
                original_quantity_micros=quantity_micros,
                remaining_quantity_micros=quantity_micros,
                cost_per_share_cents=divide_cents(gross_instrument, quantity_micros),
                cost_currency=instrument.currency,
                original_cost_basis_cents=gross_instrument,
                remaining_cost_basis_cents=gross_instrument,
                original_cost_basis_account_cents=cost_basis_account,
                remaining_cost_basis_account_cents=cost_basis_account,
                fx_rate_e8=fx_e8,
                fee_cents_account=fee_cents,
                source="buy",
                is_estimated=False,
            )
        return txn, lot

    def _open_lots(self, account: Account, instrument: Instrument) -> list[Lot]:
        return list(
            Lot.select()
            .where(
                (Lot.account == account)
                & (Lot.instrument == instrument)
                & (Lot.remaining_quantity_micros > 0)
            )
            .order_by(Lot.acquired_date, Lot.id)
        )

    def _plan_consumption(
        self, lots: list[Lot], quantity_micros: int, method: str
    ) -> list[tuple[Lot, int]]:
        total = sum(lot.remaining_quantity_micros for lot in lots)
        if total < quantity_micros:
            raise ValueError(
                f"Insufficient shares: requested {from_micros(quantity_micros)}, held {from_micros(total)}."
            )
        method = (method or "fifo").lower()
        if method == "average":
            plan: list[tuple[Lot, int]] = []
            left = quantity_micros
            for index, lot in enumerate(lots):
                if index == len(lots) - 1:
                    qty = left
                else:
                    qty = min(lot.remaining_quantity_micros, prorate_cents(quantity_micros, lot.remaining_quantity_micros, total))
                qty = max(0, min(qty, lot.remaining_quantity_micros, left))
                if qty:
                    plan.append((lot, qty))
                    left -= qty
            if left:
                # Rounding leftovers go to the largest remaining lot.
                for lot in sorted(lots, key=lambda item: item.remaining_quantity_micros, reverse=True):
                    already = next((q for planned, q in plan if planned.id == lot.id), 0)
                    room = lot.remaining_quantity_micros - already
                    add = min(room, left)
                    if add:
                        for i, (planned, q) in enumerate(plan):
                            if planned.id == lot.id:
                                plan[i] = (planned, q + add)
                                break
                        else:
                            plan.append((lot, add))
                        left -= add
                    if not left:
                        break
            return plan

        ordered = list(lots)
        if method == "lifo":
            ordered.reverse()
        plan = []
        left = quantity_micros
        for lot in ordered:
            if left <= 0:
                break
            qty = min(lot.remaining_quantity_micros, left)
            if qty:
                plan.append((lot, qty))
                left -= qty
        return plan

    def _consume_lots(
        self,
        account: Account,
        instrument: Instrument,
        sell_txn: Transaction,
        quantity_micros: int,
        proceeds_account_cents: int,
        proceeds_instrument_cents: int,
        method: str,
        realized_at: str,
        fx_e8: int,
    ) -> list[LotDisposal]:
        lots = self._open_lots(account, instrument)
        plan = self._plan_consumption(lots, quantity_micros, method)
        disposals: list[LotDisposal] = []
        left_proceeds_account = proceeds_account_cents
        left_proceeds_instrument = proceeds_instrument_cents
        left_quantity = quantity_micros

        for lot, qty in plan:
            is_last_proceeds = qty == left_quantity
            fully_consumed = qty == lot.remaining_quantity_micros
            if fully_consumed:
                cost_account = lot.remaining_cost_basis_account_cents
                cost_instrument = lot.remaining_cost_basis_cents
            else:
                cost_account = prorate_cents(
                    lot.remaining_cost_basis_account_cents, qty, lot.remaining_quantity_micros
                )
                cost_instrument = prorate_cents(
                    lot.remaining_cost_basis_cents, qty, lot.remaining_quantity_micros
                )
            if is_last_proceeds:
                proceeds_account = left_proceeds_account
                proceeds_instrument = left_proceeds_instrument
            else:
                proceeds_account = prorate_cents(
                    proceeds_account_cents, qty, quantity_micros
                )
                proceeds_instrument = prorate_cents(
                    proceeds_instrument_cents, qty, quantity_micros
                )

            lot.remaining_quantity_micros -= qty
            lot.remaining_cost_basis_account_cents -= cost_account
            lot.remaining_cost_basis_cents -= cost_instrument
            if lot.remaining_quantity_micros <= 0:
                lot.remaining_quantity_micros = 0
                lot.remaining_cost_basis_account_cents = 0
                lot.remaining_cost_basis_cents = 0
                lot.closed_at = realized_at
            lot.save()

            disposal = LotDisposal.create(
                lot=lot,
                sell_txn=sell_txn,
                account=account,
                instrument=instrument,
                quantity_micros=qty,
                proceeds_cents=proceeds_account,
                cost_basis_cents=cost_account,
                realized_pnl_cents=proceeds_account - cost_account,
                proceeds_instrument_cents=proceeds_instrument,
                cost_basis_instrument_cents=cost_instrument,
                realized_pnl_instrument_cents=proceeds_instrument - cost_instrument,
                currency=instrument.currency,
                fx_rate_e8=fx_e8,
                realized_at=realized_at,
            )
            disposals.append(disposal)
            left_proceeds_account -= proceeds_account
            left_proceeds_instrument -= proceeds_instrument
            left_quantity -= qty

        return disposals

    def _sell_summary(self, txn: Transaction) -> dict:
        disposals = list(LotDisposal.select().where(LotDisposal.sell_txn == txn))
        proceeds = sum((d.proceeds_cents for d in disposals), 0)
        cost = sum((d.cost_basis_cents for d in disposals), 0)
        return {
            "txn": txn,
            "proceeds": from_cents(proceeds),
            "proceeds_instrument": from_cents(
                sum((d.proceeds_instrument_cents for d in disposals), 0)
            ),
            "cost_basis": from_cents(cost),
            "realized_pnl": from_cents(proceeds - cost),
            "currency": txn.currency,
            "fx_rate": from_e8(txn.fx_rate_e8),
            "disposals": disposals,
        }

    def record_sell(
        self,
        account: Account | str,
        symbol: str,
        quantity: float | Decimal,
        price: float | Decimal,
        currency: str | None = None,
        trade_date: Any = None,
        fee: float | Decimal = 0,
        fx_rate: float | None = None,
        method: str = "fifo",
        external_id: str | None = None,
        note: str | None = None,
    ) -> dict:
        acc = self._account(account)
        if external_id:
            existing = Transaction.get_or_none(
                (Transaction.account == acc) & (Transaction.external_id == external_id)
            )
            if existing:
                return self._sell_summary(existing)

        instrument = (
            Instrument.select()
            .where(Instrument.symbol == normalise_symbol(symbol))
            .order_by(Instrument.id)
            .first()
        )
        if instrument is None:
            raise ValueError(f"Position {normalise_symbol(symbol)} not found in {acc.name} account.")
        if currency and currency.upper() != instrument.currency:
            instrument.currency = currency.upper()
            instrument.save()

        quantity_micros = to_micros(quantity)
        if quantity_micros <= 0:
            raise ValueError("Sell quantity must be positive.")
        lots = self._open_lots(acc, instrument)
        held = sum(lot.remaining_quantity_micros for lot in lots)
        if held < quantity_micros:
            raise ValueError(
                f"Insufficient shares of {instrument.symbol} in {acc.name} account."
            )

        price_cents = to_cents(price)
        fee_cents = to_cents(fee)
        fx_e8 = self._resolve_fx(acc, instrument.currency, fx_rate)
        proceeds_instrument = quantity_price_to_cents(quantity_micros, price_cents)
        proceeds_account = convert_cents(proceeds_instrument, fx_e8) - fee_cents
        trade = to_iso_date(trade_date)

        with db.atomic():
            txn = Transaction.create(
                account=acc,
                instrument=instrument,
                type="sell",
                trade_date=trade,
                quantity_micros=quantity_micros,
                price_cents=price_cents,
                gross_cents=proceeds_instrument,
                fee_cents=fee_cents,
                currency=instrument.currency,
                fx_rate_e8=fx_e8,
                cash_delta_cents=proceeds_account,
                external_id=external_id,
                note=note,
                created_at=utc_now_iso(),
            )
            self._consume_lots(
                acc,
                instrument,
                txn,
                quantity_micros,
                proceeds_account,
                proceeds_instrument,
                method,
                trade,
                fx_e8,
            )
        return self._sell_summary(txn)

    def record_write_off(
        self,
        account: Account | str,
        symbol: str,
        quantity: float | Decimal | None = None,
        trade_date: Any = None,
        note: str | None = None,
    ) -> dict:
        """Remove shares without proceeds (correction / write-off)."""
        acc = self._account(account)
        instrument = (
            Instrument.select()
            .where(Instrument.symbol == normalise_symbol(symbol))
            .order_by(Instrument.id)
            .first()
        )
        if instrument is None:
            raise ValueError(f"Position {normalise_symbol(symbol)} not found in {acc.name} account.")
        lots = self._open_lots(acc, instrument)
        held = sum(lot.remaining_quantity_micros for lot in lots)
        quantity_micros = held if quantity is None else to_micros(quantity)
        if quantity_micros > held:
            quantity_micros = held
        if quantity_micros <= 0:
            raise ValueError(f"Position {instrument.symbol} not found in {acc.name} account.")
        trade = to_iso_date(trade_date)
        with db.atomic():
            txn = Transaction.create(
                account=acc,
                instrument=instrument,
                type="adjustment",
                trade_date=trade,
                quantity_micros=quantity_micros,
                price_cents=0,
                gross_cents=0,
                fee_cents=0,
                currency=instrument.currency,
                fx_rate_e8=ONE_E8,
                cash_delta_cents=0,
                note=note or "Position write-off",
                created_at=utc_now_iso(),
            )
            self._consume_lots(
                acc,
                instrument,
                txn,
                quantity_micros,
                0,
                0,
                "fifo",
                trade,
                ONE_E8,
            )
        return self._sell_summary(txn)

    # ------------------------------------------------------------------
    # Dividends / corporate actions
    # ------------------------------------------------------------------
    def record_dividend(
        self,
        account: Account | str,
        symbol: str,
        shares: float | Decimal,
        amount_per_share: float | Decimal,
        currency: str | None = None,
        pay_date: Any = None,
        withholding: float | Decimal = 0,
        ex_date: Any = None,
        fx_rate: float | None = None,
        external_id: str | None = None,
        note: str | None = None,
    ) -> tuple[Transaction, Dividend]:
        acc = self._account(account) if not isinstance(account, str) else self.ensure_account(account)
        if external_id:
            existing = Transaction.get_or_none(
                (Transaction.account == acc) & (Transaction.external_id == external_id)
            )
            if existing:
                dividend = Dividend.get_or_none(Dividend.txn == existing)
                if dividend:
                    return existing, dividend

        instrument = self.get_or_create_instrument(symbol, currency=currency)
        shares_micros = to_micros(shares)
        per_share_cents = to_cents(amount_per_share)
        withholding_cents = to_cents(withholding)
        fx_e8 = self._resolve_fx(acc, instrument.currency, fx_rate)
        gross_instrument = quantity_price_to_cents(shares_micros, per_share_cents)
        gross_account = convert_cents(gross_instrument, fx_e8)
        net_account = gross_account - withholding_cents
        pay = to_iso_date(pay_date)

        with db.atomic():
            txn = Transaction.create(
                account=acc,
                instrument=instrument,
                type="dividend",
                trade_date=pay,
                quantity_micros=0,
                price_cents=0,
                gross_cents=gross_instrument,
                fee_cents=0,
                currency=instrument.currency,
                fx_rate_e8=fx_e8,
                cash_delta_cents=net_account,
                external_id=external_id,
                note=note,
                created_at=utc_now_iso(),
            )
            dividend = Dividend.create(
                account=acc,
                instrument=instrument,
                txn=txn,
                ex_date=to_iso_date(ex_date) if ex_date else None,
                pay_date=pay,
                shares_micros=shares_micros,
                amount_per_share_cents=per_share_cents,
                gross_cents=gross_instrument,
                withholding_cents=withholding_cents,
                net_cents=net_account,
                currency=instrument.currency,
                fx_rate_e8=fx_e8,
                created_at=utc_now_iso(),
            )
        return txn, dividend

    def record_split(
        self,
        instrument: Instrument | str,
        ratio: float | Decimal,
        effective_date: Any = None,
        note: str | None = None,
    ) -> CorporateAction:
        if isinstance(instrument, str):
            instrument = self.get_or_create_instrument(instrument)
        ratio_e8 = to_e8(ratio)
        if ratio_e8 <= 0:
            raise ValueError("Split ratio must be positive.")
        effective = to_iso_date(effective_date)
        with db.atomic():
            action, created = CorporateAction.get_or_create(
                instrument=instrument,
                type="split",
                effective_date=effective,
                defaults={"ratio_e8": ratio_e8, "note": note},
            )
            if not created:
                return action
            account_deltas: dict[int, int] = {}
            for lot in Lot.select().where(
                (Lot.instrument == instrument) & (Lot.remaining_quantity_micros > 0)
            ):
                before = lot.remaining_quantity_micros
                lot.original_quantity_micros = prorate_cents(
                    lot.original_quantity_micros, ratio_e8, ONE_E8
                )
                lot.remaining_quantity_micros = prorate_cents(
                    lot.remaining_quantity_micros, ratio_e8, ONE_E8
                )
                lot.cost_per_share_cents = divide_cents(
                    lot.remaining_cost_basis_cents, lot.remaining_quantity_micros
                )
                lot.save()
                account_deltas[lot.account_id] = account_deltas.get(lot.account_id, 0) + (
                    lot.remaining_quantity_micros - before
                )
            for account_id, delta in account_deltas.items():
                if delta == 0:
                    continue
                account = Account.get_by_id(account_id)
                Transaction.create(
                    account=account,
                    instrument=instrument,
                    type="split",
                    trade_date=effective,
                    quantity_micros=delta,
                    price_cents=0,
                    gross_cents=0,
                    fee_cents=0,
                    currency=instrument.currency,
                    fx_rate_e8=ONE_E8,
                    cash_delta_cents=0,
                    external_id=f"split:{instrument.id}:{effective}:{account_id}",
                    note=note or f"{instrument.symbol} split ratio {from_e8(ratio_e8)}",
                    created_at=utc_now_iso(),
                )
            action.processed_at = utc_now_iso()
            action.save()
        return action

    def update_lot(
        self,
        lot_id: int,
        *,
        acquired_date: Any = None,
        cost_per_share: float | Decimal | None = None,
        total_cost: float | Decimal | None = None,
        fx_rate: float | Decimal | None = None,
        mark_verified: bool = True,
        note: str | None = None,
    ) -> Lot:
        """Correct a lot's acquisition date and/or cost basis.

        Typically used to replace a legacy aggregate lot (``is_estimated``)
        with real broker data.  The lot quantity is never changed.  A
        ``lot_adjustment`` transaction is appended as an audit record, and any
        existing disposals are re-priced against the corrected cost basis.
        """
        try:
            lot = Lot.get_by_id(lot_id)
        except Lot.DoesNotExist:
            raise ValueError(f"Lot {lot_id} not found.") from None

        if cost_per_share is not None and total_cost is not None:
            raise ValueError("Provide either cost_per_share or total_cost, not both.")
        if lot.original_quantity_micros <= 0:
            raise ValueError(f"Lot {lot.id} has no original quantity to re-price.")

        changes: list[str] = []

        new_date = lot.acquired_date
        if acquired_date is not None:
            new_date = to_iso_date(acquired_date)
            if new_date != lot.acquired_date:
                changes.append(f"date {lot.acquired_date} -> {new_date}")

        new_fx_e8 = lot.fx_rate_e8
        if fx_rate is not None:
            new_fx_e8 = to_e8(fx_rate)
            if new_fx_e8 <= 0:
                raise ValueError("FX rate must be positive.")
            if new_fx_e8 != lot.fx_rate_e8:
                changes.append(
                    f"fx {from_e8(lot.fx_rate_e8)} -> {from_e8(new_fx_e8)}"
                )

        new_total_cost = lot.original_cost_basis_cents
        if cost_per_share is not None:
            price_cents = to_cents(cost_per_share)
            if price_cents < 0:
                raise ValueError("Cost per share cannot be negative.")
            new_total_cost = quantity_price_to_cents(
                lot.original_quantity_micros, price_cents
            )
        elif total_cost is not None:
            new_total_cost = to_cents(total_cost)
            if new_total_cost < 0:
                raise ValueError("Total cost cannot be negative.")
        if new_total_cost != lot.original_cost_basis_cents:
            changes.append(
                f"cost basis {from_cents(lot.original_cost_basis_cents)} -> "
                f"{from_cents(new_total_cost)} {lot.cost_currency}"
            )

        disposals = list(
            LotDisposal.select()
            .where(LotDisposal.lot == lot)
            .order_by(LotDisposal.realized_at, LotDisposal.id)
        )
        if acquired_date is not None:
            for disposal in disposals:
                if new_date > disposal.realized_at:
                    raise ValueError(
                        f"Acquired date {new_date} is after disposal on "
                        f"{disposal.realized_at}."
                    )

        if mark_verified and lot.is_estimated:
            changes.append("estimate flag cleared")

        if not changes:
            raise ValueError("No changes requested.")

        total_quantity = lot.original_quantity_micros
        with db.atomic():
            # Allocate the corrected cost basis across disposals using
            # cumulative proration, which keeps the rounding exact.
            allocated = 0
            disposed_quantity = 0
            for disposal in disposals:
                disposed_quantity += disposal.quantity_micros
                cumulative = prorate_cents(
                    new_total_cost, disposed_quantity, total_quantity
                )
                cost_instrument = cumulative - allocated
                allocated = cumulative
                cost_account = convert_cents(cost_instrument, new_fx_e8)
                disposal.cost_basis_instrument_cents = cost_instrument
                disposal.cost_basis_cents = cost_account
                disposal.realized_pnl_instrument_cents = (
                    disposal.proceeds_instrument_cents - cost_instrument
                )
                disposal.realized_pnl_cents = disposal.proceeds_cents - cost_account
                disposal.save()

            remaining_cost_instrument = max(0, new_total_cost - allocated)
            remaining_cost_account = convert_cents(
                remaining_cost_instrument, new_fx_e8
            )

            lot.acquired_date = new_date
            lot.cost_per_share_cents = divide_cents(new_total_cost, total_quantity)
            lot.original_cost_basis_cents = new_total_cost
            lot.remaining_cost_basis_cents = remaining_cost_instrument
            lot.original_cost_basis_account_cents = convert_cents(
                new_total_cost, new_fx_e8
            )
            lot.remaining_cost_basis_account_cents = remaining_cost_account
            lot.fx_rate_e8 = new_fx_e8
            if mark_verified:
                lot.is_estimated = False
            lot.save()

            adjustment_note = note or "Lot correction: " + "; ".join(changes)
            Transaction.create(
                account=lot.account,
                instrument=lot.instrument,
                type="lot_adjustment",
                trade_date=date.today().isoformat(),
                quantity_micros=0,
                price_cents=0,
                gross_cents=0,
                fee_cents=0,
                currency=lot.cost_currency,
                fx_rate_e8=new_fx_e8,
                cash_delta_cents=0,
                external_id=f"lot-adjust:{lot.id}:{uuid.uuid4().hex[:12]}",
                note=adjustment_note,
                created_at=utc_now_iso(),
            )
        return lot

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def get_cash(self, account: Account | str) -> Decimal:
        acc = self._account(account)
        row = db.execute_sql(
            "SELECT COALESCE(SUM(cash_delta_cents), 0) FROM txn WHERE account_id = ?",
            (acc.id,),
        ).fetchone()
        return from_cents(int(row[0] if row else 0))

    def get_positions(
        self,
        account: Account | str | None = None,
        as_of: Any = None,
        *,
        include_paper: bool = False,
    ) -> list[Position]:
        """Return positions, excluding paper accounts unless asked.

        Passing an explicit ``account`` always returns that account (even a
        paper one).  With ``account=None``, paper/shadow accounts are omitted
        by default so real-portfolio callers cannot accidentally include them.
        """
        params: list[Any] = []
        if as_of is None:
            sql = (
                "SELECT p.account_id, a.name, p.instrument_id, i.symbol, i.currency,"
                " p.shares_micros, p.cost_basis_account_cents, p.avg_cost_account_cents,"
                " p.open_lot_count"
                " FROM v_position p"
                " JOIN account a ON a.id = p.account_id"
                " JOIN instrument i ON i.id = p.instrument_id"
            )
            if account is not None:
                sql += " WHERE a.name = ?"
                params.append(self._account(account).name)
            elif not include_paper:
                sql += " WHERE a.kind NOT IN (?, ?)"
                params.extend(PAPER_KINDS)
            sql += " ORDER BY a.name, i.symbol"
        else:
            cutoff = to_iso_date(as_of)
            sql = (
                "SELECT l.account_id, a.name, l.instrument_id, i.symbol, i.currency,"
                " SUM(l.original_quantity_micros - COALESCE(d.qty, 0)) AS shares_micros,"
                " SUM(l.original_cost_basis_account_cents - COALESCE(d.cost, 0))"
                "   AS cost_basis_account_cents,"
                " CASE WHEN SUM(l.original_quantity_micros - COALESCE(d.qty, 0)) > 0"
                "   THEN CAST(SUM(l.original_cost_basis_account_cents - COALESCE(d.cost, 0))"
                "     * 1000000 / SUM(l.original_quantity_micros - COALESCE(d.qty, 0)) AS INTEGER)"
                "   ELSE 0 END AS avg_cost_account_cents,"
                " COUNT(*) AS open_lot_count"
                " FROM lot l"
                " JOIN account a ON a.id = l.account_id"
                " JOIN instrument i ON i.id = l.instrument_id"
                " LEFT JOIN ("
                "   SELECT lot_id, SUM(quantity_micros) qty, SUM(cost_basis_cents) cost"
                "   FROM lot_disposal WHERE realized_at <= ? GROUP BY lot_id"
                " ) d ON d.lot_id = l.id"
                " WHERE l.acquired_date <= ?"
            )
            params.extend([cutoff, cutoff])
            if account is not None:
                sql += " AND a.name = ?"
                params.append(self._account(account).name)
            elif not include_paper:
                sql += " AND a.kind NOT IN (?, ?)"
                params.extend(PAPER_KINDS)
            sql += (
                " GROUP BY l.account_id, l.instrument_id"
                " HAVING SUM(l.original_quantity_micros - COALESCE(d.qty, 0)) > 0"
                " ORDER BY a.name, i.symbol"
            )
        rows = db.execute_sql(sql, tuple(params)).fetchall()
        return [
            Position(
                account_id=row[0],
                account=row[1],
                instrument_id=row[2],
                symbol=row[3],
                currency=row[4],
                shares_micros=int(row[5]),
                cost_basis_account_cents=int(row[6]),
                avg_cost_account_cents=int(row[7]),
                lot_count=int(row[8]),
            )
            for row in rows
        ]

    def get_lot(self, lot_id: int) -> Lot | None:
        return Lot.get_or_none(Lot.id == lot_id)

    def get_lots(
        self,
        account: Account | str | None = None,
        symbol: str | None = None,
        open_only: bool = True,
        *,
        include_paper: bool = False,
    ) -> list[Lot]:
        query = Lot.select().join(Account).switch(Lot).join(Instrument)
        if open_only:
            query = query.where(Lot.remaining_quantity_micros > 0)
        if account is not None:
            query = query.where(Account.name == self._account(account).name)
        elif not include_paper:
            query = query.where(Account.kind.not_in(list(PAPER_KINDS)))
        if symbol:
            query = query.where(Instrument.symbol == normalise_symbol(symbol))
        return list(query.order_by(Lot.acquired_date, Lot.id))

    def get_transactions(
        self,
        account: Account | str | None = None,
        start: Any = None,
        end: Any = None,
        symbol: str | None = None,
        *,
        include_paper: bool = False,
    ) -> list[Transaction]:
        query = Transaction.select().join(Account).switch(Transaction).left_outer_join(Instrument)
        if account is not None:
            query = query.where(Account.name == self._account(account).name)
        elif not include_paper:
            query = query.where(Account.kind.not_in(list(PAPER_KINDS)))
        if start:
            query = query.where(Transaction.trade_date >= to_iso_date(start))
        if end:
            query = query.where(Transaction.trade_date <= to_iso_date(end))
        if symbol:
            query = query.where(Instrument.symbol == normalise_symbol(symbol))
        return list(query.order_by(Transaction.trade_date, Transaction.id))

    def get_realized_pnl(
        self,
        account: Account | str | None = None,
        start: Any = None,
        end: Any = None,
        symbol: str | None = None,
        *,
        include_paper: bool = False,
    ) -> list[LotDisposal]:
        query = LotDisposal.select().join(Account).switch(LotDisposal).join(Instrument)
        if account is not None:
            query = query.where(Account.name == self._account(account).name)
        elif not include_paper:
            query = query.where(Account.kind.not_in(list(PAPER_KINDS)))
        if start:
            query = query.where(LotDisposal.realized_at >= to_iso_date(start))
        if end:
            query = query.where(LotDisposal.realized_at <= to_iso_date(end))
        if symbol:
            query = query.where(Instrument.symbol == normalise_symbol(symbol))
        return list(query.order_by(LotDisposal.realized_at, LotDisposal.id))

    def get_dividends(
        self,
        account: Account | str | None = None,
        start: Any = None,
        end: Any = None,
        *,
        include_paper: bool = False,
    ) -> list[Dividend]:
        query = Dividend.select().join(Account).switch(Dividend).join(Instrument)
        if account is not None:
            query = query.where(Account.name == self._account(account).name)
        elif not include_paper:
            query = query.where(Account.kind.not_in(list(PAPER_KINDS)))
        if start:
            query = query.where(Dividend.pay_date >= to_iso_date(start))
        if end:
            query = query.where(Dividend.pay_date <= to_iso_date(end))
        return list(query.order_by(Dividend.pay_date, Dividend.id))

    def get_cost_basis(self, account: Account | str, symbol: str) -> Decimal:
        row = db.execute_sql(
            "SELECT COALESCE(SUM(l.remaining_cost_basis_account_cents), 0)"
            " FROM lot l JOIN account a ON a.id = l.account_id"
            " JOIN instrument i ON i.id = l.instrument_id"
            " WHERE a.name = ? AND i.symbol = ? AND l.remaining_quantity_micros > 0",
            (self._account(account).name, normalise_symbol(symbol)),
        ).fetchone()
        return from_cents(int(row[0] if row else 0))

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------
    def reconcile(self, account: Account | str | None = None) -> list[dict]:
        problems: list[dict] = []

        for lot in Lot.select().where(
            (Lot.remaining_quantity_micros < 0)
            | (Lot.remaining_quantity_micros > Lot.original_quantity_micros)
        ):
            problems.append(
                {
                    "type": "invalid_lot",
                    "lot_id": lot.id,
                    "message": "remaining quantity outside [0, original]",
                }
            )

        account_filter = ""
        params: list[Any] = []
        if account is not None:
            account_filter = " AND a.name = ?"
            params.append(self._account(account).name)

        rows = db.execute_sql(
            "SELECT a.name, i.symbol,"
            " COALESCE(SUM(CASE"
            "   WHEN t.type = 'buy' THEN t.quantity_micros"
            "   WHEN t.type IN ('sell', 'adjustment') THEN -t.quantity_micros"
            "   WHEN t.type = 'split' THEN t.quantity_micros"
            "   ELSE 0 END), 0) AS net_txn_qty"
            " FROM txn t"
            " JOIN account a ON a.id = t.account_id"
            " JOIN instrument i ON i.id = t.instrument_id"
            " WHERE t.instrument_id IS NOT NULL" + account_filter +
            " GROUP BY a.name, i.symbol",
            tuple(params),
        ).fetchall()
        lot_rows = db.execute_sql(
            "SELECT a.name, i.symbol, COALESCE(SUM(l.remaining_quantity_micros), 0)"
            " FROM lot l JOIN account a ON a.id = l.account_id"
            " JOIN instrument i ON i.id = l.instrument_id"
            " WHERE l.remaining_quantity_micros > 0" + account_filter +
            " GROUP BY a.name, i.symbol",
            tuple(params),
        ).fetchall()
        lots_by_position = {(row[0], row[1]): int(row[2]) for row in lot_rows}
        positions = {(row[0], row[1]) for row in rows} | set(lots_by_position)
        for acc_name, symbol in sorted(positions):
            txn_qty = next(
                (int(row[2]) for row in rows if row[0] == acc_name and row[1] == symbol), 0
            )
            lot_qty = lots_by_position.get((acc_name, symbol), 0)
            if txn_qty != lot_qty:
                problems.append(
                    {
                        "type": "quantity_mismatch",
                        "account": acc_name,
                        "symbol": symbol,
                        "message": f"transactions={txn_qty} lots={lot_qty}",
                    }
                )

        # Cash view must equal the raw ledger sum.
        for acc in Account.select():
            if account is not None and acc.name != self._account(account).name:
                continue
            raw = db.execute_sql(
                "SELECT COALESCE(SUM(cash_delta_cents), 0) FROM txn WHERE account_id = ?",
                (acc.id,),
            ).fetchone()[0]
            view = db.execute_sql(
                "SELECT cash_cents FROM v_account_cash WHERE account_id = ?", (acc.id,)
            ).fetchone()
            if view is None or int(view[0]) != int(raw):
                problems.append(
                    {
                        "type": "cash_mismatch",
                        "account": acc.name,
                        "message": f"ledger={raw} view={view[0] if view else None}",
                    }
                )
        return problems
