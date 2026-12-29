from __future__ import annotations

from datetime import date, datetime
from typing import Any

from src.database import (
    init_db,
    Account,
    Instrument,
    PriceBar,
)
from src.instruments import normalise_symbol
from src.ledger import Ledger
from src.paper import PAPER_KINDS
from src.money import from_cents, from_e8, from_micros


def _num(value):
    return float(value) if value is not None else None


class SqlitePortfolioRepo:
    def get_accounts(self, include_paper: bool = False) -> list[dict[str, Any]]:
        """List accounts (real accounts only unless ``include_paper=True``)."""
        init_db()
        ledger = Ledger()
        query = Account.select().order_by(Account.name)
        if not include_paper:
            query = query.where(Account.kind.not_in(list(PAPER_KINDS)))
        return [
            {
                "name": a.name,
                "cash": float(ledger.get_cash(a)),
                "initial_cash": a.initial_cash_cents / 100.0,
                "currency": a.currency,
            }
            for a in query
        ]

    def get_holdings(
        self, account: str | None = None, *, include_paper: bool = False
    ) -> list[dict[str, Any]]:
        init_db()
        ledger = Ledger()
        return [
            {
                "account": position.account,
                "ticker": position.symbol,
                "shares": float(position.shares),
                "avg_price": float(position.avg_cost),
                "currency": position.currency,
                "cost_basis": float(position.cost_basis),
            }
            for position in ledger.get_positions(account, include_paper=include_paper)
        ]

    def get_cash(self, account: str) -> float:
        init_db()
        try:
            a = Account.get(Account.name == account.upper())
        except Account.DoesNotExist:
            return 0.0
        return float(Ledger().get_cash(a))

    def get_transactions(
        self,
        account: str | None = None,
        start: str | None = None,
        end: str | None = None,
        symbol: str | None = None,
        *,
        include_paper: bool = False,
    ) -> list[dict[str, Any]]:
        init_db()
        return [
            {
                "date": txn.trade_date,
                "account": txn.account.name,
                "type": txn.type,
                "ticker": txn.instrument.symbol if txn.instrument else None,
                "quantity": _num(from_micros(txn.quantity_micros)),
                "price": _num(from_cents(txn.price_cents)),
                "fee": _num(from_cents(txn.fee_cents)),
                "gross": _num(from_cents(txn.gross_cents)),
                "currency": txn.currency,
                "fx_rate": _num(from_e8(txn.fx_rate_e8)),
                "cash_delta": _num(from_cents(txn.cash_delta_cents)),
                "external_id": txn.external_id,
                "note": txn.note,
            }
            for txn in Ledger().get_transactions(
                account,
                start=start,
                end=end,
                symbol=symbol,
                include_paper=include_paper,
            )
        ]

    def get_lots(
        self,
        account: str | None = None,
        symbol: str | None = None,
        open_only: bool = True,
        *,
        include_paper: bool = False,
    ) -> list[dict[str, Any]]:
        init_db()
        return [
            {
                "account": lot.account.name,
                "ticker": lot.instrument.symbol,
                "acquired_date": lot.acquired_date,
                "original_quantity": _num(from_micros(lot.original_quantity_micros)),
                "remaining_quantity": _num(from_micros(lot.remaining_quantity_micros)),
                "cost_per_share": _num(from_cents(lot.cost_per_share_cents)),
                "cost_currency": lot.cost_currency,
                "original_cost_basis": _num(from_cents(lot.original_cost_basis_cents)),
                "remaining_cost_basis": _num(
                    from_cents(lot.remaining_cost_basis_account_cents)
                ),
                "fx_rate": _num(from_e8(lot.fx_rate_e8)),
                "source": lot.source,
                "is_estimated": bool(lot.is_estimated),
                "closed_at": lot.closed_at,
            }
            for lot in Ledger().get_lots(
                account,
                symbol=symbol,
                open_only=open_only,
                include_paper=include_paper,
            )
        ]

    def get_realized_pnl(
        self,
        account: str | None = None,
        start: str | None = None,
        end: str | None = None,
        symbol: str | None = None,
        *,
        include_paper: bool = False,
    ) -> list[dict[str, Any]]:
        init_db()
        return [
            {
                "account": disposal.account.name,
                "ticker": disposal.instrument.symbol,
                "quantity": _num(from_micros(disposal.quantity_micros)),
                "proceeds": _num(from_cents(disposal.proceeds_cents)),
                "cost_basis": _num(from_cents(disposal.cost_basis_cents)),
                "realized_pnl": _num(from_cents(disposal.realized_pnl_cents)),
                "currency": disposal.currency,
                "fx_rate": _num(from_e8(disposal.fx_rate_e8)),
                "realized_at": disposal.realized_at,
            }
            for disposal in Ledger().get_realized_pnl(
                account,
                start=start,
                end=end,
                symbol=symbol,
                include_paper=include_paper,
            )
        ]

    def get_dividends(
        self,
        account: str | None = None,
        start: str | None = None,
        end: str | None = None,
        *,
        include_paper: bool = False,
    ) -> list[dict[str, Any]]:
        init_db()
        return [
            {
                "account": dividend.account.name,
                "ticker": dividend.instrument.symbol,
                "pay_date": dividend.pay_date,
                "ex_date": dividend.ex_date,
                "shares": _num(from_micros(dividend.shares_micros)),
                "amount_per_share": _num(from_cents(dividend.amount_per_share_cents)),
                "gross": _num(from_cents(dividend.gross_cents)),
                "withholding": _num(from_cents(dividend.withholding_cents)),
                "net": _num(from_cents(dividend.net_cents)),
                "currency": dividend.currency,
                "fx_rate": _num(from_e8(dividend.fx_rate_e8)),
            }
            for dividend in Ledger().get_dividends(
                account, start=start, end=end, include_paper=include_paper
            )
        ]

    def get_cost_basis(self, account: str, symbol: str) -> float:
        init_db()
        return float(Ledger().get_cost_basis(account, symbol))

    def get_net_worth_history(self) -> dict[str, float]:
        from src import portfolio

        init_db()
        return portfolio.get_history()


class SqliteMarketRepo:
    def _instrument(self, ticker: str) -> Instrument:
        return Ledger().get_or_create_instrument(ticker)

    def get_price_bars(
        self, ticker: str, start: str | None = None, end: str | None = None
    ) -> list[dict[str, Any]]:
        init_db()
        instrument = self._instrument(ticker)
        q = PriceBar.select().where(PriceBar.instrument == instrument).order_by(PriceBar.date)
        if start:
            q = q.where(PriceBar.date >= start[:10])
        if end:
            q = q.where(PriceBar.date <= end[:10])
        return [
            {
                "ticker": instrument.symbol,
                "date": str(b.date),
                "open": b.open,
                "high": b.high,
                "low": b.low,
                "close": b.close,
                "adj_close": b.adj_close,
                "volume": b.volume,
                "source": b.source,
            }
            for b in q
        ]

    def save_price_bars(self, bars: list[dict[str, Any]]) -> int:
        init_db()
        ledger = Ledger()
        count = 0
        for b in bars:
            try:
                ticker = normalise_symbol(b.get("ticker") or "")
                d = b.get("date")
                if isinstance(d, str):
                    d = date.fromisoformat(d[:10])
                elif isinstance(d, datetime):
                    d = d.date()
                if not ticker or not d:
                    continue
                instrument = ledger.get_or_create_instrument(ticker)
                PriceBar.replace(
                    instrument=instrument,
                    date=d.isoformat(),
                    open=b.get("open"),
                    high=b.get("high"),
                    low=b.get("low"),
                    close=b.get("close"),
                    adj_close=b.get("adj_close") or b.get("close"),
                    volume=b.get("volume"),
                    source=b.get("source", "yfinance"),
                ).execute()
                count += 1
            except Exception:
                continue
        return count
