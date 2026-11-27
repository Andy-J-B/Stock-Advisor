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


class SqlitePortfolioRepo:
    def get_accounts(self) -> list[dict[str, Any]]:
        init_db()
        ledger = Ledger()
        return [
            {
                "name": a.name,
                "cash": float(ledger.get_cash(a)),
                "initial_cash": a.initial_cash_cents / 100.0,
                "currency": a.currency,
            }
            for a in Account.select().order_by(Account.name)
        ]

    def get_holdings(self, account: str | None = None) -> list[dict[str, Any]]:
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
            for position in ledger.get_positions(account)
        ]

    def get_cash(self, account: str) -> float:
        init_db()
        try:
            a = Account.get(Account.name == account.upper())
        except Account.DoesNotExist:
            return 0.0
        return float(Ledger().get_cash(a))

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
