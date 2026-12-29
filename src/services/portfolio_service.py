from __future__ import annotations

from datetime import date
from typing import Any

from src import data_client
from src.repositories.sqlite_repo import SqlitePortfolioRepo, SqliteMarketRepo


class PortfolioService:
    def __init__(
        self,
        portfolio_repo: SqlitePortfolioRepo | None = None,
        market_repo: SqliteMarketRepo | None = None,
    ):
        self.portfolio_repo = portfolio_repo or SqlitePortfolioRepo()
        self.market_repo = market_repo or SqliteMarketRepo()

    def snapshot(self) -> dict[str, Any]:
        from src import portfolio

        return portfolio.snapshot()

    def get_accounts(self, include_paper: bool = False) -> list[dict[str, Any]]:
        return self.portfolio_repo.get_accounts(include_paper=include_paper)

    def get_holdings(
        self, account: str | None = None, *, include_paper: bool = False
    ) -> list[dict[str, Any]]:
        return self.portfolio_repo.get_holdings(account, include_paper=include_paper)

    def get_transactions(
        self,
        account: str | None = None,
        start: str | None = None,
        end: str | None = None,
        symbol: str | None = None,
        *,
        include_paper: bool = False,
    ) -> list[dict[str, Any]]:
        return self.portfolio_repo.get_transactions(
            account,
            start=start,
            end=end,
            symbol=symbol,
            include_paper=include_paper,
        )

    def get_lots(
        self,
        account: str | None = None,
        symbol: str | None = None,
        open_only: bool = True,
        *,
        include_paper: bool = False,
    ) -> list[dict[str, Any]]:
        return self.portfolio_repo.get_lots(
            account,
            symbol=symbol,
            open_only=open_only,
            include_paper=include_paper,
        )

    def get_realized_pnl(
        self,
        account: str | None = None,
        start: str | None = None,
        end: str | None = None,
        symbol: str | None = None,
        *,
        include_paper: bool = False,
    ) -> list[dict[str, Any]]:
        return self.portfolio_repo.get_realized_pnl(
            account,
            start=start,
            end=end,
            symbol=symbol,
            include_paper=include_paper,
        )

    def get_dividends(
        self,
        account: str | None = None,
        start: str | None = None,
        end: str | None = None,
        *,
        include_paper: bool = False,
    ) -> list[dict[str, Any]]:
        return self.portfolio_repo.get_dividends(
            account, start=start, end=end, include_paper=include_paper
        )

    def get_cost_basis(self, account: str, symbol: str) -> float:
        return self.portfolio_repo.get_cost_basis(account, symbol)

    @staticmethod
    def _fetch_price_history(ticker: str, period: str):
        try:
            return data_client.get_price_history(ticker, period=period)
        except Exception:
            return None

    def _save_price_history(self, ticker: str, hist) -> int:
        if hist is None or hist.empty:
            return 0
        bars = []
        for idx, row in hist.iterrows():
            try:
                d = (
                    idx.date()
                    if hasattr(idx, "date")
                    else date.fromisoformat(str(idx)[:10])
                )
            except Exception:
                continue
            bars.append(
                {
                    "ticker": ticker,
                    "date": d,
                    "open": float(row.get("Open")) if row.get("Open") is not None else None,
                    "high": float(row.get("High")) if row.get("High") is not None else None,
                    "low": float(row.get("Low")) if row.get("Low") is not None else None,
                    "close": float(row.get("Close"))
                    if row.get("Close") is not None
                    else None,
                    "adj_close": float(row.get("Close"))
                    if row.get("Close") is not None
                    else None,
                    "volume": float(row.get("Volume"))
                    if row.get("Volume") is not None
                    else None,
                    "source": "yfinance",
                }
            )
        try:
            return self.market_repo.save_price_bars(bars)
        except Exception:
            return 0

    def ensure_price_bars(self, tickers: list[str], period: str = "1y") -> int:
        from src import ticker_map

        total = 0
        symbols = [
            str(t or "").strip().upper()
            for t in tickers
            if str(t or "").strip()
        ]
        for t in dict.fromkeys(symbols):
            hist = self._fetch_price_history(t, period)
            if hist is not None and not hist.empty:
                total += self._save_price_history(t, hist)
            if hist is not None and not hist.empty and len(hist) >= 31:
                continue
            # Canadian CDRs often only have a handful of local bars.  Persist
            # the US-listed equivalent under its own symbol so risk reports
            # and charts can use a full history as a fallback.
            try:
                candidates = ticker_map.us_candidate_tickers(t)
            except Exception:
                candidates = []
            for candidate in candidates:
                if not candidate or candidate == t:
                    continue
                candidate_hist = self._fetch_price_history(candidate, period)
                if candidate_hist is None or candidate_hist.empty:
                    continue
                total += self._save_price_history(candidate, candidate_hist)
                if len(candidate_hist) >= 31:
                    break
        return total
