"""Live quote/stat helpers for the Streamlit dashboard.

This module is intentionally free of ``src.database`` / ``src.data_client``
imports: the dashboard is a read-only viewer over Postgres history tables and
must never touch the local SQLite ledger (importing ``data_client`` calls
``init_db()`` at import time).

Network failures degrade to empty dicts / zero prices so callers can fall back
to the last persisted snapshot.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor

import httpx
import yfinance as yf

log = logging.getLogger(__name__)

_FX_URLS = (
    "https://latest.currency-api.pages.dev/v1/currencies/usd.json",
    "https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@latest/v1/currencies/usd.json",
)
_CAD_SUFFIXES = (".TO", ".V", ".NE")
PNL_GREEN = "#16a34a"
PNL_RED = "#dc2626"


def pnl_color(value) -> str:
    """CSS style for a signed change: green when positive, red when negative."""
    number = _num(value)
    if number is None or number == 0:
        return ""
    color = PNL_GREEN if number > 0 else PNL_RED
    return f"color: {color}; font-weight: 600"


def _normalize_tickers(tickers) -> list[str]:
    seen: dict[str, None] = {}
    for raw in tickers or []:
        ticker = str(raw or "").strip().upper()
        if ticker and ticker not in seen:
            seen[ticker] = None
    return list(seen)


def _num(value) -> float | None:
    """Coerce a Yahoo value to float, returning None for missing/NaN/''."""
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def _pos(value, default: float = 0.0) -> float:
    result = _num(value)
    return result if result is not None and result > 0 else default


def fetch_fx_usd_cad(fallback: float = 1.35) -> float:
    """Fetch the live USD→CAD rate, returning *fallback* when offline."""
    for url in _FX_URLS:
        try:
            response = httpx.get(url, timeout=6)
            response.raise_for_status()
            rate = _pos(response.json()["usd"]["cad"])
            if rate > 0:
                return rate
        except Exception as exc:
            log.debug("FX fetch failed from %s: %s", url, exc)
    return float(fallback) if _pos(fallback) > 0 else 1.35


def _fetch_quote(ticker: str) -> dict:
    price = 0.0
    prev = 0.0
    currency = ""
    try:
        fast = yf.Ticker(ticker).fast_info
        price = _pos(fast.get("lastPrice"))
        prev = _pos(fast.get("previousClose")) or _pos(fast.get("regularMarketPreviousClose"))
        currency = str(fast.get("currency") or "").upper()
    except Exception as exc:
        log.debug("fast_info failed for %s: %s", ticker, exc)

    if price <= 0:
        try:
            info = yf.Ticker(ticker).info or {}
            price = _pos(info.get("currentPrice")) or _pos(info.get("regularMarketPrice"))
            prev = prev or _pos(info.get("previousClose"))
            currency = currency or str(info.get("currency") or "").upper()
        except Exception as exc:
            log.debug("info fallback failed for %s: %s", ticker, exc)

    if price <= 0:
        return {}

    day_change = (price - prev) if prev > 0 else 0.0
    day_pct = ((price / prev) - 1) * 100 if prev > 0 else 0.0
    return {
        "ticker": ticker,
        "price": round(price, 4),
        "previous_close": round(prev, 4),
        "day_change": round(day_change, 4),
        "day_pct": round(day_pct, 4),
        "currency": currency,
    }


def fetch_live_quotes(tickers) -> dict[str, dict]:
    """Fetch live price + previous close for *tickers* concurrently."""
    symbols = _normalize_tickers(tickers)
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=min(len(symbols), 8)) as pool:
        results = list(pool.map(_fetch_quote, symbols))
    return {symbol: quote for symbol, quote in zip(symbols, results) if quote}


def _fetch_stats(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception as exc:
        log.debug("info stats failed for %s: %s", ticker, exc)
        return {}
    if not info:
        return {}

    week_change = _num(info.get("52WeekChange"))
    market_cap = _num(info.get("marketCap"))
    result = {
        "name": info.get("shortName") or info.get("longName") or ticker,
        "sector": info.get("sector") or "",
        "industry": info.get("industry") or "",
        "country": info.get("country") or "",
        "quote_type": str(info.get("quoteType") or "").upper(),
        "currency": str(info.get("currency") or "").upper(),
        "market_cap": market_cap,
        "pe": _num(info.get("trailingPE")),
        "forward_pe": _num(info.get("forwardPE")),
        "dividend_yield": _num(info.get("dividendYield")),
        "high_52w": _num(info.get("fiftyTwoWeekHigh")),
        "low_52w": _num(info.get("fiftyTwoWeekLow")),
        "fifty_two_week_change_pct": week_change * 100 if week_change is not None else None,
        "volume": _num(info.get("volume")),
        "avg_volume": _num(info.get("averageVolume")),
        "beta": _num(info.get("beta")),
        "target_mean": _num(info.get("targetMeanPrice")),
    }
    substantive = (
        "sector",
        "industry",
        "market_cap",
        "pe",
        "forward_pe",
        "high_52w",
        "low_52w",
        "beta",
        "target_mean",
    )
    if not any(result[field] not in (None, "") for field in substantive) and result["name"] == ticker:
        return {}
    return result


def fetch_ticker_stats(tickers) -> dict[str, dict]:
    """Fetch company/fundamental statistics for *tickers* concurrently."""
    symbols = _normalize_tickers(tickers)
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=min(len(symbols), 6)) as pool:
        results = list(pool.map(_fetch_stats, symbols))
    return {symbol: stats for symbol, stats in zip(symbols, results) if stats}


def _currency_for(ticker: str, holding: dict, quote: dict) -> str:
    for candidate in (quote.get("currency"), holding.get("currency")):
        if candidate and str(candidate).strip():
            return str(candidate).strip().upper()
    # A bare US symbol held in a CAD account is still a USD instrument; the
    # ticker suffix is the reliable currency signal when metadata is missing.
    if ticker.endswith(_CAD_SUFFIXES):
        return "CAD"
    return "USD"


def reprice_portfolio(
    holdings: list[dict],
    quotes: dict[str, dict],
    fx_usd_cad: float,
    *,
    cash_cad: float = 0.0,
    initial_cad: float = 0.0,
) -> dict:
    """Re-price portfolio *holdings* with live *quotes* (all totals in CAD).

    Each holding dict needs ``ticker`` and ``shares``; optional keys:
    ``account``, ``avg_price``, ``currency``, ``cost_basis_cad`` and the
    snapshot fallbacks ``fallback_price`` / ``fallback_day_pct``. Holdings
    without a live quote fall back to the snapshot price, then to cost basis
    (matching ``portfolio.snapshot``) and are reported in ``missing``.
    """
    fx = _pos(fx_usd_cad, 1.0)
    quotes_upper = {str(k).upper(): v for k, v in (quotes or {}).items()}
    rows: list[dict] = []
    missing: list[str] = []

    for holding in holdings or []:
        ticker = str(holding.get("ticker") or "").strip().upper()
        if not ticker:
            continue
        shares = _pos(holding.get("shares"))
        avg_price = _pos(holding.get("avg_price"))
        quote = quotes_upper.get(ticker) or {}
        live = _pos(quote.get("price"))
        prev = _pos(quote.get("previous_close"))
        source = "live"

        if live <= 0:
            fallback_price = _pos(holding.get("fallback_price"))
            if fallback_price > 0:
                live = fallback_price
                source = "snapshot"
            else:
                live = avg_price
                source = "cost"

        fallback_pct = _num(holding.get("fallback_day_pct"))
        if prev <= 0 and live > 0 and fallback_pct is not None and fallback_pct > -100:
            prev = live / (1 + fallback_pct / 100.0)
            if source == "cost":
                prev = 0.0

        currency = _currency_for(ticker, holding, quote)
        multiplier = fx if currency == "USD" else 1.0

        cost_cad = _pos(holding.get("cost_basis_cad"))
        if cost_cad <= 0:
            cost_cad = shares * avg_price * multiplier

        value_cad = shares * live * multiplier
        return_cad = value_cad - cost_cad
        return_pct = (return_cad / cost_cad * 100) if cost_cad > 0 else 0.0

        if prev > 0 and live > 0:
            day_chg_cad = (live - prev) * shares * multiplier
            day_pct = (live / prev - 1) * 100
        else:
            day_chg_cad = 0.0
            day_pct = 0.0

        rows.append(
            {
                "ticker": ticker,
                "account": str(holding.get("account") or "CAD"),
                "currency": currency,
                "shares": shares,
                "avg_price": avg_price,
                "price": live,
                "previous_close": prev,
                "price_cad": live * multiplier,
                "day_pct": day_pct,
                "day_chg_cad": day_chg_cad,
                "cost_cad": cost_cad,
                "value_cad": value_cad,
                "return_pct": return_pct,
                "return_cad": return_cad,
                "price_source": source,
            }
        )
        if source != "live":
            missing.append(ticker)

    rows.sort(key=lambda row: row["value_cad"], reverse=True)
    invested = sum(row["value_cad"] for row in rows)
    cost = sum(row["cost_cad"] for row in rows)
    day_chg = sum(row["day_chg_cad"] for row in rows)
    cash = _pos(cash_cad)
    net_worth = invested + cash
    prior_invested = invested - day_chg
    day_pct = (day_chg / prior_invested * 100) if prior_invested > 0 else 0.0
    return_cad = invested - cost
    return_pct = (return_cad / cost * 100) if cost > 0 else 0.0
    initial = _pos(initial_cad)
    if initial > 0:
        all_time_cad = net_worth - initial
        all_time_pct = all_time_cad / initial * 100
    else:
        all_time_cad = 0.0
        all_time_pct = 0.0

    unique_missing = sorted(set(missing))
    return {
        "rows": rows,
        "net_worth": net_worth,
        "invested": invested,
        "cash": cash,
        "cost": cost,
        "day_chg": day_chg,
        "day_pct": day_pct,
        "return_cad": return_cad,
        "return_pct": return_pct,
        "initial_cad": initial,
        "all_time_cad": all_time_cad,
        "all_time_pct": all_time_pct,
        "fx_usd_cad": fx,
        "live_count": sum(1 for row in rows if row["price_source"] == "live"),
        "missing": unique_missing,
    }


def build_holdings_table(
    rows: list[dict], stats: dict[str, dict] | None = None
) -> list[dict]:
    """Flatten repriced holdings + ticker stats into display-ready table rows."""
    stats_upper = {str(k).upper(): v for k, v in (stats or {}).items()}
    table: list[dict] = []
    for row in rows or []:
        ticker = str(row.get("ticker") or "").upper()
        info = stats_upper.get(ticker) or {}
        price = _pos(row.get("price"))
        high = _num(info.get("high_52w"))
        low = _num(info.get("low_52w"))
        target = _num(info.get("target_mean"))
        from_high = ((price / high) - 1) * 100 if high and high > 0 and price > 0 else None
        upside = ((target / price) - 1) * 100 if target and target > 0 and price > 0 else None
        table.append(
            {
                "Ticker": ticker,
                "Company": info.get("name") or ticker,
                "Sector": info.get("sector") or "",
                "Account": row.get("account") or "",
                "Ccy": row.get("currency") or "",
                "Shares": _pos(row.get("shares")),
                "Avg Cost": _pos(row.get("avg_price")),
                "Live Price": price,
                "Day %": row.get("day_pct"),
                "Day P&L (CAD)": row.get("day_chg_cad"),
                "Market Value (CAD)": row.get("value_cad"),
                "Unrealized P&L (CAD)": row.get("return_cad"),
                "Return %": row.get("return_pct"),
                "52w Low": low,
                "52w High": high,
                "% from 52w High": from_high,
                "52w Change %": _num(info.get("fifty_two_week_change_pct")),
                "P/E": _num(info.get("pe")),
                "Fwd P/E": _num(info.get("forward_pe")),
                "Div Yield %": _num(info.get("dividend_yield")),
                "Market Cap": _num(info.get("market_cap")),
                "Target": target,
                "Upside %": upside,
                "Beta": _num(info.get("beta")),
                "Price Source": row.get("price_source") or "",
            }
        )
    return table
