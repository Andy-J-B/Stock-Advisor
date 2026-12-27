import os
import time
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone

import pandas as pd
import yfinance as yf
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from src.database import init_db, cache_get, cache_set
from src import news

log = logging.getLogger(__name__)

init_db()

FINNHUB_KEY = os.getenv("FINNHUB_API_KEY", "")
FMP_KEY = os.getenv("FMP_API_KEY", "")
NEWSAPI_KEY = os.getenv("NEWSAPI_API_KEY", "")

_http = httpx.Client(timeout=10)

# TTL constants (seconds)
TTL_PRICE = 300  # 5 min – live prices
TTL_FX = 3600  # 1 h – exchange rates
TTL_NEWS = 3600  # 1 h – news headlines
TTL_INFO = 86400  # 24 h – ticker fundamentals
TTL_METRICS = 86400  # 24 h – advanced metrics
TTL_HISTORY = 3600  # 1 h – daily OHLCV bars
TTL_EARNINGS = 6 * 3600  # 6 h – next earnings date
TTL_CORPORATE = 6 * 3600  # 6 h – earnings / dividends / splits calendar


# ---------------------------------------------------------------------------
# FX rate
# ---------------------------------------------------------------------------


@retry(stop=stop_after_attempt(2), wait=wait_exponential(min=1, max=4))
def get_usd_to_cad() -> float:
    cached = cache_get("fx:usd_cad", TTL_FX)
    if cached is not None:
        return cached

    primary_url = "https://latest.currency-api.pages.dev/v1/currencies/usd.json"
    fallback_url = (
        "https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@latest/v1/currencies/usd.json"
    )
    try:
        try:
            response = _http.get(primary_url)
            response.raise_for_status()
        except httpx.HTTPError:
            response = _http.get(fallback_url)
            response.raise_for_status()
        rate = response.json()["usd"]["cad"]
    except Exception:
        rate = 1.35

    cache_set("fx:usd_cad", rate)
    return rate


# ---------------------------------------------------------------------------
# Ticker info / fundamentals
# ---------------------------------------------------------------------------


def get_ticker_info(ticker: str) -> dict:
    """Returns the full yfinance info dict for a ticker (cached 24h)."""
    cache_key = f"info:{ticker}"
    cached = cache_get(cache_key, TTL_INFO)
    if cached is not None:
        return cached

    # yfinance .info returns {} transiently when Yahoo rate-limits (a few
    # seconds after a heavy price/history burst) — retry with backoff so a
    # freshly-run brief still populates the newsletter/dashboard valuation.
    result = {}
    for attempt in range(3):
        try:
            result = yf.Ticker(ticker).info or {}
        except Exception:
            result = {}
        if result:
            break
        time.sleep(1.5 * (attempt + 1))

    # Only cache non-empty results — caching {} would poison the
    # newsletter/dashboard for the whole TTL instead of retrying next call.
    if result:
        cache_set(cache_key, result)
    return result


# ---------------------------------------------------------------------------
# Live price
# ---------------------------------------------------------------------------


def get_current_price(ticker: str) -> tuple[float, float]:
    """Returns (current_price, previous_close)."""
    cache_key = f"price:{ticker}"
    cached = cache_get(cache_key, TTL_PRICE)
    if cached is not None:
        return tuple(cached)

    try:
        stock = yf.Ticker(ticker)
        current = round(stock.fast_info["lastPrice"], 2)
        try:
            prev_close = round(stock.fast_info["previousClose"], 2)
        except KeyError:
            prev_close = current
        result = [current, prev_close]
    except Exception:
        result = [0.0, 0.0]

    cache_set(cache_key, result)
    return tuple(result)


def get_current_prices_batch(tickers: list[str]) -> dict[str, tuple[float, float]]:
    """Fetch prices for multiple tickers concurrently via thread pool."""
    if not tickers:
        return {}
    with ThreadPoolExecutor(max_workers=min(len(tickers), 10)) as pool:
        results = list(pool.map(get_current_price, tickers))
    return dict(zip(tickers, results))


# ---------------------------------------------------------------------------
# Historical prices
# ---------------------------------------------------------------------------


def get_price_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Fetch daily OHLCV history for *ticker* (cached 1 h).

    Returns a DataFrame indexed by date with columns:
    Open, High, Low, Close, Volume.
    """
    cache_key = f"history:{ticker}:{period}"
    cached = cache_get(cache_key, TTL_HISTORY)
    if cached is not None:
        if not cached.get("dates"):
            return pd.DataFrame()
        return pd.DataFrame(cached["data"], index=pd.DatetimeIndex(cached["dates"]))

    try:
        df = yf.Ticker(ticker).history(period=period)
        if df is not None and not df.empty:
            cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
            # Normalize to tz-naive UTC to avoid "Mixed timezones" errors in pandas 3.x
            dates = df.index
            if dates.tz is not None:
                dates = dates.tz_convert("UTC").tz_localize(None)
            result = {
                "dates": [str(d) for d in dates],
                "data": {c: df[c].tolist() for c in cols},
            }
        else:
            result = {"dates": [], "data": {}}
    except Exception:
        result = {"dates": [], "data": {}}

    cache_set(cache_key, result)

    if result["dates"]:
        return pd.DataFrame(result["data"], index=pd.DatetimeIndex(result["dates"]))
    return pd.DataFrame()


def get_close_prices(tickers: list[str], period: str = "1y", min_rows: int = 1) -> pd.DataFrame:
    """Fetch aligned daily close prices for multiple tickers.

    Tickers with fewer than *min_rows* of history are excluded, so one
    sparse listing doesn't collapse the shared date index.

    Returns a DataFrame with tickers as columns and a shared date index.
    Rows with any NaN are dropped.
    """
    if not tickers:
        return pd.DataFrame()
    frames = {}
    for ticker in tickers:
        df = get_price_history(ticker, period)
        if not df.empty and "Close" in df.columns and len(df) >= min_rows:
            frames[ticker] = df["Close"]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).dropna()


def get_next_earnings_date(ticker: str) -> str | None:
    """Return the next earnings date (``YYYY-MM-DD``) or ``None`` if unknown.

    Best-effort: yfinance's ``calendar`` first, then the earnings timestamp in
    ``info``.  Cached for 6 hours; every failure returns ``None``.
    """
    from datetime import date as _date
    from datetime import datetime as _datetime
    from datetime import timezone as _timezone

    cache_key = f"earnings:{ticker}"
    cached = cache_get(cache_key, TTL_EARNINGS)
    if cached is not None:
        return cached.get("date") if isinstance(cached, dict) else cached or None

    today = _date.today()
    candidates: list[_date] = []

    def _add(value) -> None:
        if value is None:
            return
        try:
            if isinstance(value, _datetime):
                candidates.append(value.date())
            elif isinstance(value, _date):
                candidates.append(value)
            else:
                text = str(value).strip()
                if not text:
                    return
                candidates.append(_date.fromisoformat(text[:10]))
        except (TypeError, ValueError):
            return

    try:
        stock = yf.Ticker(ticker)
        calendar = stock.calendar
        if isinstance(calendar, dict):
            raw = calendar.get("Earnings Date") or calendar.get("Earnings Date ")
            if raw is not None:
                if isinstance(raw, (list, tuple, set)):
                    for item in raw:
                        _add(item)
                else:
                    _add(raw)
        elif calendar is not None and hasattr(calendar, "itertuples"):
            for row in calendar.itertuples(index=False):
                for item in row:
                    if isinstance(item, (_date, _datetime)):
                        _add(item)
    except Exception as exc:  # network / parser failure
        log.debug("Earnings calendar failed for %s: %s", ticker, exc)

    if not candidates:
        try:
            info = get_ticker_info(ticker) or {}
            for key in ("earningsTimestampStart", "earningsTimestamp"):
                ts = info.get(key)
                if ts:
                    _add(_datetime.fromtimestamp(float(ts), tz=_timezone.utc))
                    break
        except Exception:
            pass

    future = sorted(d for d in candidates if d >= today)
    result = future[0].isoformat() if future else None
    cache_set(cache_key, {"date": result})
    return result


def _event_date(value) -> date | None:
    """Coerce a yfinance calendar/info value into a date (or None)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(timezone.utc).date()
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, (int, float)) and value > 0:
        timestamp = float(value)
        if timestamp > 1e11:  # milliseconds
            timestamp /= 1000.0
        try:
            return datetime.fromtimestamp(timestamp, tz=timezone.utc).date()
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _event_dates(value) -> list[date]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        result: list[date] = []
        for item in value:
            coerced = _event_date(item)
            if coerced is not None:
                result.append(coerced)
        return result
    coerced = _event_date(value)
    return [coerced] if coerced is not None else []


def _first_future(dates, today) -> str | None:
    future = sorted(d for d in dates if d >= today)
    return future[0].isoformat() if future else None


def extract_corporate_events(
    calendar,
    info: dict | None,
    *,
    splits=None,
    today=None,
) -> dict:
    """Parse yfinance calendar/info/splits data into normalized event dates.

    Pure helper used by :func:`get_corporate_events`; dates earlier than
    ``today`` are discarded so callers only see upcoming events.
    """
    today = today or date.today()
    info = info or {}
    calendar_map: dict[str, object] = {}
    fallback_calendar_dates: list[date] = []
    if isinstance(calendar, dict):
        for key, value in calendar.items():
            calendar_map[str(key).strip().lower()] = value
    elif calendar is not None and hasattr(calendar, "itertuples"):
        # Older yfinance versions returned a one-table DataFrame.
        for row in calendar.itertuples(index=False):
            for item in row:
                fallback_calendar_dates.extend(_event_dates(item))
    else:
        fallback_calendar_dates = _event_dates(calendar)

    def cal(*keys):
        values = []
        for key in keys:
            values.extend(_event_dates(calendar_map.get(key.strip().lower())))
        return values

    earnings = cal("earnings date", "earnings date start")
    if not earnings:
        earnings.extend(fallback_calendar_dates)
    for key in ("earningsTimestampStart", "earningsTimestamp"):
        earnings.extend(
            d for d in _event_dates(info.get(key)) if d not in earnings
        )

    ex_dividend = cal("ex-dividend date", "ex dividend date")
    ex_dividend.extend(
        d for d in _event_dates(info.get("exDividendDate")) if d not in ex_dividend
    )

    dividend_pay = cal("dividend date", "dividend pay date", "pay date")
    dividend_pay.extend(
        d for d in _event_dates(info.get("dividendDate")) if d not in dividend_pay
    )

    split_dates = cal("split date", "stock split date")
    for key in ("nextSplitDate", "splitDate"):
        split_dates.extend(_event_dates(info.get(key)))
    split_factor = None
    if splits is not None and hasattr(splits, "items"):
        try:
            for raw_day, raw_ratio in splits.items():
                day = _event_date(raw_day)
                if day is None or day < today:
                    continue
                split_dates.append(day)
                if split_factor is None:
                    try:
                        ratio = float(raw_ratio)
                        if ratio > 0:
                            split_factor = ratio
                    except (TypeError, ValueError):
                        pass
        except Exception:
            pass

    return {
        "earnings_date": _first_future(earnings, today),
        "ex_dividend_date": _first_future(ex_dividend, today),
        "dividend_pay_date": _first_future(dividend_pay, today),
        "split_date": _first_future(split_dates, today),
        "split_factor": split_factor,
        "source": "yfinance",
    }


def get_corporate_events(ticker: str) -> dict:
    """Return upcoming earnings, dividend, pay and split dates for *ticker*.

    Best-effort and cached for 6 hours.  Any provider/parser failure yields
    ``None`` fields rather than raising, so the calendar and brief never break
    when Yahoo rate-limits or the ticker is unknown.
    """
    cache_key = f"corporate:{ticker}"
    cached = cache_get(cache_key, TTL_CORPORATE)
    if isinstance(cached, dict):
        return cached

    calendar = None
    splits = None
    try:
        stock = yf.Ticker(ticker)
        calendar = stock.calendar
        try:
            splits = stock.splits
        except Exception:
            splits = None
    except Exception as exc:
        log.debug("Corporate calendar failed for %s: %s", ticker, exc)

    info: dict = {}
    needs_info = True
    if isinstance(calendar, dict):
        lowered = {str(k).strip().lower() for k in calendar}
        # Pay/split dates and fallbacks are usually on `.info`; fetch it when
        # those are absent (get_ticker_info itself is cached for 24h).
        needs_info = not {
            "dividend date",
            "ex-dividend date",
        }.issubset(lowered) or calendar is None
    if calendar is None or needs_info:
        try:
            info = get_ticker_info(ticker) or {}
        except Exception as exc:
            log.debug("Ticker info fallback failed for %s: %s", ticker, exc)
            info = {}

    result = extract_corporate_events(calendar, info, splits=splits)
    result["ticker"] = str(ticker).upper()
    cache_set(cache_key, result)
    return result


# ---------------------------------------------------------------------------
# Advanced metrics (FMP + yfinance fallback)
# ---------------------------------------------------------------------------


def get_advanced_metrics(ticker: str) -> dict:
    """Fetches comprehensive financial data for the Deep-Dive report."""
    cache_key = f"metrics:{ticker}"
    cached = cache_get(cache_key, TTL_METRICS)
    if cached is not None:
        return cached

    base_ticker = ticker.split(".")[0]
    if base_ticker == "VISA":
        base_ticker = "V"

    result = None
    if FMP_KEY:
        try:
            url = f"https://financialmodelingprep.com/api/v3/key-metrics-ttm/{base_ticker}?apikey={FMP_KEY}"
            res = _http.get(url).json()
            if res:
                m = res[0]
                result = {
                    "P/E Ratio (TTM)": round(m.get("peRatioTTM", 0), 2),
                    "Debt to Equity": round(m.get("debtToEquityTTM", 0), 2),
                    "Revenue Growth (YoY)": "See yfinance",
                    "Dividend Yield": f"{m.get('dividendYieldPercentageTTM', 0):.2f}%",
                    "Free Cash Flow": f"${m.get('freeCashFlowYieldTTM', 0) * 100:.2f}% Yield",
                }
        except Exception:
            pass

    if result is None:
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            current = info.get("currentPrice", 0)
            target = info.get("targetMeanPrice", 0)
            mos = ((target - current) / target * 100) if target else 0
            result = {
                "Trailing P/E": info.get("trailingPE", "N/A"),
                "Forward P/E": info.get("forwardPE", "N/A"),
                "Price to Book": info.get("priceToBook", "N/A"),
                "Debt-to-Equity": info.get("debtToEquity", "N/A"),
                "Revenue Growth (YoY)": (
                    f"{info.get('revenueGrowth', 0) * 100:.2f}%"
                    if info.get("revenueGrowth")
                    else "N/A"
                ),
                "Profit Margins": (
                    f"{info.get('profitMargins', 0) * 100:.2f}%"
                    if info.get("profitMargins")
                    else "N/A"
                ),
                "Free Cash Flow": info.get("freeCashflow", "N/A"),
                "52-Week High/Low": f"${info.get('fiftyTwoWeekHigh')} / ${info.get('fiftyTwoWeekLow')}",
                "Analyst Target (Mean)": f"${target}",
                "Recommendation": info.get("recommendationKey", "N/A").upper(),
                "Margin of Safety": f"{mos:.2f}%",
            }
        except Exception:
            result = {"Error": "Could not retrieve fundamental data."}

    cache_set(cache_key, result)
    return result


# ---------------------------------------------------------------------------
# News
# ---------------------------------------------------------------------------


MACRO_NEWS_LIMIT = 10
_MACRO_NEWS_FALLBACK = (
    "Markets await new data as volatility continues."
)


def _normalize_macro_news(raw_items, default_category: str, limit: int) -> list:
    normalized = []
    for raw in raw_items or []:
        item = news.normalize_news_item(raw, default_category=default_category)
        if item is not None:
            normalized.append(item)
    return news.dedupe_and_diversify(normalized, limit=limit)


def get_macro_news(limit: int = MACRO_NEWS_LIMIT) -> list:
    """Fetch normalized macro market news (Finnhub → NewsAPI → placeholder).

    Every item has the shape documented in ``src/news.py`` (title, publisher,
    link, summary, published_at, image, category, tickers). Items are deduped
    and spread across publishers so one source cannot fill the whole list.
    """
    limit = max(1, int(limit))
    cache_key = f"macro_news:{limit}"
    cached = cache_get(cache_key, TTL_NEWS)
    if cached is not None:
        return cached

    result = None
    if FINNHUB_KEY:
        try:
            res = _http.get(
                f"https://finnhub.io/api/v1/news?category=general&token={FINNHUB_KEY}"
            )
            data = res.json()
            result = _normalize_macro_news(data, "general", limit) if isinstance(data, list) else None
            if not result:
                result = None
        except Exception:
            result = None

    if result is None and NEWSAPI_KEY:
        try:
            res = _http.get(
                "https://newsapi.org/v2/top-headlines"
                f"?category=business&pageSize={min(limit * 4, 100)}&apiKey={NEWSAPI_KEY}"
            )
            articles = res.json().get("articles", [])
            result = _normalize_macro_news(articles, "business", limit) or None
        except Exception:
            result = None

    if result is None:
        result = _normalize_macro_news(
            [{"title": _MACRO_NEWS_FALLBACK, "publisher": "System"}],
            "general",
            limit,
        )

    cache_set(cache_key, result)
    return result


def get_ticker_news(ticker: str, limit: int = 3) -> list:
    """Fetches specific ticker news via yfinance."""
    cache_key = f"news:{ticker}:{limit}"
    cached = cache_get(cache_key, TTL_NEWS)
    if cached is not None:
        return cached

    try:
        stock = yf.Ticker(ticker)
        result = []
        for a in stock.news[:limit]:
            # yfinance nests news under "content" — handle both old and new formats
            c = a.get("content") or a
            result.append(
                {
                    "title": c.get("title", ""),
                    "publisher": (c.get("provider") or {}).get("displayName", ""),
                    "link": (c.get("canonicalUrl") or c.get("clickThroughUrl") or {}).get(
                        "url", ""
                    ),
                }
            )
    except Exception:
        result = [{"title": f"Could not fetch news for {ticker}.", "publisher": "System"}]

    cache_set(cache_key, result)
    return result


def get_ticker_news_batch(tickers: list[str], limit: int = 3) -> dict[str, list]:
    """Fetch news for multiple tickers concurrently via thread pool."""
    if not tickers:
        return {}
    with ThreadPoolExecutor(max_workers=min(len(tickers), 10)) as pool:
        results = list(pool.map(lambda t: get_ticker_news(t, limit), tickers))
    return dict(zip(tickers, results))
