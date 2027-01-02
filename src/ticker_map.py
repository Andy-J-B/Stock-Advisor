"""
src/ticker_map.py

Maps Canadian-listed tickers (.NE CDRs, .TO TSX) to their US equivalents
so that Alpha Vantage API calls (news, overview, pricing) return real data
instead of zeros or empty results.

yfinance works natively with Canadian tickers, but Alpha Vantage only
supports US-listed symbols.
"""

from __future__ import annotations

import logging
from typing import Dict

import yfinance as yf

from src.database import cache_get, cache_set

log = logging.getLogger(__name__)

# Alpha Vantage / yfinance US exchange codes
_US_EXCHANGES = frozenset({"NMS", "NYQ", "PCX", "BTS", "PSE", "NCM", "NGM"})

# Known edge cases where the base ticker doesn't map to the US listing.
# These are CDRs whose base ticker either doesn't exist or resolves to
# the wrong security on US exchanges.  Keep the common CDRs here so price
# history / risk statistics resolve even when yfinance is offline.
_CDR_TO_US: Dict[str, str] = {
    "VISA.NE": "V",
    "BRK.TO": "BRK-B",
    "GOOG.NE": "GOOG",
    "GOOGL.NE": "GOOGL",
    "NVDA.NE": "NVDA",
}

# CDRs with a closely related US share class that is an acceptable history
# fallback if the primary equivalent has no data.
_CDR_ALTERNATES: Dict[str, tuple[str, ...]] = {
    "GOOG.NE": ("GOOGL",),
    "GOOGL.NE": ("GOOG",),
}

# Canadian-only securities whose base ticker falsely resolves to a US
# exchange (yfinance returns an empty ECNQUOTE/NMS quote for these).
# They must always stay on TSX.
_CANADIAN_ONLY = frozenset({"VCE.TO", "VFV.TO"})

# Cache ticker mappings for 30 days — they rarely change.
TTL_TICKER_MAP = 86400 * 30

_CANADIAN_SUFFIXES = (".NE", ".TO")

# Fallback news search terms for Canadian tickers that don't resolve to US equivalents.
# Maps ticker → (display label, yfinance ticker to fetch news from).
_NEWS_FALLBACK: Dict[str, tuple[str, str]] = {
    "KILO-B.TO": ("gold", "GLD"),
    "KILO.TO": ("gold", "GLD"),
    "VFV.TO": ("S&P 500", "SPY"),
    "VCE.TO": ("Canadian market", "XIU.TO"),
    "XIU.TO": ("Canadian market", "XIU.TO"),
    "XIC.TO": ("Canadian market", "XIC.TO"),
    "ATRL.TO": ("AtkinsRealis", "ATRL.TO"),
}


def _is_canadian(ticker: str) -> bool:
    return any(ticker.upper().endswith(s) for s in _CANADIAN_SUFFIXES)


def _is_us_ticker(ticker: str) -> bool:
    """Heuristic: a ticker is US if it has no .NE/.TO suffix."""
    return not _is_canadian(ticker)


def us_candidate_tickers(ticker: str) -> list[str]:
    """Return deterministic US-equivalent candidates for *ticker*.

    Unlike :func:`resolve_us_ticker` this never performs network I/O.  It is
    used by risk/statistics code that can fall back to a US listing when the
    Canadian CDR's own price history is sparse.  Static edge-case mappings
    come first, followed by the stripped base symbol for ``.NE`` CDRs.
    """
    symbol = str(ticker or "").strip().upper()
    if not symbol or not _is_canadian(symbol):
        return []
    candidates: list[str] = []
    static = _CDR_TO_US.get(symbol)
    if static:
        candidates.append(static.upper())
    if symbol.endswith(".NE") and symbol not in _CANADIAN_ONLY:
        base = symbol.rsplit(".", 1)[0]
        if base and base not in candidates:
            candidates.append(base)
    for alternate in _CDR_ALTERNATES.get(symbol, ()):
        if alternate and alternate not in candidates:
            candidates.append(alternate)
    return candidates


def equivalent_symbol(ticker: str) -> str:
    """Return a deterministic economic-equivalence key for *ticker*.

    Cross-listed Canadian CDRs/TSX symbols share a key with their US listing
    (``VISA.NE`` / ``V`` -> ``V``, ``BRK.TO`` / ``BRK-B`` / ``BRK.B`` ->
    ``BRK-B``, ``MU.NE`` / ``MU`` -> ``MU``).  Canadian-only and unresolved
    symbols keep their own symbol.  Offline: no yfinance or cache I/O.
    """
    symbol = str(ticker or "").strip().upper()
    if not symbol:
        return ""
    if _is_canadian(symbol):
        candidates = us_candidate_tickers(symbol)
        return candidates[0] if candidates else symbol
    # Normalise share-class notation (BRK.B -> BRK-B) for US symbols too.
    if "." in symbol:
        return symbol.replace(".", "-")
    return symbol


def resolve_us_ticker(ticker: str) -> str:
    """
    Return the US-listed equivalent of *ticker* for Alpha Vantage calls.

    Resolution order:
      1. US tickers (no .NE/.TO suffix) pass through unchanged.
      2. Static lookup for known edge cases (VISA.NE → V, BRK.TO → BRK-B).
      3. Strip suffix and check if the base ticker trades on a US exchange.
      4. If no US equivalent is found, return the original ticker unchanged.

    Results are cached in the database so repeated calls are instant.
    """
    ticker = ticker.upper().strip()

    # Fast path — already a US ticker
    if _is_us_ticker(ticker):
        return ticker

    cache_key = f"ticker_map:{ticker}"

    # Step 1: static map for known CDRs.  Check before the cache so a stale
    # negative mapping cached before a ticker was added still resolves.
    if ticker in _CDR_TO_US:
        us = _CDR_TO_US[ticker]
        cache_set(cache_key, us)
        log.debug("ticker_map: %s → %s (static)", ticker, us)
        return us

    # Step 1b: Canadian-only securities — never map to a US base ticker
    if ticker in _CANADIAN_ONLY:
        cache_set(cache_key, ticker)
        log.debug("ticker_map: %s → %s (Canadian-only)", ticker, ticker)
        return ticker

    # Check cache (including cached negative results)
    cached = cache_get(cache_key, TTL_TICKER_MAP)
    if cached is not None:
        return cached

    # Step 2: strip suffix, try base ticker on US exchanges
    base = ticker.split(".")[0]
    try:
        info = yf.Ticker(base).info
        exchange = info.get("exchange", "")
        if exchange in _US_EXCHANGES:
            cache_set(cache_key, base)
            log.debug("ticker_map: %s → %s (base, exchange=%s)", ticker, base, exchange)
            return base
    except Exception as exc:
        log.debug("ticker_map: yfinance lookup failed for %s: %s", base, exc)

    # No US equivalent — cache and return original
    cache_set(cache_key, ticker)
    log.debug("ticker_map: %s → %s (no US equivalent)", ticker, ticker)
    return ticker


def resolve_tickers(tickers: list[str]) -> Dict[str, str]:
    """
    Batch-resolve a list of tickers to their US equivalents.

    Returns a dict mapping each input ticker to its resolved US ticker.
    Tickrs without a .NE/.TO suffix map to themselves.
    """
    result: Dict[str, str] = {}
    for t in tickers:
        t_upper = t.upper().strip()
        result[t_upper] = resolve_us_ticker(t_upper)
    return result


def get_news_fallback(ticker: str) -> tuple[str, str] | None:
    """
    Return fallback (label, yfinance_ticker) for a ticker with no US equivalent.

    Used when yfinance returns no news for a Canadian ticker, so we can
    fetch news from a related ETF/index (e.g. GLD for gold holdings).
    Returns None if no fallback is defined.
    """
    return _NEWS_FALLBACK.get(ticker.upper().strip())
