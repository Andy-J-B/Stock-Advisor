"""Instrument identity helpers: ticker suffix -> currency / exchange.

Tickers are not identities.  ``AAPL`` on NASDAQ and ``AAPL`` on a Canadian
exchange are different instruments.  The ledger stores ``(symbol, exchange)``
and keeps the trading currency on the instrument so live prices can be
converted correctly.
"""

from __future__ import annotations

_CURRENCY_BY_SUFFIX = {
    "TO": "CAD",
    "V": "CAD",
    "NE": "CAD",
    "CN": "CAD",
    "L": "GBP",
    "DE": "EUR",
    "PA": "EUR",
    "AS": "EUR",
    "T": "JPY",
    "HK": "HKD",
    "AX": "AUD",
    "SI": "SGD",
}


def split_symbol(symbol: str) -> tuple[str, str]:
    """Return ``(base_symbol, exchange_suffix)`` for a ticker."""
    text = (symbol or "").strip().upper()
    if "." not in text:
        return text, ""
    base, suffix = text.rsplit(".", 1)
    return base, suffix


def infer_exchange(symbol: str) -> str:
    """Return the exchange suffix (``TO``, ``NE``, ...) or ``""`` for US listings."""
    return split_symbol(symbol)[1]


def infer_currency(symbol: str) -> str:
    """Infer an instrument's trading currency from its ticker suffix."""
    suffix = infer_exchange(symbol)
    return _CURRENCY_BY_SUFFIX.get(suffix, "USD")


def normalise_symbol(symbol: str) -> str:
    return (symbol or "").strip().upper()
