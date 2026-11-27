"""Exact money, quantity and FX helpers for the lot-level ledger.

SQLite stores money as integer cents, share quantities as integer
micro-shares and FX rates as integer e-8 values.  Floats are only used at the
UI / pandas / analytics boundary; every persistence path goes through these
helpers so rounding is deterministic (ROUND_HALF_UP).
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

MICROS = Decimal("0.000001")
E8 = Decimal("100000000")
CENT = Decimal("0.01")

_MICROS_PER_SHARE = 1_000_000
_CENTS_PER_UNIT = 100
_E8_ONE = 100_000_000


def to_cents(value: Any) -> int:
    """Convert a money amount to integer cents (ROUND_HALF_UP)."""
    return int((Decimal(str(value)) * _CENTS_PER_UNIT).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def from_cents(cents: int) -> Decimal:
    """Convert integer cents to a Decimal amount with two decimal places."""
    return (Decimal(int(cents)) / _CENTS_PER_UNIT).quantize(CENT)


def to_micros(value: Any) -> int:
    """Convert a share quantity to integer micro-shares (1 share = 1_000_000)."""
    return int((Decimal(str(value)) / MICROS).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def from_micros(micros: int) -> Decimal:
    """Convert integer micro-shares to a Decimal share quantity."""
    return (Decimal(int(micros)) * MICROS).quantize(MICROS)


def to_e8(value: Any) -> int:
    """Convert an FX rate / ratio to integer e-8 (1.0 = 100_000_000)."""
    return int((Decimal(str(value)) * _E8_ONE).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def from_e8(value: int) -> Decimal:
    """Convert integer e-8 to a Decimal rate."""
    return (Decimal(int(value)) / _E8_ONE).quantize(Decimal("0.00000001"))


def mul_div_round(numerator: int, denominator: int, divisor: int) -> int:
    """Return ``round(numerator * denominator / divisor)`` with half-up rounding.

    Uses integer arithmetic only.  Handles negative numerators so cash deltas
    round symmetrically.
    """
    if divisor == 0:
        raise ZeroDivisionError("divisor must not be zero")
    product = int(numerator) * int(denominator)
    if product >= 0:
        return (product + divisor // 2) // divisor
    return -((-product + divisor // 2) // divisor)


def quantity_price_to_cents(quantity_micros: int, price_cents: int) -> int:
    """``quantity * price`` in cents (quantity in micro-shares, price in cents)."""
    return mul_div_round(quantity_micros, price_cents, _MICROS_PER_SHARE)


def convert_cents(cents: int, fx_rate_e8: int) -> int:
    """Convert an amount in cents using an e-8 FX rate (account per instrument)."""
    return mul_div_round(cents, fx_rate_e8, _E8_ONE)


def divide_cents(cents: int, quantity_micros: int) -> int:
    """Cost per share in cents from a total cost and a micro-share quantity."""
    if quantity_micros == 0:
        return 0
    return mul_div_round(cents, _MICROS_PER_SHARE, quantity_micros)


def prorate_cents(total_cents: int, part_micros: int, whole_micros: int) -> int:
    """Prorate ``total_cents`` by ``part_micros / whole_micros``."""
    if whole_micros == 0:
        return 0
    return mul_div_round(total_cents, part_micros, whole_micros)


def to_iso_date(value: Any) -> str:
    """Normalise a date/datetime/string to an ISO-8601 ``YYYY-MM-DD`` string."""
    if value is None:
        return date.today().isoformat()
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if not text:
        return date.today().isoformat()
    return text[:10]


def utc_now_iso() -> str:
    """Return the current UTC timestamp as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )
