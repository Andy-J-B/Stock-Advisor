"""Paper trading / shadow portfolio (P2.2).

A paper account is a normal ledger account with ``Account.kind = 'paper'``.
It uses the same append-only ledger, lots, deposits, prices and FX rules as a
real account, but it is deliberately excluded from the real portfolio's net
worth, snapshots, brief mirror, performance reports and risk limits.  The real
portfolio is the "portfolio of record"; the paper account is a shadow test
that can be compared against real performance and a benchmark.

This module owns the paper-specific lifecycle (init/reset/status/run/compare)
and keeps the account-kind helpers in one place.  Imports of :mod:`src.portfolio`
and other higher-level modules are done lazily inside functions to avoid
import cycles (``src.portfolio`` imports this module for the kind helpers).
"""

from __future__ import annotations

from typing import Any, Mapping

from src.database import Account, Setting, init_db

PAPER_KIND = "paper"
DEFAULT_PAPER_ACCOUNT = "PAPER"
DEFAULT_PAPER_CURRENCY = "CAD"
DEFAULT_PAPER_CASH = 100_000.0
DEFAULT_PAPER_BENCHMARK = "VFV.TO"
DEFAULT_PAPER_MIN_DAYS = 90
DEFAULT_PAPER_COMMISSION_BPS = 10.0
DEFAULT_PAPER_SLIPPAGE_BPS = 5.0
PROMOTION_MIN_DAYS = 90

# Stored individually as ``Setting.key = value`` rows so the generic settings
# command can list/edit them along with the risk limits.
DEFAULT_PAPER_SETTINGS: dict[str, Any] = {
    "paper_virtual_cash": DEFAULT_PAPER_CASH,
    "paper_currency": DEFAULT_PAPER_CURRENCY,
    "paper_benchmark": DEFAULT_PAPER_BENCHMARK,
    "paper_min_days": DEFAULT_PAPER_MIN_DAYS,
    "paper_commission_bps": DEFAULT_PAPER_COMMISSION_BPS,
    "paper_slippage_bps": DEFAULT_PAPER_SLIPPAGE_BPS,
}


# ---------------------------------------------------------------------------
# Account-kind helpers (safe to import from portfolio/brief/etc.)
# ---------------------------------------------------------------------------


def is_paper_account(account: Account | str | None) -> bool:
    """Return True when *account* is a paper/shadow account."""
    if account is None:
        return False
    if isinstance(account, str):
        row = Account.get_or_none(Account.name == account.strip().upper())
        account = row
    if account is None:
        return False
    return str(getattr(account, "kind", "") or "").strip().lower() == PAPER_KIND


def paper_accounts() -> list[Account]:
    """All paper accounts, ordered by name."""
    init_db()
    return list(
        Account.select()
        .where(Account.kind == PAPER_KIND)
        .order_by(Account.name)
    )


def real_accounts() -> list[Account]:
    """All non-paper accounts, ordered by name (the portfolio of record)."""
    init_db()
    return list(
        Account.select()
        .where(Account.kind != PAPER_KIND)
        .order_by(Account.name)
    )


def get_paper_account(account: str | None = None) -> Account | None:
    """Find one paper account by name, or the first paper account."""
    init_db()
    if account:
        row = Account.get_or_none(Account.name == account.strip().upper())
        if row is None or not is_paper_account(row):
            return None
        return row
    rows = paper_accounts()
    return rows[0] if rows else None


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def _coerce_setting(key: str, raw: Any) -> Any:
    default = DEFAULT_PAPER_SETTINGS[key]
    if isinstance(default, str):
        text = str(raw or "").strip().upper()
        return text or default
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return default
    if key in ("paper_min_days",):
        return max(1, int(number))
    if key in ("paper_commission_bps", "paper_slippage_bps"):
        return max(0.0, number)
    if key == "paper_virtual_cash":
        return number if number > 0 else default
    return number


def load_paper_settings() -> dict[str, Any]:
    """Load paper-trading settings, merging stored overrides with defaults."""
    init_db()
    settings = dict(DEFAULT_PAPER_SETTINGS)
    for key in DEFAULT_PAPER_SETTINGS:
        row = Setting.get_or_none(Setting.key == key)
        if row is None:
            continue
        settings[key] = _coerce_setting(key, row.value)
    return settings


def update_paper_settings(updates: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and persist a partial paper-settings update."""
    allowed = set(DEFAULT_PAPER_SETTINGS)
    cleaned: dict[str, Any] = {}
    for key, value in updates.items():
        if key not in allowed:
            raise ValueError(f"Unknown paper setting: {key}")
        if value is None:
            continue
        default = DEFAULT_PAPER_SETTINGS[key]
        if isinstance(default, str):
            text = str(value).strip().upper()
            if key == "paper_currency" and text not in ("CAD", "USD"):
                raise ValueError("paper_currency must be CAD or USD.")
            if key == "paper_benchmark" and not text:
                raise ValueError("paper_benchmark must not be empty.")
            cleaned[key] = text
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number.") from None
        if key == "paper_virtual_cash":
            if number <= 0:
                raise ValueError("paper_virtual_cash must be positive.")
            cleaned[key] = number
        elif key == "paper_min_days":
            if number < 1 or number > 3650:
                raise ValueError("paper_min_days must be between 1 and 3650.")
            cleaned[key] = int(number)
        elif key in ("paper_commission_bps", "paper_slippage_bps"):
            if number < 0 or number > 1000:
                raise ValueError(f"{key} must be between 0 and 1000 bps.")
            cleaned[key] = number
    if cleaned:
        init_db()
        for key, value in cleaned.items():
            row, _ = Setting.get_or_create(key=key, defaults={"value": str(value)})
            row.value = str(value)
            row.save()
    return load_paper_settings()
