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

import json
import logging
from datetime import date, datetime
from typing import Any, Callable, Iterable, Mapping

from src import market_calendar
from src.database import Account, Setting, init_db

log = logging.getLogger(__name__)

PAPER_KIND = "paper"
ARCHIVED_PAPER_KIND = "paper_archived"
PAPER_KINDS = (PAPER_KIND, ARCHIVED_PAPER_KIND)
DEFAULT_PAPER_ACCOUNT = "PAPER"
DEFAULT_PLAN_PAPER_ACCOUNT = "TRADE_PLAN"
DEFAULT_PREDICTION_PAPER_ACCOUNT = "PREDICTIONS"
RUN_SOURCE_TECHNICAL = "technical"
RUN_SOURCE_TRADE_PLAN = "trade_plan"
RUN_SOURCE_PREDICTIONS = "predictions"
RUN_SOURCES = (
    RUN_SOURCE_TECHNICAL,
    RUN_SOURCE_TRADE_PLAN,
    RUN_SOURCE_PREDICTIONS,
)
DEFAULT_PREDICTION_PLAN_LIMIT = 10
DEFAULT_PAPER_CURRENCY = "CAD"
DEFAULT_PAPER_CASH = 100_000.0
DEFAULT_PAPER_BENCHMARK = "VFV.TO"
DEFAULT_PAPER_MIN_DAYS = 90
DEFAULT_PAPER_COMMISSION_BPS = 10.0
DEFAULT_PAPER_SLIPPAGE_BPS = 5.0
DEFAULT_PAPER_FX_SPREAD_BPS = 10.0
PROMOTION_MIN_DAYS = 90

# Stored individually as ``Setting.key = value`` rows so the generic settings
# command can list/edit them along with the risk limits.  The cost defaults
# mirror ``BacktestConfig`` so paper results are comparable to backtests after
# costs.
DEFAULT_PAPER_SETTINGS: dict[str, Any] = {
    "paper_virtual_cash": DEFAULT_PAPER_CASH,
    "paper_currency": DEFAULT_PAPER_CURRENCY,
    "paper_benchmark": DEFAULT_PAPER_BENCHMARK,
    "paper_min_days": DEFAULT_PAPER_MIN_DAYS,
    "paper_commission_bps": DEFAULT_PAPER_COMMISSION_BPS,
    "paper_slippage_bps": DEFAULT_PAPER_SLIPPAGE_BPS,
    "paper_fx_spread_bps": DEFAULT_PAPER_FX_SPREAD_BPS,
}


# ---------------------------------------------------------------------------
# Account-kind helpers (safe to import from portfolio/brief/etc.)
# ---------------------------------------------------------------------------


def is_paper_kind(kind: Any) -> bool:
    """True for active or archived paper ledger kinds."""
    return str(kind or "").strip().lower() in PAPER_KINDS


def is_paper_account(account: Account | str | None) -> bool:
    """Return True when *account* is an active paper/shadow account."""
    if account is None:
        return False
    if isinstance(account, str):
        row = Account.get_or_none(Account.name == account.strip().upper())
        account = row
    if account is None:
        return False
    return str(getattr(account, "kind", "") or "").strip().lower() == PAPER_KIND


def paper_accounts() -> list[Account]:
    """All active paper accounts, ordered by name."""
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
        .where(Account.kind.not_in(list(PAPER_KINDS)))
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
    if key in (
        "paper_commission_bps",
        "paper_slippage_bps",
        "paper_fx_spread_bps",
    ):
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
        elif key in (
            "paper_commission_bps",
            "paper_slippage_bps",
            "paper_fx_spread_bps",
        ):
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


# ---------------------------------------------------------------------------
# Account lifecycle
# ---------------------------------------------------------------------------


def _trade_date_iso(trade_date: Any = None) -> str:
    if trade_date is None:
        return market_calendar.market_today().isoformat()
    if isinstance(trade_date, datetime):
        return trade_date.date().isoformat()
    if isinstance(trade_date, date):
        return trade_date.isoformat()
    return str(trade_date)[:10]


def _paper_account_or_raise(account: str | None = None) -> Account:
    acc = get_paper_account(account)
    if acc is None:
        name = (account or DEFAULT_PAPER_ACCOUNT).strip().upper()
        raise ValueError(
            f"No paper account '{name}'. Run 'paper init' first."
        )
    return acc


def _archive_paper_account(acc: Account) -> str:
    """Retire an existing paper account without deleting ledger history."""
    base = f"{acc.name}_ARCHIVED_{market_calendar.market_today():%Y%m%d}"
    candidate = base
    suffix = 2
    while Account.get_or_none(Account.name == candidate) is not None:
        candidate = f"{base}_{suffix}"
        suffix += 1
    acc.name = candidate
    acc.kind = ARCHIVED_PAPER_KIND
    acc.save()
    return candidate


def _pull_paper_sync(account: str | None = None) -> None:
    """Best-effort hydrate shared paper state from Supabase before a command."""
    try:
        from src import paper_sync

        paper_sync.pull_paper_state(account=account)
    except Exception as exc:  # noqa: BLE001 - offline/local use must keep working
        log.warning("Could not pull shared paper state: %s", exc)


def _push_paper_sync(account: str | None = None) -> None:
    """Best-effort publish local paper state after a mutating command."""
    try:
        from src import paper_sync

        paper_sync.push_paper_state(account=account)
    except Exception as exc:  # noqa: BLE001 - offline/local use must keep working
        log.warning("Could not push shared paper state: %s", exc)


def init_paper(
    account: str | None = None,
    *,
    cash: float | None = None,
    currency: str | None = None,
    benchmark: str | None = None,
    reset: bool = False,
    trade_date: Any = None,
) -> dict[str, Any]:
    """Create the paper account with virtual starting cash.

    Idempotent by default: an existing paper account is returned untouched.
    ``reset=True`` archives the old paper account (keeping its ledger history)
    and starts a fresh one with the same name.
    """
    from src.ledger import Ledger

    name = (account or DEFAULT_PAPER_ACCOUNT).strip().upper()
    _pull_paper_sync(name)
    settings = load_paper_settings()
    if benchmark:
        settings = update_paper_settings({"paper_benchmark": benchmark})
    name = (account or DEFAULT_PAPER_ACCOUNT).strip().upper()
    ccy = (currency or settings["paper_currency"] or DEFAULT_PAPER_CURRENCY).strip().upper()
    if ccy not in ("CAD", "USD"):
        raise ValueError("Paper account currency must be CAD or USD.")
    amount = float(cash if cash is not None else settings["paper_virtual_cash"])
    if amount <= 0:
        raise ValueError("Virtual starting cash must be positive.")

    init_db()
    existing = Account.get_or_none(Account.name == name)
    archived = None
    if existing is not None:
        if not is_paper_account(existing):
            raise ValueError(
                f"Account '{name}' already exists and is not a paper account."
            )
        if not reset:
            return {
                "account": existing.name,
                "created": False,
                "currency": existing.currency,
                "virtual_cash": amount,
                "archived": None,
                "benchmark": settings["paper_benchmark"],
            }
        archived = _archive_paper_account(existing)

    ledger = Ledger()
    acc = ledger.ensure_account(name, ccy, kind=PAPER_KIND)
    if (acc.currency or "").upper() != ccy:
        acc.currency = ccy
        acc.save()
    ledger.record_deposit(
        acc,
        amount,
        ccy,
        trade_date=trade_date or market_calendar.market_today(),
        note="Paper virtual starting cash",
        external_id=f"paper-init:{acc.name}",
    )
    _push_paper_sync()
    return {
        "account": acc.name,
        "created": True,
        "currency": acc.currency,
        "virtual_cash": amount,
        "archived": archived,
        "benchmark": settings["paper_benchmark"],
    }


# ---------------------------------------------------------------------------
# Plan execution
# ---------------------------------------------------------------------------


def _plan_value(plan: Any, key: str, default: Any = None) -> Any:
    if isinstance(plan, Mapping):
        return plan.get(key, default)
    return getattr(plan, key, default)


def _merge_cost_settings(settings: Mapping[str, Any] | None) -> dict[str, Any]:
    merged = load_paper_settings()
    if settings:
        for key in (
            "paper_commission_bps",
            "paper_slippage_bps",
            "paper_fx_spread_bps",
        ):
            if key in settings and settings[key] is not None:
                merged[key] = max(0.0, float(settings[key]))
    return merged


def _fx_usd_cad(fx_usd_cad: float | None = None) -> float:
    if fx_usd_cad is not None:
        try:
            value = float(fx_usd_cad)
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            return value
    try:
        from src import data_client

        value = float(data_client.get_usd_to_cad())
        if value > 0:
            return value
    except Exception:  # noqa: BLE001 - offline fallback
        pass
    return 1.0


def fx_rate_to_account(
    account_currency: str,
    instrument_currency: str,
    fx_usd_cad: float = 1.0,
) -> float:
    """Conversion multiplier from instrument currency to account currency."""
    source = (instrument_currency or account_currency or "CAD").upper()
    target = (account_currency or "CAD").upper()
    if source == target:
        return 1.0
    if {source, target} == {"USD", "CAD"}:
        rate = float(fx_usd_cad or 1.0)
        return rate if (source == "USD" and target == "CAD") else (1.0 / rate)
    return 1.0


def _held_shares(ledger: Any, account: Account, ticker: str) -> float:
    for position in ledger.get_positions(account):
        if position.symbol.upper() == ticker.upper():
            return float(position.shares)
    return 0.0


def _execution_result(
    *,
    ticker: str,
    action: str,
    side: str | None,
    status: str,
    shares: int = 0,
    price: float | None = None,
    fee: float = 0.0,
    notional_account: float = 0.0,
    currency: str | None = None,
    external_id: str | None = None,
    reason: str = "",
    txn_id: int | None = None,
    realized_pnl: float | None = None,
) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "action": action,
        "side": side,
        "status": status,
        "shares": int(shares),
        "price": round(float(price), 6) if price is not None else None,
        "fee": round(float(fee), 4),
        "notional_account": round(float(notional_account), 2),
        "currency": currency,
        "external_id": external_id,
        "reason": reason,
        "txn_id": txn_id,
        "realized_pnl": (
            round(float(realized_pnl), 2) if realized_pnl is not None else None
        ),
    }


def _existing_paper_txn(acc: Account, external_id: str) -> Any | None:
    from src.database import Transaction

    return Transaction.get_or_none(
        (Transaction.account == acc) & (Transaction.external_id == external_id)
    )


def _existing_paper_txn_for_day(
    acc: Account,
    prefix: str,
    trade_iso: str,
    ticker: str,
) -> Any | None:
    """Find any transaction for *ticker* on *trade_iso* under *prefix*."""
    from src.database import Transaction

    stem = f"{prefix}:{trade_iso}:{ticker}:"
    return (
        Transaction.select()
        .where(
            (Transaction.account == acc)
            & (Transaction.external_id.startswith(stem))
        )
        .first()
    )


def execute_plans(
    plans: Iterable[Any],
    *,
    account: str | None = None,
    trade_date: Any = None,
    dry_run: bool = False,
    settings: Mapping[str, Any] | None = None,
    fx_usd_cad: float | None = None,
    external_id_prefix: str = "paper",
    note_prefix: str = "Paper shadow",
    one_per_ticker_per_day: bool = False,
) -> list[dict[str, Any]]:
    """Apply deterministic trade plans to the paper account.

    BUY/ADD plans are executed only when ``accepted`` and sized above zero;
    TRIM plans sell the suggested shares (capped at the paper holding).
    Execution applies adverse slippage (buy up / sell down), an FX spread on
    cross-currency trades and a commission fee, all in basis points from the
    paper settings.  The cost defaults match ``BacktestConfig`` so paper
    results can be checked against backtest expectations after costs.  Each
    trade carries a deterministic ``external_id`` so re-running the same day's
    plans is idempotent.  ``one_per_ticker_per_day`` additionally treats any
    prior transaction for the same ticker/date as a duplicate even when a
    recomputed plan changed action (used by the prediction tracker).
    """
    from src.instruments import infer_currency
    from src.ledger import Ledger

    acc = _paper_account_or_raise(account)
    costs = _merge_cost_settings(settings)
    commission_bps = float(costs["paper_commission_bps"])
    slippage_bps = float(costs["paper_slippage_bps"])
    fx_spread_bps = float(costs["paper_fx_spread_bps"])
    trade_iso = _trade_date_iso(trade_date)
    fx_global = _fx_usd_cad(fx_usd_cad)
    ledger = Ledger()
    results: list[dict[str, Any]] = []

    for plan in plans:
        ticker = str(_plan_value(plan, "ticker", "") or "").strip().upper()
        action = str(_plan_value(plan, "action", "") or "").strip()
        action_key = action.lower()
        side = None
        if action_key in ("buy", "add"):
            side = "buy"
        elif action_key in ("trim", "sell", "reduce"):
            side = "sell"
        if not ticker or side is None:
            if ticker:
                results.append(
                    _execution_result(
                        ticker=ticker,
                        action=action,
                        side=None,
                        status="ignored",
                        reason=f"No trade for action {action or '-'}.",
                    )
                )
            continue

        external_id = f"{external_id_prefix}:{trade_iso}:{ticker}:{action_key}"
        currency = str(
            _plan_value(plan, "currency", "") or infer_currency(ticker) or "CAD"
        ).upper()
        if one_per_ticker_per_day:
            prior = _existing_paper_txn_for_day(
                acc, external_id_prefix, trade_iso, ticker
            )
            if prior is not None:
                results.append(
                    _execution_result(
                        ticker=ticker,
                        action=action,
                        side=side,
                        status="duplicate",
                        currency=currency,
                        external_id=external_id,
                        reason="Already executed for this date.",
                        txn_id=prior.id,
                    )
                )
                continue
        try:
            raw_price = float(_plan_value(plan, "price", 0) or 0.0)
        except (TypeError, ValueError):
            raw_price = 0.0
        if raw_price <= 0:
            results.append(
                _execution_result(
                    ticker=ticker,
                    action=action,
                    side=side,
                    status="skipped",
                    currency=currency,
                    external_id=external_id,
                    reason="Plan has no valid price.",
                )
            )
            continue

        if side == "buy" and not bool(_plan_value(plan, "accepted", True)):
            results.append(
                _execution_result(
                    ticker=ticker,
                    action=action,
                    side=side,
                    status="skipped",
                    currency=currency,
                    external_id=external_id,
                    reason="Plan not accepted (R:R below minimum).",
                )
            )
            continue

        try:
            shares = int(_plan_value(plan, "suggested_shares", 0) or 0)
        except (TypeError, ValueError):
            shares = 0
        if shares <= 0:
            results.append(
                _execution_result(
                    ticker=ticker,
                    action=action,
                    side=side,
                    status="skipped",
                    currency=currency,
                    external_id=external_id,
                    reason="Plan suggests no shares.",
                )
            )
            continue

        if side == "sell":
            held = _held_shares(ledger, acc, ticker)
            if held <= 0:
                results.append(
                    _execution_result(
                        ticker=ticker,
                        action=action,
                        side=side,
                        status="skipped",
                        currency=currency,
                        external_id=external_id,
                        reason="Not held in the paper account.",
                    )
                )
                continue
            shares = min(shares, int(held + 1e-9))
            if shares <= 0:
                results.append(
                    _execution_result(
                        ticker=ticker,
                        action=action,
                        side=side,
                        status="skipped",
                        currency=currency,
                        external_id=external_id,
                        reason="No whole shares available to sell.",
                    )
                )
                continue

        spread = slippage_bps / 10_000.0
        if currency.upper() != (acc.currency or "CAD").upper():
            spread += fx_spread_bps / 10_000.0
        exec_price = (
            raw_price * (1 + spread)
            if side == "buy"
            else raw_price * (1 - spread)
        )
        if exec_price <= 0:
            results.append(
                _execution_result(
                    ticker=ticker,
                    action=action,
                    side=side,
                    status="skipped",
                    currency=currency,
                    external_id=external_id,
                    reason="Slippage-adjusted price is not positive.",
                )
            )
            continue

        fx_rate = fx_rate_to_account(acc.currency, currency, fx_global)
        notional_account = shares * exec_price * fx_rate
        fee = notional_account * commission_bps / 10_000.0

        existing = _existing_paper_txn(acc, external_id)
        if existing is not None:
            results.append(
                _execution_result(
                    ticker=ticker,
                    action=action,
                    side=side,
                    status="duplicate",
                    shares=shares,
                    price=exec_price,
                    fee=fee,
                    notional_account=notional_account,
                    currency=currency,
                    external_id=external_id,
                    reason="Already executed for this date.",
                    txn_id=existing.id,
                )
            )
            continue

        if side == "buy":
            total_cost = notional_account + fee
            cash = float(ledger.get_cash(acc))
            if total_cost > cash + 1e-6:
                results.append(
                    _execution_result(
                        ticker=ticker,
                        action=action,
                        side=side,
                        status="skipped",
                        shares=shares,
                        price=exec_price,
                        fee=fee,
                        notional_account=notional_account,
                        currency=currency,
                        external_id=external_id,
                        reason=(
                            f"Insufficient paper cash (need {total_cost:,.2f}, "
                            f"have {cash:,.2f} {acc.currency})."
                        ),
                    )
                )
                continue

        if dry_run:
            results.append(
                _execution_result(
                    ticker=ticker,
                    action=action,
                    side=side,
                    status="would_execute",
                    shares=shares,
                    price=exec_price,
                    fee=fee,
                    notional_account=notional_account,
                    currency=currency,
                    external_id=external_id,
                    reason="Dry run.",
                )
            )
            continue

        try:
            if side == "buy":
                txn, _lot = ledger.record_buy(
                    acc,
                    ticker,
                    shares,
                    exec_price,
                    currency=currency,
                    trade_date=trade_iso,
                    fee=fee,
                    fx_rate=fx_rate,
                    external_id=external_id,
                    note=f"{note_prefix} {action}",
                )
                results.append(
                    _execution_result(
                        ticker=ticker,
                        action=action,
                        side=side,
                        status="executed",
                        shares=shares,
                        price=exec_price,
                        fee=fee,
                        notional_account=notional_account,
                        currency=currency,
                        external_id=external_id,
                        reason=f"Bought {shares} {ticker}.",
                        txn_id=txn.id,
                    )
                )
            else:
                summary = ledger.record_sell(
                    acc,
                    ticker,
                    shares,
                    exec_price,
                    currency=currency,
                    trade_date=trade_iso,
                    fee=fee,
                    fx_rate=fx_rate,
                    method=getattr(acc, "cost_basis_method", None) or "fifo",
                    external_id=external_id,
                    note=f"{note_prefix} {action}",
                )
                txn = summary["txn"]
                results.append(
                    _execution_result(
                        ticker=ticker,
                        action=action,
                        side=side,
                        status="executed",
                        shares=shares,
                        price=exec_price,
                        fee=fee,
                        notional_account=notional_account,
                        currency=currency,
                        external_id=external_id,
                        reason=f"Sold {shares} {ticker}.",
                        txn_id=txn.id,
                        realized_pnl=float(summary["realized_pnl"]),
                    )
                )
        except Exception as exc:  # noqa: BLE001 - one bad plan is isolated
            log.warning("Paper execution failed for %s %s: %s", action, ticker, exc)
            results.append(
                _execution_result(
                    ticker=ticker,
                    action=action,
                    side=side,
                    status="error",
                    shares=shares,
                    price=exec_price,
                    fee=fee,
                    notional_account=notional_account,
                    currency=currency,
                    external_id=external_id,
                    reason=str(exc),
                )
            )
    return results


# ---------------------------------------------------------------------------
# Daily shadow run
# ---------------------------------------------------------------------------


def _default_run_tickers(
    ctx: Any, include_watchlist: bool, *, remote_watchlist: bool = False
) -> list[str]:
    tickers: list[str] = []
    for raw in ctx.holdings:
        symbol = str(raw or "").strip().upper()
        if symbol and symbol not in tickers:
            tickers.append(symbol)
    if include_watchlist:
        try:
            from src.database import get_watchlist

            sources = [get_watchlist()]
        except Exception as exc:  # noqa: BLE001 - watchlist is optional
            log.debug("Paper run watchlist unavailable: %s", exc)
            sources = []
        if remote_watchlist:
            try:
                from src import brief

                sources.append(brief.fetch_brief_watchlist())
            except Exception as exc:  # noqa: BLE001 - remote mirror is optional
                log.debug("Paper run remote watchlist unavailable: %s", exc)
        for source in sources:
            for raw in source or []:
                symbol = str(raw or "").strip().upper()
                if symbol and symbol not in tickers:
                    tickers.append(symbol)
    return tickers


def _normalize_run_source(source: Any) -> str:
    text = str(source or RUN_SOURCE_TECHNICAL).strip().lower().replace("-", "_")
    aliases = {
        "technical": RUN_SOURCE_TECHNICAL,
        "shadow": RUN_SOURCE_TECHNICAL,
        "trade_plan": RUN_SOURCE_TRADE_PLAN,
        "plan": RUN_SOURCE_TRADE_PLAN,
        "trade_plans": RUN_SOURCE_TRADE_PLAN,
        "predictions": RUN_SOURCE_PREDICTIONS,
        "prediction": RUN_SOURCE_PREDICTIONS,
        "prediction_snapshot": RUN_SOURCE_PREDICTIONS,
        "quant_alg": RUN_SOURCE_PREDICTIONS,
    }
    normalized = aliases.get(text)
    if normalized is None:
        raise ValueError(
            f"Unknown paper run source {source!r}. Use 'technical', "
            "'trade-plan' or 'predictions'."
        )
    return normalized


def load_daily_trade_plans(
    run_date: Any = None,
    *,
    fetcher: Callable[[date], Iterable[Any]] | None = None,
) -> list[Any]:
    """Load the persisted daily brief trade plans for one run date.

    Plans are read from the Supabase ``trade_plans`` table by default (the
    nightly brief writes them there).  Pass *fetcher* to inject another source
    in tests or local workflows.
    """
    day = _coerce_capture_date(run_date)
    if fetcher is not None:
        raw = fetcher(day)
    else:
        from src import brief

        raw = brief.fetch_trade_plans(day)
    return list(raw or [])


def load_daily_predictions(
    run_date: Any = None,
    *,
    fetcher: Callable[[date], Iterable[Any]] | None = None,
    source: str = "auto",
) -> list[dict[str, Any]]:
    """Load imported quant-alg prediction rows for one run date.

    Rows are read from the Supabase ``predictions`` table (with local SQLite
    fallback) written by ``sync-predictions``.  Pass *fetcher* to inject
    another source in tests or local workflows.
    """
    day = _coerce_capture_date(run_date)
    if fetcher is not None:
        raw = fetcher(day)
        return [item for item in (raw or [])]
    from src import predictions

    return list(predictions.prediction_rows_for_date(day, source=source))


def aggregate_predictions(rows: Iterable[Any]) -> list[dict[str, Any]]:
    """Aggregate non-stale prediction rows into one directional consensus/ticker.

    Every non-stale row from every predictor and horizon gets one directional
    vote (``+1`` bullish, ``-1`` bearish, ``0`` no-call).  No-calls are counted
    but excluded from the denominator; ties produce no plan.  Conviction is
    ``(bullish - bearish) / (bullish + bearish) * 100`` in ``[-100, +100]`` and
    results are sorted by absolute conviction (desc) then ticker (asc).
    """
    buckets: dict[str, dict[str, Any]] = {}
    for raw in rows or []:
        getter = raw.get if isinstance(raw, Mapping) else lambda k, d=None: getattr(raw, k, d)
        ticker = str(getter("ticker", "") or "").strip().upper()
        if not ticker:
            continue
        tier = str(getter("tier", "") or "").strip().lower()
        if tier == "stale":
            continue
        try:
            direction = int(getter("direction", 0) or 0)
        except (TypeError, ValueError):
            continue
        if direction not in (-1, 0, 1):
            continue
        try:
            horizon = int(getter("horizon_days", 0) or 0)
        except (TypeError, ValueError):
            horizon = 0
        predictor = str(getter("predictor", "") or "").strip()
        bucket = buckets.setdefault(
            ticker,
            {
                "bullish": 0,
                "bearish": 0,
                "flat": 0,
                "rows": 0,
                "horizons": set(),
                "predictors": set(),
                "tiers": set(),
            },
        )
        bucket["rows"] += 1
        if direction > 0:
            bucket["bullish"] += 1
        elif direction < 0:
            bucket["bearish"] += 1
        else:
            bucket["flat"] += 1
        if horizon > 0:
            bucket["horizons"].add(horizon)
        if predictor:
            bucket["predictors"].add(predictor)
        if tier:
            bucket["tiers"].add(tier)

    consensus: list[dict[str, Any]] = []
    for ticker, bucket in buckets.items():
        directional = bucket["bullish"] + bucket["bearish"]
        if directional == 0 or bucket["bullish"] == bucket["bearish"]:
            continue
        conviction = round(
            (bucket["bullish"] - bucket["bearish"]) / directional * 100.0,
            2,
        )
        consensus.append(
            {
                "ticker": ticker,
                "direction": 1 if conviction > 0 else -1,
                "conviction": conviction,
                "bullish": bucket["bullish"],
                "bearish": bucket["bearish"],
                "flat": bucket["flat"],
                "rows": bucket["rows"],
                "horizons": sorted(bucket["horizons"]),
                "predictors": sorted(bucket["predictors"]),
                "tiers": sorted(bucket["tiers"]),
            }
        )
    consensus.sort(key=lambda item: (-abs(item["conviction"]), item["ticker"]))
    return consensus


def _prediction_plans(
    rows: Iterable[Any],
    *,
    context: Any,
    limit: int = DEFAULT_PREDICTION_PLAN_LIMIT,
    ignore_earnings_block: bool = False,
    today: date | None = None,
) -> list[Any]:
    """Turn prediction consensus into deterministic sized trade plans."""
    from src import planning

    consensus = aggregate_predictions(rows)
    if limit and limit > 0:
        consensus = consensus[: int(limit)]
    plans: list[Any] = []
    for item in consensus:
        recommendation = (
            "Add / accumulate"
            if item["direction"] > 0
            else "Reduce / consider trimming"
        )
        try:
            plan = planning.plan_ticker(
                item["ticker"],
                context=context,
                conviction=item["conviction"],
                recommendation=recommendation,
                ignore_earnings_block=ignore_earnings_block,
                today=today,
            )
        except Exception as exc:  # noqa: BLE001 - one bad ticker must not stop the run
            log.warning(
                "Could not build prediction plan for %s: %s",
                item["ticker"],
                exc,
            )
            continue
        note = (
            f"Prediction consensus {item['conviction']:+.0f} "
            f"({item['bullish']} up / {item['bearish']} down / "
            f"{item['flat']} flat; "
            f"horizons {','.join(str(h) for h in item['horizons']) or '-'}; "
            f"tiers {','.join(item['tiers']) or '-'}; "
            f"predictors {len(item['predictors'])})."
        )
        if isinstance(plan, Mapping):
            plan = dict(plan)
            existing_notes = list(plan.get("notes") or [])
            existing_notes.append(note)
            plan["notes"] = existing_notes
        else:
            notes = getattr(plan, "notes", None)
            if isinstance(notes, list):
                notes.append(note)
        plans.append(plan)
    return plans


def run_paper(
    *,
    account: str | None = None,
    tickers: Iterable[str] | None = None,
    include_watchlist: bool = True,
    dry_run: bool = False,
    trade_date: Any = None,
    ignore_earnings: bool = False,
    execute: bool = True,
    remote_watchlist: bool = False,
    source: str = RUN_SOURCE_TECHNICAL,
    plan_loader: Callable[[date], Iterable[Any]] | None = None,
    prediction_loader: Callable[[date], Iterable[Any]] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Build or load trade plans for a paper portfolio and execute them.

    ``source='technical'`` keeps the original behaviour: build deterministic
    technical plans with a paper-scoped context; ``source='trade_plan'`` loads
    the day's persisted daily brief trade plans (the Trade Plans tab) and
    mirrors them into the dedicated ``TRADE_PLAN`` paper account by default;
    ``source='predictions'`` loads the day's imported quant-alg prediction rows,
    turns the per-ticker consensus into deterministic plans and tracks them in
    the dedicated ``PREDICTIONS`` paper account by default.
    """
    from src import planning

    run_source = _normalize_run_source(source)
    trade_iso = _trade_date_iso(trade_date)
    trade_day = date.fromisoformat(trade_iso)
    warnings: list[str] = []
    _pull_paper_sync(account)
    if run_source == RUN_SOURCE_TRADE_PLAN:
        wanted = (account or DEFAULT_PLAN_PAPER_ACCOUNT).strip().upper()
        acc = get_paper_account(wanted)
        if acc is None:
            raise ValueError(
                f"No paper account '{wanted}'. "
                f"Run 'paper init --account {wanted}' first."
            )
    elif run_source == RUN_SOURCE_PREDICTIONS:
        wanted = (account or DEFAULT_PREDICTION_PAPER_ACCOUNT).strip().upper()
        acc = get_paper_account(wanted)
        if acc is None:
            raise ValueError(
                f"No paper account '{wanted}'. "
                f"Run 'paper init --account {wanted}' first."
            )
    else:
        acc = _paper_account_or_raise(account)
    ctx = planning.build_context(account=acc.name)

    if run_source == RUN_SOURCE_TRADE_PLAN:
        plans = load_daily_trade_plans(trade_day, fetcher=plan_loader)
        symbols: list[str] = []
        for plan in plans:
            symbol = str(_plan_value(plan, "ticker", "") or "").strip().upper()
            if symbol and symbol not in symbols:
                symbols.append(symbol)
        if not plans:
            warnings.append(f"No daily trade plans found for {trade_iso}.")
    elif run_source == RUN_SOURCE_PREDICTIONS:
        rows = load_daily_predictions(trade_day, fetcher=prediction_loader)
        max_plans = max(1, int(limit)) if limit else DEFAULT_PREDICTION_PLAN_LIMIT
        consensus = aggregate_predictions(rows)[:max_plans]
        symbols = [str(item["ticker"]) for item in consensus]
        plans = (
            _prediction_plans(
                rows,
                context=ctx,
                limit=max_plans,
                ignore_earnings_block=ignore_earnings,
                today=trade_day,
            )
            if rows
            else []
        )
        if not rows:
            warnings.append(f"No predictions found for {trade_iso}.")
        elif not plans:
            warnings.append(f"No directional prediction consensus for {trade_iso}.")
    else:
        explicit = []
        for raw in tickers or []:
            symbol = str(raw or "").strip().upper()
            if symbol and symbol not in explicit:
                explicit.append(symbol)
        symbols = explicit or _default_run_tickers(
            ctx, include_watchlist, remote_watchlist=remote_watchlist
        )
        plans = (
            planning.plan_tickers(
                symbols,
                context=ctx,
                ignore_earnings_block=ignore_earnings,
            )
            if symbols
            else []
        )

    is_trade_plan = run_source == RUN_SOURCE_TRADE_PLAN
    is_predictions = run_source == RUN_SOURCE_PREDICTIONS
    if is_trade_plan:
        external_id_prefix = "paper-plan"
        note_prefix = "Trade-plan paper"
    elif is_predictions:
        external_id_prefix = "paper-pred"
        note_prefix = "Prediction paper"
    else:
        external_id_prefix = "paper"
        note_prefix = "Paper shadow"
    executions = (
        execute_plans(
            plans,
            account=acc.name,
            trade_date=trade_day,
            dry_run=dry_run,
            fx_usd_cad=float(
                (ctx.snapshot or {}).get("fx_usd_cad") or ctx.fx_usd_cad or 1.35
            ),
            external_id_prefix=external_id_prefix,
            note_prefix=note_prefix,
            one_per_ticker_per_day=is_predictions,
        )
        if execute
        else []
    )
    snap = None
    if not dry_run:
        from src import portfolio

        try:
            snap = portfolio.snapshot(account_kind="paper", account=acc.name)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not build paper snapshot: %s", exc)
        if snap is not None:
            try:
                portfolio.log_paper_snapshots(
                    snap,
                    account=acc.name,
                    snapshot_date=trade_day,
                )
            except Exception as exc:  # noqa: BLE001 - snapshot logging is best effort
                log.warning("Could not log paper snapshot: %s", exc)
        _push_paper_sync(acc.name)
    return {
        "account": acc.name,
        "source": run_source,
        "trade_date": trade_iso,
        "plan_date": trade_iso if is_trade_plan else None,
        "prediction_date": trade_iso if is_predictions else None,
        "dry_run": bool(dry_run),
        "tickers": symbols,
        "warnings": warnings,
        "context": {
            "net_worth_cad": ctx.net_worth_cad,
            "cash_cad": ctx.cash_cad,
            "holdings": list(ctx.holdings.keys()),
        },
        "plans": [
            p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in plans
        ],
        "executions": executions,
        "snapshot": snap,
    }


# ---------------------------------------------------------------------------
# Status and comparison
# ---------------------------------------------------------------------------


def _paper_start_date(acc: Account, flows: list[dict[str, Any]] | None = None) -> date | None:
    dates: list[date] = []
    for flow in flows or []:
        when = flow.get("date")
        if isinstance(when, datetime):
            dates.append(when.date())
        elif isinstance(when, date):
            dates.append(when)
        elif when:
            try:
                dates.append(date.fromisoformat(str(when)[:10]))
            except ValueError:
                pass
    if acc.opened_at:
        try:
            dates.append(date.fromisoformat(str(acc.opened_at)[:10]))
        except ValueError:
            pass
    try:
        from src.ledger import Ledger

        txns = Ledger().get_transactions(acc)
        for txn in txns:
            try:
                dates.append(date.fromisoformat(str(txn.trade_date)[:10]))
            except ValueError:
                pass
    except Exception:  # noqa: BLE001 - status should stay available
        pass
    return min(dates) if dates else None


def paper_status(
    account: str | None = None,
    *,
    snap: Mapping[str, Any] | None = None,
    today: date | None = None,
    _sync: bool = True,
) -> dict[str, Any]:
    """Current paper portfolio state, track record length and eligibility.

    ``eligible`` requires at least ``paper_min_days`` of forward history AND
    a positive total return, matching the roadmap gate before any automation.
    """
    from src import performance_report as report
    from src.database import init_db

    if _sync:
        _pull_paper_sync(account)
    settings = load_paper_settings()
    init_db()
    acc = get_paper_account(account)
    if acc is None:
        return {
            "exists": False,
            "account": (account or DEFAULT_PAPER_ACCOUNT).strip().upper(),
            "benchmark": settings["paper_benchmark"],
            "min_days": settings["paper_min_days"],
        }
    if snap is None:
        from src import portfolio

        snap = portfolio.snapshot(account_kind="paper", account=acc.name)
    fx_rate = float(snap.get("fx_usd_cad") or 1.35)
    flows = report.load_external_flows(
        fx_lookup=lambda _d: fx_rate,
        account_kind="paper",
        account=acc.name,
    )
    today_date = today or market_calendar.market_today()
    start = _paper_start_date(acc, flows)
    days = max(0, (today_date - start).days) if start else 0
    min_days = int(settings["paper_min_days"])
    total_return_pct = float(snap.get("all_time_pct") or 0.0)
    curve = report.load_snapshot_curve(
        account_kind="paper", account=acc.name, end=today_date
    )
    try:
        pnl = report.load_pnl_components(
            snap=snap,
            fx=fx_rate,
            account_kind="paper",
            account=acc.name,
        )
    except Exception:  # noqa: BLE001 - status remains useful without P&L
        pnl = {}
    days_gate_met = bool(start and days >= min_days)
    return_gate_met = total_return_pct > 0
    eligible = days_gate_met and return_gate_met
    return {
        "exists": True,
        "account": acc.name,
        "currency": acc.currency,
        "kind": acc.kind,
        "start_date": start.isoformat() if start else None,
        "days": days,
        "min_days": min_days,
        "days_remaining": max(0, min_days - days),
        "days_gate_met": days_gate_met,
        "return_gate_met": return_gate_met,
        "eligible": eligible,
        "net_worth_cad": float(snap.get("net_worth") or 0.0),
        "cash_cad": float(snap.get("cash") or 0.0),
        "invested_cad": float(snap.get("invested") or 0.0),
        "cost_cad": float(snap.get("cost") or 0.0),
        "unrealized_pnl_cad": float(snap.get("return_cad") or 0.0),
        "unrealized_pnl_pct": float(snap.get("return_pct") or 0.0),
        "total_return_cad": float(snap.get("all_time_cad") or 0.0),
        "total_return_pct": total_return_pct,
        "day_chg_cad": float(snap.get("day_chg") or 0.0),
        "net_contributions_cad": sum(
            float(flow.get("amount_cad") or 0.0) for flow in flows
        ),
        "positions": list(snap.get("rows") or []),
        "pnl": pnl,
        "benchmark": settings["paper_benchmark"],
        "virtual_cash": settings["paper_virtual_cash"],
        "commission_bps": settings["paper_commission_bps"],
        "slippage_bps": settings["paper_slippage_bps"],
        "fx_spread_bps": settings["paper_fx_spread_bps"],
        "snapshot_count": len(curve),
        "snapshots_ready": len(curve) >= 2,
    }


def _coerce_capture_date(value: Any) -> date:
    if value is None:
        return market_calendar.market_today()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return market_calendar.market_today()


def _compare_metric_snapshot(result: Mapping[str, Any]) -> dict[str, Any]:
    """Scalar comparison metrics worth diffing between captures."""
    raw = result.get("comparison") or {}
    metrics: dict[str, Any] = {}
    for key, value in raw.items():
        if value is None or isinstance(value, (bool, int, float)):
            metrics[str(key)] = value
    return metrics


def _load_compare_payload(raw: Any) -> dict[str, Any]:
    try:
        data = json.loads(str(raw or "{}"))
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _current_compare_holdings(acc: Account) -> dict[str, dict[str, float]]:
    """Current paper and real share maps, without live prices or network calls."""
    from src.ledger import Ledger

    ledger = Ledger()

    def _aggregate(positions: Iterable[Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for position in positions:
            ticker = str(getattr(position, "symbol", "") or "").strip().upper()
            if not ticker:
                continue
            out[ticker] = out.get(ticker, 0.0) + float(position.shares)
        return out

    return {
        "paper": _aggregate(ledger.get_positions(acc)),
        "real": _aggregate(ledger.get_positions()),
    }


def _holdings_change(
    previous: Any, current: Any
) -> dict[str, list[dict[str, Any]]]:
    try:
        prev_map = {
            str(k).upper(): float(v)
            for k, v in (previous or {}).items()
            if str(k or "").strip()
        }
        cur_map = {
            str(k).upper(): float(v)
            for k, v in (current or {}).items()
            if str(k or "").strip()
        }
    except (AttributeError, TypeError, ValueError):
        prev_map, cur_map = {}, {}
    added = [
        {"ticker": ticker, "shares": cur_map[ticker]}
        for ticker in sorted(set(cur_map) - set(prev_map))
    ]
    removed = [
        {"ticker": ticker, "shares": prev_map[ticker]}
        for ticker in sorted(set(prev_map) - set(cur_map))
    ]
    changed = []
    for ticker in sorted(set(prev_map) & set(cur_map)):
        delta = cur_map[ticker] - prev_map[ticker]
        if abs(delta) > 1e-9:
            changed.append(
                {
                    "ticker": ticker,
                    "previous_shares": prev_map[ticker],
                    "current_shares": cur_map[ticker],
                    "delta_shares": delta,
                }
            )
    return {"added": added, "removed": removed, "changed": changed}


def _build_compare_diff(
    result: Mapping[str, Any],
    previous_row: Any | None,
    current_holdings: Mapping[str, Any],
    *,
    captured_on: date,
) -> dict[str, Any]:
    current_metrics = _compare_metric_snapshot(result)
    previous_payload = (
        _load_compare_payload(getattr(previous_row, "payload", None))
        if previous_row is not None
        else {}
    )
    previous_metrics = previous_payload.get("metrics") or {}
    if not isinstance(previous_metrics, Mapping):
        previous_metrics = {}
    metric_keys = list(
        dict.fromkeys([*current_metrics.keys(), *previous_metrics.keys()])
    )
    metrics: dict[str, dict[str, Any]] = {}
    for key in metric_keys:
        prev_val = previous_metrics.get(key)
        cur_val = current_metrics.get(key)
        delta: float | None = None
        if (
            prev_val is not None
            and cur_val is not None
            and not isinstance(prev_val, bool)
            and not isinstance(cur_val, bool)
        ):
            try:
                delta = float(cur_val) - float(prev_val)
            except (TypeError, ValueError):
                delta = None
        metrics[key] = {
            "previous": prev_val,
            "current": cur_val,
            "delta": delta,
        }
    previous_holdings = previous_payload.get("holdings") or {}
    if not isinstance(previous_holdings, Mapping):
        previous_holdings = {}
    holdings_diff = {
        "paper": _holdings_change(
            previous_holdings.get("paper"), current_holdings.get("paper")
        ),
        "real": _holdings_change(
            previous_holdings.get("real"), current_holdings.get("real")
        ),
    }
    previous_on = (
        str(getattr(previous_row, "captured_on", "") or "") or None
        if previous_row is not None
        else None
    )
    days_between = 0
    if previous_on:
        try:
            days_between = max(
                0, (captured_on - date.fromisoformat(previous_on[:10])).days
            )
        except ValueError:
            days_between = 0
    return {
        "has_previous": previous_row is not None,
        "previous_captured_on": previous_on,
        "current_captured_on": captured_on.isoformat(),
        "days_between": days_between,
        "previous_report_end": (
            getattr(previous_row, "report_end", None)
            if previous_row is not None
            else None
        ),
        "current_report_end": result.get("end"),
        "metrics": metrics,
        "holdings": holdings_diff,
    }


def _save_compare_snapshot(
    acc: Account,
    result: Mapping[str, Any],
    *,
    captured_on: date,
) -> Any:
    from src.database import PaperCompareSnapshot, db, init_db
    from src.money import utc_now_iso

    init_db()
    captured_iso = captured_on.isoformat()
    metrics = _compare_metric_snapshot(result)
    holdings = _current_compare_holdings(acc)
    payload = json.dumps(
        {"metrics": metrics, "holdings": holdings}, sort_keys=True
    )
    report_end = str(result.get("end") or "") or None
    benchmark = str(result.get("benchmark") or "") or None
    with db.atomic():
        row = PaperCompareSnapshot.get_or_none(
            (PaperCompareSnapshot.account == acc.name)
            & (PaperCompareSnapshot.captured_on == captured_iso)
        )
        if row is None:
            return PaperCompareSnapshot.create(
                account=acc.name,
                captured_on=captured_iso,
                report_end=report_end,
                benchmark=benchmark,
                payload=payload,
                captured_at=utc_now_iso(),
            )
        row.report_end = report_end
        row.benchmark = benchmark
        row.payload = payload
        row.captured_at = utc_now_iso()
        row.save()
        return row


def compare_paper(
    account: str | None = None,
    *,
    since: Any = None,
    period: str | None = "1y",
    benchmark: str | None = None,
    until: Any = None,
    price_loader: Any = None,
    fx_loader: Any = None,
    today: date | None = None,
    capture: bool = True,
    captured_on: Any = None,
) -> dict[str, Any]:
    """Compare the paper portfolio against the real portfolio and benchmark.

    Both reports are aligned to the paper account's inception (or the
    requested later start) so the comparison is over the same window.  The
    benchmark defaults to the configured ``paper_benchmark`` and is shared
    with the real report for an apples-to-apples excess return.

    By default the scalar metrics and holdings are captured in
    ``paper_compare_snapshot`` (one row per account/date) and the result
    includes a ``diff`` against the previous capture.  Pass ``capture=False``
    to compute the diff without storing a new snapshot.
    """
    from src import performance_report as report

    _pull_paper_sync(account)
    acc = _paper_account_or_raise(account)
    settings = load_paper_settings()
    bench = (benchmark or settings["paper_benchmark"] or DEFAULT_PAPER_BENCHMARK)
    bench = str(bench).strip().upper()
    today_date = today or market_calendar.market_today()
    requested_start = report.resolve_start(since, period, today=today_date)
    status = paper_status(account=acc.name, today=today_date, _sync=False)
    paper_start = (
        date.fromisoformat(status["start_date"]) if status.get("start_date") else None
    )
    if requested_start and paper_start:
        aligned_start = max(requested_start, paper_start)
    else:
        aligned_start = requested_start or paper_start
    common = dict(
        since=aligned_start,
        benchmark=bench,
        until=until,
        price_loader=price_loader,
        fx_loader=fx_loader,
        today=today_date,
    )
    paper_report = report.build_performance_report(
        account_kind="paper", account=acc.name, **common
    )
    real_report = report.build_performance_report(account_kind="real", **common)

    paper_twr = float(paper_report.get("twr") or 0.0)
    real_twr = float(real_report.get("twr") or 0.0)
    paper_bench = paper_report.get("benchmark", {}).get("total_return")
    real_bench = real_report.get("benchmark", {}).get("total_return")
    paper_pnl = paper_report.get("pnl") or {}
    real_pnl = real_report.get("pnl") or {}
    comparison = {
        "benchmark": bench,
        "paper_twr": paper_twr,
        "real_twr": real_twr,
        "paper_xirr": paper_report.get("xirr"),
        "real_xirr": real_report.get("xirr"),
        "paper_max_drawdown": paper_report.get("max_drawdown", 0.0),
        "real_max_drawdown": real_report.get("max_drawdown", 0.0),
        "benchmark_total_return": paper_bench,
        "benchmark_max_drawdown": (
            paper_report.get("benchmark") or {}
        ).get("max_drawdown"),
        "paper_excess_return": (
            paper_twr - float(paper_bench) if paper_bench is not None else None
        ),
        "real_excess_return": (
            real_twr - float(real_bench) if real_bench is not None else None
        ),
        "paper_vs_real": paper_twr - real_twr,
        "paper_net_pnl_cad": paper_pnl.get("net_pnl_cad"),
        "real_net_pnl_cad": real_pnl.get("net_pnl_cad"),
        "paper_pnl_reconciles": paper_pnl.get("reconciles"),
        "real_pnl_reconciles": real_pnl.get("reconciles"),
    }
    result = {
        "account": acc.name,
        "benchmark": bench,
        "start": paper_report.get("start"),
        "end": paper_report.get("end"),
        "days": paper_report.get("days", 0),
        "paper": paper_report,
        "real": real_report,
        "comparison": comparison,
    }

    capture_date = _coerce_capture_date(captured_on or today_date)
    captured_iso = capture_date.isoformat()
    previous_row = None
    saved = False
    try:
        from src.database import PaperCompareSnapshot, init_db

        init_db()
        previous_row = (
            PaperCompareSnapshot.select()
            .where(
                (PaperCompareSnapshot.account == acc.name)
                & (PaperCompareSnapshot.captured_on < captured_iso)
            )
            .order_by(
                PaperCompareSnapshot.captured_on.desc(),
                PaperCompareSnapshot.id.desc(),
            )
            .first()
        )
        holdings = _current_compare_holdings(acc)
        diff = _build_compare_diff(
            result,
            previous_row,
            holdings,
            captured_on=capture_date,
        )
        if capture:
            _save_compare_snapshot(acc, result, captured_on=capture_date)
            saved = True
    except Exception as exc:  # noqa: BLE001 - compare remains useful without history
        log.warning("Could not read/write paper compare snapshots: %s", exc)
        holdings = _current_compare_holdings(acc)
        diff = _build_compare_diff(
            result,
            previous_row,
            holdings,
            captured_on=capture_date,
        )
    result["capture"] = {
        "captured": bool(capture),
        "saved": bool(saved),
        "captured_on": captured_iso,
    }
    result["diff"] = diff
    if capture:
        _push_paper_sync(acc.name)
    return result


def compare_strategies(
    *,
    accounts: Iterable[str] | str | None = None,
    since: Any = None,
    period: str | None = "1y",
    benchmark: str | None = None,
    until: Any = None,
    today: date | None = None,
    sync: bool = True,
    price_loader: Any = None,
    fx_loader: Any = None,
) -> dict[str, Any]:
    """Compare all active paper strategies plus real and a benchmark together.

    Unlike :func:`compare_paper`, which aligns one paper account with the real
    portfolio, this aligns every selected paper account (by default the active
    ``PAPER``, ``TRADE_PLAN``, ``PREDICTIONS`` and any other paper strategies)
    on one common calendar window.  No compare snapshot is captured here; the
    per-account ``paper compare`` command remains responsible for its own
    day-over-day diff.
    """
    from src import paper_comparison
    from src import performance_report as report

    if sync:
        _pull_paper_sync()
    init_db()
    settings = load_paper_settings()
    bench = str(
        benchmark or settings["paper_benchmark"] or DEFAULT_PAPER_BENCHMARK
    ).strip().upper()
    today_date = today or market_calendar.market_today()
    requested_start = report.resolve_start(since, period, today=today_date)
    if isinstance(accounts, str):
        account_names = [
            part.strip().upper() for part in accounts.split(",") if part.strip()
        ]
    elif accounts is not None:
        account_names = [
            str(part).strip().upper() for part in accounts if str(part).strip()
        ]
    else:
        account_names = None
    result = paper_comparison.load_local_strategy_comparison(
        accounts=account_names,
        benchmark=bench,
        start=requested_start,
        end=until,
        price_loader=price_loader,
        fx_loader=fx_loader,
    )
    result["period"] = period
    result["requested_start"] = (
        requested_start.isoformat() if requested_start else None
    )
    return result


# ---------------------------------------------------------------------------
# Paper alert evaluation
# ---------------------------------------------------------------------------


def _paper_plan_levels(account_name: str) -> Callable[[str], dict[str, Any]]:
    """Plan-level resolver whose sizing context is the paper account."""

    def resolve(ticker: str) -> dict[str, Any]:
        from src import planning

        plan = planning.plan_ticker(
            ticker, account=account_name, fetch_lots=False
        )
        return {
            "entry_low": float(plan.entry_low),
            "entry_high": float(plan.entry_high),
            "stop": float(plan.stop),
            "target_1": float(plan.target_1),
            "target_2": float(plan.target_2),
            "rr": float(plan.rr),
            "action": plan.action,
        }

    return resolve


def paper_alerts(
    account: str | None = None,
    *,
    now: Any = None,
    quote_fn: Any = None,
    history_fn: Any = None,
    events_fn: Any = None,
    conviction_fn: Any = None,
    portfolio_fn: Any = None,
    equity_fn: Any = None,
    plan_fn: Any = None,
    limits_fn: Any = None,
    market_open_fn: Any = None,
) -> dict[str, Any]:
    """Evaluate active alert rules against the paper account (dry run only).

    Uses the same rule definitions, quote/history/conviction providers,
    market-hours guard and concentration/drawdown thresholds as
    ``alerts check``, but injects the paper snapshot, paper equity curve and
    paper-scoped plan levels.  It never persists alert events, updates real
    rule cooldowns, or sends notifications.
    """
    _pull_paper_sync(account)
    acc = _paper_account_or_raise(account)
    from src import alerts
    from src import performance_report as report
    from src import portfolio

    snap = (
        dict(portfolio_fn())
        if portfolio_fn is not None
        else portfolio.snapshot(account_kind="paper", account=acc.name)
    )
    if equity_fn is not None:
        equity_values = list(equity_fn() or [])
    else:
        curve = report.load_snapshot_curve(
            account_kind="paper", account=acc.name
        )
        equity_values = [float(row.get("net_worth") or 0.0) for row in curve]
    result = alerts.check_alerts(
        now=now,
        dry_run=True,
        pull=False,
        persist=False,
        quote_fn=quote_fn,
        history_fn=history_fn,
        events_fn=events_fn,
        conviction_fn=conviction_fn,
        portfolio_fn=lambda: snap,
        equity_fn=lambda: equity_values,
        plan_fn=plan_fn or _paper_plan_levels(acc.name),
        limits_fn=limits_fn,
        market_open_fn=market_open_fn,
    )
    result["account"] = acc.name
    result["scope"] = "paper"
    result["snapshot"] = {
        "net_worth_cad": float(snap.get("net_worth") or 0.0),
        "cash_cad": float(snap.get("cash") or 0.0),
        "invested_cad": float(snap.get("invested") or 0.0),
        "positions": len(snap.get("rows") or []),
    }
    return result
