"""Portfolio compatibility facade over the append-only ledger.

The public functions keep the dict shape used by the CLI, brief, newsletter
and advisor, but all state is now derived from :mod:`src.ledger`.
"""

from __future__ import annotations

import os
import warnings
from datetime import date
from decimal import Decimal
from typing import Optional

from src import data_client, market_calendar
from src.database import (
    Account,
    PortfolioSnapshot,
    PositionSnapshot,
    db,
    init_db,
)
from src.instruments import infer_currency
from src.ledger import Ledger, Position
from src.money import from_cents, to_cents, to_e8, utc_now_iso
from src.paper import is_paper_account, paper_accounts, real_accounts

_ONE_E8 = 100_000_000


def _ledger() -> Ledger:
    return Ledger()


def _default_account_currency(name: str) -> str:
    upper = (name or "").upper()
    if upper in ("USD", "CAD"):
        return upper
    if len(upper) == 3 and upper.isalpha():
        return upper
    return "CAD"


def _instrument_to_account_fx(
    instrument_currency: str, account_currency: str, usd_cad: float
) -> float:
    source = (instrument_currency or account_currency).upper()
    target = (account_currency or "CAD").upper()
    if source == target:
        return 1.0
    if {source, target} == {"USD", "CAD"}:
        return usd_cad if target == "CAD" else (1.0 / usd_cad if usd_cad else 1.0)
    return 1.0


def _net_contributions(account: Account) -> Decimal:
    row = db.execute_sql(
        "SELECT COALESCE(contributions_cents, 0) FROM v_net_contributions"
        " WHERE account_id = ?",
        (account.id,),
    ).fetchone()
    return from_cents(int(row[0] if row else 0))


def _baseline(account: Account) -> Decimal:
    if account.initial_cash_cents:
        return from_cents(account.initial_cash_cents)
    return _net_contributions(account)


def load(include_paper: bool = False) -> dict:
    """Return the legacy portfolio dict, derived from the ledger.

    Paper/shadow accounts (``Account.kind == 'paper'``) are excluded by
    default so every caller that thinks it is looking at the portfolio of
    record (brief, newsletter, advisor, sync) never includes virtual money.
    """
    init_db()
    ledger = _ledger()
    result: dict = {"accounts": {}}
    accounts = (
        list(Account.select().order_by(Account.name))
        if include_paper
        else real_accounts()
    )
    for acc in accounts:
        holdings = {}
        for position in ledger.get_positions(acc):
            holdings[position.symbol] = {
                "shares": float(position.shares),
                "avg_price": float(position.avg_cost),
                "currency": position.currency,
                "cost_basis": float(position.cost_basis),
                "lot_count": position.lot_count,
            }
        result["accounts"][acc.name] = {
            "holdings": holdings,
            "cash": float(ledger.get_cash(acc)),
            "initial_cash": float(from_cents(acc.initial_cash_cents)),
            "currency": acc.currency,
        }
    if not result["accounts"]:
        for name in ["USD", "CAD"]:
            result["accounts"][name] = {
                "holdings": {},
                "cash": 0.0,
                "initial_cash": 0.0,
                "currency": name,
            }
    return result


def snapshot(account_kind: str = "real", account: str | None = None) -> dict:
    """Live portfolio snapshot (all aggregate values in CAD).

    ``account_kind`` scopes the snapshot to ``"real"`` (default, excludes
    paper accounts), ``"paper"`` (shadow accounts only) or ``"all"``.
    ``account`` optionally restricts to one account name.
    """
    init_db()
    ledger = _ledger()
    fx = data_client.get_usd_to_cad()

    if account_kind == "all":
        accounts = list(Account.select().order_by(Account.name))
    elif account_kind == "paper":
        accounts = paper_accounts()
    else:
        accounts = real_accounts()
    if account:
        wanted = account.strip().upper()
        accounts = [acc for acc in accounts if acc.name == wanted]
    tickers: list[str] = []
    positions_by_account: dict[str, list[Position]] = {}
    for acc in accounts:
        positions = ledger.get_positions(acc)
        positions_by_account[acc.name] = positions
        tickers.extend(position.symbol for position in positions)
    tickers = list(dict.fromkeys(tickers))
    prices = data_client.get_current_prices_batch(tickers) if tickers else {}

    grand = {"value": 0.0, "cost": 0.0, "cash": 0.0, "initial": 0.0, "day_chg": 0.0}
    rows: list[dict] = []
    for acc in accounts:
        account_multiplier = fx if acc.currency.upper() == "USD" else 1.0
        cash_account = float(ledger.get_cash(acc))
        grand["cash"] += cash_account * account_multiplier
        grand["initial"] += float(_baseline(acc)) * account_multiplier

        for position in positions_by_account.get(acc.name, []):
            live, prev = prices.get(position.symbol, (0.0, 0.0))
            inst_fx = _instrument_to_account_fx(position.currency, acc.currency, fx)
            live_account = live * inst_fx
            prev_account = prev * inst_fx
            shares = float(position.shares)
            cost = float(position.cost_basis)
            value = shares * live_account if live_account else cost
            day_chg = (live_account - prev_account) * shares if prev_account else 0.0
            ret = value - cost
            rows.append(
                {
                    "ticker": position.symbol,
                    "account": acc.name,
                    "shares": shares,
                    "avg_price": float(position.avg_cost),
                    "price": live,
                    "price_account": live_account,
                    "currency": position.currency,
                    "day_pct": ((live - prev) / prev * 100) if (prev and live) else 0.0,
                    "day_chg_cad": day_chg * account_multiplier,
                    "value_cad": value * account_multiplier,
                    "return_pct": (ret / cost * 100) if cost else 0.0,
                    "return_cad": ret * account_multiplier,
                }
            )
            grand["value"] += value * account_multiplier
            grand["cost"] += cost * account_multiplier
            grand["day_chg"] += day_chg * account_multiplier

    net_worth = grand["value"] + grand["cash"]
    return {
        "rows": sorted(rows, key=lambda r: r["value_cad"], reverse=True),
        "net_worth": net_worth,
        "invested": grand["value"],
        "cash": grand["cash"],
        "cost": grand["cost"],
        "day_chg": grand["day_chg"],
        "day_pct": (grand["day_chg"] / (grand["value"] - grand["day_chg"]) * 100)
        if (grand["value"] - grand["day_chg"]) > 0
        else 0.0,
        "return_pct": (grand["value"] - grand["cost"]) / grand["cost"] * 100
        if grand["cost"]
        else 0.0,
        "return_cad": grand["value"] - grand["cost"],
        "all_time_pct": (net_worth - grand["initial"]) / grand["initial"] * 100
        if grand["initial"]
        else 0.0,
        "all_time_cad": net_worth - grand["initial"],
        "fx_usd_cad": fx,
    }


def save(data: dict):
    """Deprecated no-op for the old mutable JSON-shaped save.

    The ledger is the source of truth; callers must use the explicit
    ``add_position`` / ``sell_position`` / ``deposit_cash`` operations instead.
    """
    warnings.warn(
        "portfolio.save() is deprecated; the ledger is append-only. "
        "Use add_position/sell_position/deposit_cash/update_cash instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    init_db()
    for acc_name in data.get("accounts", {}):
        _ledger().ensure_account(acc_name, _default_account_currency(acc_name))


def ensure_account_exists(portfolio_data: dict, account_name: str) -> tuple[dict, str]:
    """Ensure an account exists in the dict and the ledger."""
    account_name = account_name.upper()
    if "accounts" not in portfolio_data:
        portfolio_data["accounts"] = {}
    if account_name not in portfolio_data["accounts"]:
        portfolio_data["accounts"][account_name] = {
            "holdings": {},
            "cash": 0.0,
            "initial_cash": 0.0,
            "currency": _default_account_currency(account_name),
        }
    if "initial_cash" not in portfolio_data["accounts"][account_name]:
        portfolio_data["accounts"][account_name]["initial_cash"] = 0.0
    _ledger().ensure_account(account_name, _default_account_currency(account_name))
    return portfolio_data, account_name


def _account_for_sync(account: str) -> Account | None:
    return Account.get_or_none(Account.name == (account or "").strip().upper())


def _sync_if_real(account: str):
    acc = _account_for_sync(account)
    if acc is not None and is_paper_account(acc):
        return
    _auto_sync_portfolio()


def set_initial_cash(account: str, amount: float):
    init_db()
    acc = _ledger().ensure_account(account, _default_account_currency(account))
    acc.initial_cash_cents = to_cents(amount)
    acc.save()
    if not is_paper_account(acc):
        _auto_sync_portfolio()


def deposit_cash(
    amount: float,
    currency: str,
    account: str = "CAD",
    trade_date=None,
) -> tuple[float, float]:
    """Deposit cash; returns ``(amount_in_account_currency, display_rate)``."""
    init_db()
    acc = _ledger().ensure_account(account, _default_account_currency(account))
    _, final_amount, display_rate = _ledger().record_deposit(
        acc, amount, currency, trade_date=trade_date or date.today()
    )
    if not is_paper_account(acc):
        _auto_sync_portfolio()
    return float(final_amount), float(display_rate)


def sell_position_details(
    account: str,
    ticker: str,
    shares: float,
    price: float,
    trade_date=None,
    fee: float = 0,
    fx_rate: float | None = None,
    method: str = "fifo",
    note: str | None = None,
) -> dict:
    """Sell shares and return the full ledger result (proceeds, P&L, lots)."""
    init_db()
    result = _ledger().record_sell(
        account,
        ticker,
        shares,
        price,
        trade_date=trade_date,
        fee=fee,
        fx_rate=fx_rate,
        method=method,
        note=note,
    )
    _sync_if_real(account)
    return result


def sell_position(
    account: str,
    ticker: str,
    shares: float,
    price: float,
    trade_date=None,
    fee: float = 0,
    fx_rate: float | None = None,
    note: str | None = None,
) -> tuple[float, float]:
    """Sell shares. Proceeds stay in the selling account (accounting fix)."""
    result = sell_position_details(
        account,
        ticker,
        shares,
        price,
        trade_date=trade_date,
        fee=fee,
        fx_rate=fx_rate,
        note=note,
    )
    return float(result["proceeds"]), float(result["fx_rate"])


def update_cash(account: str, amount: float, trade_date=None):
    """Set an absolute cash target by writing an adjustment transaction."""
    init_db()
    acc = _ledger().ensure_account(account, _default_account_currency(account))
    _ledger().adjust_cash(acc, amount, trade_date=trade_date or date.today())
    if not is_paper_account(acc):
        _auto_sync_portfolio()


def get_cash(account: str) -> float:
    init_db()
    try:
        acc = Account.get(Account.name == account.upper())
    except Account.DoesNotExist:
        return 0.0
    return float(_ledger().get_cash(acc))


def _auto_sync_portfolio():
    if os.getenv("STOCK_ADVISOR_NO_SYNC"):
        return
    try:
        from src import brief

        run = brief.run_brief(fetch_market=False)
        brief.persist_to_supabase(run)
    except Exception:
        pass


def add_position(
    account: str,
    ticker: str,
    shares: float,
    price: float,
    currency: Optional[str] = None,
    trade_date=None,
    fee: float = 0,
    fx_rate: float | None = None,
    note: str | None = None,
):
    init_db()
    acc = _ledger().ensure_account(account, _default_account_currency(account))
    _ledger().record_buy(
        acc,
        ticker,
        shares,
        price,
        currency=currency or infer_currency(ticker),
        trade_date=trade_date,
        fee=fee,
        fx_rate=fx_rate,
        note=note,
    )
    if not is_paper_account(acc):
        _auto_sync_portfolio()


def remove_position(
    account: str,
    ticker: str,
    shares: Optional[float] = None,
    price: Optional[float] = None,
    trade_date=None,
):
    init_db()
    if price is not None:
        if shares is None:
            holdings = get_account_holdings(account)
            position = holdings.get(ticker.upper())
            if position is None:
                raise ValueError(
                    f"Position {ticker.upper()} not found in {account.upper()} account."
                )
            shares = position["shares"]
        result = _ledger().record_sell(
            account, ticker, shares, price, trade_date=trade_date, note="Position removal"
        )
        _sync_if_real(account)
        return result
    result = _ledger().record_write_off(account, ticker, shares, trade_date=trade_date)
    _sync_if_real(account)
    return result


def get_account_holdings(account: str) -> dict:
    init_db()
    try:
        acc = Account.get(Account.name == account.upper())
    except Account.DoesNotExist:
        return {}
    return {
        position.symbol: {
            "shares": float(position.shares),
            "avg_price": float(position.avg_cost),
            "currency": position.currency,
            "cost_basis": float(position.cost_basis),
        }
        for position in _ledger().get_positions(acc)
    }


def _write_account_snapshot(acc: Account, snap: dict, today: str) -> None:
    """Upsert the per-account + per-position daily snapshot rows for *acc*."""
    ledger = _ledger()
    fx = snap["fx_usd_cad"]
    fx_e8 = to_e8(fx)
    rows_by_account: dict[str, list[dict]] = {}
    for row in snap.get("rows") or []:
        rows_by_account.setdefault(row["account"], []).append(row)
    account_multiplier = fx if acc.currency.upper() == "USD" else 1.0
    cash_cad = float(ledger.get_cash(acc)) * account_multiplier
    acc_rows = rows_by_account.get(acc.name, [])
    invested = sum(r["value_cad"] for r in acc_rows)
    cost = sum(r["value_cad"] - r["return_cad"] for r in acc_rows)
    day = sum(r["day_chg_cad"] for r in acc_rows)
    snapshot_row, _ = PortfolioSnapshot.get_or_create(
        snapshot_date=today,
        account=acc,
        defaults={
            "net_worth_cents": to_cents(invested + cash_cad),
            "invested_cents": to_cents(invested),
            "cash_cents": to_cents(cash_cad),
            "cost_basis_cents": to_cents(cost),
            "day_change_cents": to_cents(day),
            "fx_rate_e8": fx_e8,
        },
    )
    snapshot_row.net_worth_cents = to_cents(invested + cash_cad)
    snapshot_row.invested_cents = to_cents(invested)
    snapshot_row.cash_cents = to_cents(cash_cad)
    snapshot_row.cost_basis_cents = to_cents(cost)
    snapshot_row.day_change_cents = to_cents(day)
    snapshot_row.fx_rate_e8 = fx_e8
    snapshot_row.created_at = utc_now_iso()
    snapshot_row.save()

    total_value = invested or 1.0
    for position in ledger.get_positions(acc):
        row = next((r for r in acc_rows if r["ticker"] == position.symbol), None)
        value_cad = row["value_cad"] if row else float(position.cost_basis) * account_multiplier
        cost_cad = value_cad - (row["return_cad"] if row else 0.0)
        pos_snap, _ = PositionSnapshot.get_or_create(
            snapshot=snapshot_row,
            account=acc,
            instrument=position.instrument_id,
            defaults={},
        )
        pos_snap.shares_micros = position.shares_micros
        pos_snap.price_cents = to_cents(row["price_account"]) if row else None
        pos_snap.value_cents = to_cents(value_cad)
        pos_snap.cost_basis_cents = to_cents(cost_cad)
        pos_snap.unrealized_pnl_cents = to_cents(value_cad - cost_cad)
        pos_snap.weight_e6 = int(round(value_cad / total_value * 1_000_000))
        pos_snap.save()


def log_paper_snapshots(
    snap: dict | None = None,
    *,
    account: str | Account | None = None,
    snapshot_date=None,
) -> dict | None:
    """Log per-account daily snapshots for paper accounts only.

    Paper snapshots never touch the aggregate (``account IS NULL``) series, so
    real net-worth history and performance reports stay clean.  Pass
    ``account`` to write only one paper account and ``snapshot_date`` to stamp
    a historical or simulated run on its trade date.
    """
    init_db()
    accounts = paper_accounts()
    if account is not None:
        wanted = (
            account.strip().upper()
            if isinstance(account, str)
            else str(getattr(account, "name", "") or "").strip().upper()
        )
        accounts = [acc for acc in accounts if acc.name == wanted]
    if not accounts:
        return None
    if snapshot_date is None:
        day = market_calendar.market_today().isoformat()
    elif hasattr(snapshot_date, "isoformat"):
        day = snapshot_date.isoformat()[:10]
    else:
        day = str(snapshot_date)[:10]
    if snap is None:
        # Build a scoped snapshot per account so multiple paper strategies
        # (e.g. PAPER plus TRADE_PLAN) never record each other's holdings/value.
        last_snap = None
        for acc in accounts:
            paper_snap = snapshot(account_kind="paper", account=acc.name)
            _write_account_snapshot(acc, paper_snap, day)
            last_snap = paper_snap
        return last_snap
    for acc in accounts:
        _write_account_snapshot(acc, snap, day)
    return snap


def log_net_worth(snap: dict | None = None):
    """Write an aggregate + per-account + per-position daily snapshot.

    The aggregate and real account rows use *snap* (real portfolio only);
    paper accounts get their own per-account snapshot rows without touching
    the aggregate net-worth series.
    """
    init_db()
    snap = snap if snap is not None else snapshot()
    today = market_calendar.market_today().isoformat()
    fx = snap["fx_usd_cad"]
    fx_e8 = to_e8(fx)

    aggregate, _ = PortfolioSnapshot.get_or_create(
        snapshot_date=today,
        account=None,
        defaults={
            "net_worth_cents": to_cents(snap["net_worth"]),
            "invested_cents": to_cents(snap["invested"]),
            "cash_cents": to_cents(snap["cash"]),
            "cost_basis_cents": to_cents(snap["cost"]),
            "day_change_cents": to_cents(snap["day_chg"]),
            "fx_rate_e8": fx_e8,
        },
    )
    aggregate.net_worth_cents = to_cents(snap["net_worth"])
    aggregate.invested_cents = to_cents(snap["invested"])
    aggregate.cash_cents = to_cents(snap["cash"])
    aggregate.cost_basis_cents = to_cents(snap["cost"])
    aggregate.day_change_cents = to_cents(snap["day_chg"])
    aggregate.fx_rate_e8 = fx_e8
    aggregate.save()

    for acc in real_accounts():
        _write_account_snapshot(acc, snap, today)
    try:
        log_paper_snapshots()
    except Exception:
        pass


def log_daily_snapshot() -> dict | None:
    """Log today's snapshot when the local ledger has anything to track.

    Called automatically from the nightly brief (and newsletter) so the
    ``portfolio_snapshot`` history used by TWR/XIRR grows every trading day.
    Returns ``None`` without writing when the local database is empty (e.g. a
    fresh CI runner), avoiding meaningless $0 snapshots.  Paper accounts are
    logged separately via per-account rows only.  Returns the real snapshot
    when one was written (or ``None``).
    """
    init_db()
    if not real_accounts() and not paper_accounts():
        return None
    snap = None
    if real_accounts():
        snap = snapshot()
    if snap is not None and (snap["rows"] or float(snap.get("net_worth") or 0.0) > 0):
        log_net_worth(snap)
        return snap
    if paper_accounts():
        try:
            log_paper_snapshots()
        except Exception:
            pass
    return None


def get_history() -> dict:
    init_db()
    query = (
        PortfolioSnapshot.select()
        .where(PortfolioSnapshot.account.is_null(True))
        .order_by(PortfolioSnapshot.snapshot_date)
    )
    return {
        str(snapshot.snapshot_date): float(from_cents(snapshot.net_worth_cents))
        for snapshot in query
    }
