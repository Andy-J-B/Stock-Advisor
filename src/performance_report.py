"""Build portfolio performance and attribution reports from the local ledger.

The pure math lives in :mod:`src.services.performance`.  This module gathers
the inputs (daily portfolio snapshots, investor cash flows, ledger P&L, price
bars and FX rates), keeps every network call best-effort, and returns plain
dicts that the CLI, newsletter and tests can consume.
"""

from __future__ import annotations

import logging
import os
from datetime import date, datetime, timedelta
from statistics import mean
from typing import Any, Callable, Iterable, Mapping

from src.instruments import infer_currency
from src.paper import PAPER_KIND, PAPER_KINDS, is_paper_account, is_paper_kind, paper_accounts
from src.services import performance as perf

log = logging.getLogger(__name__)

DEFAULT_US_BENCHMARK = "VFV.TO"
DEFAULT_CA_BENCHMARK = "XIU.TO"
VALID_BENCHMARK_ALIASES = ("", "auto", "blended", "default")


def default_us_benchmark() -> str:
    return (os.getenv("STOCK_ADVISOR_US_BENCHMARK") or DEFAULT_US_BENCHMARK).upper()


def default_ca_benchmark() -> str:
    return (os.getenv("STOCK_ADVISOR_CA_BENCHMARK") or DEFAULT_CA_BENCHMARK).upper()


def _to_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def parse_period(period: str | None, today: date | None = None) -> date | None:
    """Convert ``1y`` / ``6m`` / ``30d`` / ``ytd`` / ``max`` into a start date."""
    if period is None:
        return None
    text = str(period).strip().lower()
    if not text or text in ("max", "all", "inception"):
        return None
    today = today or date.today()
    if text == "ytd":
        return date(today.year, 1, 1)
    unit = text[-1]
    try:
        amount = int(text[:-1])
    except ValueError:
        raise ValueError(f"Invalid period '{period}'. Use e.g. 30d, 6m, 1y, ytd, max.") from None
    if amount <= 0:
        raise ValueError(f"Period must be positive, got '{period}'.")
    if unit == "d":
        return today - timedelta(days=amount)
    if unit == "w":
        return today - timedelta(days=7 * amount)
    if unit == "m":
        return today - timedelta(days=30 * amount)
    if unit == "y":
        try:
            return today.replace(year=today.year - amount)
        except ValueError:  # Feb 29
            return today - timedelta(days=365 * amount)
    raise ValueError(f"Invalid period '{period}'. Use e.g. 30d, 6m, 1y, ytd, max.")


def resolve_start(
    since: date | str | None = None,
    period: str | None = None,
    today: date | None = None,
) -> date | None:
    if since:
        return _to_date(since)
    return parse_period(period, today=today)


def _safe_fx() -> float:
    try:
        from src import data_client

        return float(data_client.get_usd_to_cad())
    except Exception:
        return 1.35


def _account_multiplier(currency: str | None, fx: float) -> float:
    return fx if (currency or "CAD").upper() == "USD" else 1.0


# ---------------------------------------------------------------------------
# Local ledger / snapshot loaders
# ---------------------------------------------------------------------------


def _scope_accounts(
    account_kind: str = "real", account: str | None = None
) -> list[Any] | None:
    """Accounts selected by a report scope, or None for the real aggregate."""
    from src.database import Account, init_db

    init_db()
    if account:
        row = Account.get_or_none(Account.name == str(account).strip().upper())
        return [row] if row is not None else []
    if str(account_kind or "real").strip().lower() == "paper":
        return paper_accounts()
    return None


def _scope_snapshot(account_kind: str = "real", account: str | None = None) -> dict[str, Any]:
    """Live snapshot matching a report scope (real aggregate or paper)."""
    from src import portfolio

    if account or str(account_kind or "real").strip().lower() == "paper":
        kind = "paper" if str(account_kind or "").strip().lower() == "paper" else "real"
        return portfolio.snapshot(account_kind=kind, account=account)
    return portfolio.snapshot()


def load_snapshot_curve(
    start: date | None = None,
    end: date | None = None,
    *,
    include_cash: bool = True,
    account_kind: str = "real",
    account: str | None = None,
) -> list[dict[str, Any]]:
    """Aggregate daily ``portfolio_snapshot`` rows (CAD).

    Defaults to the real aggregate series (``account IS NULL``).  Pass
    ``account_kind="paper"`` (optionally with ``account=``) to read the
    per-account shadow snapshots instead.
    """
    from src.database import PortfolioSnapshot, init_db
    from src.money import from_cents, from_e8

    init_db()
    scoped = _scope_accounts(account_kind, account)
    if scoped is None:
        query = PortfolioSnapshot.select().where(
            PortfolioSnapshot.account.is_null(True)
        )
    else:
        if not scoped:
            return []
        query = PortfolioSnapshot.select().where(
            PortfolioSnapshot.account.in_(scoped)
        )
    if start:
        query = query.where(PortfolioSnapshot.snapshot_date >= start.isoformat())
    if end:
        query = query.where(PortfolioSnapshot.snapshot_date <= end.isoformat())
    rows = list(query.order_by(PortfolioSnapshot.snapshot_date, PortfolioSnapshot.id))
    by_date: dict[date, dict[str, Any]] = {}
    for row in rows:
        when = _to_date(row.snapshot_date)
        item = by_date.get(when)
        if item is None:
            item = {
                "date": when,
                "net_worth_cents": 0,
                "cash_cents": 0,
                "invested_cents": 0,
                "fx_rate": float(from_e8(row.fx_rate_e8)),
            }
            by_date[when] = item
        if scoped is None:
            # Aggregate rows already cover the whole real portfolio.
            item["net_worth_cents"] = int(row.net_worth_cents or 0)
            item["cash_cents"] = int(row.cash_cents or 0)
            item["invested_cents"] = int(row.invested_cents or 0)
            item["fx_rate"] = float(from_e8(row.fx_rate_e8))
        else:
            item["net_worth_cents"] += int(row.net_worth_cents or 0)
            item["cash_cents"] += int(row.cash_cents or 0)
            item["invested_cents"] += int(row.invested_cents or 0)
    out: list[dict[str, Any]] = []
    for when in sorted(by_date):
        item = by_date[when]
        entry = {
            "date": when,
            "net_worth": float(from_cents(item["net_worth_cents"])),
            "cash": float(from_cents(item["cash_cents"])),
            "invested": float(from_cents(item["invested_cents"])),
            "fx_rate": item["fx_rate"],
        }
        if not include_cash:
            entry["net_worth"] = entry["invested"]
        out.append(entry)
    return out


def _fx_lookup_builder(
    snapshots: Iterable[Mapping[str, Any]] | None,
    fallback: float,
) -> Callable[[Any], float]:
    points: list[tuple[date, float]] = []
    for row in snapshots or []:
        rate = row.get("fx_rate") if isinstance(row, Mapping) else None
        when = row.get("date") if isinstance(row, Mapping) else None
        if when is not None and rate:
            points.append((_to_date(when), float(rate)))
    points.sort(key=lambda item: item[0])
    if not points:
        return lambda _d: fallback

    def lookup(raw: Any) -> float:
        when = _to_date(raw)
        chosen = fallback
        for d, rate in points:
            if d <= when:
                chosen = rate
            else:
                break
        return chosen

    return lookup


def load_external_flows(
    start: date | None = None,
    end: date | None = None,
    *,
    fx_lookup: Callable[[Any], float] | None = None,
    account_kind: str = "real",
    account: str | None = None,
) -> list[dict[str, Any]]:
    """Investor cash flows (deposits/withdrawals) converted to CAD.

    ``amount_cad`` is positive for money contributed to the portfolio and
    negative for money withdrawn.  ``opening`` transactions are ledger
    baselines (migration/current-balance seeds), not external contributions:
    the opening cash does not represent migrated holdings, and snapshot
    valuations already include it.
    """
    from src.database import Account, Transaction, init_db
    from src.money import from_cents

    init_db()
    snapshots = load_snapshot_curve(end=end) if fx_lookup is None else []
    lookup = fx_lookup or _fx_lookup_builder(snapshots, _safe_fx())
    condition = Transaction.type.in_(["deposit", "withdrawal"])
    if account:
        condition = condition & (Account.name == str(account).strip().upper())
    elif str(account_kind or "real").strip().lower() == "paper":
        condition = condition & (Account.kind == PAPER_KIND)
    else:
        condition = condition & (Account.kind.not_in(list(PAPER_KINDS)))
    query = Transaction.select(Transaction, Account).join(Account).where(condition)
    if start:
        query = query.where(Transaction.trade_date >= start.isoformat())
    if end:
        query = query.where(Transaction.trade_date <= end.isoformat())
    out: list[dict[str, Any]] = []
    for txn in query.order_by(Transaction.trade_date, Transaction.id):
        account = txn.account
        amount_acc = float(from_cents(txn.cash_delta_cents))
        multiplier = _account_multiplier(account.currency, lookup(txn.trade_date))
        out.append(
            {
                "date": _to_date(txn.trade_date),
                "amount_cad": amount_acc * multiplier,
                "type": txn.type,
                "account": account.name,
                "currency": account.currency,
            }
        )
    return out


def _normalize_flows(
    flows: Iterable[Any] | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in flows or []:
        if isinstance(item, Mapping):
            amount = item.get("amount_cad", item.get("amount", 0.0))
            when = item.get("date")
            kind = item.get("type", "flow")
            account = item.get("account")
        else:
            when, amount = item
            kind, account = "flow", None
        if str(kind or "").lower() == "opening":
            continue
        if not amount:
            continue
        out.append(
            {
                "date": _to_date(when),
                "amount_cad": float(amount),
                "type": kind,
                "account": account,
            }
        )
    out.sort(key=lambda row: row["date"])
    return out


def load_pnl_components(
    start: date | str | None = None,
    end: date | str | None = None,
    *,
    snap: Mapping[str, Any] | None = None,
    fx: float | None = None,
    account_kind: str = "real",
    account: str | None = None,
) -> dict[str, Any]:
    """Realized + unrealized + dividends - fees, reconciled to the ledger.

    Realized and unrealized values are reported net (as stored in the ledger,
    with buy fees embedded in cost basis and sell fees netted from proceeds).
    Gross components are reconstructed by allocating those fees back out so
    the decomposition ``gross realized + gross unrealized + dividends - fees``
    equals the ledger's net P&L within rounding.
    """
    from src.database import Account, db, init_db
    from src.money import from_cents

    init_db()
    start_date = _to_date(start) if start else None
    end_date = _to_date(end) if end else None

    snap_data = dict(snap) if snap is not None else None
    if snap_data is None:
        try:
            snap_data = _scope_snapshot(account_kind=account_kind, account=account)
        except Exception as exc:
            log.warning("Portfolio snapshot unavailable for P&L decomposition: %s", exc)
            snap_data = None

    fx_current = float(fx or (snap_data or {}).get("fx_usd_cad") or _safe_fx())
    accounts = {acc.id: acc for acc in Account.select()}
    if account:
        wanted = str(account).strip().upper()
        target_ids = {
            acc.id for acc in accounts.values() if acc.name == wanted
        }
    elif str(account_kind or "real").strip().lower() == "paper":
        target_ids = {
            acc.id
            for acc in accounts.values()
            if str(acc.kind or "").strip().lower() == PAPER_KIND
        }
    else:
        target_ids = {
            acc.id for acc in accounts.values() if not is_paper_kind(acc.kind)
        }

    def multiplier(account_id: int) -> float:
        acc = accounts.get(account_id)
        return _account_multiplier(acc.currency if acc else "CAD", fx_current)

    # --- Realized gross / net from disposals ---
    sql = (
        "SELECT d.account_id, d.quantity_micros, d.realized_pnl_cents,"
        " d.realized_at, l.fee_cents_account, l.original_quantity_micros,"
        " t.fee_cents, t.quantity_micros"
        " FROM lot_disposal d"
        " JOIN lot l ON l.id = d.lot_id"
        " JOIN txn t ON t.id = d.sell_txn_id"
    )
    where: list[str] = []
    params: list[Any] = []
    if start_date:
        where.append("d.realized_at >= ?")
        params.append(start_date.isoformat())
    if end_date:
        where.append("d.realized_at <= ?")
        params.append(end_date.isoformat())
    if where:
        sql += " WHERE " + " AND ".join(where)
    rows = db.execute_sql(sql, params).fetchall()

    net_realized_cad = 0.0
    gross_realized_cad = 0.0
    disposal_fees_cad = 0.0
    for (
        account_id,
        qty_micros,
        realized_cents,
        _realized_at,
        lot_fee_cents,
        lot_orig_qty_micros,
        sell_fee_cents,
        sell_qty_micros,
    ) in rows:
        if int(account_id) not in target_ids:
            continue
        mult = multiplier(int(account_id))
        net_cents = int(realized_cents or 0)
        qty = int(qty_micros or 0)
        buy_fee_alloc = 0
        if lot_fee_cents and lot_orig_qty_micros:
            buy_fee_alloc = round(int(lot_fee_cents) * qty / int(lot_orig_qty_micros))
        sell_fee_alloc = 0
        if sell_fee_cents and sell_qty_micros:
            sell_fee_alloc = round(int(sell_fee_cents) * qty / int(sell_qty_micros))
        net_realized_cad += float(from_cents(net_cents)) * mult
        gross_realized_cad += float(
            from_cents(net_cents + buy_fee_alloc + sell_fee_alloc)
        ) * mult
        disposal_fees_cad += float(
            from_cents(buy_fee_alloc + sell_fee_alloc)
        ) * mult

    # --- Dividends (net of withholding) ---
    div_sql = "SELECT account_id, SUM(net_cents), SUM(withholding_cents) FROM dividend"
    div_where: list[str] = []
    div_params: list[Any] = []
    if start_date:
        div_where.append("pay_date >= ?")
        div_params.append(start_date.isoformat())
    if end_date:
        div_where.append("pay_date <= ?")
        div_params.append(end_date.isoformat())
    if div_where:
        div_sql += " WHERE " + " AND ".join(div_where)
    div_sql += " GROUP BY account_id"
    dividends_cad = 0.0
    withholding_cad = 0.0
    for account_id, net_sum, withhold_sum in db.execute_sql(div_sql, div_params).fetchall():
        if int(account_id) not in target_ids:
            continue
        mult = multiplier(int(account_id))
        dividends_cad += float(from_cents(int(net_sum or 0))) * mult
        withholding_cad += float(from_cents(int(withhold_sum or 0))) * mult

    # --- Open buy fees still embedded in remaining cost basis ---
    open_fees_cad = 0.0
    for account_id, fee_cents, remaining_qty, original_qty in db.execute_sql(
        "SELECT account_id, fee_cents_account, remaining_quantity_micros,"
        " original_quantity_micros FROM lot"
        " WHERE remaining_quantity_micros > 0 AND fee_cents_account > 0"
    ).fetchall():
        if int(account_id) not in target_ids or not original_qty:
            continue
        allocated = round(int(fee_cents) * int(remaining_qty) / int(original_qty))
        open_fees_cad += float(from_cents(allocated)) * multiplier(
            int(account_id)
        )

    # --- Unrealized P&L (net from snapshot/latest position snapshots) ---
    net_unrealized_cad: float | None = None
    if snap_data is not None and snap_data.get("rows") is not None:
        net_unrealized_cad = sum(
            float(row.get("return_cad") or 0.0)
            for row in snap_data.get("rows") or []
        )
    elif target_ids:
        id_placeholders = ", ".join("?" for _ in target_ids)
        id_params = tuple(sorted(target_ids))
        latest = db.execute_sql(
            "SELECT COALESCE(SUM(ps.unrealized_pnl_cents), 0)"
            " FROM position_snapshot ps"
            " JOIN portfolio_snapshot p ON p.id = ps.snapshot_id"
            f" WHERE ps.account_id IN ({id_placeholders})"
            "   AND p.account_id IS NOT NULL AND p.snapshot_date = ("
            "     SELECT MAX(p2.snapshot_date) FROM portfolio_snapshot p2"
            f"     WHERE p2.account_id IN ({id_placeholders}))",
            id_params + id_params,
        ).fetchone()
        if latest is not None and latest[0]:
            net_unrealized_cad = float(from_cents(int(latest[0])))
    if net_unrealized_cad is None:
        net_unrealized_cad = 0.0

    gross_unrealized_cad = net_unrealized_cad + open_fees_cad
    # Fees embedded in the reported components (disposal fee allocations plus
    # open buy fees still in cost basis).  This keeps the decomposition exactly
    # reconciled to the net ledger figures even for a partial date window.
    fees_cad = disposal_fees_cad + open_fees_cad
    decomposition = perf.pnl_decomposition(
        realized_pnl=gross_realized_cad,
        unrealized_pnl=gross_unrealized_cad,
        dividends=dividends_cad,
        fees=fees_cad,
    )
    net_pnl_cad = net_realized_cad + net_unrealized_cad + dividends_cad
    difference = decomposition["total_pnl"] - net_pnl_cad
    return {
        "realized_pnl_cad": net_realized_cad,
        "unrealized_pnl_cad": net_unrealized_cad,
        "dividends_cad": dividends_cad,
        "withholding_cad": withholding_cad,
        "fees_cad": fees_cad,
        "gross_realized_pnl_cad": gross_realized_cad,
        "gross_unrealized_pnl_cad": gross_unrealized_cad,
        "open_buy_fees_cad": open_fees_cad,
        "total_pnl_cad": decomposition["total_pnl"],
        "net_pnl_cad": net_pnl_cad,
        "difference_cad": difference,
        "reconciles": abs(difference) <= 0.05,
    }


# ---------------------------------------------------------------------------
# Market data loaders
# ---------------------------------------------------------------------------


def _period_for_window(start: date, end: date) -> str:
    days = max(1, (end - start).days)
    if days > 5 * 365:
        return "10y"
    if days > 2 * 365:
        return "5y"
    if days > 365:
        return "2y"
    return "1y"


def default_price_loader(
    ticker: str, start: date, end: date
) -> list[tuple[date, float]]:
    """Load daily closes from Supabase/local bars, falling back to live."""
    try:
        from src import track_record

        bars = track_record.load_price_bars(
            [ticker],
            start,
            end,
            source="auto",
            allow_live=True,
            log_missing=False,
        )
        points = [
            (bar.date, float(bar.close))
            for bar in bars.get(ticker, [])
            if bar.close is not None
        ]
        if points:
            return points
    except Exception as exc:
        log.debug("Stored price bars failed for %s: %s", ticker, exc)
    try:
        from src import data_client

        frame = data_client.get_price_history(
            ticker, period=_period_for_window(start, end)
        )
        if frame is None or frame.empty or "Close" not in frame.columns:
            return []
        points: list[tuple[date, float]] = []
        for idx, value in frame["Close"].items():
            if value is None:
                continue
            try:
                points.append((_to_date(idx), float(value)))
            except (TypeError, ValueError):
                continue
        points.sort(key=lambda item: item[0])
        return points
    except Exception as exc:
        log.debug("Live price fetch failed for %s: %s", ticker, exc)
        return []


def default_fx_loader(start: date, end: date) -> list[tuple[date, float]]:
    """USD/CAD daily closes from the FX table, then live yfinance fallback."""
    points: list[tuple[date, float]] = []
    try:
        from src.database import FxRate, init_db
        from src.money import from_e8

        init_db()
        query = (
            FxRate.select()
            .where(
                (FxRate.base == "USD")
                & (FxRate.quote == "CAD")
                & (FxRate.date >= start.isoformat())
                & (FxRate.date <= end.isoformat())
            )
            .order_by(FxRate.date)
        )
        points = [(_to_date(row.date), float(from_e8(row.rate_e8))) for row in query]
    except Exception as exc:
        log.debug("Stored FX series unavailable: %s", exc)
    if points:
        return points
    try:
        from src import data_client

        frame = data_client.get_price_history(
            "CAD=X", period=_period_for_window(start, end)
        )
        if frame is not None and not frame.empty and "Close" in frame.columns:
            for idx, value in frame["Close"].items():
                if value is None:
                    continue
                try:
                    points.append((_to_date(idx), float(value)))
                except (TypeError, ValueError):
                    continue
    except Exception as exc:
        log.debug("Live FX series failed: %s", exc)
    if not points:
        rate = _safe_fx()
        if rate > 0:
            points = [(start, rate), (end, rate)]
    points.sort(key=lambda item: item[0])
    return points


# ---------------------------------------------------------------------------
# Exposure / benchmark helpers
# ---------------------------------------------------------------------------


def currency_exposure_from_snap(
    snap: Mapping[str, Any] | None,
    fx: float | None = None,
    *,
    account_kind: str = "real",
    account: str | None = None,
) -> dict[str, float]:
    """CAD value exposure by currency from a portfolio snapshot.

    Holdings use their instrument currency; cash is split across USD/CAD
    accounts when local accounts exist, otherwise treated as CAD.
    """
    if not snap:
        return {}
    fx_rate = float(fx or snap.get("fx_usd_cad") or _safe_fx())
    net_worth = float(snap.get("net_worth") or 0.0)
    total_cash = float(snap.get("cash") or 0.0)
    exposure: dict[str, float] = {"USD": 0.0, "CAD": 0.0}
    for row in snap.get("rows") or []:
        currency = str(row.get("currency") or infer_currency(row.get("ticker"))).upper()
        key = "USD" if currency == "USD" else "CAD"
        exposure[key] += float(row.get("value_cad") or 0.0)
    usd_cash_cad = 0.0
    try:
        from src.database import Account, init_db
        from src.ledger import Ledger

        init_db()
        ledger = Ledger()
        if account:
            cash_accounts = Account.select().where(
                Account.name == str(account).strip().upper()
            )
        elif str(account_kind or "real").strip().lower() == "paper":
            cash_accounts = Account.select().where(Account.kind == PAPER_KIND)
        else:
            cash_accounts = Account.select().where(
                Account.kind.not_in(list(PAPER_KINDS))
            )
        for cash_account in cash_accounts:
            if (cash_account.currency or "CAD").upper() == "USD":
                usd_cash_cad += float(ledger.get_cash(cash_account)) * fx_rate
    except Exception:
        usd_cash_cad = 0.0
    if total_cash > 0:
        usd_cash_cad = min(max(usd_cash_cad, 0.0), total_cash)
        exposure["USD"] += usd_cash_cad
        exposure["CAD"] += total_cash - usd_cash_cad
    if net_worth > 0:
        return {k: v / net_worth for k, v in exposure.items() if v}
    # Snapshot without net worth: fall back to relative shares.
    total = sum(exposure.values())
    if total > 0:
        return {k: v / total for k, v in exposure.items() if v}
    return {}


def _exposure_from_db(
    account_kind: str = "real", account: str | None = None
) -> dict[str, float]:
    """Currency exposure from the latest stored snapshot items."""
    try:
        from src.database import (
            Account,
            Instrument,
            PortfolioSnapshot,
            PositionSnapshot,
            init_db,
        )
        from src.money import from_cents

        init_db()
        scoped = _scope_accounts(account_kind, account)
        if scoped is None:
            latest = (
                PortfolioSnapshot.select()
                .where(PortfolioSnapshot.account.is_null(True))
                .order_by(PortfolioSnapshot.snapshot_date.desc())
                .first()
            )
            if not latest:
                return {}
            latest_date = latest.snapshot_date
            total = float(from_cents(latest.net_worth_cents))
            cash = float(from_cents(latest.cash_cents))
            pos_account_ids = [
                row.id
                for row in Account.select(Account.id).where(
                    Account.kind.not_in(list(PAPER_KINDS))
                )
            ]
        else:
            if not scoped:
                return {}
            rows = list(
                PortfolioSnapshot.select()
                .where(PortfolioSnapshot.account.in_(scoped))
                .order_by(PortfolioSnapshot.snapshot_date.desc(), PortfolioSnapshot.id.desc())
            )
            if not rows:
                return {}
            latest_date = rows[0].snapshot_date
            rows_at = [r for r in rows if r.snapshot_date == latest_date]
            total = sum(float(from_cents(r.net_worth_cents)) for r in rows_at)
            cash = sum(float(from_cents(r.cash_cents)) for r in rows_at)
            pos_account_ids = [acc.id for acc in scoped]
        if total <= 0:
            return {}
        exposure: dict[str, float] = {"CAD": cash}
        if not pos_account_ids:
            return {k: v / total for k, v in exposure.items() if v > 0}
        query = (
            PositionSnapshot.select(PositionSnapshot, Instrument)
            .join(Instrument)
            .join(PortfolioSnapshot)
            .where(
                (PortfolioSnapshot.snapshot_date == latest_date)
                & (PortfolioSnapshot.account.is_null(False))
                & (PositionSnapshot.account.in_(pos_account_ids))
            )
        )
        for pos in query:
            currency = "USD" if (pos.instrument.currency or "").upper() == "USD" else "CAD"
            exposure[currency] = exposure.get(currency, 0.0) + float(
                from_cents(pos.value_cents or 0)
            )
        return {k: v / total for k, v in exposure.items() if v > 0}
    except Exception:
        return {}


def choose_benchmarks(
    benchmark: str | None,
    exposure_weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Pick a single benchmark or a currency-weighted blend of US + CA ETFs."""
    text = (benchmark or "").strip()
    if text and text.lower() not in VALID_BENCHMARK_ALIASES:
        symbol = text.upper()
        return {
            "label": symbol,
            "weights": {symbol: 1.0},
            "blended": False,
            "explicit": True,
        }
    exposure = exposure_weights or {}
    usd = max(0.0, float(exposure.get("USD", 0.0)))
    cad = max(0.0, float(exposure.get("CAD", 0.0)))
    if usd > 0 and cad <= 0:
        symbol = default_us_benchmark()
        return {"label": symbol, "weights": {symbol: 1.0}, "blended": False, "explicit": False}
    if cad > 0 and usd <= 0:
        symbol = default_ca_benchmark()
        return {"label": symbol, "weights": {symbol: 1.0}, "blended": False, "explicit": False}
    if usd <= 0 and cad <= 0:
        symbol = default_ca_benchmark()
        return {"label": symbol, "weights": {symbol: 1.0}, "blended": False, "explicit": False}
    total = usd + cad
    weights = {
        default_us_benchmark(): usd / total,
        default_ca_benchmark(): cad / total,
    }
    label = "Blended (" + ", ".join(
        f"{sym} {weight:.0%}" for sym, weight in weights.items()
    ) + ")"
    return {"label": label, "weights": weights, "blended": True, "explicit": False}


def _benchmark_base_and_points(
    curve: list[tuple[date, float]], start: date, end: date
) -> tuple[float | None, list[tuple[date, float]]]:
    clean = perf._clean_series(curve)
    if not clean:
        return None, []
    base_idx = None
    for i, (when, _value) in enumerate(clean):
        if when <= start:
            base_idx = i
        else:
            break
    if base_idx is None:
        # No price on/before start: use the first price after start.
        for i, (when, _value) in enumerate(clean):
            if when >= start:
                base_idx = i
                break
    if base_idx is None:
        return None, []
    base = clean[base_idx][1]
    if base <= 0:
        return None, []
    points = [(clean[base_idx][0], 1.0)]
    for when, value in clean[base_idx + 1 :]:
        if when > end:
            break
        if when >= start:
            points.append((when, value / base))
    if len(points) == 1 or points[0][0] < start:
        # Anchor the chart at the requested start date.
        points = [(start, 1.0)] + [p for p in points if p[0] > start]
    return base, points


def compute_benchmark(
    benchmark: str | None,
    exposure_weights: Mapping[str, float] | None,
    start: date,
    end: date,
    *,
    price_loader: Callable[[str, date, date], list[tuple[date, float]]] | None = None,
    fx_loader: Callable[[date, date], list[tuple[date, float]]] | None = None,
) -> dict[str, Any]:
    """Compute the benchmark return/curve in CAD over ``[start, end]``."""
    price_loader = price_loader or default_price_loader
    fx_loader = fx_loader or default_fx_loader
    choice = choose_benchmarks(benchmark, exposure_weights)
    weights = dict(choice["weights"])
    warnings: list[str] = []
    fetch_start = start - timedelta(days=14)
    fx_series = []
    usd_symbols = [s for s in weights if infer_currency(s) == "USD"]
    if usd_symbols:
        try:
            fx_series = fx_loader(fetch_start, end)
        except Exception as exc:
            log.debug("FX history failed: %s", exc)
            fx_series = []
    curves: dict[str, list[tuple[date, float]]] = {}
    adjusted_flags: list[bool] = []
    for symbol in weights:
        currency = infer_currency(symbol)
        try:
            raw = price_loader(symbol, fetch_start, end)
        except Exception as exc:
            log.debug("Benchmark prices failed for %s: %s", symbol, exc)
            raw = []
        raw = [
            (when, float(value))
            for when, value in perf._clean_series(raw or [])
            if start - timedelta(days=14) <= when <= end
        ]
        if not raw:
            warnings.append(f"No price history for benchmark {symbol}.")
            continue
        if currency == "USD":
            converted, adjusted = perf.convert_prices_to_cad(raw, fx_series, "USD")
            if not adjusted:
                warnings.append(
                    f"USD/CAD history unavailable; {symbol} is in USD, not CAD-adjusted."
                )
            adjusted_flags.append(adjusted)
            curves[symbol] = converted
        else:
            adjusted_flags.append(True)
            curves[symbol] = raw

    if not curves:
        return {
            "label": choice["label"],
            "symbols": [],
            "weights": weights,
            "blended": choice["blended"],
            "currency_adjusted": False,
            "total_return": None,
            "curve": [],
            "monthly": [],
            "max_drawdown": 0.0,
            "warnings": warnings,
        }

    available_weight = sum(weights[s] for s in curves)
    if available_weight <= 0:
        available_weight = 1.0
    norm_weights = {s: weights[s] / available_weight for s in curves}
    if len(curves) == 1:
        blended_curve = next(iter(curves.values()))
    else:
        blended_curve = perf.blend_benchmark_series(curves, norm_weights)
    base, normalized = _benchmark_base_and_points(blended_curve, start, end)
    total_return = (normalized[-1][1] - 1.0) if base and normalized else None
    curve = [(start, 1.0)] + [p for p in normalized if p[0] > start]
    monthly = perf.monthly_returns_from_series(curve)
    values = [v for _, v in curve]
    return {
        "label": choice["label"],
        "symbols": list(curves.keys()),
        "weights": norm_weights,
        "blended": len(curves) > 1,
        "currency_adjusted": all(adjusted_flags) if adjusted_flags else False,
        "base_currency": "CAD",
        "total_return": total_return,
        "curve": curve,
        "monthly": monthly,
        "max_drawdown": perf.max_drawdown(values),
        "warnings": warnings,
    }


def _period_return_from_points(
    points: Iterable[tuple[date, float]], start: date, end: date
) -> float | None:
    _base, normalized = _benchmark_base_and_points(list(points or []), start, end)
    if len(normalized) < 2:
        return None
    return normalized[-1][1] - 1.0


# ---------------------------------------------------------------------------
# Performance report
# ---------------------------------------------------------------------------


def build_performance_report(
    *,
    since: date | str | None = None,
    period: str | None = None,
    benchmark: str | None = None,
    until: date | str | None = None,
    equity_curve: Iterable[tuple[Any, float]] | None = None,
    external_flows: Iterable[Any] | None = None,
    components: Mapping[str, Any] | None = None,
    snap: Mapping[str, Any] | None = None,
    price_loader: Callable[[str, date, date], list[tuple[date, float]]] | None = None,
    fx_loader: Callable[[date, date], list[tuple[date, float]]] | None = None,
    exposure_weights: Mapping[str, float] | None = None,
    today: date | None = None,
    account_kind: str = "real",
    account: str | None = None,
) -> dict[str, Any]:
    """Assemble XIRR, true TWR, benchmark and P&L reconciliation.

    Defaults to the real portfolio of record.  Pass ``account_kind="paper"``
    (optionally ``account=``) to report on shadow-account history instead.
    """
    today = today or date.today()
    end = _to_date(until) if until else today
    requested_start = resolve_start(since, period, today=today)
    warnings: list[str] = []
    scope_kind = (
        "paper" if str(account_kind or "real").strip().lower() == "paper" else "real"
    )
    if account:
        from src.database import Account, init_db

        init_db()
        row = Account.get_or_none(Account.name == str(account).strip().upper())
        if row is not None:
            scope_kind = "paper" if is_paper_account(row) else "real"

    # --- Portfolio equity curve ---
    if equity_curve is not None:
        curve_raw = [
            (_to_date(d), float(v)) for d, v in perf._clean_series(equity_curve)
        ]
        if requested_start:
            curve_raw = [p for p in curve_raw if p[0] >= requested_start]
        curve_effective = [(d, v) for d, v in curve_raw if d <= end]
        snapshot_rows: list[dict[str, Any]] = []
    else:
        snapshot_rows = load_snapshot_curve(
            start=requested_start,
            end=end,
            account_kind=scope_kind,
            account=account,
        )
        curve_effective = [(row["date"], row["net_worth"]) for row in snapshot_rows]
        if not curve_effective:
            # Fall back to the live portfolio value as a single point so XIRR
            # and P&L still work; TWR needs at least two daily snapshots.
            snap_for_curve = snap
            if snap_for_curve is None:
                try:
                    snap_for_curve = _scope_snapshot(
                        account_kind=scope_kind, account=account
                    )
                except Exception as exc:
                    log.warning("Portfolio snapshot unavailable: %s", exc)
                    snap_for_curve = None
            if snap_for_curve and float(snap_for_curve.get("net_worth") or 0) > 0:
                curve_effective = [
                    (requested_start or end, float(snap_for_curve["net_worth"]))
                ]
                warnings.append(
                    "No daily portfolio snapshots found; TWR needs at least two "
                    "daily valuations. Showing XIRR and P&L only."
                )
            else:
                warnings.append("No portfolio snapshot history available.")

    if len(curve_effective) < 2 and curve_effective:
        warnings.append(
            "Only one portfolio valuation in the window; TWR is not meaningful "
            "until another daily snapshot is logged."
        )

    # --- Cash flows ---
    if external_flows is not None:
        flows = _normalize_flows(external_flows)
    else:
        flow_start = requested_start
        flows = load_external_flows(
            start=flow_start,
            end=end,
            account_kind=scope_kind,
            account=account,
        )
    flow_tuples = [(row["date"], row["amount_cad"]) for row in flows]

    effective_start = curve_effective[0][0] if curve_effective else (requested_start or end)
    effective_end = curve_effective[-1][0] if curve_effective else end

    # --- TWR ---
    twr = perf.true_twr(curve_effective, flow_tuples) if len(curve_effective) >= 2 else 0.0
    twr_points = perf.twr_series(curve_effective, flow_tuples)
    twr_map = {d: v for d, v in twr_points}
    annualized = (
        perf.annualized_return(twr, effective_start, effective_end)
        if len(curve_effective) >= 2 and effective_end > effective_start
        else None
    )

    # --- XIRR (investor perspective) ---
    xirr_flows: list[tuple[date, float]] = []
    if len(curve_effective) >= 2:
        xirr_flows = perf.xirr_flows_from_valuation(curve_effective, flow_tuples)
    elif requested_start is not None and curve_effective:
        first_value = curve_effective[0][1]
        if first_value > 0:
            xirr_flows.append((effective_start, -first_value))
        for row in flows:
            if effective_start < row["date"] <= effective_end:
                xirr_flows.append((row["date"], -row["amount_cad"]))
        if curve_effective[-1][1] > 0:
            xirr_flows.append((effective_end, curve_effective[-1][1]))
    else:
        for row in flows:
            if row["date"] <= effective_end:
                xirr_flows.append((row["date"], -row["amount_cad"]))
        if curve_effective:
            if not flows and curve_effective[0][1] > 0:
                xirr_flows.append((effective_start, -curve_effective[0][1]))
            if curve_effective[-1][1] > 0:
                xirr_flows.append((effective_end, curve_effective[-1][1]))
    money_weighted = perf.xirr(xirr_flows)

    # --- P&L decomposition ---
    if components is None:
        try:
            pnl = load_pnl_components(
                start=requested_start,
                end=end,
                snap=snap,
                account_kind=scope_kind,
                account=account,
            )
        except Exception as exc:
            log.warning("P&L decomposition unavailable: %s", exc)
            pnl = {"error": str(exc)}
            warnings.append(f"P&L decomposition unavailable: {exc}")
    else:
        pnl = dict(components)

    # --- Currency exposure and benchmark ---
    if exposure_weights is None:
        exposure = (
            currency_exposure_from_snap(
                snap, account_kind=scope_kind, account=account
            )
            if snap is not None
            else _exposure_from_db(account_kind=scope_kind, account=account)
        )
    else:
        exposure = dict(exposure_weights)
    benchmark_start = requested_start or effective_start
    benchmark_end = effective_end
    bench = compute_benchmark(
        benchmark,
        exposure,
        benchmark_start,
        benchmark_end,
        price_loader=price_loader,
        fx_loader=fx_loader,
    )
    warnings.extend(bench.get("warnings") or [])

    # --- Aligned chart rows ---
    bench_curve = bench.get("curve") or []
    bench_aligned = (
        perf.align_series_on_or_before(bench_curve, [d for d, _ in curve_effective])
        if bench_curve
        else {}
    )
    twr_values = [twr_map.get(d, 1.0) for d, _ in curve_effective]
    drawdowns = perf.drawdown_series(twr_values)
    chart: list[dict[str, Any]] = []
    for idx, (when, value) in enumerate(curve_effective):
        twr_index = twr_values[idx]
        bench_index = bench_aligned.get(when)
        chart.append(
            {
                "date": when.isoformat(),
                "net_worth_cad": value,
                "twr_index": twr_index,
                "twr_return_pct": (twr_index - 1.0) * 100.0,
                "benchmark_index": bench_index,
                "benchmark_return_pct": (bench_index - 1.0) * 100.0
                if bench_index is not None
                else None,
                "drawdown_pct": drawdowns[idx] * 100.0,
            }
        )

    # --- Monthly combined returns ---
    portfolio_monthly = (
        perf.monthly_returns(curve_effective, flow_tuples)
        if len(curve_effective) >= 2
        else []
    )
    bench_monthly = {row["month"]: row["return"] for row in bench.get("monthly") or []}
    port_monthly = {row["month"]: row["return"] for row in portfolio_monthly}
    months = sorted(set(port_monthly) | set(bench_monthly))
    monthly = [
        {
            "month": month,
            "portfolio": port_monthly.get(month),
            "benchmark": bench_monthly.get(month),
        }
        for month in months
    ]

    bench_return = bench.get("total_return")
    excess = (twr - bench_return) if bench_return is not None else None
    return {
        "start": (requested_start or effective_start).isoformat(),
        "end": effective_end.isoformat(),
        "as_of": end.isoformat(),
        "days": max(0, (effective_end - (requested_start or effective_start)).days),
        "xirr": money_weighted,
        "twr": twr,
        "twr_annualized": annualized,
        "max_drawdown": perf.max_drawdown(twr_values) if len(twr_values) >= 2 else 0.0,
        "benchmark": {
            "label": bench["label"],
            "symbols": bench["symbols"],
            "weights": bench["weights"],
            "blended": bench["blended"],
            "currency_adjusted": bench["currency_adjusted"],
            "total_return": bench_return,
            "excess_return": excess,
            "max_drawdown": bench.get("max_drawdown", 0.0),
        },
        "exposure_weights": exposure,
        "cash_flows": [
            {
                "date": row["date"].isoformat(),
                "amount_cad": row["amount_cad"],
                "type": row["type"],
                "account": row.get("account"),
            }
            for row in flows
        ],
        "xirr_cash_flows": [
            {"date": when.isoformat(), "amount_cad": amount}
            for when, amount in xirr_flows
        ],
        "equity_curve": chart,
        "monthly_returns": monthly,
        "pnl": pnl,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Attribution report
# ---------------------------------------------------------------------------


def _default_sector_lookup(ticker: str) -> str:
    try:
        from src import planning

        return planning._sector_lookup_default(ticker) or "Unknown"
    except Exception:
        return "Unknown"


def _holdings_from_snap(snap: Mapping[str, Any]) -> list[dict[str, Any]]:
    totals: dict[str, float] = {}
    for row in snap.get("rows") or []:
        ticker = str(row.get("ticker") or "").upper()
        if not ticker:
            continue
        totals[ticker] = totals.get(ticker, 0.0) + float(row.get("value_cad") or 0.0)
    net_worth = float(snap.get("net_worth") or 0.0) or sum(totals.values())
    out = []
    for ticker, value in totals.items():
        out.append(
            {
                "ticker": ticker,
                "value_cad": value,
                "weight_pct": (value / net_worth * 100.0) if net_worth > 0 else 0.0,
            }
        )
    return sorted(out, key=lambda row: row["value_cad"], reverse=True)


def build_attribution_report(
    *,
    since: date | str | None = None,
    period: str | None = "1y",
    benchmark: str | None = None,
    until: date | str | None = None,
    snap: Mapping[str, Any] | None = None,
    equity_curve: Iterable[tuple[Any, float]] | None = None,
    snapshot_curve: Iterable[Mapping[str, Any]] | None = None,
    external_flows: Iterable[Any] | None = None,
    price_loader: Callable[[str, date, date], list[tuple[date, float]]] | None = None,
    fx_loader: Callable[[date, date], list[tuple[date, float]]] | None = None,
    sector_map: Mapping[str, str] | None = None,
    sector_lookup: Callable[[str], str] | None = None,
    benchmark_sector_weights: Mapping[str, float] | None = None,
    benchmark_sector_returns: Mapping[str, float] | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Contribution by holding/sector, FX effect and cash drag for a period."""
    today = today or date.today()
    end = _to_date(until) if until else today
    start = resolve_start(since, period, today=today) or (end - timedelta(days=365))
    if start >= end:
        start = end - timedelta(days=365)
    price_loader = price_loader or default_price_loader
    fx_loader = fx_loader or default_fx_loader
    warnings: list[str] = []

    if snapshot_curve is not None:
        snaps = [dict(row) for row in snapshot_curve]
        snaps = [
            row
            for row in snaps
            if start <= _to_date(row.get("date")) <= end
        ]
    elif equity_curve is not None:
        snaps = []
    else:
        snaps = load_snapshot_curve(start=start, end=end)

    if snap is None:
        try:
            from src import portfolio

            snap = portfolio.snapshot()
        except Exception as exc:
            log.warning("Portfolio snapshot unavailable for attribution: %s", exc)
            snap = None
    if not snap:
        return {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "holdings": [],
            "sectors": {"contributions": [], "allocation": None, "selection": None},
            "currency": {},
            "cash": {},
            "total_return_pct": 0.0,
            "benchmark_return_pct": None,
            "excess_return_pct": None,
            "warnings": ["Portfolio snapshot unavailable; attribution needs current holdings."],
        }

    fx_rate = float(snap.get("fx_usd_cad") or _safe_fx())
    exposure = currency_exposure_from_snap(snap, fx=fx_rate)
    fx_series: list[tuple[date, float]] = []
    if exposure.get("USD", 0.0) > 0:
        try:
            fx_series = fx_loader(start - timedelta(days=14), end)
        except Exception as exc:
            log.debug("FX history failed: %s", exc)
            fx_series = []
    fx_return = _period_return_from_points(fx_series, start, end)

    holdings = _holdings_from_snap(snap)
    weights_pct = {row["ticker"]: row["weight_pct"] for row in holdings}
    returns_pct: dict[str, float | None] = {}
    local_returns: dict[str, float | None] = {}
    for row in holdings:
        ticker = row["ticker"]
        currency = infer_currency(ticker)
        try:
            raw = price_loader(ticker, start - timedelta(days=14), end)
        except Exception as exc:
            log.debug("Attribution prices failed for %s: %s", ticker, exc)
            raw = []
        raw = [
            (when, float(value))
            for when, value in perf._clean_series(raw or [])
            if when <= end
        ]
        local_ret = _period_return_from_points(raw, start, end)
        local_returns[ticker] = local_ret
        if local_ret is None:
            warnings.append(f"No price history for {ticker} in the selected period.")
            returns_pct[ticker] = None
            continue
        if currency == "USD":
            converted, adjusted = perf.convert_prices_to_cad(raw, fx_series, "USD")
            if not adjusted:
                warnings.append(
                    f"USD/CAD history unavailable; {ticker} return was not CAD-adjusted."
                )
            cad_ret = _period_return_from_points(converted, start, end)
            returns_pct[ticker] = (cad_ret if cad_ret is not None else local_ret) * 100.0
        else:
            returns_pct[ticker] = local_ret * 100.0

    contribution_rows = perf.contribution_by_holding(
        weights_pct,
        {k: v for k, v in returns_pct.items() if v is not None},
    )
    weight_by_ticker = {row["ticker"]: row["weight_pct"] for row in holdings}
    value_by_ticker = {row["ticker"]: row["value_cad"] for row in holdings}
    for row in contribution_rows:
        row["value_cad"] = value_by_ticker.get(row["ticker"], 0.0)
        row["weight_pct"] = weight_by_ticker.get(row["ticker"], row["weight_pct"])

    # --- Sector contributions ---
    lookup: Callable[[str], str]
    if sector_lookup is not None:
        lookup = sector_lookup
    elif sector_map is not None:
        mapping = {str(k).upper(): str(v) for k, v in sector_map.items()}
        lookup = lambda t: mapping.get(str(t).upper(), "Unknown")  # noqa: E731
    else:
        lookup = _default_sector_lookup

    sector_weights: dict[str, float] = {}
    sector_weighted_ret: dict[str, float] = {}
    sector_returns_pct: dict[str, float] = {}
    ticker_sector: dict[str, str] = {}
    for row in contribution_rows:
        ticker = row["ticker"]
        sector = lookup(ticker) or "Unknown"
        ticker_sector[ticker] = sector
        weight = row["weight_pct"]
        sector_weights[sector] = sector_weights.get(sector, 0.0) + weight
        ret = row["return_pct"]
        if ret is not None:
            sector_weighted_ret[sector] = sector_weighted_ret.get(sector, 0.0) + weight * ret
    net_worth = float(snap.get("net_worth") or 0.0)
    cash_value = float(snap.get("cash") or 0.0)
    cash_weight_pct = (cash_value / net_worth * 100.0) if net_worth > 0 else 0.0
    if cash_weight_pct:
        sector_weights["Cash"] = sector_weights.get("Cash", 0.0) + cash_weight_pct
        sector_returns_pct["Cash"] = 0.0
    for sector, weight in sector_weights.items():
        if sector == "Cash":
            continue
        if weight > 0:
            sector_returns_pct[sector] = sector_weighted_ret.get(sector, 0.0) / weight
    sector_contributions = [
        {
            "sector": sector,
            "weight_pct": weight,
            "return_pct": sector_returns_pct.get(sector),
            "contribution_pct": weight / 100.0 * (sector_returns_pct.get(sector) or 0.0),
        }
        for sector, weight in sector_weights.items()
    ]
    sector_contributions.sort(key=lambda row: row["contribution_pct"], reverse=True)

    # --- Benchmark ---
    bench = compute_benchmark(
        benchmark,
        exposure,
        start,
        end,
        price_loader=price_loader,
        fx_loader=fx_loader,
    )
    warnings.extend(bench.get("warnings") or [])
    bench_return = bench.get("total_return")

    # --- TWR if snapshot curve is available ---
    total_twr_pct: float | None = None
    effective_snaps = snaps
    if not effective_snaps and equity_curve is not None:
        effective_snaps = [
            {"date": _to_date(d), "net_worth": float(v), "cash": 0.0}
            for d, v in perf._clean_series(equity_curve)
            if start <= _to_date(d) <= end
        ]
    if len(effective_snaps) >= 2:
        curve_pairs = [
            (_to_date(row["date"]), float(row["net_worth"])) for row in effective_snaps
        ]
        if external_flows is not None:
            flows = _normalize_flows(external_flows)
        else:
            flows = load_external_flows(start=start, end=end)
        total_twr = perf.true_twr(
            curve_pairs, [(row["date"], row["amount_cad"]) for row in flows]
        )
        total_twr_pct = total_twr * 100.0
        return_basis = "twr"
    else:
        total_twr_pct = sum(
            (row["contribution_pct"] for row in contribution_rows), 0.0
        )
        return_basis = "current_weights_estimate"
        warnings.append(
            "Fewer than two daily snapshots; total return is estimated from "
            "current weights times period returns."
        )

    # --- Brinson sector allocation / selection ---
    portfolio_sector_weights = {
        sector: weight / 100.0 for sector, weight in sector_weights.items()
    }
    portfolio_sector_returns = {
        sector: (ret or 0.0) / 100.0 for sector, ret in sector_returns_pct.items()
    }
    if benchmark_sector_weights is not None and benchmark_sector_returns is not None:
        brinson = perf.brinson_attribution(
            portfolio_sector_weights,
            portfolio_sector_returns,
            benchmark_sector_weights,
            benchmark_sector_returns,
        )
        brinson_note = "Brinson attribution using supplied benchmark sector mix."
    elif bench_return is not None:
        # No independent benchmark sector mix: hold benchmark weights equal to
        # portfolio weights (allocation effect 0 by construction) and compare
        # each sector with the overall benchmark return.
        bench_weights = dict(portfolio_sector_weights)
        bench_returns = {
            sector: (0.0 if sector == "Cash" else bench_return)
            for sector in portfolio_sector_weights
        }
        brinson = perf.brinson_attribution(
            portfolio_sector_weights,
            portfolio_sector_returns,
            bench_weights,
            bench_returns,
        )
        brinson_note = (
            "Benchmark sector mix unavailable: allocation effect is 0 by "
            "construction and selection compares sectors with the index return; "
            "cash drag is reported separately."
        )
    else:
        brinson = None
        brinson_note = "Benchmark sector composition unavailable."

    # --- Currency contribution ---
    usd_weight = float(exposure.get("USD", 0.0))
    usd_holdings = [
        row for row in holdings if infer_currency(row["ticker"]) == "USD"
    ]
    usd_total_value = sum(row["value_cad"] for row in usd_holdings)
    usd_local_return = 0.0
    if usd_total_value > 0:
        weighted = 0.0
        for row in usd_holdings:
            local = local_returns.get(row["ticker"])
            if local is not None:
                weighted += (row["value_cad"] / usd_total_value) * local
        usd_local_return = weighted
    fx_effect_pct = perf.currency_contribution(
        usd_weight, usd_local_return, fx_return or 0.0
    ) * 100.0

    # --- Cash drag vs benchmark ---
    cash_weights = []
    for row in effective_snaps:
        nw = float(row.get("net_worth") or 0.0)
        if nw > 0:
            cash_weights.append(float(row.get("cash") or 0.0) / nw)
    avg_cash_weight = mean(cash_weights) if cash_weights else (cash_weight_pct / 100.0)
    drag_base = bench_return if bench_return is not None else 0.0
    cash_drag_pct = perf.cash_drag(avg_cash_weight, drag_base) * 100.0

    benchmark_pct = bench_return * 100.0 if bench_return is not None else None
    excess_pct = (
        total_twr_pct - benchmark_pct if benchmark_pct is not None else None
    )
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "return_basis": return_basis,
        "holdings": contribution_rows,
        "sectors": {
            "contributions": sector_contributions,
            "allocation": brinson["allocation"] * 100.0 if brinson else None,
            "selection": brinson["selection"] * 100.0 if brinson else None,
            "interaction": brinson["interaction"] * 100.0 if brinson else None,
            "excess_return": brinson["excess_return"] * 100.0 if brinson else None,
            "note": brinson_note,
        },
        "currency": {
            "usd_exposure_pct": usd_weight * 100.0,
            "usd_local_return_pct": usd_local_return * 100.0,
            "fx_return_pct": (fx_return or 0.0) * 100.0,
            "contribution_pct": fx_effect_pct,
            "fx_series_available": bool(fx_series),
        },
        "cash": {
            "cash_weight_pct": avg_cash_weight * 100.0,
            "benchmark_return_pct": benchmark_pct,
            "drag_pct": cash_drag_pct,
        },
        "benchmark": {
            "label": bench["label"],
            "currency_adjusted": bench["currency_adjusted"],
            "total_return": bench_return,
        },
        "total_return_pct": total_twr_pct,
        "benchmark_return_pct": benchmark_pct,
        "excess_return_pct": excess_pct,
        "exposure_weights": exposure,
        "warnings": warnings,
    }
