"""Shared paper-trading state in Supabase.

Paper accounts live in the local SQLite ledger, but local machines and the
scheduled GitHub Actions runner must agree on the same paper accounts.  This
module mirrors the complete paper ledger state (accounts, transactions, lots,
disposals, dividends), per-account daily snapshots and compare captures to
Supabase tables, and hydrates them back into SQLite before paper commands run.

Design:

* ``paper_accounts`` stores one row per paper account with its full ledger
  state as JSON.  Paper ledgers are small and append-only, so a single JSONB
  document keeps restore exact (integer cents/micro-shares, FX rates and lots)
  without needing six REST round-trips.
* ``paper_snapshots`` stores per-account daily snapshot metrics (cents) plus a
  holdings JSON document, giving the dashboard a shared performance series.
* ``paper_compare_snapshots`` stores the metrics/holdings payload captured by
  ``paper compare`` for day-over-day diffs and the dashboard comparison table.

Remote is canonical after a successful pull.  If the local ledger has
transactions the remote does not (offline local work), local is kept and will
be pushed on the next mutation/explicit ``paper sync``.  Every network call is
best-effort: offline use and unconfigured tests never fail because Supabase is
unavailable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import date, datetime, timezone
from typing import Any, Iterable, Mapping

from src.paper import PAPER_KIND, PAPER_KINDS, is_paper_kind

log = logging.getLogger(__name__)

TABLE_ACCOUNTS = "paper_accounts"
TABLE_SNAPSHOTS = "paper_snapshots"
TABLE_COMPARES = "paper_compare_snapshots"
TABLE_SETTINGS = "paper_settings"
STATE_VERSION = 1


def _parse_dt(value: Any) -> datetime | None:
    """Parse an ISO timestamp from SQLite or PostgREST, returning naive UTC."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _remote_is_newer(remote_updated: Any, local_updated: Any) -> bool:
    """True when *remote_updated* is strictly newer than *local_updated*."""
    remote_dt = _parse_dt(remote_updated)
    if remote_dt is None:
        return False
    local_dt = _parse_dt(local_updated)
    if local_dt is None:
        return True
    return remote_dt > local_dt


# ---------------------------------------------------------------------------
# Configuration / gating
# ---------------------------------------------------------------------------


def _rest_config() -> tuple[str, str]:
    rest_url = os.getenv("DATABASE_REST_URL", "").strip()
    api_key = (
        os.getenv("SUPABASE_PUBLISHABLE_KEY", "").strip()
        or os.getenv("SUPABASE_ANON_KEY", "").strip()
    )
    return rest_url, api_key


def _is_memory_db() -> bool:
    from src.database import db

    target = str(db.database)
    return target == ":memory:" or target.startswith("file::memory")


def _sync_enabled(force: bool = False) -> bool:
    if force:
        return True
    if os.getenv("STOCK_ADVISOR_NO_SYNC"):
        return False
    # Unit tests use in-memory SQLite; never let them touch the network.
    if _is_memory_db():
        return False
    return True


def _headers(api_key: str, *, prefer: str | None = None) -> dict[str, str]:
    headers = {
        "apikey": api_key,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers


# ---------------------------------------------------------------------------
# Stable keys and serialization
# ---------------------------------------------------------------------------


def _int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _txn_key(txn: Any) -> str:
    external_id = getattr(txn, "external_id", None)
    if external_id:
        return f"ext:{external_id}"
    instrument = getattr(txn, "instrument", None)
    payload = {
        "trade_date": getattr(txn, "trade_date", None),
        "settle_date": getattr(txn, "settle_date", None),
        "type": getattr(txn, "type", None),
        "ticker": getattr(instrument, "symbol", None),
        "exchange": getattr(instrument, "exchange", None),
        "quantity_micros": _int(getattr(txn, "quantity_micros", 0)),
        "price_cents": _int(getattr(txn, "price_cents", 0)),
        "gross_cents": _int(getattr(txn, "gross_cents", 0)),
        "fee_cents": _int(getattr(txn, "fee_cents", 0)),
        "currency": getattr(txn, "currency", None),
        "fx_rate_e8": _int(getattr(txn, "fx_rate_e8", 0), 100_000_000),
        "cash_delta_cents": _int(getattr(txn, "cash_delta_cents", 0)),
        "transfer_group_id": getattr(txn, "transfer_group_id", None),
        "note": getattr(txn, "note", None),
        "created_at": getattr(txn, "created_at", None),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:24]
    return f"h:{digest}"


def _instrument_fields(instrument: Any) -> dict[str, Any]:
    if instrument is None:
        return {
            "ticker": None,
            "exchange": None,
            "instrument_currency": None,
        }
    return {
        "ticker": getattr(instrument, "symbol", None),
        "exchange": getattr(instrument, "exchange", None) or "",
        "instrument_currency": getattr(instrument, "currency", None),
    }


def serialize_paper_account(acc: Any) -> dict[str, Any]:
    """Serialize one paper account and its complete ledger state."""
    from src.database import Dividend, Lot, LotDisposal, Transaction

    txns = list(
        Transaction.select()
        .where(Transaction.account == acc)
        .order_by(Transaction.id)
    )
    txn_key_by_id = {txn.id: _txn_key(txn) for txn in txns}

    transaction_rows: list[dict[str, Any]] = []
    for txn in txns:
        row = {
            "key": txn_key_by_id[txn.id],
            "external_id": txn.external_id,
            "trade_date": txn.trade_date,
            "settle_date": txn.settle_date,
            "type": txn.type,
            "quantity_micros": int(txn.quantity_micros or 0),
            "price_cents": int(txn.price_cents or 0),
            "gross_cents": int(txn.gross_cents or 0),
            "fee_cents": int(txn.fee_cents or 0),
            "currency": txn.currency,
            "fx_rate_e8": int(txn.fx_rate_e8 or 100_000_000),
            "cash_delta_cents": int(txn.cash_delta_cents or 0),
            "transfer_group_id": txn.transfer_group_id,
            "note": txn.note,
            "created_at": txn.created_at,
        }
        row.update(_instrument_fields(txn.instrument))
        transaction_rows.append(row)

    lot_rows: list[dict[str, Any]] = []
    for lot in Lot.select().where(Lot.account == acc).order_by(Lot.id):
        open_key = txn_key_by_id.get(lot.open_txn_id)
        if not open_key:
            continue
        row = {
            "key": open_key,
            "open_txn_key": open_key,
            "acquired_date": lot.acquired_date,
            "original_quantity_micros": int(lot.original_quantity_micros or 0),
            "remaining_quantity_micros": int(lot.remaining_quantity_micros or 0),
            "cost_per_share_cents": int(lot.cost_per_share_cents or 0),
            "cost_currency": lot.cost_currency,
            "original_cost_basis_cents": int(lot.original_cost_basis_cents or 0),
            "remaining_cost_basis_cents": int(lot.remaining_cost_basis_cents or 0),
            "original_cost_basis_account_cents": int(
                lot.original_cost_basis_account_cents or 0
            ),
            "remaining_cost_basis_account_cents": int(
                lot.remaining_cost_basis_account_cents or 0
            ),
            "fx_rate_e8": int(lot.fx_rate_e8 or 100_000_000),
            "fee_cents_account": int(lot.fee_cents_account or 0),
            "source": lot.source,
            "is_estimated": bool(lot.is_estimated),
            "closed_at": lot.closed_at,
        }
        row.update(_instrument_fields(lot.instrument))
        lot_rows.append(row)

    disposal_rows: list[dict[str, Any]] = []
    for disposal in LotDisposal.select().where(LotDisposal.account == acc).order_by(
        LotDisposal.id
    ):
        lot_key = txn_key_by_id.get(disposal.lot.open_txn_id)
        sell_key = txn_key_by_id.get(disposal.sell_txn_id)
        if not lot_key or not sell_key:
            continue
        disposal_rows.append(
            {
                "key": f"{sell_key}|{lot_key}",
                "lot_key": lot_key,
                "sell_txn_key": sell_key,
                "quantity_micros": int(disposal.quantity_micros or 0),
                "proceeds_cents": int(disposal.proceeds_cents or 0),
                "cost_basis_cents": int(disposal.cost_basis_cents or 0),
                "realized_pnl_cents": int(disposal.realized_pnl_cents or 0),
                "proceeds_instrument_cents": int(
                    disposal.proceeds_instrument_cents or 0
                ),
                "cost_basis_instrument_cents": int(
                    disposal.cost_basis_instrument_cents or 0
                ),
                "realized_pnl_instrument_cents": int(
                    disposal.realized_pnl_instrument_cents or 0
                ),
                "currency": disposal.currency,
                "fx_rate_e8": int(disposal.fx_rate_e8 or 100_000_000),
                "realized_at": disposal.realized_at,
            }
        )

    dividend_rows: list[dict[str, Any]] = []
    for dividend in Dividend.select().where(Dividend.account == acc).order_by(Dividend.id):
        txn_key = txn_key_by_id.get(dividend.txn_id)
        if not txn_key:
            continue
        row = {
            "key": txn_key,
            "txn_key": txn_key,
            "ex_date": dividend.ex_date,
            "pay_date": dividend.pay_date,
            "shares_micros": int(dividend.shares_micros or 0),
            "amount_per_share_cents": int(dividend.amount_per_share_cents or 0),
            "gross_cents": int(dividend.gross_cents or 0),
            "withholding_cents": int(dividend.withholding_cents or 0),
            "net_cents": int(dividend.net_cents or 0),
            "currency": dividend.currency,
            "fx_rate_e8": int(dividend.fx_rate_e8 or 100_000_000),
            "created_at": dividend.created_at,
        }
        row.update(_instrument_fields(dividend.instrument))
        dividend_rows.append(row)

    return {
        "account": acc.name,
        "currency": acc.currency or "CAD",
        "kind": acc.kind or PAPER_KIND,
        "cost_basis_method": acc.cost_basis_method or "fifo",
        "initial_cash_cents": int(acc.initial_cash_cents or 0),
        "opened_at": acc.opened_at,
        "is_active": bool(acc.is_active),
        "created_at": acc.created_at,
        "state": {
            "version": STATE_VERSION,
            "transactions": transaction_rows,
            "lots": lot_rows,
            "disposals": disposal_rows,
            "dividends": dividend_rows,
        },
    }


def _payload_signature(payload: Mapping[str, Any]) -> str:
    stable = {
        key: payload.get(key)
        for key in (
            "account",
            "currency",
            "kind",
            "cost_basis_method",
            "initial_cash_cents",
            "opened_at",
            "is_active",
            "created_at",
            "state",
        )
    }
    return json.dumps(stable, sort_keys=True, default=str)


def _txn_key_set(payload: Mapping[str, Any]) -> set[str]:
    state = payload.get("state") or {}
    if isinstance(state, str):
        try:
            state = json.loads(state)
        except (TypeError, ValueError):
            state = {}
    if not isinstance(state, Mapping):
        return set()
    return {
        str(row.get("key"))
        for row in state.get("transactions") or []
        if isinstance(row, Mapping) and row.get("key")
    }


def _latest_txn_created(payload: Mapping[str, Any]) -> str:
    state = payload.get("state") or {}
    if isinstance(state, str):
        try:
            state = json.loads(state)
        except (TypeError, ValueError):
            state = {}
    if not isinstance(state, Mapping):
        return ""
    return max(
        (
            str(row.get("created_at") or "")
            for row in state.get("transactions") or []
            if isinstance(row, Mapping)
        ),
        default="",
    )


def _should_adopt_remote(
    local_payload: Mapping[str, Any], remote_payload: Mapping[str, Any]
) -> bool:
    """Decide whether remote state replaces local state."""
    if _payload_signature(local_payload) == _payload_signature(remote_payload):
        return True
    local_keys = _txn_key_set(local_payload)
    remote_keys = _txn_key_set(remote_payload)
    local_extra = local_keys - remote_keys
    remote_extra = remote_keys - local_keys
    if remote_extra and not local_extra:
        return True
    if local_extra and not remote_extra:
        # Local has offline transactions not pushed yet — keep them.
        return False
    if local_extra and remote_extra:
        # Diverged (e.g. offline local work plus a CI run).  Prefer the side
        # with the newest transaction and log a warning; the next push makes
        # that side canonical.
        local_latest = _latest_txn_created(local_payload)
        remote_latest = _latest_txn_created(remote_payload)
        if local_latest > remote_latest:
            log.warning(
                "Paper account %s diverged locally and remotely; keeping local "
                "state (newer transaction).",
                remote_payload.get("account") or local_payload.get("account"),
            )
            return False
        log.warning(
            "Paper account %s diverged locally and remotely; adopting remote "
            "state (newer or equal transaction).",
            remote_payload.get("account") or local_payload.get("account"),
        )
        return True
    # Same transaction keys but metadata differs (e.g. archived/kind/currency):
    # remote is canonical after a pull.
    return True


# ---------------------------------------------------------------------------
# Hydration into local SQLite
# ---------------------------------------------------------------------------


def _as_state(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    state = payload.get("state") or {}
    if isinstance(state, str):
        try:
            state = json.loads(state)
        except (TypeError, ValueError):
            return {}
    return state if isinstance(state, Mapping) else {}


def hydrate_paper_account(row: Mapping[str, Any]) -> bool:
    """Replace a local paper account and its ledger state from a remote row."""
    from src.database import (
        Account,
        Dividend,
        Lot,
        LotDisposal,
        Transaction,
        db,
        init_db,
    )
    from src.ledger import Ledger
    from src.money import utc_now_iso

    init_db()
    name = str(row.get("account") or "").strip().upper()
    if not name:
        return False
    kind = str(row.get("kind") or PAPER_KIND).strip().lower()
    if kind not in PAPER_KINDS:
        log.warning("Skipping remote account %s with non-paper kind %r.", name, kind)
        return False
    existing = Account.get_or_none(Account.name == name)
    if existing is not None and not is_paper_kind(existing.kind):
        log.warning(
            "Skipping remote paper account %s: local account is not a paper account.",
            name,
        )
        return False

    state = _as_state(row)
    ledger = Ledger()
    currency = str(row.get("currency") or "CAD").strip().upper() or "CAD"
    cost_basis_method = str(row.get("cost_basis_method") or "fifo").strip() or "fifo"
    opened_at = str(row.get("opened_at") or "") or None
    created_at = str(row.get("created_at") or "") or None
    initial_cash_cents = _int(row.get("initial_cash_cents"), 0)
    is_active = bool(row.get("is_active", True))

    with db.atomic():
        if existing is None:
            acc = Account.create(
                name=name,
                currency=currency,
                kind=kind,
                cost_basis_method=cost_basis_method,
                initial_cash_cents=initial_cash_cents,
                opened_at=opened_at,
                is_active=is_active,
                created_at=created_at or utc_now_iso(),
            )
        else:
            acc = existing
            acc.currency = currency
            acc.kind = kind
            acc.cost_basis_method = cost_basis_method
            acc.initial_cash_cents = initial_cash_cents
            acc.opened_at = opened_at
            acc.is_active = is_active
            if created_at:
                acc.created_at = created_at
            acc.save()
            # Child-before-parent delete so FK constraints stay satisfied.
            LotDisposal.delete().where(LotDisposal.account == acc).execute()
            Dividend.delete().where(Dividend.account == acc).execute()
            Lot.delete().where(Lot.account == acc).execute()
            Transaction.delete().where(Transaction.account == acc).execute()

        txn_by_key: dict[str, Any] = {}
        for item in state.get("transactions") or []:
            if not isinstance(item, Mapping):
                continue
            key = str(item.get("key") or "").strip()
            if not key:
                continue
            ticker = str(item.get("ticker") or "").strip().upper()
            instrument = None
            if ticker:
                instrument = ledger.get_or_create_instrument(
                    ticker,
                    currency=item.get("instrument_currency") or None,
                    exchange=str(item.get("exchange") or ""),
                )
            txn = Transaction.create(
                account=acc,
                instrument=instrument,
                type=str(item.get("type") or "adjustment"),
                trade_date=str(item.get("trade_date") or date.today().isoformat())[:10],
                settle_date=(
                    str(item.get("settle_date"))[:10]
                    if item.get("settle_date")
                    else None
                ),
                quantity_micros=_int(item.get("quantity_micros"), 0),
                price_cents=_int(item.get("price_cents"), 0),
                gross_cents=_int(item.get("gross_cents"), 0),
                fee_cents=_int(item.get("fee_cents"), 0),
                currency=str(item.get("currency") or acc.currency),
                fx_rate_e8=_int(item.get("fx_rate_e8"), 100_000_000),
                cash_delta_cents=_int(item.get("cash_delta_cents"), 0),
                transfer_group_id=item.get("transfer_group_id"),
                external_id=item.get("external_id"),
                note=item.get("note"),
                created_at=str(item.get("created_at") or "") or utc_now_iso(),
            )
            txn_by_key[key] = txn

        lot_by_key: dict[str, Any] = {}
        for item in state.get("lots") or []:
            if not isinstance(item, Mapping):
                continue
            key = str(item.get("key") or item.get("open_txn_key") or "").strip()
            open_txn = txn_by_key.get(str(item.get("open_txn_key") or key))
            if open_txn is None:
                continue
            ticker = str(item.get("ticker") or "").strip().upper()
            if ticker and open_txn.instrument is None:
                instrument = ledger.get_or_create_instrument(
                    ticker,
                    currency=item.get("instrument_currency") or None,
                    exchange=str(item.get("exchange") or ""),
                )
            elif ticker:
                instrument = open_txn.instrument
            else:
                instrument = open_txn.instrument
            if instrument is None:
                continue
            lot = Lot.create(
                account=acc,
                instrument=instrument,
                open_txn=open_txn,
                acquired_date=str(item.get("acquired_date") or open_txn.trade_date)[:10],
                original_quantity_micros=_int(item.get("original_quantity_micros"), 0),
                remaining_quantity_micros=_int(item.get("remaining_quantity_micros"), 0),
                cost_per_share_cents=_int(item.get("cost_per_share_cents"), 0),
                cost_currency=str(item.get("cost_currency") or instrument.currency),
                original_cost_basis_cents=_int(item.get("original_cost_basis_cents"), 0),
                remaining_cost_basis_cents=_int(
                    item.get("remaining_cost_basis_cents"), 0
                ),
                original_cost_basis_account_cents=_int(
                    item.get("original_cost_basis_account_cents"), 0
                ),
                remaining_cost_basis_account_cents=_int(
                    item.get("remaining_cost_basis_account_cents"), 0
                ),
                fx_rate_e8=_int(item.get("fx_rate_e8"), 100_000_000),
                fee_cents_account=_int(item.get("fee_cents_account"), 0),
                source=str(item.get("source") or "buy"),
                is_estimated=bool(item.get("is_estimated")),
                closed_at=item.get("closed_at"),
            )
            lot_by_key[key] = lot

        for item in state.get("disposals") or []:
            if not isinstance(item, Mapping):
                continue
            lot = lot_by_key.get(str(item.get("lot_key") or ""))
            sell_txn = txn_by_key.get(str(item.get("sell_txn_key") or ""))
            if lot is None or sell_txn is None:
                continue
            LotDisposal.create(
                lot=lot,
                sell_txn=sell_txn,
                account=acc,
                instrument=lot.instrument,
                quantity_micros=_int(item.get("quantity_micros"), 0),
                proceeds_cents=_int(item.get("proceeds_cents"), 0),
                cost_basis_cents=_int(item.get("cost_basis_cents"), 0),
                realized_pnl_cents=_int(item.get("realized_pnl_cents"), 0),
                proceeds_instrument_cents=_int(
                    item.get("proceeds_instrument_cents"), 0
                ),
                cost_basis_instrument_cents=_int(
                    item.get("cost_basis_instrument_cents"), 0
                ),
                realized_pnl_instrument_cents=_int(
                    item.get("realized_pnl_instrument_cents"), 0
                ),
                currency=str(item.get("currency") or lot.instrument.currency),
                fx_rate_e8=_int(item.get("fx_rate_e8"), 100_000_000),
                realized_at=str(
                    item.get("realized_at") or sell_txn.trade_date
                )[:10],
            )

        for item in state.get("dividends") or []:
            if not isinstance(item, Mapping):
                continue
            txn = txn_by_key.get(str(item.get("txn_key") or item.get("key") or ""))
            if txn is None:
                continue
            instrument = txn.instrument
            ticker = str(item.get("ticker") or "").strip().upper()
            if instrument is None and ticker:
                instrument = ledger.get_or_create_instrument(
                    ticker,
                    currency=item.get("instrument_currency") or None,
                    exchange=str(item.get("exchange") or ""),
                )
            if instrument is None:
                continue
            Dividend.create(
                account=acc,
                instrument=instrument,
                txn=txn,
                ex_date=(
                    str(item.get("ex_date"))[:10] if item.get("ex_date") else None
                ),
                pay_date=str(
                    item.get("pay_date") or txn.trade_date
                )[:10],
                shares_micros=_int(item.get("shares_micros"), 0),
                amount_per_share_cents=_int(
                    item.get("amount_per_share_cents"), 0
                ),
                gross_cents=_int(item.get("gross_cents"), 0),
                withholding_cents=_int(item.get("withholding_cents"), 0),
                net_cents=_int(item.get("net_cents"), 0),
                currency=str(item.get("currency") or instrument.currency),
                fx_rate_e8=_int(item.get("fx_rate_e8"), 100_000_000),
                created_at=str(item.get("created_at") or "") or utc_now_iso(),
            )
    return True


def _paper_account_rows(
    account: str | None = None, *, include_archived: bool = True
) -> list[Any]:
    from src.database import Account, init_db

    init_db()
    query = Account.select()
    if include_archived:
        query = query.where(Account.kind.in_(list(PAPER_KINDS)))
    else:
        query = query.where(Account.kind == PAPER_KIND)
    if account:
        query = query.where(Account.name == str(account).strip().upper())
    return list(query.order_by(Account.name))


def serialize_paper_snapshots(account: str | None = None) -> list[dict[str, Any]]:
    """Serialize local paper-account daily snapshot rows for Supabase."""
    from src.database import PortfolioSnapshot, PositionSnapshot

    accounts = _paper_account_rows(account)
    if not accounts:
        return []
    rows = (
        PortfolioSnapshot.select()
        .where(PortfolioSnapshot.account.in_([acc.id for acc in accounts]))
        .order_by(PortfolioSnapshot.snapshot_date, PortfolioSnapshot.id)
    )
    out: list[dict[str, Any]] = []
    for snap in rows:
        holdings: list[dict[str, Any]] = []
        for position in PositionSnapshot.select().where(
            PositionSnapshot.snapshot == snap
        ):
            instrument = position.instrument
            holdings.append(
                {
                    "ticker": instrument.symbol if instrument else None,
                    "exchange": (instrument.exchange if instrument else "") or "",
                    "instrument_currency": (
                        instrument.currency if instrument else None
                    ),
                    "shares_micros": int(position.shares_micros or 0),
                    "price_cents": (
                        int(position.price_cents)
                        if position.price_cents is not None
                        else None
                    ),
                    "value_cents": (
                        int(position.value_cents)
                        if position.value_cents is not None
                        else None
                    ),
                    "cost_basis_cents": (
                        int(position.cost_basis_cents)
                        if position.cost_basis_cents is not None
                        else None
                    ),
                    "unrealized_pnl_cents": (
                        int(position.unrealized_pnl_cents)
                        if position.unrealized_pnl_cents is not None
                        else None
                    ),
                    "realized_pnl_cents": int(position.realized_pnl_cents or 0),
                    "weight_e6": int(position.weight_e6 or 0),
                }
            )
        out.append(
            {
                "account": snap.account.name,
                "snapshot_date": snap.snapshot_date,
                "net_worth_cents": int(snap.net_worth_cents or 0),
                "invested_cents": int(snap.invested_cents or 0),
                "cash_cents": int(snap.cash_cents or 0),
                "cost_basis_cents": int(snap.cost_basis_cents or 0),
                "day_change_cents": int(snap.day_change_cents or 0),
                "fx_rate_e8": int(snap.fx_rate_e8 or 100_000_000),
                "holdings": holdings,
                "created_at": snap.created_at,
            }
        )
    return out


def hydrate_paper_snapshot(row: Mapping[str, Any]) -> bool:
    """Upsert one remote paper snapshot (and its holdings) into SQLite."""
    from src.database import (
        Account,
        PortfolioSnapshot,
        PositionSnapshot,
        db,
        init_db,
    )
    from src.ledger import Ledger

    init_db()
    name = str(row.get("account") or "").strip().upper()
    day = str(row.get("snapshot_date") or "")[:10]
    if not name or not day:
        return False
    acc = Account.get_or_none(Account.name == name)
    if acc is None or not is_paper_kind(acc.kind):
        return False
    holdings = row.get("holdings") or []
    if isinstance(holdings, str):
        try:
            holdings = json.loads(holdings)
        except (TypeError, ValueError):
            holdings = []
    if not isinstance(holdings, list):
        holdings = []

    existing_snap = PortfolioSnapshot.get_or_none(
        (PortfolioSnapshot.snapshot_date == day)
        & (PortfolioSnapshot.account == acc)
    )
    remote_updated = row.get("updated_at")
    if existing_snap is not None and remote_updated is not None:
        if not _remote_is_newer(remote_updated, existing_snap.created_at):
            return False

    with db.atomic():
        snap, _ = PortfolioSnapshot.get_or_create(
            snapshot_date=day,
            account=acc,
            defaults={
                "net_worth_cents": _int(row.get("net_worth_cents"), 0),
                "invested_cents": _int(row.get("invested_cents"), 0),
                "cash_cents": _int(row.get("cash_cents"), 0),
                "cost_basis_cents": _int(row.get("cost_basis_cents"), 0),
                "day_change_cents": _int(row.get("day_change_cents"), 0),
                "fx_rate_e8": _int(row.get("fx_rate_e8"), 100_000_000),
            },
        )
        snap.net_worth_cents = _int(row.get("net_worth_cents"), 0)
        snap.invested_cents = _int(row.get("invested_cents"), 0)
        snap.cash_cents = _int(row.get("cash_cents"), 0)
        snap.cost_basis_cents = _int(row.get("cost_basis_cents"), 0)
        snap.day_change_cents = _int(row.get("day_change_cents"), 0)
        snap.fx_rate_e8 = _int(row.get("fx_rate_e8"), 100_000_000)
        snapshot_stamp = row.get("created_at") or remote_updated
        if snapshot_stamp:
            snap.created_at = str(snapshot_stamp)
        snap.save()

        PositionSnapshot.delete().where(PositionSnapshot.snapshot == snap).execute()
        ledger = Ledger()
        for item in holdings:
            if not isinstance(item, Mapping):
                continue
            ticker = str(item.get("ticker") or "").strip().upper()
            if not ticker:
                continue
            instrument = ledger.get_or_create_instrument(
                ticker,
                currency=item.get("instrument_currency") or None,
                exchange=str(item.get("exchange") or ""),
            )
            PositionSnapshot.create(
                snapshot=snap,
                account=acc,
                instrument=instrument,
                shares_micros=_int(item.get("shares_micros"), 0),
                price_cents=(
                    _int(item.get("price_cents"))
                    if item.get("price_cents") is not None
                    else None
                ),
                value_cents=(
                    _int(item.get("value_cents"))
                    if item.get("value_cents") is not None
                    else None
                ),
                cost_basis_cents=(
                    _int(item.get("cost_basis_cents"))
                    if item.get("cost_basis_cents") is not None
                    else None
                ),
                unrealized_pnl_cents=(
                    _int(item.get("unrealized_pnl_cents"))
                    if item.get("unrealized_pnl_cents") is not None
                    else None
                ),
                realized_pnl_cents=_int(item.get("realized_pnl_cents"), 0),
                weight_e6=_int(item.get("weight_e6"), 0),
            )
    return True


def serialize_paper_compares(account: str | None = None) -> list[dict[str, Any]]:
    """Serialize local paper compare captures for Supabase."""
    from src.database import PaperCompareSnapshot, init_db

    init_db()
    names = [
        acc.name
        for acc in _paper_account_rows(account)
    ]
    query = PaperCompareSnapshot.select()
    if account:
        name = str(account).strip().upper()
        query = query.where(PaperCompareSnapshot.account == name)
    elif names:
        query = query.where(PaperCompareSnapshot.account.in_(names))
    else:
        return []
    out: list[dict[str, Any]] = []
    for row in query.order_by(PaperCompareSnapshot.captured_on, PaperCompareSnapshot.id):
        try:
            payload = json.loads(row.payload or "{}")
        except (TypeError, ValueError):
            payload = {}
        if not isinstance(payload, Mapping):
            payload = {}
        out.append(
            {
                "account": row.account,
                "captured_on": row.captured_on,
                "report_end": row.report_end,
                "benchmark": row.benchmark,
                "payload": dict(payload),
                "captured_at": row.captured_at,
                "updated_at": row.captured_at,
            }
        )
    return out


def serialize_paper_settings() -> list[dict[str, Any]]:
    """Serialize the effective paper settings as key/value rows."""
    from src.paper import load_paper_settings

    settings = load_paper_settings()
    return [
        {"key": str(key), "value": str(value)}
        for key, value in settings.items()
    ]


def hydrate_paper_settings(rows: Iterable[Mapping[str, Any]]) -> int:
    """Apply remote paper settings when the local DB has no overrides yet."""
    from src.database import Setting, init_db
    from src.paper import DEFAULT_PAPER_SETTINGS, _coerce_setting

    init_db()
    existing = (
        Setting.select()
        .where(Setting.key.in_(list(DEFAULT_PAPER_SETTINGS.keys())))
        .count()
    )
    if existing:
        return 0
    applied = 0
    for row in rows:
        key = str(row.get("key") or "").strip()
        if key not in DEFAULT_PAPER_SETTINGS:
            continue
        raw = row.get("value")
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                parsed = raw
        else:
            parsed = raw
        value = _coerce_setting(key, parsed)
        Setting.get_or_create(key=key, defaults={"value": str(value)})
        applied += 1
    return applied


def hydrate_paper_compare(row: Mapping[str, Any]) -> bool:
    """Upsert one remote paper compare capture into SQLite."""
    from src.database import PaperCompareSnapshot, init_db
    from src.money import utc_now_iso

    init_db()
    account = str(row.get("account") or "").strip().upper()
    captured_on = str(row.get("captured_on") or "")[:10]
    if not account or not captured_on:
        return False
    payload = row.get("payload") or {}
    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
        except (TypeError, ValueError):
            parsed = {}
        payload_text = payload
    else:
        parsed = dict(payload) if isinstance(payload, Mapping) else {}
        payload_text = json.dumps(parsed, sort_keys=True)
    if not isinstance(parsed, Mapping):
        payload_text = "{}"

    row_obj = PaperCompareSnapshot.get_or_none(
        (PaperCompareSnapshot.account == account)
        & (PaperCompareSnapshot.captured_on == captured_on)
    )
    report_end = str(row.get("report_end") or "")[:10] or None
    benchmark = str(row.get("benchmark") or "") or None
    captured_at = str(row.get("captured_at") or "") or utc_now_iso()
    if row_obj is None:
        PaperCompareSnapshot.create(
            account=account,
            captured_on=captured_on,
            report_end=report_end,
            benchmark=benchmark,
            payload=payload_text,
            captured_at=captured_at,
        )
    else:
        remote_updated = row.get("updated_at")
        if remote_updated is not None and not _remote_is_newer(
            remote_updated, row_obj.captured_at
        ):
            return False
        row_obj.report_end = report_end
        row_obj.benchmark = benchmark
        row_obj.payload = payload_text
        row_obj.captured_at = captured_at
        row_obj.save()
    return True


# ---------------------------------------------------------------------------
# REST operations
# ---------------------------------------------------------------------------


def _get_rows(
    client: Any, rest_url: str, table: str, api_key: str, account: str | None = None
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"select": "*"}
    if account:
        params["account"] = f"eq.{str(account).strip().upper()}"
    resp = client.get(
        f"{rest_url}/{table}",
        headers=_headers(api_key),
        params=params,
    )
    resp.raise_for_status()
    rows = resp.json() or []
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, Mapping)]


def _upsert_rows(
    client: Any,
    rest_url: str,
    table: str,
    api_key: str,
    on_conflict: str,
    rows: Iterable[Mapping[str, Any]],
) -> int:
    payloads = [dict(row) for row in rows]
    if not payloads:
        return 0
    headers = _headers(api_key, prefer="resolution=merge-duplicates")
    for start in range(0, len(payloads), 50):
        batch = payloads[start : start + 50]
        resp = client.post(
            f"{rest_url}/{table}?on_conflict={on_conflict}",
            json=batch,
            headers=headers,
        )
        resp.raise_for_status()
    return len(payloads)


def _client_runner(client: Any, fn: Any) -> Any:
    if client is not None:
        return fn(client)
    import httpx

    with httpx.Client(timeout=20) as cli:
        return fn(cli)


def pull_paper_state(
    account: str | None = None,
    *,
    force: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """Pull remote paper state into the local SQLite ledger."""
    summary: dict[str, Any] = {
        "enabled": False,
        "accounts": 0,
        "snapshots": 0,
        "compares": 0,
        "settings": 0,
        "kept_local": [],
        "errors": [],
    }
    if not _sync_enabled(force):
        return summary
    rest_url, api_key = _rest_config()
    if not rest_url or not api_key:
        summary["reason"] = "unconfigured"
        return summary
    summary["enabled"] = True
    wanted = str(account).strip().upper() if account else None

    def _run(cli: Any) -> None:
        try:
            summary["settings"] = hydrate_paper_settings(
                _get_rows(cli, rest_url, TABLE_SETTINGS, api_key)
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not pull paper settings from Supabase: %s", exc)
            summary["errors"].append(f"paper_settings: {exc}")
        try:
            account_rows = _get_rows(
                cli, rest_url, TABLE_ACCOUNTS, api_key, wanted
            )
            for row in account_rows:
                name = str(row.get("account") or "").strip().upper()
                if not name:
                    continue
                existing = None
                try:
                    from src.database import Account, init_db

                    init_db()
                    existing = Account.get_or_none(Account.name == name)
                except Exception:  # noqa: BLE001
                    existing = None
                if existing is not None and is_paper_kind(existing.kind):
                    local_payload = serialize_paper_account(existing)
                    if not _should_adopt_remote(local_payload, row):
                        summary["kept_local"].append(name)
                        continue
                    if _payload_signature(local_payload) == _payload_signature(row):
                        continue
                if existing is not None and not is_paper_kind(existing.kind):
                    log.warning(
                        "Remote paper account %s conflicts with local non-paper account; skipping.",
                        name,
                    )
                    continue
                if hydrate_paper_account(row):
                    summary["accounts"] += 1
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not pull paper accounts from Supabase: %s", exc)
            summary["errors"].append(f"paper_accounts: {exc}")

        try:
            for row in _get_rows(
                cli, rest_url, TABLE_SNAPSHOTS, api_key, wanted
            ):
                if hydrate_paper_snapshot(row):
                    summary["snapshots"] += 1
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not pull paper snapshots from Supabase: %s", exc)
            summary["errors"].append(f"paper_snapshots: {exc}")

        try:
            for row in _get_rows(
                cli, rest_url, TABLE_COMPARES, api_key, wanted
            ):
                if hydrate_paper_compare(row):
                    summary["compares"] += 1
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not pull paper compare snapshots from Supabase: %s", exc)
            summary["errors"].append(f"paper_compare_snapshots: {exc}")

    try:
        _client_runner(client, _run)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not pull paper state from Supabase: %s", exc)
        summary["errors"].append(str(exc))
    return summary


def push_paper_state(
    account: str | None = None,
    *,
    force: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """Push local paper ledger, snapshots and compare captures to Supabase."""
    from src.money import utc_now_iso

    summary: dict[str, Any] = {
        "enabled": False,
        "accounts": 0,
        "snapshots": 0,
        "compares": 0,
        "settings": 0,
        "errors": [],
    }
    if not _sync_enabled(force):
        return summary
    rest_url, api_key = _rest_config()
    if not rest_url or not api_key:
        summary["reason"] = "unconfigured"
        return summary
    summary["enabled"] = True
    now = utc_now_iso()

    try:
        account_rows = []
        for acc in _paper_account_rows(account):
            row = serialize_paper_account(acc)
            row["updated_at"] = now
            account_rows.append(row)
        snapshot_rows = []
        for row in serialize_paper_snapshots(account):
            row["updated_at"] = row.get("created_at") or now
            snapshot_rows.append(row)
        compare_rows = []
        for row in serialize_paper_compares(account):
            row["updated_at"] = row.get("captured_at") or now
            compare_rows.append(row)
        setting_rows = serialize_paper_settings()
        for row in setting_rows:
            row["updated_at"] = now
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not serialize paper state: %s", exc)
        summary["errors"].append(str(exc))
        return summary

    def _run(cli: Any) -> None:
        try:
            summary["settings"] = _upsert_rows(
                cli,
                rest_url,
                TABLE_SETTINGS,
                api_key,
                "key",
                setting_rows,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not push paper settings to Supabase: %s", exc)
            summary["errors"].append(f"paper_settings: {exc}")
        try:
            summary["accounts"] = _upsert_rows(
                cli,
                rest_url,
                TABLE_ACCOUNTS,
                api_key,
                "account",
                account_rows,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not push paper accounts to Supabase: %s", exc)
            summary["errors"].append(f"paper_accounts: {exc}")
        try:
            summary["snapshots"] = _upsert_rows(
                cli,
                rest_url,
                TABLE_SNAPSHOTS,
                api_key,
                "account,snapshot_date",
                snapshot_rows,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not push paper snapshots to Supabase: %s", exc)
            summary["errors"].append(f"paper_snapshots: {exc}")
        try:
            summary["compares"] = _upsert_rows(
                cli,
                rest_url,
                TABLE_COMPARES,
                api_key,
                "account,captured_on",
                compare_rows,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not push paper compare captures to Supabase: %s", exc)
            summary["errors"].append(f"paper_compare_snapshots: {exc}")

    try:
        _client_runner(client, _run)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not push paper state to Supabase: %s", exc)
        summary["errors"].append(str(exc))
    return summary


def sync_paper_state(
    account: str | None = None,
    *,
    push: bool = True,
    force: bool = False,
    client: Any = None,
) -> dict[str, Any]:
    """Pull remote paper state, then push local state (unless disabled)."""
    pulled = pull_paper_state(account=account, force=force, client=client)
    pushed = (
        push_paper_state(account=account, force=force, client=client)
        if push
        else {
            "enabled": pulled.get("enabled", False),
            "accounts": 0,
            "snapshots": 0,
            "compares": 0,
            "settings": 0,
            "errors": [],
        }
    )
    return {
        "account": str(account).strip().upper() if account else None,
        "pulled": pulled,
        "pushed": pushed,
    }
