"""Maintenance operations for the Supabase history tables.

Currently provides :func:`purge_run_date`, which removes every date-keyed row
written by a bad nightly run (for example a brief that fired on a market
holiday).  It connects with the direct Postgres URL in ``DATABASE_URL`` (in CI
that is the ``SUPABASE_DB_URL`` secret) so the deletes run in one transaction
and can reach tables that the publishable REST key cannot delete from.

Current-state mirrors are deliberately left alone: ``portfolio_holdings``,
``portfolio_accounts``, the ``ledger_*`` tables and ``watchlist`` describe the
portfolio of record, not a single run date.  Price bars, position performance,
predictions, outcomes and every run-scoped history table *are* date-scoped and
are removed for the requested date.
"""

from __future__ import annotations

import os
from datetime import date

import psycopg

# Tables intentionally not touched by a date purge (documented in README):
#   portfolio_holdings, portfolio_accounts, ledger_transactions, ledger_lots,
#   ledger_disposals, ledger_dividends, watchlist

# Ordered child-before-parent so explicit deletes never rely on FK cascades.
_PURGE_OPERATIONS: tuple[tuple[str, str], ...] = (
    (
        "portfolio_snapshot_items",
        "snapshot_id IN ("
        "SELECT id FROM portfolio_snapshots "
        "WHERE run_date = %s "
        "OR run_id IN (SELECT id FROM brief_runs WHERE run_date = %s)"
        ")",
    ),
    (
        "portfolio_snapshots",
        "run_date = %s "
        "OR run_id IN (SELECT id FROM brief_runs WHERE run_date = %s)",
    ),
    (
        "ticker_scores",
        "run_id IN (SELECT id FROM brief_runs WHERE run_date = %s)",
    ),
    (
        "recommendations",
        "run_id IN (SELECT id FROM brief_runs WHERE run_date = %s)",
    ),
    ("trade_plans", "run_date = %s"),
    ("brief_runs", "run_date = %s"),
    ("market_overview", "run_date = %s"),
    ("signal_outcomes", "run_date = %s"),
    (
        "top_buys_picks",
        "run_id IN (SELECT id FROM top_buys_runs WHERE run_date = %s)",
    ),
    ("top_buys_runs", "run_date = %s"),
    (
        "stock_status_rows",
        "run_id IN (SELECT id FROM stock_status_runs WHERE run_date = %s)",
    ),
    ("stock_status_runs", "run_date = %s"),
    ("predictions", "run_date = %s"),
    ("price_bars_daily", "date = %s"),
    ("position_performance_daily", "date = %s"),
)


class SupabaseMaintenanceError(RuntimeError):
    """Raised when a maintenance operation cannot run."""


def purge_plan(target: date) -> list[tuple[str, str, tuple[str, ...]]]:
    """Return ``(table, where_sql, params)`` in delete order for *target*."""
    params = (target.isoformat(),)
    plan: list[tuple[str, str, tuple[str, ...]]] = []
    for table, where in _PURGE_OPERATIONS:
        placeholders = where.count("%s")
        plan.append((table, where, params * placeholders))
    return plan


def purge_run_date(
    target: date | str,
    *,
    dsn: str | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Delete all date-keyed Supabase rows for *target*.

    With ``dry_run=True`` only ``COUNT(*)`` queries run and nothing is
    modified.  Returns an ordered mapping ``{table: affected_rows}``.
    """
    if isinstance(target, str):
        try:
            target = date.fromisoformat(target)
        except ValueError as exc:
            raise ValueError("target must be an ISO date (YYYY-MM-DD)") from exc

    dsn = dsn or os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL") or ""
    if not dsn:
        raise SupabaseMaintenanceError(
            "DATABASE_URL (or SUPABASE_DB_URL) is not set — cannot reach Supabase."
        )

    counts: dict[str, int] = {}
    try:
        with psycopg.connect(dsn, connect_timeout=20) as conn:
            with conn.cursor() as cur:
                for table, where, params in purge_plan(target):
                    if dry_run:
                        cur.execute(
                            f"SELECT COUNT(*) FROM {table} WHERE {where}",
                            params,
                        )
                        row = cur.fetchone()
                        counts[table] = int(row[0]) if row else 0
                    else:
                        cur.execute(
                            f"DELETE FROM {table} WHERE {where}",
                            params,
                        )
                        counts[table] = max(int(cur.rowcount), 0)
    except psycopg.Error as exc:
        raise SupabaseMaintenanceError(f"Supabase purge failed: {exc}") from exc
    return counts
