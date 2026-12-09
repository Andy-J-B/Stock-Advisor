"""m004 — pending-state columns for the local signal_outcome table.

``track-record`` now stores ``status`` (``pending`` / ``complete``) and
``bars_elapsed`` so the dashboard can show "7d in progress, day 3/7" instead of
silently skipping horizons that have not matured yet.
"""

from __future__ import annotations

VERSION = 4
DESCRIPTION = "add pending-state columns to signal_outcome"


def _columns(db, table: str) -> set[str]:
    rows = db.execute_sql(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def up(db) -> None:
    columns = _columns(db, "signal_outcome")
    if "status" not in columns:
        db.execute_sql(
            "ALTER TABLE signal_outcome ADD COLUMN status TEXT NOT NULL DEFAULT 'complete'"
        )
    if "bars_elapsed" not in columns:
        db.execute_sql(
            "ALTER TABLE signal_outcome ADD COLUMN bars_elapsed INTEGER NOT NULL DEFAULT 0"
        )
    db.execute_sql(
        "CREATE INDEX IF NOT EXISTS idx_signal_outcome_status"
        " ON signal_outcome (status)"
    )


def down(db) -> None:
    # SQLite cannot reliably drop columns on older versions; the added columns
    # are harmless for older code, so leave them in place.
    db.execute_sql("DROP INDEX IF EXISTS idx_signal_outcome_status")
