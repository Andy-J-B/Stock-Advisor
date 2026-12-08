"""m003 — signal outcome tracking (track record).

Creates the local ``signal_outcome`` table used by ``main.py track-record``.
The Supabase mirror lives in ``sql/supabase_brief.sql``.
"""

from __future__ import annotations

VERSION = 3
DESCRIPTION = "add signal_outcome table for track record evaluation"


def up(db) -> None:
    from src.database import ALL_MODELS

    # ``safe=True`` creates only missing tables, so this is a no-op for every
    # model except the newly added SignalOutcome.
    db.create_tables(ALL_MODELS, safe=True)
    db.execute_sql(
        "CREATE INDEX IF NOT EXISTS idx_signal_outcome_ticker_date"
        " ON signal_outcome (ticker, run_date)"
    )


def down(db) -> None:
    db.execute_sql("DROP TABLE IF EXISTS signal_outcome")
