"""m005 — multi-predictor dimension for the track record.

The outcome table was keyed by ``(run_date, ticker, horizon_days, benchmark)``,
which can only hold one source. Imported quant-alg predictions need to be
evaluated beside the composite score, so this migration:

- adds ``predictor``, ``score``, ``probability_up``, ``tier`` and ``model_id``
  to ``signal_outcome`` (existing rows become ``composite``);
- replaces the old four-column unique index with a five-column one;
- creates the ``prediction`` table (what was predicted, before the outcome).
"""

from __future__ import annotations

VERSION = 5
DESCRIPTION = "add predictor dimension and prediction table"

_NEW_OUTCOME_COLUMNS = {
    "predictor": "TEXT NOT NULL DEFAULT 'composite'",
    "score": "REAL",
    "probability_up": "REAL",
    "tier": "TEXT NOT NULL DEFAULT 'composite'",
    "model_id": "TEXT",
    "direction": "INTEGER",
}
_NEW_KEY_COLUMNS = ["run_date", "ticker", "horizon_days", "predictor", "benchmark"]
_OLD_KEY_COLUMNS = ["run_date", "ticker", "horizon_days", "benchmark"]


def _columns(db, table: str) -> set[str]:
    rows = db.execute_sql(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def _index_columns(db, name: str) -> list[str]:
    rows = db.execute_sql(f'PRAGMA index_info("{name}")').fetchall()
    return [row[2] for row in rows]


def _unique_indexes(db, table: str) -> list[tuple[str, str]]:
    """Return ``(name, origin)`` for unique indexes on ``table``."""
    rows = db.execute_sql(f"PRAGMA index_list({table})").fetchall()
    # (seq, name, unique, origin, partial)
    return [(row[1], row[3]) for row in rows if int(row[2]) == 1]


def _has_unique_index(db, table: str, columns: list[str]) -> bool:
    return any(
        _index_columns(db, name) == columns
        for name, _origin in _unique_indexes(db, table)
    )


def up(db) -> None:
    columns = _columns(db, "signal_outcome")
    for name, ddl in _NEW_OUTCOME_COLUMNS.items():
        if name not in columns:
            db.execute_sql(f"ALTER TABLE signal_outcome ADD COLUMN {name} {ddl}")

    # The old key would reject a model row for the same date/ticker/horizon.
    # Only named indexes can be dropped; a UNIQUE table constraint (origin='u')
    # would require a table rebuild, which the current schema never uses.
    for name, origin in _unique_indexes(db, "signal_outcome"):
        if origin == "u":
            continue
        if _index_columns(db, name) == _OLD_KEY_COLUMNS:
            db.execute_sql(f'DROP INDEX IF EXISTS "{name}"')

    if not _has_unique_index(db, "signal_outcome", _NEW_KEY_COLUMNS):
        db.execute_sql(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_signal_outcome_predictor_unique"
            " ON signal_outcome"
            " (run_date, ticker, horizon_days, predictor, benchmark)"
        )

    from src.database import Prediction

    db.create_tables([Prediction], safe=True)
    db.execute_sql(
        "CREATE INDEX IF NOT EXISTS idx_prediction_ticker_date"
        " ON prediction (ticker, run_date)"
    )
    db.execute_sql(
        "CREATE INDEX IF NOT EXISTS idx_prediction_predictor"
        " ON prediction (predictor)"
    )


def down(db) -> None:
    db.execute_sql("DROP INDEX IF EXISTS idx_prediction_predictor")
    db.execute_sql("DROP INDEX IF EXISTS idx_prediction_ticker_date")
    db.execute_sql("DROP TABLE IF EXISTS prediction")
    db.execute_sql("DROP INDEX IF EXISTS idx_signal_outcome_predictor_unique")
    # SQLite cannot reliably drop columns; the added columns are harmless.
