"""Ordered migration package for the local SQLite database.

Migrations are plain modules exposing ``VERSION``, ``DESCRIPTION`` and
``up(db)`` / ``down(db)``.  The runner records applied versions in
``schema_version`` and keeps an audit trail in ``migration_run``.
"""

from __future__ import annotations

# Populated as migrations are added.  Kept here (instead of importing modules
# from runner.py) to avoid import cycles with src.database.
from src.migrations import (
    m001_initial,
    m002_backfill,
    m003_signal_outcomes,
    m004_outcome_pending_state,
    m005_predictor_dimension,
    m006_alerts,
    m007_paper_compare,
)

MIGRATIONS: list = [
    m001_initial,
    m002_backfill,
    m003_signal_outcomes,
    m004_outcome_pending_state,
    m005_predictor_dimension,
    m006_alerts,
    m007_paper_compare,
]
