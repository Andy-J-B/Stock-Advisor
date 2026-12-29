"""m007 — persisted paper-compare snapshots for day-over-day diffs (P2.2)."""

from __future__ import annotations

VERSION = 7
DESCRIPTION = "add paper_compare_snapshot table"


def up(db) -> None:
    from src.database import PaperCompareSnapshot

    db.create_tables([PaperCompareSnapshot], safe=True)


def down(db) -> None:
    db.execute_sql("DROP TABLE IF EXISTS paper_compare_snapshot")
