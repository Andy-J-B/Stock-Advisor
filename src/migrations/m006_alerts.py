"""m006 — alert rules and alert events for the intraday monitor (P0.3)."""

from __future__ import annotations

VERSION = 6
DESCRIPTION = "add alert rules and alert events"


def up(db) -> None:
    from src.database import AlertEvent, AlertRule

    db.create_tables([AlertRule, AlertEvent], safe=True)


def down(db) -> None:
    db.execute_sql("DROP TABLE IF EXISTS alert_event")
    db.execute_sql("DROP TABLE IF EXISTS alert_rule")
