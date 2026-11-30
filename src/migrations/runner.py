"""Versioned migration runner for the local SQLite database."""

from __future__ import annotations

import hashlib
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.migrations import MIGRATIONS

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
BACKUP_DIR = DATA_DIR / "backups"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _is_memory(database: Any) -> bool:
    text = str(database)
    return text in (":memory:", "") or text.startswith("file::memory:")


def ensure_version_table(db) -> None:
    db.execute_sql(
        """
        CREATE TABLE IF NOT EXISTS schema_version (
            version      INTEGER PRIMARY KEY,
            applied_at   TEXT NOT NULL,
            description  TEXT NOT NULL,
            checksum     TEXT
        )
        """
    )
    db.execute_sql(
        """
        CREATE TABLE IF NOT EXISTS migration_run (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            version      INTEGER NOT NULL,
            applied_at   TEXT NOT NULL,
            description  TEXT NOT NULL,
            checksum     TEXT,
            status       TEXT NOT NULL DEFAULT 'applied'
        )
        """
    )


def current_version(db) -> int:
    ensure_version_table(db)
    row = db.execute_sql("SELECT MAX(version) FROM schema_version").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _checksum(migration) -> str:
    payload = f"{getattr(migration, 'VERSION', 0)}:{getattr(migration, 'DESCRIPTION', '')}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def backup_db(db, backup_dir: Path | None = None) -> Path | None:
    """Copy the SQLite file to ``data/backups`` before a destructive migration.

    Returns the backup path, or ``None`` for in-memory databases / missing files.
    """
    database = getattr(db, "database", None)
    if database is None or _is_memory(database):
        return None
    source = Path(str(database))
    if not source.exists():
        return None
    target_dir = Path(backup_dir) if backup_dir else BACKUP_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = target_dir / f"{source.stem}-{stamp}{source.suffix}"
    shutil.copy2(source, target)
    log.info("Database backup written to %s", target)
    return target


def pending_migrations(db) -> list:
    version = current_version(db)
    return [m for m in sorted(MIGRATIONS, key=lambda m: m.VERSION) if m.VERSION > version]


def apply_pending(db, *, backup: bool = True) -> int:
    """Apply every migration newer than ``schema_version`` and return the version.

    Each migration runs inside its own transaction.  A file-backed database is
    backed up first; if a migration raises, the backup is restored and the
    original database is left usable at its previous version.
    """
    ensure_version_table(db)
    pending = pending_migrations(db)
    if not pending:
        return current_version(db)

    database = getattr(db, "database", None)
    source = None if database is None or _is_memory(database) else Path(str(database))
    backup_path = backup_db(db) if backup else None

    # SQLite cannot toggle foreign_keys inside a transaction; migrations that
    # rebuild legacy tables do it themselves before entering db.atomic().
    try:
        for migration in pending:
            version = migration.VERSION
            description = migration.DESCRIPTION
            log.info("Applying migration %s: %s", version, description)
            with db.atomic():
                migration.up(db)
                checksum = _checksum(migration)
                db.execute_sql(
                    "INSERT OR REPLACE INTO schema_version (version, applied_at, description, checksum)"
                    " VALUES (?, ?, ?, ?)",
                    (version, _utc_now(), description, checksum),
                )
                db.execute_sql(
                    "INSERT INTO migration_run (version, applied_at, description, checksum, status)"
                    " VALUES (?, ?, ?, ?, 'applied')",
                    (version, _utc_now(), description, checksum),
                )
            log.info("Applied migration %s", version)
    except Exception:
        if backup_path and source and source.exists():
            log.error("Migration failed; restoring backup %s", backup_path)
            _restore_backup(db, backup_path, source)
        raise

    return current_version(db)


def _restore_backup(db, backup_path: Path, source: Path) -> None:
    """Replace a file-backed database with a pre-migration backup."""
    if not db.is_closed():
        db.close()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{source}{suffix}")
        if sidecar.exists():
            sidecar.unlink()
    shutil.copy2(backup_path, source)
    db.connect()


def legacy_tables(db) -> list[str]:
    """Return the names of archived v1 tables (``legacy_*``)."""
    return [
        row[0]
        for row in db.execute_sql(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'legacy_%'"
            " ORDER BY name"
        )
    ]


def drop_legacy_tables(db) -> list[str]:
    """Drop every ``legacy_*`` table, tolerating the FKs between them.

    The v1 tables reference each other (holding → account, etc.), so SQLite
    rejects an arbitrary drop order while foreign keys are enforced.  Disable
    enforcement for the duration of the drop and restore it afterwards; the v2
    schema does not reference any legacy table, so this is safe.
    """
    tables = legacy_tables(db)
    if not tables:
        return []
    db.execute_sql("PRAGMA foreign_keys = OFF")
    try:
        with db.atomic():
            for name in tables:
                db.execute_sql(f'DROP TABLE IF EXISTS "{name}"')
    finally:
        db.execute_sql("PRAGMA foreign_keys = ON")
    return tables
