"""Import quant-alg prediction snapshots into the local ``prediction`` table.

The snapshot contract is documented in quant-alg's ``docs/predictions.md`` and
validated here defensively: a mismatched contract, schema version, or row shape
is a hard failure, never a guess. Parquet is preferred for speed; JSONL is the
portable fallback (and the only format whose ``content_sha`` can be verified).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable

log = logging.getLogger(__name__)

CONTRACT = "quant-alg/predictions"
SCHEMA_VERSION = 1
TIERS = {"validated", "research", "stale"}

REQUIRED_MANIFEST_FIELDS = {
    "contract",
    "schema_version",
    "snapshot_id",
    "generated_at",
    "as_of_bar",
    "source_window",
    "feature_pipeline_fingerprint",
    "predictors",
    "horizons",
    "row_count",
    "content_sha",
}
REQUIRED_ROW_FIELDS = {
    "run_date",
    "ticker",
    "horizon_days",
    "predictor",
    "direction",
    "score",
    "validated_edge",
    "tier",
}

DB_FIELDS = [
    "run_date",
    "ticker",
    "horizon_days",
    "predictor",
    "direction",
    "probability_up",
    "confidence",
    "score",
    "validated_edge",
    "tier",
    "model_id",
    "feature_fingerprint",
    "snapshot_id",
]


class SnapshotError(ValueError):
    """Raised when a snapshot violates the contract."""


@dataclass
class Snapshot:
    path: Path
    manifest: dict[str, Any]
    rows: list[dict[str, Any]]


@dataclass
class ImportResult:
    """What a snapshot import actually covered (for the nightly brief)."""

    written: int
    snapshot_id: str
    since: date | None
    until: date | None
    predictors: list[str]


def read_manifest(path: Path | str) -> dict[str, Any]:
    manifest_path = Path(path) / "manifest.json"
    if not manifest_path.exists():
        raise SnapshotError(f"no manifest.json in {path}")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as exc:
        raise SnapshotError(f"invalid manifest.json: {exc}") from exc

    missing = REQUIRED_MANIFEST_FIELDS - set(manifest)
    if missing:
        raise SnapshotError(f"manifest missing fields: {sorted(missing)}")
    if manifest["contract"] != CONTRACT:
        raise SnapshotError(
            f"unknown contract {manifest['contract']!r}; expected {CONTRACT!r}"
        )
    if int(manifest["schema_version"]) != SCHEMA_VERSION:
        raise SnapshotError(
            f"schema_version {manifest['schema_version']!r} unsupported "
            f"(expected {SCHEMA_VERSION})"
        )
    return manifest


def _read_rows(path: Path, *, verify_content: bool) -> list[dict[str, Any]]:
    parquet = path / "predictions.parquet"
    jsonl = path / "predictions.jsonl"

    if parquet.exists() and not verify_content:
        try:
            import pandas as pd

            frame = pd.read_parquet(parquet)
            return frame.to_dict("records")
        except Exception as exc:  # noqa: BLE001
            log.warning("could not read %s (%s); falling back to JSONL", parquet, exc)

    if not jsonl.exists():
        raise SnapshotError(f"no predictions.parquet or predictions.jsonl in {path}")

    raw = jsonl.read_bytes()
    if verify_content:
        manifest = read_manifest(path)
        digest = hashlib.sha256(raw).hexdigest()
        if digest != manifest["content_sha"]:
            raise SnapshotError(
                f"content_sha mismatch: file={digest} manifest={manifest['content_sha']}"
            )
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SnapshotError(f"bad JSONL at line {line_no}: {exc}") from exc
    return rows


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise SnapshotError(f"not a number: {value!r}") from exc


def _normalize_row(row: dict[str, Any], line_hint: str) -> dict[str, Any]:
    missing = REQUIRED_ROW_FIELDS - set(row)
    if missing:
        raise SnapshotError(f"{line_hint}: missing fields {sorted(missing)}")

    try:
        direction = int(row["direction"])
        horizon = int(row["horizon_days"])
    except (TypeError, ValueError) as exc:
        raise SnapshotError(f"{line_hint}: bad integer field") from exc
    if direction not in (-1, 0, 1):
        raise SnapshotError(f"{line_hint}: direction must be -1/0/+1, got {direction}")
    if horizon < 1:
        raise SnapshotError(f"{line_hint}: horizon_days must be >= 1")

    tier = str(row["tier"])
    if tier not in TIERS:
        raise SnapshotError(f"{line_hint}: unknown tier {tier!r}")

    ticker = str(row["ticker"]).upper().strip()
    predictor = str(row["predictor"]).strip()
    if not ticker or not predictor:
        raise SnapshotError(f"{line_hint}: empty ticker or predictor")

    return {
        "run_date": str(row["run_date"]),
        "ticker": ticker,
        "horizon_days": horizon,
        "predictor": predictor,
        "direction": direction,
        "probability_up": _float_or_none(row.get("probability_up")),
        "confidence": _float_or_none(row.get("confidence")),
        "score": _float_or_none(row.get("score")),
        "validated_edge": bool(row["validated_edge"]),
        "tier": tier,
        "model_id": row.get("model_id"),
        "feature_fingerprint": row.get("feature_fingerprint"),
        "snapshot_id": row.get("snapshot_id"),
    }


def load_snapshot(
    path: Path | str,
    *,
    verify_content: bool = False,
) -> Snapshot:
    """Load and validate a snapshot. Rows are normalized to DB field names."""
    root = Path(path)
    manifest = read_manifest(root)
    raw_rows = _read_rows(root, verify_content=verify_content)
    rows = [_normalize_row(row, f"row {i}") for i, row in enumerate(raw_rows, start=1)]
    for row in rows:
        if not row.get("snapshot_id"):
            row["snapshot_id"] = manifest["snapshot_id"]
    if len(rows) != int(manifest["row_count"]):
        raise SnapshotError(
            f"row_count mismatch: file={len(rows)} manifest={manifest['row_count']}"
        )
    return Snapshot(path=root, manifest=manifest, rows=rows)


def _filter_rows(
    rows: Iterable[dict[str, Any]],
    *,
    predictors: set[str] | None,
    horizons: set[int] | None,
    since: date | None,
    until: date | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if predictors and row["predictor"] not in predictors:
            continue
        if horizons and int(row["horizon_days"]) not in horizons:
            continue
        run_date = row["run_date"]
        if since and run_date < since.isoformat():
            continue
        if until and run_date > until.isoformat():
            continue
        out.append(row)
    return out


def import_snapshot_with_meta(
    path: Path | str,
    *,
    predictors: Iterable[str] | None = None,
    horizons: Iterable[int] | None = None,
    since: date | None = None,
    until: date | None = None,
    verify_content: bool = False,
    chunk_size: int = 2000,
) -> ImportResult:
    """Upsert a snapshot and report the window/predictors that were written.

    The key is ``(run_date, ticker, horizon_days, predictor)``, so reruns are
    idempotent.
    """
    from src.database import Prediction, db, init_db

    snap = load_snapshot(path, verify_content=verify_content)
    rows = _filter_rows(
        snap.rows,
        predictors=set(predictors) if predictors else None,
        horizons={int(h) for h in horizons} if horizons else None,
        since=since,
        until=until,
    )
    snapshot_id = str(snap.manifest["snapshot_id"])
    if not rows:
        log.warning("snapshot %s produced no rows after filtering", snapshot_id)
        return ImportResult(0, snapshot_id, None, None, [])

    init_db()
    written = 0
    with db.atomic():
        for start in range(0, len(rows), chunk_size):
            chunk = rows[start : start + chunk_size]
            Prediction.replace_many(chunk, fields=DB_FIELDS).execute()
            written += len(chunk)
    run_dates = sorted(row["run_date"] for row in rows)
    result = ImportResult(
        written=written,
        snapshot_id=snapshot_id,
        since=date.fromisoformat(run_dates[0]),
        until=date.fromisoformat(run_dates[-1]),
        predictors=sorted({row["predictor"] for row in rows}),
    )
    log.info(
        "imported %d prediction rows from %s (%d predictors, %d horizons, %s..%s)",
        written,
        snapshot_id,
        len(result.predictors),
        len({r["horizon_days"] for r in rows}),
        result.since,
        result.until,
    )
    return result


def import_snapshot(
    path: Path | str,
    *,
    predictors: Iterable[str] | None = None,
    horizons: Iterable[int] | None = None,
    since: date | None = None,
    until: date | None = None,
    verify_content: bool = False,
    chunk_size: int = 2000,
) -> int:
    """Backwards-compatible wrapper returning the number of imported rows."""
    return import_snapshot_with_meta(
        path,
        predictors=predictors,
        horizons=horizons,
        since=since,
        until=until,
        verify_content=verify_content,
        chunk_size=chunk_size,
    ).written


def snapshot_signals(
    path: Path | str,
    *,
    predictors: Iterable[str] | None = None,
    horizons: Iterable[int] | None = None,
    since: date | None = None,
    until: date | None = None,
) -> list[Any]:
    """Map snapshot rows to ``track_record.Signal`` objects (no DB write)."""
    snap = load_snapshot(path)
    rows = _filter_rows(
        snap.rows,
        predictors=set(predictors) if predictors else None,
        horizons={int(h) for h in horizons} if horizons else None,
        since=since,
        until=until,
    )
    return [_signal_from_row(row) for row in rows]


def _signal_from_row(row: dict[str, Any]) -> Any:
    from src.track_record import Signal

    return Signal(
        run_date=date.fromisoformat(row["run_date"]),
        ticker=row["ticker"],
        composite=float(row["score"] or 0.0),
        predictor=row["predictor"],
        direction=int(row["direction"]),
        probability_up=row["probability_up"],
        tier=row["tier"],
        model_id=row.get("model_id"),
        snapshot_id=row.get("snapshot_id"),
        horizon_days=int(row["horizon_days"]),
        score=row["score"],
    )


def signals_from_db(
    *,
    since: date | None = None,
    until: date | None = None,
    ticker: str | None = None,
    predictors: Iterable[str] | None = None,
    horizons: Iterable[int] | None = None,
) -> list[Any]:
    """Load imported predictions from SQLite as ``track_record.Signal`` rows."""
    from src.database import Prediction, init_db

    init_db()
    query = Prediction.select()
    if since:
        query = query.where(Prediction.run_date >= since.isoformat())
    if until:
        query = query.where(Prediction.run_date <= until.isoformat())
    if ticker:
        query = query.where(Prediction.ticker == ticker.upper())
    if predictors:
        query = query.where(Prediction.predictor.in_(list(predictors)))
    if horizons:
        query = query.where(Prediction.horizon_days.in_([int(h) for h in horizons]))

    signals: list[Any] = []
    for row in query.iterator():
        signals.append(
            _signal_from_row(
                {
                    "run_date": row.run_date,
                    "ticker": row.ticker,
                    "horizon_days": row.horizon_days,
                    "predictor": row.predictor,
                    "direction": row.direction,
                    "probability_up": row.probability_up,
                    "score": row.score,
                    "tier": row.tier,
                    "model_id": row.model_id,
                    "snapshot_id": row.snapshot_id,
                }
            )
        )
    return signals
