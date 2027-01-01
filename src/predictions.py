"""Import quant-alg prediction snapshots into the local ``prediction`` table.

The snapshot contract is documented in quant-alg's ``docs/predictions.md`` and
validated here defensively: a mismatched contract, schema version, or row shape
is a hard failure, never a guess. Parquet is preferred for speed; JSONL is the
portable fallback (and the only format whose ``content_sha`` can be verified).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import date, timedelta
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
    supabase_written: int = 0


@dataclass
class SyncResult:
    """End-to-end prediction sync: import, Supabase mirror, evaluation."""

    imported: ImportResult
    supabase_predictions_written: int
    signals_evaluated: int
    outcomes_complete: int
    effective_since: date
    horizons: list[int]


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
    persist_supabase: bool = False,
) -> ImportResult:
    """Upsert a snapshot and report the window/predictors that were written.

    The key is ``(run_date, ticker, horizon_days, predictor)``, so reruns are
    idempotent. With ``persist_supabase`` the same rows are mirrored into the
    Supabase ``predictions`` table so later runs can evaluate predictions that
    are still pending when the nightly job's local SQLite database disappears.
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
    if persist_supabase:
        result.supabase_written = persist_predictions_supabase(rows)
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


def persist_predictions_supabase(rows: Iterable[dict[str, Any]]) -> int:
    """Mirror normalized snapshot rows into Supabase ``predictions``.

    The table is keyed by ``(run_date, ticker, horizon_days, predictor)`` and
    already has read/write RLS policies in ``sql/supabase_brief.sql``. Returns
    the number of rows sent (0 when Supabase is not configured or the request
    fails; callers that require a durable mirror can detect that).
    """
    acked_rows = list(rows)
    if not acked_rows:
        return 0
    from src.track_record import _rest_upsert

    payloads = [
        {field: row.get(field) for field in DB_FIELDS}
        for row in acked_rows
    ]
    return _rest_upsert(
        "predictions",
        payloads,
        on_conflict="run_date,ticker,horizon_days,predictor",
    )


def _as_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def signals_from_supabase(
    *,
    since: date | None = None,
    until: date | None = None,
    ticker: str | None = None,
    predictors: Iterable[str] | None = None,
    horizons: Iterable[int] | None = None,
) -> list[Any]:
    """Load tracked predictions from Supabase as ``track_record.Signal`` rows.

    This is the durable source across CI runs: the local SQLite table is
    ephemeral, so a prediction made on day 0 must remain discoverable on day 30
    when its 30-day horizon matures.
    """
    from src.track_record import _rest_get_all

    params: dict[str, Any] = {
        "select": (
            "run_date,ticker,horizon_days,predictor,direction,probability_up,"
            "score,tier,model_id,snapshot_id"
        ),
        "order": "run_date.asc",
    }
    if since and until:
        params["and"] = (
            f"(run_date.gte.{since.isoformat()},"
            f"run_date.lte.{until.isoformat()})"
        )
    elif since:
        params["run_date"] = f"gte.{since.isoformat()}"
    elif until:
        params["run_date"] = f"lte.{until.isoformat()}"
    if ticker:
        params["ticker"] = f"eq.{ticker.upper()}"
    if predictors:
        wanted = sorted({str(p) for p in predictors})
        params["predictor"] = f"in.({','.join(wanted)})"
    if horizons:
        wanted_h = sorted({int(h) for h in horizons})
        params["horizon_days"] = f"in.({','.join(str(h) for h in wanted_h)})"

    rows = _rest_get_all("predictions", params)
    signals: list[Any] = []
    for row in rows:
        run_date = _as_date(row.get("run_date"))
        ticker_value = str(row.get("ticker") or "").upper().strip()
        if run_date is None or not ticker_value:
            continue
        try:
            horizon = int(row.get("horizon_days"))
        except (TypeError, ValueError):
            continue
        direction = row.get("direction")
        try:
            direction_int = int(direction) if direction is not None else 0
        except (TypeError, ValueError):
            direction_int = 0
        signals.append(
            _signal_from_row(
                {
                    "run_date": run_date.isoformat(),
                    "ticker": ticker_value,
                    "horizon_days": horizon,
                    "predictor": str(row.get("predictor") or ""),
                    "direction": direction_int,
                    "probability_up": _as_optional_float(row.get("probability_up")),
                    "score": _as_optional_float(row.get("score")),
                    "tier": str(row.get("tier") or "research"),
                    "model_id": row.get("model_id"),
                    "snapshot_id": row.get("snapshot_id"),
                }
            )
        )
    return signals


def _as_date(value: Any) -> date | None:
    if isinstance(value, date):
        return value
    text = str(value or "")[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _coerce_prediction_row(row: Any) -> dict[str, Any] | None:
    """Normalize one stored prediction row (Supabase or SQLite) for the paper trader."""
    if not isinstance(row, dict):
        try:
            row = dict(row)
        except (TypeError, ValueError):
            return None
    run_date = _as_date(row.get("run_date"))
    if run_date is None:
        return None
    ticker = str(row.get("ticker") or "").strip().upper()
    predictor = str(row.get("predictor") or "").strip()
    if not ticker:
        return None
    try:
        horizon = int(row.get("horizon_days"))
    except (TypeError, ValueError):
        return None
    if horizon < 1:
        return None
    direction_raw = row.get("direction")
    try:
        direction = int(direction_raw) if direction_raw is not None else 0
    except (TypeError, ValueError):
        return None
    if direction not in (-1, 0, 1):
        return None
    raw_validated = row.get("validated_edge")
    if isinstance(raw_validated, str):
        validated = raw_validated.strip().lower() in ("1", "true", "t", "yes", "y")
    else:
        validated = bool(raw_validated)
    return {
        "run_date": run_date.isoformat(),
        "ticker": ticker,
        "horizon_days": horizon,
        "predictor": predictor,
        "direction": direction,
        "probability_up": _as_optional_float(row.get("probability_up")),
        "confidence": _as_optional_float(row.get("confidence")),
        "score": _as_optional_float(row.get("score")),
        "validated_edge": validated,
        "tier": str(row.get("tier") or "research").strip().lower(),
        "model_id": row.get("model_id"),
        "feature_fingerprint": row.get("feature_fingerprint"),
        "snapshot_id": row.get("snapshot_id"),
    }


def prediction_rows_supabase(
    *,
    run_date: date | str | None = None,
    since: date | str | None = None,
    until: date | str | None = None,
) -> list[dict[str, Any]]:
    """Read normalized prediction rows from Supabase ``predictions``."""
    from src.track_record import _rest_get_all

    params: dict[str, Any] = {
        "select": ",".join(DB_FIELDS),
        "order": "run_date.asc,ticker.asc,predictor.asc,horizon_days.asc",
    }
    if run_date is not None:
        day = _as_date(run_date)
        if day is None:
            return []
        params["run_date"] = f"eq.{day.isoformat()}"
    else:
        since_day = _as_date(since) if since is not None else None
        until_day = _as_date(until) if until is not None else None
        if since_day and until_day:
            params["and"] = (
                f"(run_date.gte.{since_day.isoformat()},"
                f"run_date.lte.{until_day.isoformat()})"
            )
        elif since_day:
            params["run_date"] = f"gte.{since_day.isoformat()}"
        elif until_day:
            params["run_date"] = f"lte.{until_day.isoformat()}"

    rows = _rest_get_all("predictions", params)
    out: list[dict[str, Any]] = []
    for raw in rows:
        normalized = _coerce_prediction_row(raw)
        if normalized is not None:
            out.append(normalized)
    return out


def prediction_rows_db(
    *,
    run_date: date | str | None = None,
    since: date | str | None = None,
    until: date | str | None = None,
) -> list[dict[str, Any]]:
    """Read normalized prediction rows from the local ``prediction`` table."""
    from src.database import Prediction, init_db

    init_db()
    query = Prediction.select()
    if run_date is not None:
        day = _as_date(run_date)
        if day is None:
            return []
        query = query.where(Prediction.run_date == day.isoformat())
    else:
        since_day = _as_date(since) if since is not None else None
        until_day = _as_date(until) if until is not None else None
        if since_day:
            query = query.where(Prediction.run_date >= since_day.isoformat())
        if until_day:
            query = query.where(Prediction.run_date <= until_day.isoformat())
    query = query.order_by(
        Prediction.run_date,
        Prediction.ticker,
        Prediction.predictor,
        Prediction.horizon_days,
    )
    out: list[dict[str, Any]] = []
    for item in query:
        normalized = _coerce_prediction_row(
            {field: getattr(item, field) for field in DB_FIELDS}
        )
        if normalized is not None:
            out.append(normalized)
    return out


def prediction_rows_for_date(
    run_date: date | str | None = None,
    *,
    source: str = "auto",
) -> list[dict[str, Any]]:
    """Load prediction rows for one run date from Supabase, falling back to SQLite."""
    if run_date is None:
        from src.market_calendar import market_today

        run_date = market_today()
    day = _as_date(run_date)
    if day is None:
        return []
    source = str(source or "auto").lower()
    if source in ("auto", "supabase"):
        rows = prediction_rows_supabase(run_date=day)
        if rows or source == "supabase":
            return rows
    return prediction_rows_db(run_date=day)


def signals_from_source(
    *,
    since: date | None = None,
    until: date | None = None,
    ticker: str | None = None,
    predictors: Iterable[str] | None = None,
    horizons: Iterable[int] | None = None,
    source: str = "auto",
) -> list[Any]:
    """Load prediction signals from Supabase, falling back to local SQLite."""
    source = source.lower()
    if source in ("auto", "supabase"):
        signals = signals_from_supabase(
            since=since,
            until=until,
            ticker=ticker,
            predictors=predictors,
            horizons=horizons,
        )
        if signals or source == "supabase":
            return signals
    return signals_from_db(
        since=since,
        until=until,
        ticker=ticker,
        predictors=predictors,
        horizons=horizons,
    )


_SAFE_SNAPSHOT_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def materialize_dispatch_payload(
    payload: dict[str, Any],
    out_dir: Path | str,
) -> Path:
    """Decode a GitHub ``repository_dispatch`` snapshot into a local directory.

    Validates base64, the snapshot id (no path traversal), the contract and the
    content hash before returning a directory that ``import_snapshot`` can read.
    """
    manifest_b64 = payload.get("manifest_b64")
    predictions_b64 = payload.get("predictions_b64")
    if not manifest_b64 or not predictions_b64:
        raise SnapshotError("dispatch payload missing manifest_b64 or predictions_b64")
    try:
        manifest_bytes = base64.b64decode(str(manifest_b64), validate=True)
        jsonl_bytes = base64.b64decode(str(predictions_b64), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise SnapshotError(f"invalid dispatch base64 payload: {exc}") from exc
    try:
        manifest = json.loads(manifest_bytes)
    except json.JSONDecodeError as exc:
        raise SnapshotError(f"invalid dispatch manifest JSON: {exc}") from exc
    snapshot_id = str(manifest.get("snapshot_id") or "")
    if (
        not snapshot_id
        or not _SAFE_SNAPSHOT_ID.match(snapshot_id)
        or snapshot_id in (".", "..")
    ):
        raise SnapshotError(f"unsafe or missing snapshot_id: {snapshot_id!r}")

    root = Path(out_dir) / snapshot_id
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_bytes(manifest_bytes)
    (root / "predictions.jsonl").write_bytes(jsonl_bytes)
    # Reuse the normal consumer validation (contract, schema, row fields,
    # row_count and content_sha) so dispatch cannot bypass any check.
    load_snapshot(root, verify_content=True)
    return root


def sync_predictions_and_evaluate(
    path: Path | str,
    *,
    source: str = "auto",
    lookback_days: int = 90,
    since: date | None = None,
    verify_content: bool = False,
) -> SyncResult:
    """Import a snapshot, mirror it to Supabase, and evaluate tracked horizons.

    Evaluation spans ``since`` through today for the snapshot's predictors and
    horizons, not just the snapshot's run date. That is what lets a pending 7d
    or 30d prediction persist across ephemeral GitHub Actions runs and mature in
    place when its exit bar arrives.
    """
    source = source.lower()
    snap = load_snapshot(path, verify_content=verify_content)
    imported = import_snapshot_with_meta(
        path,
        verify_content=verify_content,
        persist_supabase=source in ("auto", "supabase"),
    )
    effective_since = since or (
        date.today() - timedelta(days=max(int(lookback_days), 1))
    )
    if imported.since and imported.since < effective_since:
        effective_since = imported.since
    horizons = sorted({int(row["horizon_days"]) for row in snap.rows})
    signals = signals_from_source(
        since=effective_since,
        predictors=imported.predictors,
        horizons=horizons,
        source=source,
    )
    from src import track_record

    outcomes = track_record.evaluate_and_store(
        since=effective_since,
        horizons=horizons,
        source=source,
        signals=signals,
    )
    return SyncResult(
        imported=imported,
        supabase_predictions_written=imported.supabase_written,
        signals_evaluated=len(signals),
        outcomes_complete=len(outcomes),
        effective_since=effective_since,
        horizons=horizons,
    )
