"""Tests for importing quant-alg prediction snapshots."""

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from src import predictions
from src.database import ALL_MODELS, db, init_db
from src.predictions import (
    SnapshotError,
    import_snapshot,
    import_snapshot_with_meta,
    load_snapshot,
    signals_from_db,
    snapshot_signals,
)


@pytest.fixture(autouse=True)
def memory_db():
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _rows() -> list[dict]:
    base = {
        "ticker": "AAA",
        "model_id": "run::abc",
        "probability_up": None,
        "confidence": None,
        "validated_edge": False,
        "tier": "research",
        "feature_as_of": "2026-01-02",
        "feature_fingerprint": "fp",
        "feature_frame_sha": None,
        "strategy": "walk_forward.tree",
        "source_window": "2010-01-01..2026-01-02",
        "entry_rule": "next_close",
        "note": "test",
    }
    rows = [
        dict(
            base,
            run_date="2026-01-02",
            horizon_days=1,
            predictor="quant_alg.tree_direction",
            direction=1,
            score=100.0,
        ),
        dict(
            base,
            run_date="2026-01-02",
            horizon_days=1,
            predictor="quant_alg.ma_rule",
            direction=0,
            score=0.0,
        ),
    ]
    return rows


def _write_snapshot(
    root: Path,
    rows: list[dict] | None = None,
    *,
    snapshot_id: str = "test-snapshot",
    tamper: bool = False,
) -> Path:
    rows = _rows() if rows is None else rows
    payload = (
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n"
    ).encode()
    content_sha = hashlib.sha256(payload).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    (root / "predictions.jsonl").write_bytes(
        payload + (b" " if tamper else b"")
    )
    manifest = {
        "contract": "quant-alg/predictions",
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "generated_at": "2026-01-03T00:00:00",
        "as_of_bar": "2026-01-02",
        "source_window": "2010-01-01..2026-01-02",
        "feature_pipeline_fingerprint": "fp",
        "predictors": sorted({row["predictor"] for row in rows}),
        "horizons": sorted({row["horizon_days"] for row in rows}),
        "row_count": len(rows),
        "content_sha": content_sha,
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_load_snapshot_validates_and_normalizes(tmp_path: Path):
    root = _write_snapshot(tmp_path / "snap")

    snap = load_snapshot(root)

    assert snap.manifest["snapshot_id"] == "test-snapshot"
    assert len(snap.rows) == 2
    assert {row["ticker"] for row in snap.rows} == {"AAA"}
    # The manifest snapshot id is backfilled onto every row.
    assert {row["snapshot_id"] for row in snap.rows} == {"test-snapshot"}


def test_load_snapshot_rejects_bad_contract(tmp_path: Path):
    root = _write_snapshot(tmp_path / "snap")
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["contract"] = "something-else"
    (root / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(SnapshotError, match="unknown contract"):
        load_snapshot(root)


def test_content_hash_mismatch_is_a_hard_failure(tmp_path: Path):
    root = _write_snapshot(tmp_path / "snap", tamper=True)

    # Without verification the payload is still readable.
    assert len(load_snapshot(root).rows) == 2
    with pytest.raises(SnapshotError, match="content_sha mismatch"):
        load_snapshot(root, verify_content=True)


def test_import_is_idempotent(tmp_path: Path):
    root = _write_snapshot(tmp_path / "snap")

    assert import_snapshot(root) == 2
    assert import_snapshot(root) == 2

    from src.database import Prediction

    assert Prediction.select().count() == 2
    keys = {(p.run_date, p.ticker, p.horizon_days, p.predictor) for p in Prediction}
    assert keys == {
        ("2026-01-02", "AAA", 1, "quant_alg.tree_direction"),
        ("2026-01-02", "AAA", 1, "quant_alg.ma_rule"),
    }


def test_import_with_meta_reports_the_imported_window(tmp_path: Path):
    root = _write_snapshot(tmp_path / "snap")

    result = import_snapshot_with_meta(root)

    assert result.written == 2
    assert result.snapshot_id == "test-snapshot"
    assert result.since == date(2026, 1, 2)
    assert result.until == date(2026, 1, 2)
    assert result.predictors == ["quant_alg.ma_rule", "quant_alg.tree_direction"]


def test_import_filters_predictors_and_horizons(tmp_path: Path):
    root = _write_snapshot(tmp_path / "snap")

    written = import_snapshot(
        root, predictors=["quant_alg.ma_rule"], horizons=[1]
    )

    assert written == 1
    from src.database import Prediction

    stored = list(Prediction.select())
    assert [p.predictor for p in stored] == ["quant_alg.ma_rule"]


def test_snapshot_signals_map_to_track_record_signals(tmp_path: Path):
    root = _write_snapshot(tmp_path / "snap")

    signals = snapshot_signals(root)
    by_predictor = {s.predictor: s for s in signals}

    tree = by_predictor["quant_alg.tree_direction"]
    assert tree.run_date == date(2026, 1, 2)
    assert tree.direction == 1
    assert tree.horizon_days == 1
    assert tree.tier == "research"
    assert tree.score == 100.0
    assert by_predictor["quant_alg.ma_rule"].direction == 0


def test_signals_from_db_reads_imported_rows(tmp_path: Path):
    root = _write_snapshot(tmp_path / "snap")
    import_snapshot(root)

    signals = signals_from_db(predictors=["quant_alg.tree_direction"])
    assert len(signals) == 1
    assert signals[0].predictor == "quant_alg.tree_direction"
    assert signals[0].snapshot_id == "test-snapshot"


def test_invalid_direction_is_rejected(tmp_path: Path):
    rows = _rows()
    rows[0]["direction"] = 2
    root = _write_snapshot(tmp_path / "snap", rows)

    with pytest.raises(SnapshotError, match="direction must be"):
        load_snapshot(root)
