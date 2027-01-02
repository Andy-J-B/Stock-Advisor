"""Tests for the durable prediction sync/evaluation loop."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from main import app, console
from src import predictions
from src.database import ALL_MODELS, db, init_db
from src.predictions import (
    ImportResult,
    SnapshotError,
    SyncResult,
    materialize_dispatch_payload,
    persist_predictions_supabase,
    signals_from_supabase,
    signals_from_source,
    sync_predictions_and_evaluate,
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
        "model_id": "fixed_horizon_aaa_1d__live",
        "probability_up": 0.8,
        "confidence": None,
        "validated_edge": False,
        "tier": "research",
        "feature_as_of": "2026-01-02",
        "feature_fingerprint": "fp",
        "feature_frame_sha": None,
        "strategy": "fixed_horizon_1d",
        "source_window": "2010-01-01..2026-01-02",
        "entry_rule": "next_close",
        "note": "test",
    }
    return [
        dict(
            base,
            run_date="2026-01-02",
            horizon_days=1,
            predictor="quant_alg.tree_fixed_horizon",
            direction=1,
            score=60.0,
        )
    ]


def _snapshot(root: Path, rows: list[dict] | None = None) -> Path:
    rows = rows if rows is not None else _rows()
    payload = ("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n").encode()
    manifest = {
        "contract": "quant-alg/predictions",
        "schema_version": 1,
        "snapshot_id": "phase-b-live-test",
        "generated_at": "2026-01-03T00:00:00",
        "as_of_bar": "2026-01-02",
        "source_window": "2010-01-01..2026-01-02",
        "feature_pipeline_fingerprint": "fp",
        "predictors": sorted({r["predictor"] for r in rows}),
        "horizons": sorted({r["horizon_days"] for r in rows}),
        "row_count": len(rows),
        "content_sha": hashlib.sha256(payload).hexdigest(),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "predictions.jsonl").write_bytes(payload)
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_persist_predictions_supabase_mirrors_normalized_rows(monkeypatch):
    captured = {}

    def fake_upsert(table, rows, on_conflict):
        captured.update(table=table, rows=rows, on_conflict=on_conflict)
        return len(rows)

    monkeypatch.setattr("src.track_record._rest_upsert", fake_upsert)
    rows = [
        {
            "run_date": "2026-01-02",
            "ticker": "AAA",
            "horizon_days": 1,
            "predictor": "model",
            "direction": 1,
            "probability_up": 0.7,
            "confidence": None,
            "score": 40.0,
            "validated_edge": False,
            "tier": "research",
            "model_id": "m",
            "feature_fingerprint": "fp",
            "snapshot_id": "snap",
        }
    ]

    assert persist_predictions_supabase(rows) == 1
    assert captured["table"] == "predictions"
    assert captured["on_conflict"] == "run_date,ticker,horizon_days,predictor"
    assert captured["rows"][0]["predictor"] == "model"


def test_signals_from_supabase_maps_rows(monkeypatch):
    monkeypatch.setattr(
        "src.track_record._rest_get_all",
        lambda table, params=None: [
            {
                "run_date": "2026-01-02",
                "ticker": "aaa",
                "horizon_days": 7,
                "predictor": "quant_alg.tree_fixed_horizon",
                "direction": 1,
                "probability_up": 0.62,
                "score": 24.0,
                "tier": "research",
                "model_id": "m",
                "snapshot_id": "snap",
            }
        ],
    )

    signals = signals_from_supabase(
        since=date(2026, 1, 1),
        predictors=["quant_alg.tree_fixed_horizon"],
        horizons=[7],
    )

    assert len(signals) == 1
    signal = signals[0]
    assert signal.ticker == "AAA"
    assert signal.horizon_days == 7
    assert signal.direction == 1
    assert signal.probability_up == pytest.approx(0.62)
    assert signal.snapshot_id == "snap"


def test_signals_from_source_falls_back_to_local(monkeypatch, tmp_path):
    snap = _snapshot(tmp_path / "snap")
    predictions.import_snapshot(snap)
    monkeypatch.setattr("src.track_record._rest_get_all", lambda *a, **k: [])

    signals = signals_from_source(
        since=date(2026, 1, 1),
        predictors=["quant_alg.tree_fixed_horizon"],
        source="auto",
    )

    assert len(signals) == 1
    assert signals[0].predictor == "quant_alg.tree_fixed_horizon"


def test_prediction_rows_supabase_normalizes_for_paper(monkeypatch):
    captured = {}

    def fake_get_all(table, params=None):
        captured["table"] = table
        captured["params"] = dict(params or {})
        return [
            {
                "run_date": "2026-01-02",
                "ticker": "aaa",
                "horizon_days": 7,
                "predictor": "quant_alg.tree_fixed_horizon",
                "direction": 1,
                "probability_up": "0.62",
                "confidence": 0.8,
                "score": 24.0,
                "validated_edge": True,
                "tier": "validated",
                "model_id": "m",
                "feature_fingerprint": "fp",
                "snapshot_id": "snap",
            },
            {
                "run_date": "2026-01-02",
                "ticker": "BAD",
                "horizon_days": 1,
                "predictor": "p",
                "direction": 2,
                "tier": "research",
            },
        ]

    monkeypatch.setattr("src.track_record._rest_get_all", fake_get_all)
    rows = predictions.prediction_rows_supabase(run_date=date(2026, 1, 2))

    assert captured["table"] == "predictions"
    assert captured["params"]["run_date"] == "eq.2026-01-02"
    assert "validated_edge" in captured["params"]["select"]
    assert len(rows) == 1
    row = rows[0]
    assert row["ticker"] == "AAA"
    assert row["validated_edge"] is True
    assert row["confidence"] == 0.8
    assert row["score"] == 24.0
    assert row["probability_up"] == pytest.approx(0.62)
    assert row["snapshot_id"] == "snap"


def test_prediction_rows_for_date_falls_back_to_local(monkeypatch, tmp_path):
    snap = _snapshot(tmp_path / "snap")
    predictions.import_snapshot(snap)
    monkeypatch.setattr("src.track_record._rest_get_all", lambda *a, **k: [])

    rows = predictions.prediction_rows_for_date(date(2026, 1, 2), source="auto")

    assert len(rows) == 1
    assert rows[0]["ticker"] == "AAA"
    assert rows[0]["predictor"] == "quant_alg.tree_fixed_horizon"
    assert rows[0]["direction"] == 1
    assert rows[0]["validated_edge"] is False
    assert predictions.prediction_rows_for_date(
        date(2026, 1, 3), source="auto"
    ) == []


def test_materialize_dispatch_payload_roundtrips_and_validates(tmp_path):
    snap = _snapshot(tmp_path / "source")
    payload = {
        "manifest_b64": base64.b64encode(
            (snap / "manifest.json").read_bytes()
        ).decode(),
        "predictions_b64": base64.b64encode(
            (snap / "predictions.jsonl").read_bytes()
        ).decode(),
    }

    root = materialize_dispatch_payload(payload, tmp_path / "incoming")
    assert root.name == "phase-b-live-test"
    assert predictions.load_snapshot(root, verify_content=True).rows[0]["ticker"] == "AAA"

    tampered = dict(payload)
    tampered["predictions_b64"] = base64.b64encode(b"{}\n").decode()
    with pytest.raises(SnapshotError, match="content_sha mismatch"):
        materialize_dispatch_payload(tampered, tmp_path / "bad")


def test_materialize_dispatch_payload_rejects_unsafe_snapshot_id(tmp_path):
    manifest = {
        "contract": "quant-alg/predictions",
        "snapshot_id": "../escape",
    }
    payload = {
        "manifest_b64": base64.b64encode(json.dumps(manifest).encode()).decode(),
        "predictions_b64": base64.b64encode(b"{}\n").decode(),
    }
    with pytest.raises(SnapshotError, match="unsafe"):
        materialize_dispatch_payload(payload, tmp_path / "incoming")


def test_sync_evaluates_a_rolling_window_and_reports_counts(monkeypatch, tmp_path):
    snap = _snapshot(tmp_path / "snap")
    calls = []
    monkeypatch.setattr(
        "main.predictions.signals_from_source",
        lambda **kwargs: ["signal-a", "signal-b"],
    )

    def fake_evaluate(**kwargs):
        calls.append(kwargs)
        return ["outcome-a"]

    monkeypatch.setattr("src.track_record.evaluate_and_store", fake_evaluate)

    result = sync_predictions_and_evaluate(
        snap, source="local", since=date(2025, 12, 1), verify_content=True
    )

    assert result.imported.written == 1
    assert result.signals_evaluated == 2
    assert result.outcomes_complete == 1
    assert result.effective_since == date(2025, 12, 1)
    assert result.horizons == [1]
    assert calls[0]["signals"] == ["signal-a", "signal-b"]
    assert calls[0]["since"] == date(2025, 12, 1)


def test_sync_cli_requires_supabase_when_requested(monkeypatch):
    runner = CliRunner()
    monkeypatch.setattr(console, "_width", 200)
    result_value = SyncResult(
        imported=ImportResult(
            written=2,
            snapshot_id="snap",
            since=date(2026, 1, 2),
            until=date(2026, 1, 2),
            predictors=["model"],
            supabase_written=0,
        ),
        supabase_predictions_written=0,
        signals_evaluated=2,
        outcomes_complete=0,
        effective_since=date(2026, 1, 1),
        horizons=[1, 7],
    )
    monkeypatch.setattr(
        "main.predictions.sync_predictions_and_evaluate",
        lambda *a, **k: result_value,
    )

    result = runner.invoke(
        app,
        ["sync-predictions", "/snap", "--source", "auto", "--require-supabase"],
    )

    assert result.exit_code == 1
    assert "Supabase prediction mirror is incomplete" in result.output


def test_sync_cli_json_includes_run_date(monkeypatch):
    runner = CliRunner()
    result_value = SyncResult(
        imported=ImportResult(
            written=2,
            snapshot_id="snap",
            since=date(2026, 1, 2),
            until=date(2026, 1, 2),
            predictors=["model"],
            supabase_written=2,
        ),
        supabase_predictions_written=2,
        signals_evaluated=2,
        outcomes_complete=0,
        effective_since=date(2026, 1, 1),
        horizons=[1, 7],
    )
    monkeypatch.setattr(
        "main.predictions.sync_predictions_and_evaluate",
        lambda *a, **k: result_value,
    )

    result = runner.invoke(app, ["sync-predictions", "/snap", "--json"])

    assert result.exit_code == 0, result.output
    # --json stdout must be pure JSON even on first-run CI setup.
    payload = json.loads(result.stdout)
    assert payload["run_date"] == "2026-01-02"
    assert payload["snapshot_id"] == "snap"


def test_signals_from_supabase_combines_since_and_until(monkeypatch):
    captured = {}

    def fake_get_all(table, params=None):
        captured["table"] = table
        captured["params"] = dict(params or {})
        return []

    monkeypatch.setattr("src.track_record._rest_get_all", fake_get_all)

    signals_from_supabase(
        since=date(2026, 1, 1),
        until=date(2026, 1, 31),
        horizons=[1, 7],
        predictors=["quant_alg.tree_fixed_horizon"],
    )

    assert captured["table"] == "predictions"
    assert captured["params"]["and"] == (
        "(run_date.gte.2026-01-01,run_date.lte.2026-01-31)"
    )
    assert "run_date" not in captured["params"]
    assert captured["params"]["horizon_days"] == "in.(1,7)"
