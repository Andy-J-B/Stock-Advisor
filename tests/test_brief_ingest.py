"""Brief CLI: prediction ingest is wired in and cannot block the composite."""

from datetime import date, datetime

import pytest
from typer.testing import CliRunner

from main import app, console
from src.brief import BriefRun, TickerScore
from src.database import ALL_MODELS, db, init_db
from src.predictions import ImportResult


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    monkeypatch.setattr(console, "_width", 200)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _run_with_one_score() -> BriefRun:
    return BriefRun(
        run_date=date(2026, 1, 5),
        generated_at=datetime(2026, 1, 5, 12, 0),
        weights_used={},
        scores=[TickerScore(ticker="AAPL", composite=20.0)],
    )


def test_ingest_failure_is_isolated_from_the_composite_brief(monkeypatch):
    runner = CliRunner()
    monkeypatch.setattr(console, "_width", 200)
    monkeypatch.setattr("src.brief.run_brief", lambda **_: _run_with_one_score())

    def explode(_path, **kwargs):
        raise RuntimeError("snapshot is unreadable")

    monkeypatch.setattr("src.predictions.import_snapshot_with_meta", explode)
    composite_calls = []
    monkeypatch.setattr(
        "main.track_record.evaluate_and_store",
        lambda **kwargs: composite_calls.append(kwargs) or [],
    )

    result = runner.invoke(
        app,
        [
            "brief",
            "--ingest-predictions",
            "/missing/snapshot",
            "--evaluate",
            "--source",
            "local",
        ],
    )

    assert result.exit_code == 0
    assert "Prediction ingest failed" in result.output
    assert "snapshot is unreadable" in result.output
    assert len(composite_calls) == 1


def test_successful_ingest_evaluates_the_imported_window(monkeypatch):
    runner = CliRunner()
    monkeypatch.setattr(console, "_width", 200)
    monkeypatch.setattr("src.brief.run_brief", lambda **_: _run_with_one_score())
    monkeypatch.setattr(
        "src.predictions.import_snapshot_with_meta",
        lambda _path, **kwargs: ImportResult(
            written=6,
            snapshot_id="phase-b-live-deadbeef",
            since=date(2026, 1, 2),
            until=date(2026, 1, 2),
            predictors=["quant_alg.tree_fixed_horizon"],
        ),
    )
    signals = object()
    monkeypatch.setattr(
        "main.predictions.signals_from_db", lambda **_: signals
    )
    calls = []

    def evaluate(**kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr("main.track_record.evaluate_and_store", evaluate)

    result = runner.invoke(
        app,
        ["brief", "--ingest-predictions", "/snap", "--evaluate", "--source", "local"],
    )

    assert result.exit_code == 0
    assert "Imported 6 prediction rows" in result.output
    assert len(calls) == 2
    assert calls[0].get("signals") is None
    assert calls[1]["signals"] is signals
    assert calls[1]["since"] == date(2026, 1, 2)
    assert calls[1].get("until") is None


def test_brief_logs_daily_snapshot_automatically(monkeypatch):
    seen = []
    monkeypatch.setattr(
        "main.portfolio.log_daily_snapshot",
        lambda: seen.append(True) or {"net_worth": 1234.5},
    )
    monkeypatch.setattr("src.brief.run_brief", lambda **_: _run_with_one_score())

    result = CliRunner().invoke(app, ["brief"])

    assert result.exit_code == 0
    assert seen == [True]
    assert "Daily snapshot logged" in result.output
    assert "1,234.50" in result.output


def test_brief_snapshot_failure_does_not_block(monkeypatch):
    def explode():
        raise RuntimeError("prices unavailable")

    monkeypatch.setattr("main.portfolio.log_daily_snapshot", explode)
    monkeypatch.setattr("src.brief.run_brief", lambda **_: _run_with_one_score())

    result = CliRunner().invoke(app, ["brief"])

    assert result.exit_code == 0
    assert "Daily snapshot not logged: prices unavailable" in result.output
    assert "AAPL" in result.output
