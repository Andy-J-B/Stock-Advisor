"""CLI tests for `main.py backtest`."""

from __future__ import annotations

import json
from datetime import date, timedelta

import pytest
from typer.testing import CliRunner

from main import app, console
from src import backtest
from src.backtest import BacktestSignal, Bar
from src.database import ALL_MODELS, Setting, db, init_db


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    Setting.get_or_create(
        key="risk_allocation",
        defaults={
            "value": json.dumps(
                {"conservative": 30, "moderate": 40, "aggressive": 30}
            )
        },
    )
    Setting.get_or_create(key="currency", defaults={"value": "USD"})
    monkeypatch.setattr(console, "_width", 220)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _sample_data(days: int = 12) -> dict:
    day0 = date(2026, 1, 2)
    dates = [day0 + timedelta(days=i) for i in range(days)]
    prices = {
        "AAA.TO": [Bar(date=d, close=100.0 + i) for i, d in enumerate(dates)],
    }
    bench = [Bar(date=d, close=100.0 + i * 0.5) for i, d in enumerate(dates)]
    signals = [BacktestSignal(day0, "AAA.TO", 50.0)]
    return {
        "signals": signals,
        "prices": prices,
        "benchmark_bars": bench,
        "benchmark": "BENCH",
        "warnings": [],
        "fx_used": False,
    }


def _install_data(monkeypatch, data):
    seen = {}

    def fake_load(strategy, start, end, **kwargs):
        seen.update({"strategy": strategy, "start": start, "end": end, **kwargs})
        return data

    monkeypatch.setattr(backtest, "load_backtest_data", fake_load)
    return seen


def test_backtest_cli_rich_output(monkeypatch):
    seen = _install_data(monkeypatch, _sample_data())
    result = CliRunner().invoke(
        app,
        [
            "backtest",
            "--strategy",
            "conviction",
            "--start",
            "2026-01-02",
            "--end",
            "2026-01-13",
            "--rebalance",
            "daily",
            "--top",
            "1",
            "--benchmark",
            "BENCH",
            "--commission-bps",
            "0",
            "--slippage-bps",
            "0",
            "--fx-spread-bps",
            "0",
        ],
    )
    assert result.exit_code == 0
    out = result.output
    assert "Backtest — conviction" in out
    assert "2026-01-02" in out
    assert "2026-01-13" in out
    assert "Final value" in out
    assert "CAGR" in out
    assert "Max drawdown" in out
    assert "Benchmark (BENCH)" in out
    assert "Alpha (ann.)" in out
    assert "Trades (first 25)" in out
    assert "AAA.TO" in out
    assert "Sample too small" in out
    assert "Long-only equal-weight" in out
    assert seen["strategy"] == "conviction"
    assert seen["start"] == date(2026, 1, 2)
    assert seen["end"] == date(2026, 1, 13)
    assert seen["benchmark"] == "BENCH"


def test_backtest_cli_json_output(monkeypatch):
    _install_data(monkeypatch, _sample_data())
    result = CliRunner().invoke(
        app,
        [
            "backtest",
            "--strategy",
            "conviction",
            "--start",
            "2026-01-02",
            "--end",
            "2026-01-13",
            "--rebalance",
            "daily",
            "--top",
            "1",
            "--benchmark",
            "BENCH",
            "--commission-bps",
            "0",
            "--slippage-bps",
            "0",
            "--fx-spread-bps",
            "0",
            "--json",
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["strategy"] == "conviction"
    assert payload["benchmark"] == "BENCH"
    assert payload["metrics"]["trading_days"] == 12
    assert payload["equity_curve"][0]["date"] == "2026-01-02"
    assert payload["trades"][0]["ticker"] == "AAA.TO"
    assert payload["trades"][0]["side"] == "buy"


def test_backtest_cli_walk_forward_folds(monkeypatch):
    day0 = date(2026, 1, 1)
    dates = [day0 + timedelta(days=i) for i in range(40)]
    data = {
        "signals": [
            BacktestSignal(day0 - timedelta(days=1), "A.TO", 20.0),
            BacktestSignal(day0 - timedelta(days=1), "B.TO", 10.0),
        ],
        "prices": {
            "A.TO": [Bar(date=d, close=100.0 * (1.01**i)) for i, d in enumerate(dates)],
            "B.TO": [Bar(date=d, close=100.0 * (0.99**i)) for i, d in enumerate(dates)],
        },
        "benchmark_bars": [Bar(date=d, close=100.0) for d in dates],
        "benchmark": "BENCH",
        "warnings": [],
        "fx_used": False,
    }
    _install_data(monkeypatch, data)
    result = CliRunner().invoke(
        app,
        [
            "backtest",
            "--strategy",
            "conviction",
            "--start",
            "2026-01-01",
            "--end",
            dates[-1].isoformat(),
            "--rebalance",
            "daily",
            "--top",
            "10",
            "--walk-forward",
            "--top-grid",
            "1,2",
            "--train-days",
            "20",
            "--test-days",
            "10",
            "--commission-bps",
            "0",
            "--slippage-bps",
            "0",
            "--fx-spread-bps",
            "0",
        ],
    )
    assert result.exit_code == 0
    out = result.output
    assert "Walk-forward folds (out-of-sample)" in out
    assert "Selected top" in out
    assert "2026-01-21 → 2026-01-30" in out


def test_backtest_cli_rejects_invalid_inputs_without_loading(monkeypatch):
    called = []
    monkeypatch.setattr(
        backtest,
        "load_backtest_data",
        lambda *a, **k: called.append(True) or _sample_data(),
    )
    bad_strategy = CliRunner().invoke(app, ["backtest", "--strategy", "magic"])
    assert bad_strategy.exit_code == 1
    assert "Unknown strategy" in bad_strategy.output

    bad_date = CliRunner().invoke(app, ["backtest", "--start", "not-a-date"])
    assert bad_date.exit_code == 1
    assert "ISO format" in bad_date.output

    reversed_dates = CliRunner().invoke(
        app, ["backtest", "--start", "2026-02-01", "--end", "2026-01-01"]
    )
    assert reversed_dates.exit_code == 1
    assert "--start must be on or before --end" in reversed_dates.output

    bad_grid = CliRunner().invoke(
        app,
        ["backtest", "--walk-forward", "--top-grid", "1,nope"],
    )
    assert bad_grid.exit_code == 1
    assert "comma-separated integers" in bad_grid.output
    assert called == []


def test_backtest_cli_empty_data_exits_nonzero_with_warning(monkeypatch):
    _install_data(
        monkeypatch,
        {
            "signals": [],
            "prices": {},
            "benchmark_bars": [],
            "benchmark": "",
            "warnings": ["No historical signals found."],
            "fx_used": False,
        },
    )
    result = CliRunner().invoke(
        app,
        [
            "backtest",
            "--start",
            "2026-01-02",
            "--end",
            "2026-02-01",
            "--json",
        ],
    )
    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["equity_curve"] == []
    assert any("No price bars" in w for w in payload["warnings"])
