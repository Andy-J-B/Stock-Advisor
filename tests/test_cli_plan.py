"""CLI tests for `main.py plan` and the brief trade-plan block."""

from __future__ import annotations

import json
from datetime import date, datetime

import pandas as pd
import pytest
from typer.testing import CliRunner

from main import app, console
from src import planning
from src.brief import BriefRun, TickerScore
from src.database import ALL_MODELS, db, init_db


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    monkeypatch.setattr(console, "_width", 220)
    monkeypatch.setattr(planning, "_sector_lookup_default", lambda t: "")
    monkeypatch.setattr(planning, "_default_analyst_target", lambda t: None)
    monkeypatch.setattr(planning, "_default_lots", lambda t: [])
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _history(price: float = 100.0) -> pd.DataFrame:
    dates = pd.date_range("2026-01-02", periods=30, freq="B")
    return pd.DataFrame(
        {
            "Open": [price] * 30,
            "High": [price + 1] * 30,
            "Low": [price - 1] * 30,
            "Close": [price] * 30,
            "Volume": [1_000_000] * 30,
        },
        index=dates,
    )


def _plan(ticker: str = "NVDA", **overrides) -> planning.TradePlan:
    kwargs = {
        "price": 100.0,
        "history": _history(),
        "currency": "USD",
        "fx_to_cad": 1.4,
        "net_worth_cad": 100_000.0,
        "cash_cad": 50_000.0,
        "today": date(2026, 3, 2),
    }
    kwargs.update(overrides)
    return planning.build_trade_plan(ticker, **kwargs)


def test_plan_single_ticker_prints_detail(monkeypatch):
    ctx = planning.PlanContext(net_worth_cad=100_000, cash_cad=50_000)
    monkeypatch.setattr(planning, "build_context", lambda **_: ctx)
    monkeypatch.setattr(planning, "plan_ticker", lambda t, **k: _plan(t))

    result = CliRunner().invoke(app, ["plan", "NVDA"])

    assert result.exit_code == 0
    assert "Trade plan — NVDA" in result.output
    assert "Entry zone" in result.output
    assert "Stop" in result.output
    assert "Suggested trade" in result.output
    assert "Tax note" in result.output


def test_plan_json_output(monkeypatch):
    ctx = planning.PlanContext(net_worth_cad=100_000, cash_cad=50_000)
    monkeypatch.setattr(planning, "build_context", lambda **_: ctx)
    monkeypatch.setattr(planning, "plan_ticker", lambda t, **k: _plan(t))

    result = CliRunner().invoke(app, ["plan", "NVDA", "--json"])

    assert result.exit_code == 0
    output = result.output
    # The root callback may print first-run setup notices before the payload.
    start = output.index("[\n")
    payload = json.loads(output[start:])
    assert payload[0]["ticker"] == "NVDA"
    assert payload[0]["action"] == "Buy"
    assert payload[0]["stop"] > 0
    assert payload[0]["suggested_shares"] > 0


def test_plan_missing_price_exits_nonzero(monkeypatch):
    ctx = planning.PlanContext()
    monkeypatch.setattr(planning, "build_context", lambda **_: ctx)

    def boom(ticker, **kwargs):
        raise ValueError("No price data for ZZZ.")

    monkeypatch.setattr(planning, "plan_ticker", boom)

    result = CliRunner().invoke(app, ["plan", "ZZZ"])
    assert result.exit_code == 1
    assert "No price data" in result.output


def test_plan_requires_target(monkeypatch):
    result = CliRunner().invoke(app, ["plan"])
    assert result.exit_code == 1
    assert "Provide a TICKER" in result.output


def test_plan_portfolio_renders_table(monkeypatch):
    ctx = planning.PlanContext(
        net_worth_cad=100_000,
        cash_cad=50_000,
        holdings={"NVDA": {"shares": 10, "value_cad": 5_000}},
    )
    monkeypatch.setattr(planning, "build_context", lambda **_: ctx)
    monkeypatch.setattr(
        planning,
        "plan_tickers",
        lambda tickers, **k: [_plan(t) for t in tickers],
    )

    result = CliRunner().invoke(app, ["plan", "--portfolio"])
    assert result.exit_code == 0
    assert "Trade Plans" in result.output
    assert "NVDA" in result.output


def test_brief_prints_compact_trade_plan_block(monkeypatch):
    run = BriefRun(
        run_date=date(2026, 3, 2),
        generated_at=datetime(2026, 3, 2, 17, 0),
        weights_used={},
        scores=[TickerScore(ticker="NVDA", composite=40.0, price=100.0)],
    )
    monkeypatch.setattr("src.brief.run_brief", lambda **_: run)
    monkeypatch.setattr(
        "main.planning.plans_for_brief",
        lambda run, limit=5: [_plan("NVDA")],
    )

    result = CliRunner().invoke(app, ["brief"])

    assert result.exit_code == 0
    assert "Trade Plans" in result.output
    assert "NVDA" in result.output


def test_plan_cli_ignore_earnings_flag_passed_through(monkeypatch):
    ctx = planning.PlanContext(net_worth_cad=100_000, cash_cad=50_000)
    monkeypatch.setattr(planning, "build_context", lambda **_: ctx)
    seen = []

    def fake_plan_ticker(ticker, **kwargs):
        seen.append((ticker, kwargs))
        return _plan(ticker)

    monkeypatch.setattr(planning, "plan_ticker", fake_plan_ticker)

    normal = CliRunner().invoke(app, ["plan", "NVDA"])
    assert normal.exit_code == 0
    override = CliRunner().invoke(app, ["plan", "NVDA", "--ignore-earnings"])
    assert override.exit_code == 0
    assert seen[0][1]["ignore_earnings_block"] is False
    assert seen[1][1]["ignore_earnings_block"] is True
