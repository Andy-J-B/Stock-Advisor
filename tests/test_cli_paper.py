"""CLI tests for `main.py paper` (P2.2 paper trading)."""

from __future__ import annotations

import json
from datetime import date

import pytest
from typer.testing import CliRunner

from main import app, console
from src import alerts, paper, planning
from src.database import ALL_MODELS, AlertEvent, AlertRule, Setting, db, init_db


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
        defaults={"value": json.dumps({"conservative": 30, "moderate": 40, "aggressive": 30})},
    )
    Setting.get_or_create(key="currency", defaults={"value": "USD"})
    monkeypatch.setattr(console, "_width", 240)
    monkeypatch.setattr("src.data_client.get_usd_to_cad", lambda: 1.35)
    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch",
        lambda tickers: {t: (100.0, 99.0) for t in tickers},
    )
    monkeypatch.setattr("src.portfolio._auto_sync_portfolio", lambda: None)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


class _DummyPlan:
    def __init__(self, ticker, action, price, shares, currency="CAD", accepted=True):
        self.ticker = ticker
        self.action = action
        self.price = price
        self.suggested_shares = shares
        self.currency = currency
        self.accepted = accepted

    def to_dict(self):
        return {
            "ticker": self.ticker,
            "action": self.action,
            "price": self.price,
            "suggested_shares": self.suggested_shares,
            "currency": self.currency,
            "accepted": self.accepted,
            "warnings": [],
        }


def test_paper_init_status_and_reset_cli(monkeypatch):
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "paper",
            "init",
            "--cash",
            "5000",
            "--benchmark",
            "XEQT.TO",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["account"] == "PAPER"
    assert data["created"] is True
    assert data["virtual_cash"] == 5000.0
    assert data["benchmark"] == "XEQT.TO"

    again = runner.invoke(app, ["paper", "init"])
    assert again.exit_code == 0
    assert "already exists" in again.output

    status_json = runner.invoke(app, ["paper", "status", "--json"])
    assert status_json.exit_code == 0, status_json.output
    status = json.loads(status_json.output)
    assert status["exists"] is True
    assert status["net_worth_cad"] == pytest.approx(5000.0)
    assert status["benchmark"] == "XEQT.TO"
    assert status["min_days"] == 90
    assert status["eligible"] is False

    status_text = runner.invoke(app, ["paper", "status"])
    assert status_text.exit_code == 0
    assert "Paper Portfolio" in status_text.output
    assert "PAPER" in status_text.output
    assert "not yet" in status_text.output
    assert "Gate checks" in status_text.output

    gate_text = runner.invoke(app, ["paper", "status", "--require-eligible"])
    assert gate_text.exit_code == 1
    assert "Paper promotion gate is not met" in gate_text.output
    gate_json = runner.invoke(
        app, ["paper", "status", "--require-eligible", "--json"]
    )
    assert gate_json.exit_code == 1
    assert json.loads(gate_json.output)["eligible"] is False

    original_status = paper.paper_status
    monkeypatch.setattr(
        paper,
        "paper_status",
        lambda account=None: {
            "exists": True,
            "account": "PAPER",
            "days_gate_met": True,
            "return_gate_met": True,
            "days_remaining": 0,
            "eligible": True,
        },
    )
    eligible = runner.invoke(
        app, ["paper", "status", "--require-eligible", "--json"]
    )
    assert eligible.exit_code == 0
    assert json.loads(eligible.output)["eligible"] is True
    monkeypatch.setattr(paper, "paper_status", original_status)

    reset = runner.invoke(
        app, ["paper", "init", "--cash", "2500", "--reset", "--json"]
    )
    assert reset.exit_code == 0, reset.output
    reset_data = json.loads(reset.output)
    assert reset_data["created"] is True
    assert reset_data["archived"].startswith("PAPER_ARCHIVED_")
    assert reset_data["virtual_cash"] == 2500.0

    bad = runner.invoke(app, ["paper", "init", "--cash", "0"])
    assert bad.exit_code == 1
    assert "positive" in bad.output


def test_paper_status_without_account_is_informative():
    result = CliRunner().invoke(app, ["paper", "status"])
    assert result.exit_code == 0
    assert "No paper account" in result.output
    as_json = CliRunner().invoke(app, ["paper", "status", "--json"])
    assert json.loads(as_json.output)["exists"] is False


def test_paper_run_cli_executes_and_is_idempotent(monkeypatch):
    paper.init_paper(cash=5000.0)
    monkeypatch.setattr(
        planning,
        "plan_tickers",
        lambda tickers, **kwargs: [_DummyPlan("AAA.TO", "Buy", 50.0, 10)],
    )
    runner = CliRunner()
    args = [
        "paper",
        "run",
        "--tickers",
        "AAA.TO",
        "--no-watchlist",
        "--date",
        "2026-02-02",
        "--json",
    ]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    report = json.loads(first.output)
    assert report["account"] == "PAPER"
    assert report["trade_date"] == "2026-02-02"
    assert report["executions"][0]["status"] == "executed"
    assert report["snapshot"]["net_worth"] > 0

    second = runner.invoke(app, args)
    assert second.exit_code == 0, second.output
    repeat = json.loads(second.output)
    assert repeat["executions"][0]["status"] == "duplicate"

    dry = runner.invoke(
        app,
        [
            "paper",
            "run",
            "--tickers",
            "AAA.TO",
            "--no-watchlist",
            "--date",
            "2026-02-03",
            "--dry-run",
        ],
    )
    assert dry.exit_code == 0, dry.output
    assert "Paper run (dry run)" in dry.output
    assert "Shadow Plans" in dry.output
    assert "would_execute" in dry.output
    assert "Dry run" in dry.output


def test_paper_run_requires_account_and_valid_date(monkeypatch):
    missing = CliRunner().invoke(app, ["paper", "run", "--tickers", "AAA.TO"])
    assert missing.exit_code == 1
    assert "No paper account" in missing.output

    paper.init_paper(cash=1000.0)
    bad_date = CliRunner().invoke(
        app, ["paper", "run", "--tickers", "AAA.TO", "--date", "not-a-date"]
    )
    assert bad_date.exit_code == 1
    assert "Invalid --date" in bad_date.output


def test_paper_run_trade_plan_source_cli(monkeypatch):
    from src import planning

    monkeypatch.setattr(
        planning,
        "build_context",
        lambda **kwargs: planning.PlanContext(
            net_worth_cad=5_000.0,
            cash_cad=5_000.0,
            fx_usd_cad=1.35,
            holdings={},
            account=kwargs.get("account"),
        ),
    )
    monkeypatch.setattr(
        paper,
        "load_daily_trade_plans",
        lambda day, fetcher=None: [_DummyPlan("AAA.TO", "Buy", 50.0, 10)],
    )
    runner = CliRunner()
    missing = runner.invoke(
        app,
        ["paper", "run", "--source", "trade-plan", "--date", "2026-02-02"],
    )
    assert missing.exit_code == 1
    assert "paper init --account TRADE_PLAN" in missing.output

    paper.init_paper(account="TRADE_PLAN", cash=5000.0)
    result = runner.invoke(
        app,
        [
            "paper",
            "run",
            "--source",
            "trade-plan",
            "--date",
            "2026-02-02",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["account"] == "TRADE_PLAN"
    assert data["source"] == "trade_plan"
    assert data["plan_date"] == "2026-02-02"
    assert data["executions"][0]["status"] == "executed"
    assert data["executions"][0]["external_id"].startswith("paper-plan:")

    text = runner.invoke(
        app,
        [
            "paper",
            "run",
            "--source",
            "trade-plan",
            "--date",
            "2026-02-03",
            "--dry-run",
        ],
    )
    assert text.exit_code == 0, text.output
    assert "Trade-plan paper run (dry run)" in text.output
    assert "Daily Trade Plans" in text.output
    assert "would_execute" in text.output

    bad = runner.invoke(app, ["paper", "run", "--source", "bogus"])
    assert bad.exit_code == 1
    assert "Unknown paper run source" in bad.output


def test_paper_run_predictions_source_cli(monkeypatch):
    from src import planning

    monkeypatch.setattr(
        planning,
        "build_context",
        lambda **kwargs: planning.PlanContext(
            net_worth_cad=5_000.0,
            cash_cad=5_000.0,
            fx_usd_cad=1.35,
            holdings={},
            account=kwargs.get("account"),
        ),
    )
    seen = {}

    def fake_plan_ticker(symbol, **kwargs):
        seen[symbol] = (
            kwargs.get("conviction"),
            kwargs.get("recommendation"),
        )
        return _DummyPlan(symbol, "Buy", 50.0, 10)

    monkeypatch.setattr(planning, "plan_ticker", fake_plan_ticker)
    monkeypatch.setattr(
        paper,
        "load_daily_predictions",
        lambda day, fetcher=None: [
            {
                "ticker": "AAA.TO",
                "direction": 1,
                "tier": "research",
                "horizon_days": 1,
                "predictor": "p1",
            }
        ],
    )
    runner = CliRunner()
    missing = runner.invoke(
        app,
        ["paper", "run", "--source", "predictions", "--date", "2026-02-02"],
    )
    assert missing.exit_code == 1
    assert "paper init --account PREDICTIONS" in missing.output

    paper.init_paper(account="PREDICTIONS", cash=5000.0)
    result = runner.invoke(
        app,
        [
            "paper",
            "run",
            "--source",
            "predictions",
            "--date",
            "2026-02-02",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["account"] == "PREDICTIONS"
    assert data["source"] == "predictions"
    assert data["prediction_date"] == "2026-02-02"
    assert data["executions"][0]["status"] == "executed"
    assert data["executions"][0]["external_id"].startswith("paper-pred:")
    assert seen["AAA.TO"] == (100.0, "Add / accumulate")

    text = runner.invoke(
        app,
        [
            "paper",
            "run",
            "--source",
            "predictions",
            "--date",
            "2026-02-03",
            "--dry-run",
        ],
    )
    assert text.exit_code == 0, text.output
    assert "Prediction paper run (dry run)" in text.output
    assert "Prediction Plans" in text.output
    assert "would_execute" in text.output


def _sample_compare():
    paper_report = {
        "start": "2026-01-02",
        "end": "2026-04-02",
        "days": 90,
        "twr": 0.05,
        "xirr": 0.10,
        "max_drawdown": -0.03,
        "benchmark": {
            "label": "XEQT.TO",
            "symbols": ["XEQT.TO"],
            "max_drawdown": -0.02,
        },
        "pnl": {"net_pnl_cad": 250.0, "reconciles": True},
        "cash_flows": [],
        "warnings": ["paper-only warning"],
    }
    real_report = {
        "start": "2026-01-02",
        "end": "2026-04-02",
        "days": 90,
        "twr": 0.08,
        "xirr": 0.12,
        "max_drawdown": -0.04,
        "benchmark": {
            "label": "XEQT.TO",
            "symbols": ["XEQT.TO"],
            "max_drawdown": -0.02,
        },
        "pnl": {"net_pnl_cad": 400.0, "reconciles": True},
        "cash_flows": [],
        "warnings": [],
    }
    return {
        "account": "PAPER",
        "benchmark": "XEQT.TO",
        "start": "2026-01-02",
        "end": "2026-04-02",
        "days": 90,
        "paper": paper_report,
        "real": real_report,
        "comparison": {
            "paper_twr": 0.05,
            "real_twr": 0.08,
            "paper_xirr": 0.10,
            "real_xirr": 0.12,
            "paper_max_drawdown": -0.03,
            "real_max_drawdown": -0.04,
            "benchmark_total_return": 0.04,
            "paper_excess_return": 0.01,
            "real_excess_return": 0.04,
            "paper_vs_real": -0.03,
            "paper_net_pnl_cad": 250.0,
            "real_net_pnl_cad": 400.0,
            "paper_pnl_reconciles": True,
            "real_pnl_reconciles": True,
        },
    }


def test_paper_compare_cli_renders_and_json(monkeypatch):
    captured = {}

    def fake_compare(**kwargs):
        captured.update(kwargs)
        return _sample_compare()

    monkeypatch.setattr(paper, "compare_paper", fake_compare)
    runner = CliRunner()
    result = runner.invoke(app, ["paper", "compare", "--json", "--period", "6m"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["account"] == "PAPER"
    assert captured["period"] == "6m"
    assert captured["since"] is None
    assert captured["account"] is None

    text = runner.invoke(
        app,
        [
            "paper",
            "compare",
            "--since",
            "2026-01-02",
            "--benchmark",
            "XEQT.TO",
        ],
    )
    assert text.exit_code == 0, text.output
    assert "Paper vs Real vs Benchmark" in text.output
    assert "PAPER" in text.output
    assert "+5.00%" in text.output
    assert "-3.00%" in text.output
    assert "paper-only warning" in text.output
    assert captured["since"] == date(2026, 1, 2)
    assert captured["benchmark"] == "XEQT.TO"


def test_paper_compare_cli_renders_diff_and_no_capture(monkeypatch):
    base = _sample_compare()
    base["capture"] = {
        "captured": True,
        "saved": True,
        "captured_on": "2026-04-03",
    }
    base["diff"] = {
        "has_previous": True,
        "previous_captured_on": "2026-04-02",
        "current_captured_on": "2026-04-03",
        "days_between": 1,
        "metrics": {
            "paper_twr": {
                "previous": 0.05,
                "current": 0.06,
                "delta": 0.01,
            },
            "benchmark_total_return": {
                "previous": 0.04,
                "current": 0.05,
                "delta": 0.01,
            },
            "paper_net_pnl_cad": {
                "previous": 250.0,
                "current": 280.0,
                "delta": 30.0,
            },
            "paper_pnl_reconciles": {
                "previous": True,
                "current": True,
                "delta": None,
            },
        },
        "holdings": {
            "paper": {
                "added": [{"ticker": "NVDA", "shares": 2.0}],
                "removed": [],
                "changed": [
                    {
                        "ticker": "AAA.TO",
                        "previous_shares": 10.0,
                        "current_shares": 12.0,
                        "delta_shares": 2.0,
                    }
                ],
            },
            "real": {"added": [], "removed": [], "changed": []},
        },
    }
    captured = {}

    def fake_compare(**kwargs):
        captured.update(kwargs)
        return base

    monkeypatch.setattr(paper, "compare_paper", fake_compare)
    runner = CliRunner()
    text = runner.invoke(app, ["paper", "compare"])
    assert text.exit_code == 0, text.output
    assert "Changes since 2026-04-02 (1 day ago)" in text.output
    assert "Paper TWR" in text.output
    assert "+1.00 pp" in text.output
    assert "Holdings changes since 2026-04-02" in text.output
    assert "NVDA" in text.output
    assert "AAA.TO" in text.output
    assert captured["capture"] is True

    no_capture = runner.invoke(app, ["paper", "compare", "--no-capture"])
    assert no_capture.exit_code == 0, no_capture.output
    assert captured["capture"] is False
    base["capture"]["captured"] = False
    show_diff_only = runner.invoke(app, ["paper", "compare", "--json"])
    assert show_diff_only.exit_code == 0, show_diff_only.output
    data = json.loads(show_diff_only.output)
    assert data["diff"]["has_previous"] is True
    assert data["diff"]["metrics"]["paper_twr"]["delta"] == pytest.approx(0.01)


def test_paper_compare_cli_errors():
    missing = CliRunner().invoke(app, ["paper", "compare"])
    assert missing.exit_code == 1
    assert "No paper account" in missing.output

    paper.init_paper(cash=1000.0)
    bad_period = CliRunner().invoke(app, ["paper", "compare", "--period", "bogus"])
    assert bad_period.exit_code == 1
    assert "Invalid period" in bad_period.output

    bad_date = CliRunner().invoke(
        app, ["paper", "compare", "--since", "nope"]
    )
    assert bad_date.exit_code == 1
    assert "Invalid --since" in bad_date.output


def test_paper_compare_all_cli_renders_and_json(monkeypatch):
    captured = {}

    def fake_compare(**kwargs):
        captured.update(kwargs)
        return {
            "available": True,
            "start": "2026-01-02",
            "end": "2026-03-01",
            "days": 58,
            "benchmark_symbol": "XEQT.TO",
            "leader_key": "PREDICTIONS",
            "leader_label": "Predictions",
            "strategies": [
                {
                    "key": "REAL",
                    "label": "Real portfolio",
                    "total_return": 0.08,
                    "xirr": 0.12,
                    "max_drawdown": -0.03,
                    "excess_return": 0.03,
                    "vs_real": 0.0,
                    "net_pnl_cad": 800.0,
                    "data_points": 2,
                },
                {
                    "key": "PAPER",
                    "label": "Paper (technical)",
                    "total_return": 0.02,
                    "xirr": 0.05,
                    "max_drawdown": -0.01,
                    "excess_return": -0.03,
                    "vs_real": -0.06,
                    "net_pnl_cad": 200.0,
                    "data_points": 2,
                },
                {
                    "key": "TRADE_PLAN",
                    "label": "Trade plan",
                    "total_return": 0.03,
                    "xirr": 0.06,
                    "max_drawdown": -0.02,
                    "excess_return": -0.02,
                    "vs_real": -0.05,
                    "net_pnl_cad": 300.0,
                    "data_points": 2,
                },
                {
                    "key": "PREDICTIONS",
                    "label": "Predictions",
                    "total_return": 0.04,
                    "xirr": 0.09,
                    "max_drawdown": -0.02,
                    "excess_return": -0.01,
                    "vs_real": -0.04,
                    "net_pnl_cad": 400.0,
                    "data_points": 2,
                },
            ],
            "benchmark": {
                "label": "XEQT.TO",
                "total_return": 0.05,
                "max_drawdown": -0.02,
                "data_points": 2,
            },
            "warnings": ["partial history warning"],
        }

    monkeypatch.setattr(paper, "compare_strategies", fake_compare)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "paper",
            "compare-all",
            "--accounts",
            "PAPER,TRADE_PLAN,PREDICTIONS",
            "--since",
            "2026-01-02",
            "--period",
            "6m",
            "--benchmark",
            "XEQT.TO",
            "--until",
            "2026-03-01",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert len(data["strategies"]) == 4
    assert captured["accounts"] == "PAPER,TRADE_PLAN,PREDICTIONS"
    assert captured["since"] == date(2026, 1, 2)
    assert captured["until"] == date(2026, 3, 1)
    assert captured["period"] == "6m"
    assert captured["benchmark"] == "XEQT.TO"

    text = runner.invoke(app, ["paper", "compare-all"])
    assert text.exit_code == 0, text.output
    assert "Strategy Comparison" in text.output
    assert "Predictions" in text.output
    assert "Trade plan" in text.output
    assert "Paper (technical)" in text.output
    assert "Best total return" in text.output
    assert "partial history warning" in text.output


def test_paper_compare_all_cli_unavailable(monkeypatch):
    monkeypatch.setattr(
        paper,
        "compare_strategies",
        lambda **kwargs: {
            "available": False,
            "warnings": ["need more snapshots"],
        },
    )
    result = CliRunner().invoke(app, ["paper", "compare-all"])
    assert result.exit_code == 0, result.output
    assert "not available yet" in result.output
    assert "need more snapshots" in result.output


def test_paper_config_cli_updates_and_validates():
    runner = CliRunner()
    updated = runner.invoke(
        app,
        [
            "paper",
            "config",
            "--benchmark",
            "xeqt.to",
            "--commission-bps",
            "15",
            "--slippage-bps",
            "5",
            "--fx-spread-bps",
            "12",
            "--min-days",
            "60",
            "--json",
        ],
    )
    assert updated.exit_code == 0, updated.output
    settings = json.loads(updated.output)
    assert settings["paper_benchmark"] == "XEQT.TO"
    assert settings["paper_commission_bps"] == 15.0
    assert settings["paper_slippage_bps"] == 5.0
    assert settings["paper_fx_spread_bps"] == 12.0
    assert settings["paper_min_days"] == 60

    text = runner.invoke(app, ["paper", "config"])
    assert text.exit_code == 0
    assert "Paper Settings" in text.output
    assert "XEQT.TO" in text.output
    assert "FX spread" in text.output

    invalid = runner.invoke(app, ["paper", "config", "--currency", "EUR"])
    assert invalid.exit_code == 1
    assert "paper_currency must be CAD or USD" in invalid.output


def test_paper_alerts_cli_runs_dry_run_against_paper_account(monkeypatch):
    paper.init_paper(cash=1_000.0)
    paper.execute_plans(
        [_DummyPlan("AAA.TO", "Buy", 50.0, 10)],
        trade_date=date(2026, 2, 2),
        settings={"paper_commission_bps": 0.0, "paper_slippage_bps": 0.0},
    )
    # 10 shares marked at 100 vs 1,500 net worth => concentration breach.
    rule = alerts.create_rule(
        kind="concentration_breach",
        threshold=10.0,
        cooldown_minutes=60,
        mirror=False,
    )
    monkeypatch.setattr(
        alerts, "is_market_open_for_ticker", lambda ticker, now: (True, "open")
    )
    runner = CliRunner()

    result = runner.invoke(app, ["paper", "alerts", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["scope"] == "paper"
    assert data["account"] == "PAPER"
    assert data["dry_run"] is True
    hits = [item for item in data["would_fire"] if item["rule_id"] == rule.id]
    assert len(hits) == 1
    assert "AAA.TO" in hits[0]["message"]
    assert data["snapshot"]["net_worth_cad"] == pytest.approx(1_500.0)
    # Nothing is persisted or counted against real cooldowns.
    assert AlertEvent.select().count() == 0
    assert AlertRule.get_by_id(rule.id).last_fired_at is None

    text = runner.invoke(app, ["paper", "alerts"])
    assert text.exit_code == 0, text.output
    assert "Paper alert check — PAPER" in text.output
    assert "Would Fire Against Paper Portfolio (dry run)" in text.output
    assert "AAA.TO" in text.output
    assert "Dry run" in text.output

    missing = runner.invoke(
        app, ["paper", "alerts", "--account", "NOPE"]
    )
    assert missing.exit_code == 1
    assert "No paper account" in missing.output
