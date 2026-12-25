"""CLI tests for `main.py performance` and `main.py attribution`."""

from __future__ import annotations

import json
from datetime import date
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from main import app, console
from src import performance_report
from src.database import ALL_MODELS, PortfolioSnapshot, Setting, db, init_db
from src.ledger import Ledger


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
    monkeypatch.setattr(console, "_width", 220)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _sample_performance():
    return {
        "start": "2026-01-02",
        "end": "2026-06-30",
        "as_of": "2026-07-01",
        "days": 179,
        "xirr": 0.123,
        "twr": 0.105,
        "twr_annualized": 0.22,
        "max_drawdown": -0.08,
        "benchmark": {
            "label": "SPY",
            "symbols": ["SPY"],
            "weights": {"SPY": 1.0},
            "blended": False,
            "currency_adjusted": True,
            "total_return": 0.10,
            "excess_return": 0.005,
            "max_drawdown": -0.06,
        },
        "exposure_weights": {"USD": 0.7, "CAD": 0.3},
        "cash_flows": [],
        "xirr_cash_flows": [],
        "equity_curve": [
            {
                "date": "2026-01-02",
                "net_worth_cad": 10_000.0,
                "twr_index": 1.0,
                "twr_return_pct": 0.0,
                "benchmark_index": 1.0,
                "benchmark_return_pct": 0.0,
                "drawdown_pct": 0.0,
            }
        ],
        "monthly_returns": [],
        "pnl": {
            "realized_pnl_cad": 800.0,
            "unrealized_pnl_cad": 400.0,
            "dividends_cad": 50.0,
            "withholding_cad": 0.0,
            "fees_cad": 20.0,
            "gross_realized_pnl_cad": 810.0,
            "gross_unrealized_pnl_cad": 410.0,
            "open_buy_fees_cad": 10.0,
            "total_pnl_cad": 1250.0,
            "net_pnl_cad": 1250.0,
            "difference_cad": 0.0,
            "reconciles": True,
        },
        "warnings": ["No daily portfolio snapshots found; showing XIRR only."],
    }


def _sample_attribution():
    return {
        "start": "2025-07-01",
        "end": "2026-06-30",
        "return_basis": "twr",
        "holdings": [
            {
                "ticker": "AAA",
                "weight_pct": 60.0,
                "return_pct": 15.5,
                "contribution_pct": 9.3,
                "value_cad": 6000.0,
            },
            {
                "ticker": "BBB.TO",
                "weight_pct": 30.0,
                "return_pct": 4.0,
                "contribution_pct": 1.2,
                "value_cad": 3000.0,
            },
        ],
        "sectors": {
            "contributions": [
                {
                    "sector": "Technology",
                    "weight_pct": 60.0,
                    "return_pct": 15.5,
                    "contribution_pct": 9.3,
                },
                {
                    "sector": "Cash",
                    "weight_pct": 10.0,
                    "return_pct": 0.0,
                    "contribution_pct": 0.0,
                },
            ],
            "allocation": 0.0,
            "selection": 1.5,
            "interaction": 0.0,
            "excess_return": 1.5,
            "note": "Benchmark sector mix unavailable: note.",
        },
        "currency": {
            "usd_exposure_pct": 60.0,
            "usd_local_return_pct": 10.0,
            "fx_return_pct": 5.0,
            "contribution_pct": 3.3,
            "fx_series_available": True,
        },
        "cash": {
            "cash_weight_pct": 10.0,
            "benchmark_return_pct": 10.0,
            "drag_pct": -1.0,
        },
        "benchmark": {
            "label": "SPY",
            "currency_adjusted": True,
            "total_return": 0.10,
        },
        "total_return_pct": 10.8,
        "benchmark_return_pct": 10.0,
        "excess_return_pct": 0.8,
        "exposure_weights": {"USD": 0.6, "CAD": 0.4},
        "warnings": ["No price history for XYZ in the selected period."],
    }


def test_performance_cli_rich_output(monkeypatch):
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return _sample_performance()

    monkeypatch.setattr(performance_report, "build_performance_report", fake)
    result = CliRunner().invoke(
        app,
        ["performance", "--since", "2026-01-02", "--benchmark", "SPY"],
    )
    assert result.exit_code == 0
    out = result.output
    assert "Performance — 2026-01-02 to 2026-06-30" in out
    assert "XIRR" in out
    assert "+12.30%" in out
    assert "+10.50%" in out
    assert "SPY" in out
    assert "CAD-adjusted" in out
    assert "P&L decomposition" in out
    assert "reconciles" in out
    assert "$1,250.00" in out
    assert "No daily portfolio snapshots" in out
    assert seen["since"] == date(2026, 1, 2)
    assert seen["benchmark"] == "SPY"


def test_performance_cli_json_output(monkeypatch):
    monkeypatch.setattr(
        performance_report,
        "build_performance_report",
        lambda **_: _sample_performance(),
    )
    result = CliRunner().invoke(
        app, ["performance", "--period", "1y", "--json"]
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["xirr"] == pytest.approx(0.123)
    assert payload["pnl"]["reconciles"] is True
    assert payload["benchmark"]["label"] == "SPY"


def test_performance_cli_rejects_bad_inputs(monkeypatch):
    monkeypatch.setattr(
        performance_report,
        "build_performance_report",
        lambda **_: _sample_performance(),
    )
    bad_date = CliRunner().invoke(app, ["performance", "--since", "nope"])
    assert bad_date.exit_code == 1
    assert "Invalid date" in bad_date.output
    bad_period = CliRunner().invoke(app, ["performance", "--period", "3q"])
    assert bad_period.exit_code == 1
    assert "Invalid period" in bad_period.output


def test_attribution_cli_rich_output(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        performance_report,
        "build_attribution_report",
        lambda **kwargs: (seen.update(kwargs), _sample_attribution())[1],
    )
    result = CliRunner().invoke(
        app,
        ["attribution", "--period", "6m", "--benchmark", "XIU.TO"],
    )
    assert result.exit_code == 0
    out = result.output
    assert "Attribution — 2025-07-01 to 2026-06-30" in out
    assert "Contribution by holding" in out
    assert "AAA" in out
    assert "+9.30%" in out
    assert "Contribution by sector" in out
    assert "Technology" in out
    assert "Brinson sector attribution" in out
    assert "Allocation" in out
    assert "FX and cash effects" in out
    assert "FX contribution" in out
    assert "+3.30%" in out
    assert "Cash drag" in out
    assert "No price history for XYZ" in out
    assert seen["period"] == "6m"
    assert seen["benchmark"] == "XIU.TO"


def test_attribution_cli_json_output(monkeypatch):
    monkeypatch.setattr(
        performance_report,
        "build_attribution_report",
        lambda **_: _sample_attribution(),
    )
    result = CliRunner().invoke(app, ["attribution", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["return_basis"] == "twr"
    assert payload["sectors"]["allocation"] == 0.0
    assert payload["holdings"][0]["ticker"] == "AAA"


def test_performance_cli_integration_with_seeded_snapshots(monkeypatch):
    ledger = Ledger()
    acc = ledger.ensure_account("CAD", "CAD")
    ledger.record_opening(acc, 1_000, trade_date=date(2026, 1, 2))
    ledger.record_deposit(acc, 1_000, "CAD", trade_date=date(2026, 1, 3))

    def seed(when: str, net_worth: float):
        PortfolioSnapshot.create(
            snapshot_date=when,
            account=None,
            net_worth_cents=round(net_worth * 100),
            invested_cents=round(net_worth * 100),
            cash_cents=round(net_worth * 100),
            cost_basis_cents=round(net_worth * 100),
            fx_rate_e8=100_000_000,
        )

    seed("2026-01-02", 1_000.0)
    seed("2026-01-03", 2_100.0)  # 1000 + 1000 deposit + 100 gain => 10%
    seed("2026-01-04", 2_310.0)  # +10%

    monkeypatch.setattr(
        performance_report,
        "default_price_loader",
        lambda ticker, start, end: [
            (date(2026, 1, 2), 100.0),
            (date(2026, 1, 4), 105.0),
        ],
    )
    monkeypatch.setattr(
        performance_report, "default_fx_loader", lambda start, end: []
    )
    monkeypatch.setattr(
        performance_report,
        "load_pnl_components",
        lambda **_: {
            "realized_pnl_cad": 0.0,
            "unrealized_pnl_cad": 0.0,
            "dividends_cad": 0.0,
            "fees_cad": 0.0,
            "total_pnl_cad": 0.0,
            "reconciles": True,
            "difference_cad": 0.0,
        },
    )
    with patch("src.portfolio.snapshot") as snap:
        snap.return_value = {
            "rows": [],
            "net_worth": 2310.0,
            "cash": 2310.0,
            "fx_usd_cad": 1.0,
        }
        result = CliRunner().invoke(
            app,
            [
                "performance",
                "--since",
                "2026-01-02",
                "--until",
                "2026-01-04",
                "--benchmark",
                "XIU.TO",
                "--json",
            ],
        )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    # Deposit did not inflate TWR: 10% * 10% = 21%.
    assert payload["twr"] == pytest.approx(0.21)
    # Benchmark XIU.TO is CAD with 5% return.
    assert payload["benchmark"]["total_return"] == pytest.approx(0.05)
    assert payload["benchmark"]["currency_adjusted"] is True
