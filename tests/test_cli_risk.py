"""CLI and context tests for `risk-report` and settings limits (P0.5)."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from main import app, console
from src import risk_report
from src.config import load_risk_settings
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
        defaults={"value": json.dumps({"conservative": 30, "moderate": 40, "aggressive": 30})},
    )
    Setting.get_or_create(key="currency", defaults={"value": "USD"})
    monkeypatch.setattr(console, "_width", 240)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _sample_report(*, breach: bool = True) -> dict:
    return {
        "date": "2026-03-02",
        "net_worth_cad": 100_000.0,
        "invested_cad": 90_000.0,
        "cash_cad": 10_000.0,
        "fx_usd_cad": 1.4,
        "concentration": {
            "top1_pct": 70.0 if breach else 40.0,
            "top5_pct": 90.0,
            "top10_pct": 90.0,
            "hhi": 0.6,
            "effective_holdings": 1.67,
            "largest_ticker": "AAA",
            "largest_weight_pct": 70.0 if breach else 40.0,
            "cash_weight_pct": 10.0,
            "positions": [],
        },
        "exposures": {
            "sector": [{"group": "Technology", "value_cad": 70_000.0, "pct": 70.0}],
            "country": [{"group": "United States", "value_cad": 70_000.0, "pct": 70.0}],
            "currency": [
                {"group": "USD", "value_cad": 70_000.0, "pct": 70.0},
                {"group": "CAD", "value_cad": 30_000.0, "pct": 30.0},
            ],
            "asset_type": [
                {"group": "equity", "value_cad": 90_000.0, "pct": 90.0},
                {"group": "cash", "value_cad": 10_000.0, "pct": 10.0},
            ],
        },
        "correlation": {
            "available": True,
            "reason": "",
            "observations": 90,
            "matrix": pd.DataFrame(
                [[1.0, 0.85], [0.85, 1.0]], index=["AAA", "BBB"], columns=["AAA", "BBB"]
            ),
            "pairs": [
                {"a": "AAA", "b": "BBB", "correlation": 0.85, "observations": 90}
            ],
            "clusters": [
                {
                    "tickers": ["AAA", "BBB"],
                    "combined_weight_pct": 90.0,
                    "avg_correlation": 0.85,
                }
            ],
        },
        "beta": {
            "portfolio": 1.2,
            "available": True,
            "estimated": False,
            "source": "history",
            "benchmark": "SPY",
            "observations": 90,
            "reason": "",
        },
        "risk": {
            "available": True,
            "observations": 90,
            "coverage_pct": 90.0,
            "var_95_pct": -2.5,
            "cvar_95_pct": -3.5,
            "var_95_cad": 2_500.0,
            "cvar_95_cad": 3_500.0,
            "var_99_pct": -4.0,
            "cvar_99_pct": -5.0,
            "var_99_cad": 4_000.0,
            "cvar_99_cad": 5_000.0,
            "reason": "",
        },
        "stress_tests": [
            {
                "key": "market_minus_10",
                "label": "Hypothetical: market -10%",
                "type": "hypothetical",
                "estimate": True,
                "assumptions": "Applies -10% x beta.",
                "pnl_cad": -10_800.0,
                "pnl_pct": -10.8,
                "end_value_cad": 89_200.0,
                "by_ticker": {},
            }
        ],
        "drawdown": {"max_drawdown_pct": 30.0, "observations": 4},
        "limits": load_risk_settings(),
        "warnings": ["Some holdings have no sector metadata."],
        "breaches": (
            [
                {
                    "key": "max_position_pct",
                    "label": "Largest position",
                    "current": 70.0,
                    "limit": 10.0,
                    "unit": "%",
                    "severity": "critical",
                    "message": "Largest position: 70.00% above limit 10%.",
                },
                {
                    "key": "min_cash_pct",
                    "label": "Cash reserve",
                    "current": 2.0,
                    "limit": 5.0,
                    "unit": "%",
                    "severity": "warning",
                    "message": "Cash reserve: 2.00% below limit 5%.",
                },
            ]
            if breach
            else []
        ),
    }


def test_risk_report_cli_rich_output(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        risk_report,
        "report_with_local_limits",
        lambda **kwargs: (seen.update(kwargs), _sample_report())[1],
    )
    result = CliRunner().invoke(
        app, ["risk-report", "--period", "1y", "--benchmark", "SPY"]
    )
    assert result.exit_code == 0
    out = result.output
    assert "Risk Report — 2026-03-02" in out
    assert "Largest position" in out
    assert "Technology" in out
    assert "Return correlations" in out
    assert "AAA / BBB" in out
    assert "Correlated clusters" in out
    assert "Market sensitivity" in out
    assert "Estimated loss for market -10%" in out
    assert "VaR 95% / CVaR 95%" in out
    assert "Stress tests (estimates only)" in out
    assert "Hypothetical: market -10%" in out
    assert "Risk limit breaches (2)" in out
    assert "Largest position: 70.00% above limit 10%." in out
    assert "Some holdings have no sector metadata." in out
    assert seen["period"] == "1y"
    assert seen["benchmark"] == "SPY"


def test_risk_report_check_exits_nonzero_only_on_breach(monkeypatch):
    monkeypatch.setattr(
        risk_report, "report_with_local_limits", lambda **_: _sample_report(breach=True)
    )
    breached = CliRunner().invoke(app, ["risk-report", "--check"])
    assert breached.exit_code == 1
    assert "Risk limit breaches" in breached.output

    monkeypatch.setattr(
        risk_report, "report_with_local_limits", lambda **_: _sample_report(breach=False)
    )
    clean = CliRunner().invoke(app, ["risk-report", "--check"])
    assert clean.exit_code == 0
    assert "No configured risk limits breached." in clean.output


def test_risk_report_cli_json_output_and_check_exit(monkeypatch):
    monkeypatch.setattr(
        risk_report, "report_with_local_limits", lambda **_: _sample_report(breach=True)
    )
    result = CliRunner().invoke(app, ["risk-report", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["net_worth_cad"] == 100_000.0
    assert payload["correlation"]["matrix"]["AAA"]["BBB"] == pytest.approx(0.85)
    assert payload["breaches"][0]["key"] == "max_position_pct"

    checked = CliRunner().invoke(app, ["risk-report", "--json", "--check"])
    assert checked.exit_code == 1
    assert json.loads(checked.output)["breaches"]


def test_risk_report_cli_rejects_bad_period(monkeypatch):
    called = []
    monkeypatch.setattr(
        risk_report,
        "report_with_local_limits",
        lambda **kwargs: called.append(kwargs) or _sample_report(breach=False),
    )
    result = CliRunner().invoke(app, ["risk-report", "--period", "3q"])
    assert result.exit_code == 1
    assert "Invalid period" in result.output
    assert called == []


def test_settings_cli_updates_and_displays_portfolio_limits():
    result = CliRunner().invoke(
        app,
        [
            "settings",
            "--max-beta",
            "1.2",
            "--var-95-limit",
            "4",
            "--cluster-correlation",
            "0.8",
            "--max-top5",
            "55",
        ],
    )
    assert result.exit_code == 0
    assert "Portfolio Risk Limits (risk-report --check)" in result.output
    assert "Max portfolio beta" in result.output
    limits = load_risk_settings()
    assert limits["max_beta"] == 1.2
    assert limits["var_95_limit_pct"] == 4.0
    assert limits["cluster_correlation"] == 0.8
    assert limits["max_top5_pct"] == 55.0

    invalid = CliRunner().invoke(app, ["settings", "--cluster-correlation", "1.5"])
    assert invalid.exit_code == 1
    assert "cluster_correlation" in invalid.output


def _price_points(returns, start=date(2025, 1, 2), base=100.0):
    dates = pd.bdate_range(start, periods=len(returns) + 1)
    prices = base * np.cumprod(np.concatenate([[1.0], 1.0 + np.asarray(returns)]))
    return [(d.date(), float(p)) for d, p in zip(dates, prices)]


def test_load_risk_report_context_is_hermetic_and_converts_usd_prices():
    rng = np.random.default_rng(11)
    market = rng.normal(0.0004, 0.01, 70)
    a_returns = 1.4 * market + rng.normal(0.0, 0.002, 70)
    b_returns = 0.8 * market + rng.normal(0.0, 0.004, 70)
    usd_prices = {
        "AAA": _price_points(a_returns),
        "BBB.TO": _price_points(b_returns),
        "SPY": _price_points(market),
    }
    seen_loads = []

    def price_loader(ticker, start, end):
        seen_loads.append(ticker)
        return usd_prices.get(ticker, [])

    def fx_loader(start, end):
        return [(date(2025, 1, 1), 1.35), (date(2025, 9, 1), 1.50)]

    info = {
        "AAA": {
            "sector": "Technology",
            "country": "United States",
            "quoteType": "EQUITY",
            "beta": 1.4,
        },
        "BBB.TO": {
            "sector": "Financials",
            "country": "Canada",
            "quoteType": "EQUITY",
            "beta": 0.8,
        },
    }
    snap = {
        "rows": [
            {"ticker": "AAA", "value_cad": 70_000.0, "currency": "USD"},
            {"ticker": "BBB.TO", "value_cad": 20_000.0, "currency": "CAD"},
        ],
        "net_worth": 100_000.0,
        "invested": 90_000.0,
        "cash": 10_000.0,
        "fx_usd_cad": 1.5,
    }
    report = risk_report.load_risk_report_context(
        snap=snap,
        benchmark="SPY",
        period="1y",
        today=date(2026, 1, 15),
        price_loader=price_loader,
        fx_loader=fx_loader,
        info_lookup=lambda t: info.get(t, {}),
        equity_values=[100_000.0, 105_000.0, 92_000.0],
        limits={"max_currency_pct": 60.0},
    )
    assert set(seen_loads) >= {"AAA", "BBB.TO", "SPY"}
    assert report["net_worth_cad"] == 100_000.0
    assert report["correlation"]["available"] is True
    assert report["beta"]["available"] is True
    assert report["beta"]["source"] == "history"
    assert report["risk"]["available"] is True
    assert report["concentration"]["top1_pct"] == pytest.approx(70.0)
    currency = {row["group"]: row for row in report["exposures"]["currency"]}
    assert currency["USD"]["pct"] == pytest.approx(70.0)
    assert currency["CAD"]["pct"] == pytest.approx(30.0)
    assert report["drawdown"]["max_drawdown_pct"] == pytest.approx(
        (105_000.0 - 92_000.0) / 105_000.0 * 100.0
    )
    assert any(item["key"] == "max_currency_pct" for item in report["breaches"])


def test_load_risk_report_context_prefers_longer_us_alias_when_direct_ok():
    rng = np.random.default_rng(33)
    market = rng.normal(0.0004, 0.01, 75)
    nvda_returns = 1.5 * market + rng.normal(0.0, 0.002, 75)
    prices = {
        "NVDA.NE": _price_points(nvda_returns)[:46],
        "NVDA": _price_points(nvda_returns),
        "SPY": _price_points(market),
    }
    seen_loads = []

    def price_loader(ticker, start, end):
        seen_loads.append(ticker)
        return prices.get(ticker, [])

    def fx_loader(start, end):
        return [(date(2025, 1, 1), 1.35)]

    snap = {
        "rows": [
            {"ticker": "NVDA.NE", "value_cad": 70_000.0, "currency": "CAD"},
        ],
        "net_worth": 100_000.0,
        "invested": 70_000.0,
        "cash": 30_000.0,
        "fx_usd_cad": 1.35,
    }
    report = risk_report.load_risk_report_context(
        snap=snap,
        benchmark="SPY",
        period="1y",
        today=date(2026, 1, 15),
        price_loader=price_loader,
        fx_loader=fx_loader,
        info_lookup=lambda t: {},
        equity_values=[100_000.0, 95_000.0],
    )

    assert "NVDA.NE" in seen_loads
    assert "NVDA" in seen_loads
    beta = report["beta"]["by_ticker"]["NVDA.NE"]
    assert beta["price_ticker"] == "NVDA"
    assert beta["observations"] >= 60


def test_load_risk_report_context_resolves_cdr_history_and_info():
    rng = np.random.default_rng(29)
    market = rng.normal(0.0004, 0.01, 70)
    nvda_returns = 1.6 * market + rng.normal(0.0, 0.002, 70)
    prices = {
        "NVDA.NE": _price_points(nvda_returns)[:2],
        "NVDA": _price_points(nvda_returns),
        "SPY": _price_points(market),
    }
    seen_loads = []

    def price_loader(ticker, start, end):
        seen_loads.append(ticker)
        return prices.get(ticker, [])

    def fx_loader(start, end):
        return [(date(2025, 1, 1), 1.35)]

    info = {
        "NVDA.NE": {},
        "NVDA": {
            "sector": "Technology",
            "country": "United States",
            "quoteType": "EQUITY",
            "beta": 1.6,
        },
    }
    snap = {
        "rows": [
            {"ticker": "NVDA.NE", "value_cad": 70_000.0, "currency": "CAD"},
        ],
        "net_worth": 100_000.0,
        "invested": 70_000.0,
        "cash": 30_000.0,
        "fx_usd_cad": 1.35,
    }
    report = risk_report.load_risk_report_context(
        snap=snap,
        benchmark="SPY",
        period="1y",
        today=date(2026, 1, 15),
        price_loader=price_loader,
        fx_loader=fx_loader,
        info_lookup=lambda t: info.get(t, {}),
        equity_values=[100_000.0, 95_000.0],
    )

    assert "NVDA.NE" in seen_loads
    assert "NVDA" in seen_loads
    assert report["beta"]["available"] is True
    assert report["beta"]["source"] == "history"
    beta = report["beta"]["by_ticker"]["NVDA.NE"]
    assert beta["source"] == "history"
    assert beta["price_ticker"] == "NVDA"
    assert beta["beta"] == pytest.approx(1.6, abs=0.15)
    assert not any("Beta assumed 1.0" in w for w in report["warnings"])
    sectors = {row["group"]: row for row in report["exposures"]["sector"]}
    assert sectors["Technology"]["pct"] == pytest.approx(70.0)
    # The original CDR identity and CAD currency are preserved in weights.
    assert report["concentration"]["positions"][0]["ticker"] == "NVDA.NE"
