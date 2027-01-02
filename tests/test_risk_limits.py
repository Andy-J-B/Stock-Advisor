"""Pure tests for actual-weight risk analytics and limit checks (P0.5)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src import risk
from src import risk_report
from src.config import DEFAULT_RISK_SETTINGS


def _price_points(returns, *, start=date(2025, 1, 2), base=100.0):
    dates = pd.bdate_range(start, periods=len(returns) + 1)
    prices = base * np.cumprod(np.concatenate([[1.0], 1.0 + np.asarray(returns)]))
    return [(d.date(), float(p)) for d, p in zip(dates, prices)]


def _market_fixture():
    rng = np.random.default_rng(7)
    market = rng.normal(0.0005, 0.01, 90)
    a = 1.5 * market + rng.normal(0.0, 0.002, 90)
    b = 1.2 * market + rng.normal(0.0, 0.002, 90)
    c = 0.1 * market + rng.normal(0.0, 0.012, 90)
    prices = {
        "AAA": _price_points(a),
        "BBB": _price_points(b),
        "CCC": _price_points(c),
    }
    benchmark = _price_points(market)
    holdings = [
        {
            "ticker": "AAA",
            "value_cad": 70_000.0,
            "currency": "USD",
            "sector": "Technology",
            "country": "United States",
            "asset_type": "equity",
        },
        {
            "ticker": "BBB",
            "value_cad": 20_000.0,
            "currency": "CAD",
            "sector": "Financials",
            "country": "Canada",
            "asset_type": "equity",
        },
        {
            "ticker": "CCC",
            "value_cad": 0.0,
            "currency": "CAD",
            "sector": "Energy",
            "country": "Canada",
            "asset_type": "equity",
        },
    ]
    return holdings, prices, benchmark


# ---------------------------------------------------------------------------
# Concentration and exposure
# ---------------------------------------------------------------------------


def test_concentration_metrics_top_weights_hhi_and_cash():
    holdings = [
        {"ticker": "AAA", "value_cad": 5_000.0},
        {"ticker": "BBB", "value_cad": 3_000.0},
        {"ticker": "CCC", "value_cad": 2_000.0},
    ]
    result = risk.concentration_metrics(holdings, net_worth=12_000.0, cash_cad=2_000.0)
    assert result["largest_ticker"] == "AAA"
    assert result["largest_weight_pct"] == pytest.approx(5_000 / 12_000 * 100)
    assert result["top1_pct"] == pytest.approx(41.6667, abs=1e-3)
    assert result["top5_pct"] == pytest.approx(10_000 / 12_000 * 100)
    assert result["top10_pct"] == pytest.approx(10_000 / 12_000 * 100)
    # HHI is over invested weights: .5^2 + .3^2 + .2^2 = .38
    assert result["hhi"] == pytest.approx(0.38)
    assert result["effective_holdings"] == pytest.approx(1 / 0.38)
    assert result["cash_weight_pct"] == pytest.approx(2_000 / 12_000 * 100)
    assert result["positions"][0]["invested_weight_pct"] == pytest.approx(50.0)


def test_concentration_metrics_merges_duplicate_tickers_and_empty():
    rows = [
        {"ticker": "aa", "value_cad": 100.0},
        {"ticker": "AA", "value_cad": 50.0},
    ]
    result = risk.concentration_metrics(rows, net_worth=200.0, cash_cad=50.0)
    assert len(result["positions"]) == 1
    assert result["positions"][0]["value_cad"] == pytest.approx(150.0)
    assert result["top1_pct"] == pytest.approx(75.0)
    empty = risk.concentration_metrics({}, net_worth=0.0)
    assert empty["positions"] == []
    assert empty["top1_pct"] == 0.0
    assert empty["hhi"] == 0.0


def test_exposure_breakdown_groups_unknown_and_currency_uppercase():
    rows = [
        {"ticker": "AAA", "value_cad": 5_000.0, "sector": "Technology"},
        {"ticker": "BBB", "value_cad": 3_000.0, "sector": "Technology"},
        {"ticker": "CCC", "value_cad": 2_000.0, "sector": None},
        {"ticker": "USD.TO", "value_cad": 1_000.0, "currency": "usd"},
    ]
    sectors = risk.exposure_breakdown(rows, "sector", net_worth=12_000.0)
    assert sectors[0] == {
        "group": "Technology",
        "value_cad": 8_000.0,
        "pct": pytest.approx(8_000 / 12_000 * 100),
    }
    # CCC (no sector) and USD.TO (no sector) combine into Unknown = 3,000.
    assert any(item["group"] == "Unknown" and item["value_cad"] == 3_000.0 for item in sectors)
    currencies = risk.exposure_breakdown(rows, "currency", net_worth=12_000.0)
    assert any(item["group"] == "USD" for item in currencies)


# ---------------------------------------------------------------------------
# Correlation, beta and actual-weight returns
# ---------------------------------------------------------------------------


def test_correlation_matrix_requires_enough_overlap_and_reports_it():
    _, prices, _ = _market_fixture()
    corr = risk.correlation_matrix(prices, min_obs=30)
    assert corr["available"] is True
    matrix = corr["matrix"]
    assert matrix.loc["AAA", "AAA"] == pytest.approx(1.0)
    assert matrix.loc["AAA", "BBB"] > 0.7
    assert corr["pairs"][0]["observations"] >= 30

    short = risk.correlation_matrix(
        {"AAA": prices["AAA"][:10], "BBB": prices["BBB"][:10]}, min_obs=30
    )
    assert short["available"] is False
    assert "2 tickers" in short["reason"] or "overlapping" in short["reason"]

    one = risk.correlation_matrix({"AAA": prices["AAA"]}, min_obs=30)
    assert one["available"] is False
    assert "at least 2" in one["reason"]


def test_correlation_clusters_groups_highly_correlated_names():
    corr = pd.DataFrame(
        [[1.0, 0.9, 0.1], [0.9, 1.0, 0.2], [0.1, 0.2, 1.0]],
        index=["AAA", "BBB", "CCC"],
        columns=["AAA", "BBB", "CCC"],
    )
    clusters = risk.correlation_clusters(
        corr, {"AAA": 40.0, "BBB": 25.0, "CCC": 35.0}, correlation_threshold=0.7
    )
    assert len(clusters) == 1
    cluster = clusters[0]
    assert cluster["tickers"] == ["AAA", "BBB"]
    assert cluster["combined_weight_pct"] == pytest.approx(65.0)
    assert cluster["avg_correlation"] == pytest.approx(0.9)


def test_portfolio_beta_regression_and_insufficient_history():
    rng = np.random.default_rng(1)
    bench = pd.Series(rng.normal(0.0, 0.01, 120))
    port = 1.5 * bench + pd.Series(rng.normal(0.0, 0.001, 120))
    result = risk.portfolio_beta(port, bench, min_obs=30)
    assert result["available"] is True
    assert result["beta"] == pytest.approx(1.5, abs=0.05)
    assert result["observations"] == 120

    short = risk.portfolio_beta(port.iloc[:10], bench.iloc[:10], min_obs=30)
    assert short["available"] is False
    assert short["beta"] is None
    assert "30" in short["reason"]


def test_weighted_portfolio_returns_use_actual_weights_and_flag_missing():
    dates = pd.bdate_range("2025-01-02", periods=4)
    a = pd.Series([100.0, 101.0, 103.02, 103.02], index=dates)
    b = pd.Series([50.0, 50.5, 50.5, 51.005], index=dates)
    result = risk.weighted_portfolio_returns(
        {"AAA": a, "BBB": b}, {"AAA": 0.5, "BBB": 0.25, "MISSING": 0.25}
    )
    assert result["coverage_pct"] == pytest.approx(75.0)
    assert result["missing"] == ["MISSING"]
    assert result["available"] == ["AAA", "BBB"]
    returns = result["returns"]
    # First return day: A +1%, B +1% => 0.5*1% + 0.25*1% = 0.75% (cash earns 0).
    assert returns.iloc[0] == pytest.approx(0.0075)
    # Second return day: A +2%, B flat => 0.5*2% = 1.0%.
    assert returns.iloc[1] == pytest.approx(0.01)
    # Weights are not renormalized to the priced positions.
    assert returns.iloc[0] != pytest.approx(0.01)


# ---------------------------------------------------------------------------
# VaR / stress
# ---------------------------------------------------------------------------


def test_stress_tests_apply_betas_cash_fx_and_sector_shocks():
    holdings = [
        {
            "ticker": "AAA",
            "value_cad": 10_000.0,
            "currency": "USD",
            "sector": "Technology",
            "country": "United States",
            "asset_type": "equity",
        },
        {
            "ticker": "BOND",
            "value_cad": 5_000.0,
            "currency": "CAD",
            "sector": "Bonds",
            "country": "Canada",
            "asset_type": "bond",
        },
    ]
    results = risk.stress_tests(
        holdings,
        net_worth=20_000.0,
        betas={"AAA": 1.5, "BOND": 0.2},
    )
    by_key = {row["key"]: row for row in results}
    market = by_key["market_minus_10"]
    assert market["estimate"] is True
    assert market["pnl_cad"] == pytest.approx(-1_500.0)
    assert market["pnl_pct"] == pytest.approx(-7.5)
    assert market["assumptions"]

    rates = by_key["rates_plus_100bp"]
    assert rates["pnl_cad"] == pytest.approx(-750.0)

    cad = by_key["cad_minus_5"]
    assert cad["pnl_cad"] == pytest.approx(10_000.0 * (1 / 0.95 - 1))
    assert cad["pnl_cad"] > 0

    sector = by_key["sector_minus_20:Technology"]
    assert sector["pnl_cad"] == pytest.approx(-2_000.0)

    gfc = by_key["gfc_2008"]
    assert gfc["estimate"] is True
    # Only the equity gets the US -57% x 1.5 shock; bonds are flat.
    assert gfc["pnl_cad"] == pytest.approx(10_000.0 * -0.57 * 1.5)
    assert risk.stress_tests([], net_worth=0.0) == []


def test_build_risk_report_uses_actual_weights_and_flags_breaches():
    holdings, prices, benchmark = _market_fixture()
    equity_values = [100_000.0, 120_000.0, 80_000.0, 90_000.0]
    report = risk_report.build_risk_report(
        holdings,
        cash_cad=10_000.0,
        net_worth_cad=100_000.0,
        price_series=prices,
        benchmark_series=benchmark,
        benchmark_label="SPY",
        equity_values=equity_values,
        today=date(2026, 3, 2),
    )
    conc = report["concentration"]
    assert report["net_worth_cad"] == 100_000.0
    assert conc["top1_pct"] == pytest.approx(70.0)
    assert conc["top5_pct"] == pytest.approx(90.0)
    assert conc["cash_weight_pct"] == pytest.approx(10.0)

    # Cash is included in currency and asset-type exposure.
    currency = {row["group"]: row for row in report["exposures"]["currency"]}
    assert currency["USD"]["pct"] == pytest.approx(70.0)
    assert currency["CAD"]["pct"] == pytest.approx(30.0)
    assets = {row["group"]: row for row in report["exposures"]["asset_type"]}
    assert assets["cash"]["pct"] == pytest.approx(10.0)

    corr = report["correlation"]
    assert corr["available"] is True
    assert any(
        set(cluster["tickers"]) == {"AAA", "BBB"} for cluster in corr["clusters"]
    )

    beta = report["beta"]
    assert beta["available"] is True
    assert beta["source"] == "history"
    assert beta["estimated"] is False
    assert beta["portfolio"] is not None

    var = report["risk"]
    assert var["available"] is True
    assert var["var_95_pct"] < 0
    assert var["cvar_95_pct"] <= var["var_95_pct"]
    assert var["var_95_cad"] > 0
    assert var["coverage_pct"] == pytest.approx(90.0)
    assert var["observations"] == 90

    keys = {row["key"] for row in report["stress_tests"]}
    assert {"gfc_2008", "covid_2020", "rate_shock_2022", "market_minus_10",
            "rates_plus_100bp", "cad_minus_5"} <= keys
    assert any(key.startswith("sector_minus_20:") for key in keys)

    breaches = {item["key"] for item in report["breaches"]}
    assert "max_position_pct" in breaches
    assert "max_top5_pct" in breaches
    assert "max_sector_pct" in breaches
    assert "max_cluster_pct" in breaches
    assert "max_drawdown_pct" in breaches
    assert "min_cash_pct" not in breaches  # 10% cash is above the 5% floor


def test_build_risk_report_resolves_cdr_to_us_history():
    rng = np.random.default_rng(21)
    market = rng.normal(0.0004, 0.01, 90)
    nvda = 1.8 * market + rng.normal(0.0, 0.002, 90)
    other = 0.7 * market + rng.normal(0.0, 0.004, 90)
    holdings = [
        {
            "ticker": "NVDA.NE",
            "value_cad": 70_000.0,
            "currency": "CAD",
            "sector": "Technology",
            "country": "United States",
            "asset_type": "equity",
        },
        {
            "ticker": "AAA",
            "value_cad": 20_000.0,
            "currency": "USD",
            "sector": "Financials",
            "country": "United States",
            "asset_type": "equity",
        },
    ]
    prices = {
        # The CDR has only two stored bars; the US listing has full history.
        "NVDA.NE": _price_points(nvda)[:3],
        "NVDA": _price_points(nvda),
        "AAA": _price_points(other),
    }
    report = risk_report.build_risk_report(
        holdings,
        cash_cad=10_000.0,
        net_worth_cad=100_000.0,
        price_series=prices,
        benchmark_series=_price_points(market),
        benchmark_label="SPY",
        today=date(2026, 3, 2),
    )

    by_ticker = report["beta"]["by_ticker"]
    assert by_ticker["NVDA.NE"]["source"] == "history"
    assert by_ticker["NVDA.NE"]["price_ticker"] == "NVDA"
    assert by_ticker["NVDA.NE"]["beta"] == pytest.approx(1.8, abs=0.15)
    assert by_ticker["NVDA.NE"]["observations"] >= 80
    assert not any("Beta assumed 1.0" in w for w in report["warnings"])
    assert "NVDA.NE" in report["correlation"]["matrix"].columns
    assert "NVDA" not in report["correlation"]["matrix"].columns
    assert report["correlation"]["available"] is True


def test_build_risk_report_ignores_non_holding_proxy_in_correlation():
    rng = np.random.default_rng(31)
    market = rng.normal(0.0004, 0.01, 90)
    visa = 1.1 * market + rng.normal(0.0, 0.002, 90)
    other = 0.4 * market + rng.normal(0.0, 0.008, 90)
    holdings = [
        {
            "ticker": "VISA.NE",
            "value_cad": 50_000.0,
            "currency": "CAD",
            "sector": "Financials",
            "country": "United States",
            "asset_type": "equity",
        },
        {
            "ticker": "AAA",
            "value_cad": 40_000.0,
            "currency": "USD",
            "sector": "Technology",
            "country": "United States",
            "asset_type": "equity",
        },
    ]
    prices = {
        "VISA.NE": _price_points(visa),
        "V": _price_points(visa),
        "AAA": _price_points(other),
    }
    report = risk_report.build_risk_report(
        holdings,
        cash_cad=10_000.0,
        net_worth_cad=100_000.0,
        price_series=prices,
        ticker_aliases={"VISA.NE": "V"},
        today=date(2026, 3, 2),
    )

    matrix = report["correlation"]["matrix"]
    assert "VISA.NE" in matrix.columns
    assert "V" not in matrix.columns
    assert not any(
        {pair["a"], pair["b"]} == {"VISA.NE", "V"}
        for pair in report["correlation"]["pairs"]
    )
    assert not any(
        "V" in cluster["tickers"] for cluster in report["correlation"]["clusters"]
    )


def test_build_risk_report_collapses_equivalent_listings_for_correlation():
    rng = np.random.default_rng(41)
    market = rng.normal(0.0003, 0.01, 90)
    visa = 1.1 * market + rng.normal(0.0, 0.002, 90)
    aaa = 1.2 * market + rng.normal(0.0, 0.002, 90)
    holdings = [
        {
            "ticker": "VISA.NE",
            "value_cad": 25_000.0,
            "currency": "CAD",
            "sector": "Financials",
            "country": "United States",
            "asset_type": "equity",
        },
        {
            "ticker": "V",
            "value_cad": 30_000.0,
            "currency": "USD",
            "sector": "Financials",
            "country": "United States",
            "asset_type": "equity",
        },
        {
            "ticker": "AAA",
            "value_cad": 45_000.0,
            "currency": "USD",
            "sector": "Technology",
            "country": "United States",
            "asset_type": "equity",
        },
    ]
    prices = {
        "VISA.NE": _price_points(visa),
        "V": _price_points(visa),
        "AAA": _price_points(aaa),
    }
    report = risk_report.build_risk_report(
        holdings,
        net_worth_cad=100_000.0,
        price_series=prices,
        today=date(2026, 3, 2),
    )

    corr = report["correlation"]
    matrix = corr["matrix"]
    # V is the larger listing, so the combined V/VISA.NE exposure uses its label.
    assert "V" in matrix.columns
    assert "VISA.NE" not in matrix.columns
    assert not any(
        {pair["a"], pair["b"]} == {"VISA.NE", "V"} for pair in corr["pairs"]
    )
    cluster = next(c for c in corr["clusters"] if "V" in c["tickers"])
    assert cluster["tickers"] == ["AAA", "V"]
    # Combined weight includes both listings: 30k + 25k + 45k = 100k.
    assert cluster["combined_weight_pct"] == pytest.approx(100.0)
    assert any("Equivalent listings" in warning for warning in report["warnings"])


def test_build_risk_report_prefers_longer_us_equivalent_history():
    rng = np.random.default_rng(51)
    market = rng.normal(0.0003, 0.01, 90)
    visa = 1.1 * market + rng.normal(0.0, 0.002, 90)
    other = 0.4 * market + rng.normal(0.0, 0.008, 90)
    holdings = [
        {
            "ticker": "VISA.NE",
            "value_cad": 60_000.0,
            "currency": "CAD",
            "sector": "Financials",
            "country": "United States",
            "asset_type": "equity",
        },
        {
            "ticker": "AAA",
            "value_cad": 30_000.0,
            "currency": "USD",
            "sector": "Technology",
            "country": "United States",
            "asset_type": "equity",
        },
    ]
    prices = {
        # Direct CDR has enough observations, but the US listing is longer.
        "VISA.NE": _price_points(visa)[:41],
        "V": _price_points(visa),
        "AAA": _price_points(other),
    }
    report = risk_report.build_risk_report(
        holdings,
        cash_cad=10_000.0,
        net_worth_cad=100_000.0,
        price_series=prices,
        benchmark_series=_price_points(market),
        benchmark_label="SPY",
        today=date(2026, 3, 2),
    )

    corr = report["correlation"]
    assert corr["available"] is True
    assert corr["observations"] >= 80
    assert "VISA.NE" in corr["matrix"].columns
    assert "V" not in corr["matrix"].columns
    assert all(pair["observations"] >= 80 for pair in corr["pairs"])
    beta = report["beta"]["by_ticker"]["VISA.NE"]
    assert beta["price_ticker"] == "V"
    assert beta["observations"] >= 80


def test_build_risk_report_looks_through_known_etf_sectors():
    holdings = [
        {
            "ticker": "VFV.TO",
            "value_cad": 50_000.0,
            "currency": "CAD",
            "sector": "",
            "country": "Canada",
            "asset_type": "etf",
        },
        {
            "ticker": "VCE.TO",
            "value_cad": 25_000.0,
            "currency": "CAD",
            "sector": "",
            "country": "Canada",
            "asset_type": "etf",
        },
        {
            "ticker": "KILO-B.TO",
            "value_cad": 15_000.0,
            "currency": "CAD",
            "sector": "",
            "country": "Canada",
            "asset_type": "etf",
        },
    ]
    report = risk_report.build_risk_report(
        holdings,
        cash_cad=10_000.0,
        net_worth_cad=100_000.0,
        price_series={},
        today=date(2026, 3, 2),
    )

    sectors = {row["group"]: row for row in report["exposures"]["sector"]}
    assert "Unknown" not in sectors
    assert sectors["Technology"]["value_cad"] == pytest.approx(18_500.0)
    assert sectors["Financial Services"]["value_cad"] == pytest.approx(14_500.0)
    assert sectors["Gold"]["value_cad"] == pytest.approx(15_000.0)
    assert not any("ETF look-through unavailable" in w for w in report["warnings"])
    assert not any("no sector metadata" in w for w in report["warnings"])
    assert not any(item["key"] == "max_sector_pct" for item in report["breaches"])

    # Sector shock follows the look-through weights, not the full ETF weight.
    shock = next(
        row
        for row in report["stress_tests"]
        if row["key"].startswith("sector_minus_20:")
    )
    assert shock["key"] == "sector_minus_20:Technology"
    assert shock["pnl_cad"] == pytest.approx(-3_700.0)
    assert risk_report._etf_sector_profile("KILO.B.TO") == {"Gold": 1.0}


def test_resolve_stat_aliases_is_deterministic_offline():
    aliases = risk_report.resolve_stat_aliases(
        ["nvda.ne", "VISA.NE", "GOOG.NE", "RY.TO", "AAA"]
    )
    assert aliases == {
        "NVDA.NE": "NVDA",
        "VISA.NE": "V",
        "GOOG.NE": "GOOG",
        "RY.TO": "RY.TO",
        "AAA": "AAA",
    }


def test_build_risk_report_degrades_when_history_is_missing():
    holdings = [
        {
            "ticker": "ZZZ",
            "value_cad": 99_000.0,
            "currency": "USD",
            "asset_type": "etf",
        }
    ]
    report = risk_report.build_risk_report(
        holdings,
        cash_cad=1_000.0,
        net_worth_cad=100_000.0,
        price_series={},
        today=date(2026, 3, 2),
    )
    assert report["correlation"]["available"] is False
    assert "Correlation unavailable" in " ".join(report["warnings"])
    assert report["risk"]["available"] is False
    assert report["risk"]["var_95_pct"] is None
    assert report["beta"]["available"] is False
    assert report["beta"]["portfolio"] == pytest.approx(0.99)
    assert any("ETF look-through unavailable" in w for w in report["warnings"])
    assert any("Beta assumed 1.0 for ZZZ" in w for w in report["warnings"])
    # min cash breach remains visible even without price history.
    assert any(item["key"] == "min_cash_pct" for item in report["breaches"])


def test_check_limits_honors_custom_thresholds_and_severity_order():
    report = {
        "net_worth_cad": 100_000.0,
        "concentration": {
            "top1_pct": 12.0,
            "top5_pct": 55.0,
            "cash_weight_pct": 2.0,
            "largest_ticker": "AAA",
        },
        "exposures": {
            "sector": [{"group": "Technology", "pct": 30.0}],
            "currency": [{"group": "USD", "pct": 95.0}],
        },
        "correlation": {
            "clusters": [
                {"tickers": ["AAA", "BBB"], "combined_weight_pct": 40.0,
                 "avg_correlation": 0.85}
            ]
        },
        "beta": {"available": True, "portfolio": 1.8},
        "risk": {"available": True, "var_95_pct": -6.0},
        "drawdown": {"max_drawdown_pct": 30.0},
        "limits": {},
    }
    breaches = risk_report.check_limits(report)
    keys = [item["key"] for item in breaches]
    assert "max_position_pct" in keys
    assert "min_cash_pct" in keys
    assert "max_currency_pct" in keys
    assert "max_cluster_pct" in keys
    assert "max_beta" in keys
    assert "var_95_limit_pct" in keys
    assert "max_drawdown_pct" in keys
    assert "max_top5_pct" not in keys  # 55 < default 60
    severities = [item["severity"] for item in breaches]
    # Critical breaches are listed before warnings.
    assert severities == sorted(severities, key=lambda s: 0 if s == "critical" else 1)

    custom = risk_report.check_limits(
        report,
        {"max_position_pct": 15.0, "max_cluster_pct": 45.0, "max_beta": 2.0,
         "max_drawdown_pct": 40.0, "var_95_limit_pct": 10.0, "min_cash_pct": 1.0},
    )
    custom_keys = {item["key"] for item in custom}
    assert "max_position_pct" not in custom_keys
    assert "max_cluster_pct" not in custom_keys
    assert "max_beta" not in custom_keys
    assert "max_drawdown_pct" not in custom_keys
    assert "var_95_limit_pct" not in custom_keys
    assert "min_cash_pct" not in custom_keys
    # Currency 95% still breaches the default 90% cap.
    assert "max_currency_pct" in custom_keys
    assert risk_report.check_limits({"net_worth_cad": 0.0}) == []


def test_default_risk_settings_include_portfolio_limits():
    expected = {
        "max_top5_pct": 60.0,
        "max_currency_pct": 90.0,
        "max_cluster_pct": 35.0,
        "max_beta": 1.5,
        "max_drawdown_pct": 25.0,
        "var_95_limit_pct": 5.0,
        "cluster_correlation": 0.70,
    }
    for key, value in expected.items():
        assert DEFAULT_RISK_SETTINGS[key] == value


def test_convert_points_usd_to_cad_uses_latest_fx_on_or_before_date():
    points = [
        (date(2025, 1, 2), 100.0),
        (date(2025, 1, 3), 110.0),
    ]
    fx_points = [
        (date(2025, 1, 1), 1.30),
        (date(2025, 1, 3), 1.40),
    ]
    converted = risk_report._convert_points_usd_to_cad(points, fx_points, 1.35)
    assert converted[0][1] == pytest.approx(130.0)
    assert converted[1][1] == pytest.approx(154.0)
    # Fallback rate is used before the first FX point.
    early = risk_report._convert_points_usd_to_cad(
        [(date(2024, 12, 31), 100.0)], fx_points, 1.35
    )
    assert early[0][1] == pytest.approx(135.0)
