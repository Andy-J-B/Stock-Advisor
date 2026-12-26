"""Tests for local performance/attribution report builders."""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

import pytest

from src import performance_report as report
from src.database import ALL_MODELS, PortfolioSnapshot, db, init_db
from src.ledger import Ledger


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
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


# ---------------------------------------------------------------------------
# Loaders and P&L reconciliation
# ---------------------------------------------------------------------------


def test_pnl_components_reconcile_with_ledger():
    ledger = Ledger()
    acc = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(acc, 10_000, "CAD", trade_date=date(2026, 1, 2))
    ledger.record_buy(
        acc,
        "AAA.TO",
        100,
        50.0,
        currency="CAD",
        trade_date=date(2026, 1, 3),
        fee=5.0,
    )
    ledger.record_sell(
        acc,
        "AAA.TO",
        40,
        60.0,
        currency="CAD",
        trade_date=date(2026, 2, 3),
        fee=4.0,
    )
    ledger.record_dividend(
        acc,
        "AAA.TO",
        60,
        1.0,
        currency="CAD",
        pay_date=date(2026, 3, 1),
    )

    def fake_prices(tickers):
        return {t: (70.0, 68.0) for t in tickers}

    with (
        patch("src.data_client.get_usd_to_cad", return_value=1.35),
        patch("src.data_client.get_current_prices_batch", side_effect=fake_prices),
    ):
        from src import portfolio

        snap = portfolio.snapshot()

    pnl = report.load_pnl_components(snap=snap)
    assert pnl["realized_pnl_cad"] == pytest.approx(394.0)
    assert pnl["gross_realized_pnl_cad"] == pytest.approx(400.0)
    # Remaining 60 shares at 70 = 4200; remaining cost basis = 60/100*5005 = 3003.
    assert pnl["unrealized_pnl_cad"] == pytest.approx(1197.0)
    assert pnl["gross_unrealized_pnl_cad"] == pytest.approx(1200.0)
    assert pnl["open_buy_fees_cad"] == pytest.approx(3.0)
    assert pnl["dividends_cad"] == pytest.approx(60.0)
    assert pnl["fees_cad"] == pytest.approx(9.0)
    # gross realized + gross unrealized + dividends - fees == net ledger P&L
    assert pnl["total_pnl_cad"] == pytest.approx(400 + 1200 + 60 - 9)
    assert pnl["net_pnl_cad"] == pytest.approx(394 + 1197 + 60)
    assert pnl["reconciles"] is True
    assert pnl["difference_cad"] == pytest.approx(0.0)


def test_pnl_components_date_filter():
    ledger = Ledger()
    acc = ledger.ensure_account("CAD", "CAD")
    ledger.record_deposit(acc, 1_000, "CAD", trade_date=date(2026, 1, 2))
    ledger.record_buy(
        acc,
        "BBB.TO",
        10,
        100.0,
        currency="CAD",
        trade_date=date(2026, 1, 3),
        fee=1.0,
    )
    ledger.record_sell(
        acc,
        "BBB.TO",
        5,
        120.0,
        currency="CAD",
        trade_date=date(2026, 2, 3),
        fee=1.0,
    )
    empty_snap = {"rows": [], "net_worth": 0.0, "cash": 0.0, "fx_usd_cad": 1.0}
    pnl = report.load_pnl_components(
        start=date(2026, 2, 1), end=date(2026, 2, 28), snap=empty_snap
    )
    # February sell: proceeds 600 - sell fee 1 = 599; allocated cost 500.5
    # (incl. 0.5 of the January buy fee) => net realized 98.5.
    assert pnl["realized_pnl_cad"] == pytest.approx(98.5)
    assert pnl["gross_realized_pnl_cad"] == pytest.approx(100.0)
    # Remaining open lot still carries 0.5 of the January buy fee.
    assert pnl["gross_unrealized_pnl_cad"] == pytest.approx(0.5)
    assert pnl["fees_cad"] == pytest.approx(2.0)
    assert pnl["total_pnl_cad"] == pytest.approx(98.5)
    assert pnl["reconciles"] is True


def test_load_external_flows_signs_currency_and_excludes_opening():
    ledger = Ledger()
    cad = ledger.ensure_account("CAD", "CAD")
    # Opening cash is a migrated ledger baseline, not an external contribution.
    ledger.record_opening(cad, 500, trade_date=date(2026, 1, 2))
    ledger.record_deposit(cad, 250, "CAD", trade_date=date(2026, 1, 3))
    ledger.record_withdrawal(cad, 100, "CAD", trade_date=date(2026, 1, 4))
    usd = ledger.ensure_account("USD", "USD")
    with patch("src.data_client.get_usd_to_cad", return_value=1.4):
        ledger.record_deposit(usd, 100, "USD", trade_date=date(2026, 1, 5))

    flows = report.load_external_flows(fx_lookup=lambda d: 1.4)
    by_type = [(f["type"], round(f["amount_cad"], 2)) for f in flows]
    assert ("opening", 500.0) not in by_type
    assert ("deposit", 250.0) in by_type
    assert ("withdrawal", -100.0) in by_type
    assert ("deposit", 140.0) in by_type
    # Callers that supply already-loaded flows also drop opening baselines.
    normalized = report._normalize_flows(
        [
            {"date": date(2026, 1, 2), "amount_cad": 500.0, "type": "opening"},
            {"date": date(2026, 1, 3), "amount_cad": 250.0, "type": "deposit"},
        ]
    )
    assert [row["type"] for row in normalized] == ["deposit"]


def _seed_snapshot(when: str, net_worth: float, cash: float = 0.0) -> None:
    PortfolioSnapshot.create(
        snapshot_date=when,
        account=None,
        net_worth_cents=round(net_worth * 100),
        invested_cents=round((net_worth - cash) * 100),
        cash_cents=round(cash * 100),
        cost_basis_cents=round((net_worth - cash) * 100),
        fx_rate_e8=140_000_000,
    )


def test_performance_report_deposit_does_not_inflate_twr_and_fx_adjusts_benchmark():
    ledger = Ledger()
    acc = ledger.ensure_account("CAD", "CAD")
    ledger.record_opening(acc, 1_000, trade_date=date(2026, 1, 2))
    ledger.record_deposit(acc, 1_000, "CAD", trade_date=date(2026, 1, 4))
    _seed_snapshot("2026-01-02", 1000.0)
    _seed_snapshot("2026-01-03", 1100.0)
    _seed_snapshot("2026-01-04", 2100.0)
    _seed_snapshot("2026-01-05", 2310.0)

    def price_loader(ticker, start, end):
        assert ticker == "SPY"
        return [
            (date(2026, 1, 2), 100.0),
            (date(2026, 1, 3), 101.0),
            (date(2026, 1, 4), 102.0),
            (date(2026, 1, 5), 110.0),
        ]

    def fx_loader(start, end):
        return [(date(2026, 1, 2), 1.4), (date(2026, 1, 5), 1.5)]

    comp = {
        "realized_pnl_cad": 0.0,
        "unrealized_pnl_cad": 0.0,
        "dividends_cad": 0.0,
        "fees_cad": 0.0,
        "total_pnl_cad": 0.0,
    }
    snap = {"rows": [], "net_worth": 2310.0, "cash": 0.0, "fx_usd_cad": 1.5}
    result = report.build_performance_report(
        benchmark="SPY",
        components=comp,
        snap=snap,
        price_loader=price_loader,
        fx_loader=fx_loader,
        exposure_weights={"USD": 1.0, "CAD": 0.0},
        today=date(2026, 1, 6),
    )

    assert result["twr"] == pytest.approx(0.21)
    assert result["max_drawdown"] == pytest.approx(0.0)
    # SPY USD +10% and USD/CAD +7.14% => CAD return 110*1.5/(100*1.4)-1.
    expected_bench = 110.0 * 1.5 / (100.0 * 1.4) - 1.0
    assert result["benchmark"]["total_return"] == pytest.approx(expected_bench)
    assert result["benchmark"]["currency_adjusted"] is True
    assert result["benchmark"]["excess_return"] == pytest.approx(0.21 - expected_bench)
    assert result["xirr"] is not None
    # XIRR line includes both contributions and the terminal value.
    assert result["xirr_cash_flows"][0]["date"] == "2026-01-02"
    assert any(cf["amount_cad"] > 0 for cf in result["xirr_cash_flows"])
    # Deposit is present as an external flow but did not inflate TWR.
    assert any(cf["type"] == "deposit" for cf in result["cash_flows"])
    assert result["equity_curve"][0]["date"] == "2026-01-02"
    assert result["equity_curve"][-1]["benchmark_return_pct"] == pytest.approx(
        expected_bench * 100
    )
    assert [row["month"] for row in result["monthly_returns"]] == ["2026-01"]


def test_migration_opening_baseline_does_not_distort_twr_or_xirr():
    ledger = Ledger()
    cad = ledger.ensure_account("CAD", "CAD")
    usd = ledger.ensure_account("USD", "USD")
    # Legacy migration seeds opening cash on a date well after snapshot history
    # began.  It must not be treated as a new external contribution.
    ledger.record_opening(cad, 23_835.44, trade_date=date(2026, 11, 26))
    ledger.record_opening(usd, 85.62, trade_date=date(2026, 11, 26))

    _seed_snapshot("2026-11-24", 64_275.13)
    _seed_snapshot("2026-11-26", 64_351.56)
    _seed_snapshot("2026-11-27", 65_000.00)
    _seed_snapshot("2026-12-24", 65_835.88)

    def price_loader(ticker, start, end):
        assert ticker == "XIU.TO"
        return [
            (date(2026, 11, 24), 53.0),
            (date(2026, 12, 24), 54.0),
        ]

    result = report.build_performance_report(
        since=date(2026, 11, 24),
        until=date(2026, 12, 24),
        benchmark="XIU.TO",
        components={
            "realized_pnl_cad": 0.0,
            "unrealized_pnl_cad": 0.0,
            "dividends_cad": 0.0,
            "fees_cad": 0.0,
            "total_pnl_cad": 0.0,
        },
        snap={"rows": [], "net_worth": 65_835.88, "cash": 0.0, "fx_usd_cad": 1.4},
        exposure_weights={"CAD": 1.0},
        price_loader=price_loader,
        fx_loader=lambda s, e: [],
        today=date(2026, 12, 24),
    )

    assert result["cash_flows"] == []
    expected_twr = 65_835.88 / 64_275.13 - 1.0
    assert result["twr"] == pytest.approx(expected_twr)
    assert result["max_drawdown"] == 0.0
    nov26 = next(row for row in result["equity_curve"] if row["date"] == "2026-11-26")
    assert nov26["twr_return_pct"] == pytest.approx((64_351.56 / 64_275.13 - 1.0) * 100)
    assert result["xirr"] == pytest.approx(
        (65_835.88 / 64_275.13) ** (365.0 / 30.0) - 1.0
    )


def test_performance_report_since_uses_initial_value_as_xirr_outflow():
    curve = [
        (date(2026, 1, 2), 1000.0),
        (date(2026, 1, 3), 1050.0),
        (date(2026, 1, 4), 1100.0),
    ]
    flows = [{"date": date(2026, 1, 3), "amount_cad": 50.0}]
    result = report.build_performance_report(
        since=date(2026, 1, 2),
        equity_curve=curve,
        external_flows=flows,
        components={},
        snap={"rows": [], "net_worth": 1100.0, "cash": 0.0, "fx_usd_cad": 1.0},
        exposure_weights={"CAD": 1.0},
        price_loader=lambda t, s, e: [(date(2026, 1, 2), 100.0), (date(2026, 1, 4), 105.0)],
        fx_loader=lambda s, e: [],
        today=date(2026, 1, 5),
    )
    # Day 2: (1050-50)/1000 - 1 = 0%; day 3: 1100/1050 - 1 = 4.7619%.
    assert result["twr"] == pytest.approx(1100.0 / 1050.0 - 1.0)
    first_flow = result["xirr_cash_flows"][0]
    assert first_flow["date"] == "2026-01-02"
    assert first_flow["amount_cad"] == pytest.approx(-1000.0)
    # Benchmark default for CAD-only exposure is the Canadian benchmark.
    assert result["benchmark"]["label"] == report.default_ca_benchmark()
    assert result["benchmark"]["total_return"] == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------


def test_attribution_contributions_sectors_fx_and_cash_drag():
    snap = {
        "rows": [
            {"ticker": "AAA", "currency": "USD", "value_cad": 6000.0},
            {"ticker": "BBB.TO", "currency": "CAD", "value_cad": 3000.0},
        ],
        "net_worth": 10_000.0,
        "cash": 1_000.0,
        "fx_usd_cad": 1.47,
    }

    def price_loader(ticker, start, end):
        if ticker == "AAA":
            return [(date(2025, 12, 20), 100.0), (date(2026, 1, 5), 110.0)]
        if ticker == "BBB.TO":
            return [(date(2025, 12, 20), 50.25), (date(2026, 1, 5), 52.5)]
        if ticker == "SPY":
            return [(date(2025, 12, 20), 100.0), (date(2026, 1, 5), 105.0)]
        return []

    def fx_loader(start, end):
        return [(date(2025, 12, 20), 1.4), (date(2026, 1, 5), 1.47)]

    snap_curve = [
        {"date": "2026-01-02", "net_worth": 10_000.0, "cash": 1_000.0},
        {"date": "2026-01-05", "net_worth": 11_080.0, "cash": 1_000.0},
    ]
    result = report.build_attribution_report(
        since=date(2026, 1, 2),
        until=date(2026, 1, 5),
        benchmark="SPY",
        snap=snap,
        snapshot_curve=snap_curve,
        external_flows=[],
        price_loader=price_loader,
        fx_loader=fx_loader,
        sector_map={"AAA": "Technology", "BBB.TO": "Financials"},
    )

    holdings = {row["ticker"]: row for row in result["holdings"]}
    # AAA: 110 USD * 1.47 = 161.7 CAD vs 100*1.40=140 => +15.5%.
    assert holdings["AAA"]["return_pct"] == pytest.approx(15.5)
    assert holdings["AAA"]["weight_pct"] == pytest.approx(60.0)
    assert holdings["AAA"]["contribution_pct"] == pytest.approx(9.3)
    # BBB.TO: 52.5 / 50.25 = +4.4776%.
    assert holdings["BBB.TO"]["return_pct"] == pytest.approx((52.5 / 50.25 - 1) * 100)
    assert holdings["BBB.TO"]["contribution_pct"] == pytest.approx(
        0.3 * (52.5 / 50.25 - 1) * 100
    )

    sectors = {row["sector"]: row for row in result["sectors"]["contributions"]}
    assert sectors["Technology"]["weight_pct"] == pytest.approx(60.0)
    assert sectors["Technology"]["contribution_pct"] == pytest.approx(9.3)
    assert sectors["Financials"]["weight_pct"] == pytest.approx(30.0)
    assert sectors["Cash"]["weight_pct"] == pytest.approx(10.0)
    assert result["sectors"]["allocation"] == pytest.approx(0.0)
    assert result["sectors"]["selection"] is not None

    # USD weight 60%, local +10%, CAD/USD +5% => 0.6*1.1*0.05 = 3.3 pct points.
    assert result["currency"]["usd_exposure_pct"] == pytest.approx(60.0)
    assert result["currency"]["fx_return_pct"] == pytest.approx(5.0)
    assert result["currency"]["contribution_pct"] == pytest.approx(3.3)

    # SPY in CAD: 105*1.47 / (100*1.4) - 1 = 10.25%.
    expected_bench_pct = (105 * 1.47 / (100 * 1.4) - 1) * 100
    assert result["benchmark_return_pct"] == pytest.approx(expected_bench_pct)
    assert result["benchmark"]["currency_adjusted"] is True
    # Snapshot curve gives a real TWR of 10.8%.
    assert result["return_basis"] == "twr"
    assert result["total_return_pct"] == pytest.approx(10.8)
    # Alert: never divide by zero in benchmark sector note.
    assert "allocation" in result["sectors"]["note"].lower()
    # Average cash weight = mean(10%, 1000/11080=9.025%).
    avg_cash = (0.10 + 1000 / 11080) / 2
    assert result["cash"]["cash_weight_pct"] == pytest.approx(avg_cash * 100)
    assert result["cash"]["drag_pct"] == pytest.approx(
        avg_cash * -expected_bench_pct / 100 * 100
    )


def test_attribution_with_explicit_benchmark_sector_mix():
    snap = {
        "rows": [{"ticker": "AAA", "currency": "CAD", "value_cad": 100.0}],
        "net_worth": 100.0,
        "cash": 0.0,
        "fx_usd_cad": 1.0,
    }
    result = report.build_attribution_report(
        since=date(2026, 1, 2),
        until=date(2026, 1, 5),
        snap=snap,
        equity_curve=[(date(2026, 1, 2), 100.0), (date(2026, 1, 5), 110.0)],
        external_flows=[],
        price_loader=lambda t, s, e: (
            [(date(2026, 1, 2), 100.0), (date(2026, 1, 5), 110.0)]
            if t == "AAA"
            else []
        ),
        fx_loader=lambda s, e: [],
        sector_map={"AAA": "Tech"},
        benchmark_sector_weights={"Tech": 0.8, "Cash": 0.2},
        benchmark_sector_returns={"Tech": 0.05, "Cash": 0.0},
    )
    assert result["sectors"]["allocation"] is not None
    assert result["sectors"]["selection"] is not None
    assert "Brinson" in result["sectors"]["note"]
    # Benchmark sector data available: no default-benchmark warning needed.
    assert result["benchmark_return_pct"] is None or isinstance(
        result["benchmark_return_pct"], float
    )


def test_parse_period_and_choose_benchmarks(monkeypatch):
    monkeypatch.delenv("STOCK_ADVISOR_US_BENCHMARK", raising=False)
    monkeypatch.delenv("STOCK_ADVISOR_CA_BENCHMARK", raising=False)
    assert report.default_us_benchmark() == "VFV.TO"
    assert report.default_ca_benchmark() == "XIU.TO"
    monkeypatch.setenv("STOCK_ADVISOR_US_BENCHMARK", "spy")
    assert report.default_us_benchmark() == "SPY"
    monkeypatch.delenv("STOCK_ADVISOR_US_BENCHMARK", raising=False)
    today = date(2026, 6, 15)
    assert report.parse_period("30d", today) == date(2026, 5, 16)
    assert report.parse_period("6m", today) == date(2025, 12, 17)
    assert report.parse_period("ytd", today) == date(2026, 1, 1)
    assert report.parse_period("max", today) is None
    with pytest.raises(ValueError):
        report.parse_period("3q", today)

    explicit = report.choose_benchmarks("vfv.to", {"USD": 0.8, "CAD": 0.2})
    assert explicit["weights"] == {"VFV.TO": 1.0}
    blended = report.choose_benchmarks(None, {"USD": 0.75, "CAD": 0.25})
    assert blended["blended"] is True
    assert blended["weights"] == {
        report.default_us_benchmark(): 0.75,
        report.default_ca_benchmark(): 0.25,
    }
    us_only = report.choose_benchmarks(None, {"USD": 1.0})
    assert us_only["weights"] == {report.default_us_benchmark(): 1.0}
    ca_only = report.choose_benchmarks(None, {"CAD": 1.0})
    assert ca_only["weights"] == {report.default_ca_benchmark(): 1.0}


def test_default_fx_loader_falls_back_to_constant_rate(monkeypatch):
    monkeypatch.setattr(report, "_safe_fx", lambda: 1.42)
    from src import data_client

    monkeypatch.setattr(data_client, "get_price_history", lambda *a, **k: None)
    points = report.default_fx_loader(date(2026, 1, 1), date(2026, 1, 5))
    assert points == [(date(2026, 1, 1), 1.42), (date(2026, 1, 5), 1.42)]
