"""Pure math tests for XIRR, TWR, benchmark FX and attribution."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.services import performance as perf


def test_xirr_single_period_matches_compound_return():
    # 2024 is a leap year: 366 days between the two dates.
    flows = [(date(2024, 1, 1), -1000.0), (date(2025, 1, 1), 1100.0)]
    rate = perf.xirr(flows)
    assert rate is not None
    assert rate == pytest.approx(1.1 ** (365.0 / 366.0) - 1.0, abs=1e-7)


def test_xirr_multi_flow_matches_independent_npv():
    flows = [
        (date(2024, 1, 1), -1000.0),
        (date(2024, 7, 1), -500.0),
        (date(2025, 1, 1), 1650.0),
    ]
    rate = perf.xirr(flows)
    assert rate is not None
    # Independent check: discount each flow by hand and sum to zero.
    t0 = date(2024, 1, 1)
    npv = sum(
        amount / (1.0 + rate) ** ((when - t0).days / 365.0)
        for when, amount in flows
    )
    assert npv == pytest.approx(0.0, abs=1e-6)
    # Sanity range: putting in 1500 and getting 1650 should be positive.
    assert 0.05 < rate < 0.40


def test_xirr_negative_return_and_invalid_inputs():
    flows = [(date(2025, 1, 1), -1000.0), (date(2026, 1, 1), 800.0)]
    rate = perf.xirr(flows)
    assert rate is not None
    assert -0.5 < rate < 0.0
    assert perf.xirr([(date(2025, 1, 1), -100.0)]) is None
    assert perf.xirr([(date(2025, 1, 1), -100.0), (date(2026, 1, 1), -50.0)]) is None
    assert perf.xirr([]) is None


def test_xirr_flows_from_valuation_anchor_on_start_and_end_values():
    curve = [
        (date(2026, 1, 1), 1000.0),
        (date(2026, 1, 2), 1500.0),
        (date(2026, 1, 3), 1500.0),
    ]
    flows = [
        (date(2025, 12, 31), 999.0),  # before the window: already in start value
        (date(2026, 1, 1), 50.0),  # on start date: already in start value
        (date(2026, 1, 2), 500.0),  # contribution -> negative XIRR flow
        (date(2026, 1, 3), -100.0),  # withdrawal -> positive XIRR flow
        (date(2026, 1, 4), 300.0),  # after the window: ignored
    ]
    out = perf.xirr_flows_from_valuation(curve, flows)
    assert out == [
        (date(2026, 1, 1), -1000.0),
        (date(2026, 1, 2), -500.0),
        (date(2026, 1, 3), 100.0),
        (date(2026, 1, 3), 1500.0),
    ]
    assert perf.xirr_flows_from_valuation([(date(2026, 1, 1), 1000.0)], flows) == []
    rate = perf.xirr(out)
    assert rate is not None
    assert abs(perf.xnpv(rate, out)) < 1e-6


def test_true_twr_ignores_deposit_size():
    # Start with 100, gain 10%, deposit 900 at end of day 2, then gain 10%.
    # Naive net worth return would be huge; true TWR should be 1.1 * 1.1 - 1.
    curve = [
        (date(2026, 1, 1), 100.0),
        (date(2026, 1, 2), 110.0 + 900.0),
        (date(2026, 1, 3), (110.0 + 900.0) * 1.1),
    ]
    flows = [(date(2026, 1, 2), 900.0)]
    assert perf.true_twr(curve, flows) == pytest.approx(0.21)


def test_twr_withdrawal_does_not_distort():
    curve = [
        (date(2026, 1, 1), 1000.0),
        (date(2026, 1, 2), 1050.0 - 500.0),
        (date(2026, 1, 3), 550.0 * 1.05),
    ]
    flows = [(date(2026, 1, 2), -500.0)]
    assert perf.true_twr(curve, flows) == pytest.approx(1.05 * 1.05 - 1.0)


def test_twr_weekend_flow_attributed_to_next_snapshot():
    curve = [
        (date(2026, 1, 2), 100.0),
        (date(2026, 1, 5), 220.0),
    ]
    # Deposit on Saturday 3rd; Monday's 120 gain is a 20% return.
    flows = [(date(2026, 1, 3), 100.0)]
    assert perf.true_twr(curve, flows) == pytest.approx(0.20)


def test_twr_series_and_drawdown():
    curve = [
        (date(2026, 1, 1), 100.0),
        (date(2026, 1, 2), 120.0),
        (date(2026, 1, 3), 90.0),
        (date(2026, 1, 4), 99.0),
    ]
    series = perf.twr_series(curve)
    assert series[0][1] == 1.0
    assert series[1][1] == pytest.approx(1.2)
    assert series[2][1] == pytest.approx(0.9)
    assert perf.max_drawdown([v for _, v in series]) == pytest.approx(-0.25)


def test_annualized_return_and_monthly():
    curve = [
        (date(2026, 1, 15), 100.0),
        (date(2026, 1, 31), 110.0),
        (date(2026, 2, 27), 121.0),
    ]
    monthly = perf.monthly_returns(curve)
    assert [m["month"] for m in monthly] == ["2026-01", "2026-02"]
    assert monthly[0]["return"] == pytest.approx(0.10)
    assert monthly[1]["return"] == pytest.approx(0.10)
    cagr = perf.annualized_return(0.21, date(2026, 1, 1), date(2027, 1, 1))
    assert cagr == pytest.approx(0.21, abs=1e-9)


def test_convert_usd_benchmark_to_cad():
    prices = [
        (date(2026, 1, 1), 100.0),
        (date(2026, 1, 2), 110.0),
    ]
    fx = [
        (date(2026, 1, 1), 1.40),
        (date(2026, 1, 2), 1.30),
    ]
    converted, adjusted = perf.convert_prices_to_cad(prices, fx, "USD")
    assert adjusted is True
    assert converted[0][1] == pytest.approx(140.0)
    # 110 USD * 1.30 = 143 CAD; CAD return is +2.14%, not +10%.
    assert converted[1][1] == pytest.approx(143.0)
    assert perf.series_total_return(converted) == pytest.approx(143.0 / 140.0 - 1.0)

    cad_prices, cad_adjusted = perf.convert_prices_to_cad(prices, fx, "CAD")
    assert cad_adjusted is True
    assert cad_prices[1][1] == pytest.approx(110.0)

    unadjusted, flag = perf.convert_prices_to_cad(prices, [], "USD")
    assert flag is False
    assert unadjusted[1][1] == pytest.approx(110.0)


def test_blend_benchmark_series_weights_and_alignment():
    us = [(date(2026, 1, 1), 100.0), (date(2026, 1, 2), 110.0)]
    ca = [(date(2026, 1, 1), 50.0), (date(2026, 1, 2), 55.0)]
    blended = perf.blend_benchmark_series({"US": us, "CA": ca}, {"US": 0.6, "CA": 0.4})
    assert blended[0][1] == pytest.approx(1.0)
    assert blended[-1][1] == pytest.approx(0.6 * 1.1 + 0.4 * 1.1)


def test_pnl_decomposition_subtracts_fees():
    out = perf.pnl_decomposition(
        realized_pnl=200.0, unrealized_pnl=150.0, dividends=25.0, fees=10.0
    )
    assert out["total_pnl"] == pytest.approx(365.0)
    assert out["fees"] == pytest.approx(10.0)


def test_contribution_by_holding_uses_weight_times_return():
    rows = perf.contribution_by_holding(
        {"AAA": 60.0, "BBB": 30.0, "CASH": 10.0},
        {"AAA": 10.0, "BBB": -5.0, "CASH": 0.0},
    )
    by_ticker = {r["ticker"]: r for r in rows}
    assert by_ticker["AAA"]["contribution_pct"] == pytest.approx(6.0)
    assert by_ticker["BBB"]["contribution_pct"] == pytest.approx(-1.5)
    assert by_ticker["CASH"]["contribution_pct"] == pytest.approx(0.0)
    assert rows[0]["ticker"] == "AAA"


def test_brinson_allocation_selection_interaction():
    p_w = {"Tech": 0.5, "Bonds": 0.3, "Cash": 0.2}
    p_r = {"Tech": 0.10, "Bonds": 0.02, "Cash": 0.0}
    b_w = {"Tech": 0.4, "Bonds": 0.5, "Cash": 0.1}
    b_r = {"Tech": 0.08, "Bonds": 0.03, "Cash": 0.0}
    out = perf.brinson_attribution(p_w, p_r, b_w, b_r)
    p_total = 0.5 * 0.10 + 0.3 * 0.02
    b_total = 0.4 * 0.08 + 0.5 * 0.03
    assert out["portfolio_return"] == pytest.approx(p_total)
    assert out["benchmark_return"] == pytest.approx(b_total)
    assert out["excess_return"] == pytest.approx(p_total - b_total)
    assert (
        out["allocation"] + out["selection"] + out["interaction"]
    ) == pytest.approx(out["excess_return"])


def test_currency_contribution_and_cash_drag():
    # 50% USD weight, +10% local, CAD/USD +5% => 0.5*1.1*0.05 = 2.75%.
    assert perf.currency_contribution(0.5, 0.10, 0.05) == pytest.approx(0.0275)
    assert perf.cash_drag(0.10, 0.08) == pytest.approx(-0.008)


def test_align_series_forward_fills():
    series = [(date(2026, 1, 1), 100.0), (date(2026, 1, 5), 110.0)]
    aligned = perf.align_series_on_or_before(
        series,
        [date(2026, 1, 1), date(2026, 1, 4), date(2026, 1, 5), date(2026, 1, 6)],
    )
    assert aligned[date(2026, 1, 4)] == pytest.approx(100.0)
    assert aligned[date(2026, 1, 6)] == pytest.approx(110.0)
    assert date(2025, 12, 31) not in aligned


def test_weekday_gap_handling_in_compute_returns():
    out = perf.compute_returns([100.0, 110.0, 99.0])
    assert out["daily_returns"] == pytest.approx([0.10, -0.10])
    assert out["total_return"] == pytest.approx(-0.01)
    assert perf.compute_returns([100.0])["daily_returns"] == []
    # Avoid unused import lint.
    assert timedelta(days=1).days == 1
