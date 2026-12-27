"""Tests for the event-driven backtesting engine (P1.1)."""

from __future__ import annotations

import json
from datetime import date, timedelta

import pytest

from src import backtest
from src.backtest import (
    BacktestConfig,
    BacktestSignal,
    Bar,
    load_backtest_data,
    load_top_buys_signals,
    load_trade_plan_signals,
    run_backtest,
    walk_forward_backtest,
)

ZERO_COSTS = dict(
    commission_bps=0.0,
    commission_per_trade=0.0,
    slippage_bps=0.0,
    fx_spread_bps=0.0,
)


def _series(start: date, closes: list[float]) -> list[Bar]:
    return [
        Bar(date=start + timedelta(days=i), close=float(close))
        for i, close in enumerate(closes)
    ]


def _config(**overrides) -> BacktestConfig:
    values = dict(
        initial_capital=1_000.0,
        top_n=1,
        rebalance="daily",
        **ZERO_COSTS,
    )
    values.update(overrides)
    return BacktestConfig(**values)


# ---------------------------------------------------------------------------
# No-lookahead and selection
# ---------------------------------------------------------------------------


def test_signal_executes_at_next_trading_day_close_not_signal_day():
    day0 = date(2026, 1, 2)
    prices = {"AAA.TO": _series(day0, [100.0, 110.0, 121.0])}
    bench = _series(day0, [100.0, 105.0, 110.0])
    signals = [BacktestSignal(run_date=day0, ticker="AAA.TO", score=50.0)]

    report = run_backtest(
        signals,
        prices,
        bench,
        day0,
        day0 + timedelta(days=2),
        _config(),
        strategy="conviction",
        benchmark_symbol="XIU.TO",
    )

    curve = report["equity_curve"]
    assert curve[0]["equity"] == pytest.approx(1_000.0)
    assert report["trades"][0]["date"] == (day0 + timedelta(days=1)).isoformat()
    assert report["trades"][0]["price"] == pytest.approx(110.0)
    assert curve[-1]["equity"] == pytest.approx(1_100.0)
    metrics = report["metrics"]
    assert metrics["total_return_pct"] == pytest.approx(10.0)
    assert metrics["benchmark_return_pct"] == pytest.approx(10.0)
    assert metrics["excess_return_pct"] == pytest.approx(0.0)


def test_signal_stamped_on_execution_day_is_not_used_same_day():
    day0 = date(2026, 1, 2)
    prices = {"AAA.TO": _series(day0, [100.0, 110.0, 121.0])}
    signals = [BacktestSignal(run_date=day0 + timedelta(days=1), ticker="AAA.TO", score=50.0)]

    report = run_backtest(
        signals,
        prices,
        _series(day0, [100.0, 105.0, 110.0]),
        day0,
        day0 + timedelta(days=2),
        _config(),
    )

    # The signal dated day1 cannot execute at day1's close; it waits for day2.
    assert len(report["trades"]) == 1
    assert report["trades"][0]["date"] == (day0 + timedelta(days=2)).isoformat()
    assert report["trades"][0]["price"] == pytest.approx(121.0)
    assert report["metrics"]["final_value"] == pytest.approx(1_000.0)


def test_top_n_equal_weight_and_min_score_filter():
    day0 = date(2026, 1, 2)
    prices = {
        "A.TO": _series(day0, [100.0, 100.0, 110.0]),
        "B.TO": _series(day0, [100.0, 100.0, 100.0]),
        "C.TO": _series(day0, [100.0, 100.0, 90.0]),
        "D.TO": _series(day0, [100.0, 100.0, 200.0]),
    }
    signals = [
        BacktestSignal(day0, "A.TO", 30.0),
        BacktestSignal(day0, "B.TO", 20.0),
        BacktestSignal(day0, "C.TO", 10.0),
        BacktestSignal(day0, "D.TO", -5.0),
    ]
    report = run_backtest(
        signals,
        prices,
        _series(day0, [100.0, 100.0, 100.0]),
        day0,
        day0 + timedelta(days=2),
        _config(top_n=2, min_score=0.0),
    )

    first_day = (day0 + timedelta(days=1)).isoformat()
    bought = sorted(
        t["ticker"]
        for t in report["trades"]
        if t["side"] == "buy" and t["date"] == first_day
    )
    assert bought == ["A.TO", "B.TO"]
    # Half in A (+10%) and half in B (flat): +5% portfolio return.
    assert report["metrics"]["total_return_pct"] == pytest.approx(5.0)
    assert report["equity_curve"][-1]["equity"] == pytest.approx(1_050.0)
    # Both initial buys are on day1, and the target notional is 50/50.
    buys = {
        t["ticker"]: t
        for t in report["trades"]
        if t["side"] == "buy" and t["date"] == first_day
    }
    assert buys["A.TO"]["notional"] == pytest.approx(500.0)
    assert buys["B.TO"]["notional"] == pytest.approx(500.0)


def test_min_score_filters_all_candidates_to_cash():
    day0 = date(2026, 1, 2)
    prices = {"A.TO": _series(day0, [100.0, 100.0, 110.0])}
    signals = [BacktestSignal(day0, "A.TO", 5.0)]
    report = run_backtest(
        signals,
        prices,
        _series(day0, [100.0, 100.0, 100.0]),
        day0,
        day0 + timedelta(days=2),
        _config(min_score=10.0),
    )
    assert report["trades"] == []
    assert report["metrics"]["final_value"] == pytest.approx(1_000.0)
    assert report["metrics"]["exposure_pct"] == pytest.approx(0.0)


def test_missing_prices_for_signal_ticker_warns_and_stays_cash():
    day0 = date(2026, 1, 2)
    report = run_backtest(
        [BacktestSignal(day0, "MISSING.TO", 50.0)],
        {"AAA.TO": _series(day0, [100.0, 101.0])},
        _series(day0, [100.0, 100.0]),
        day0,
        day0 + timedelta(days=1),
        _config(),
    )
    assert report["trades"] == []
    assert any("No price history for signal ticker" in w for w in report["warnings"])


# ---------------------------------------------------------------------------
# Costs and accounting
# ---------------------------------------------------------------------------


def test_costs_commission_slippage_and_fx_spread_applied():
    day0 = date(2026, 1, 2)
    signals = [BacktestSignal(day0, "AAA", 50.0)]  # US listing -> FX spread applies
    prices = {"AAA": _series(day0, [100.0, 100.0, 100.0])}
    config = _config(
        commission_bps=100.0,  # 1%
        commission_per_trade=1.0,
        slippage_bps=50.0,  # 0.5%
        fx_spread_bps=100.0,  # 1%
    )
    report = run_backtest(
        signals,
        prices,
        _series(day0, [100.0, 100.0, 100.0]),
        day0,
        day0 + timedelta(days=2),
        config,
    )
    trade = report["trades"][0]
    expected_fill = 100.0 * (1.005 + 0.01)
    assert trade["fill_price"] == pytest.approx(expected_fill)
    assert trade["fees"] == pytest.approx(trade["notional"] * 0.01 + 1.0)
    # Cash cannot go negative and the flat fee is paid.
    assert report["equity_curve"][1]["cash"] >= -1e-9
    assert report["metrics"]["fees_paid"] > 1.0
    assert report["metrics"]["execution_cost"] > 0.0
    assert report["metrics"]["final_value"] < 1_000.0

    # CAD listing pays slippage + commission but no FX spread.
    cad_report = run_backtest(
        [BacktestSignal(day0, "AAA.TO", 50.0)],
        {"AAA.TO": _series(day0, [100.0, 100.0, 100.0])},
        _series(day0, [100.0, 100.0, 100.0]),
        day0,
        day0 + timedelta(days=2),
        config,
    )
    assert cad_report["trades"][0]["fill_price"] == pytest.approx(100.5)


def test_round_trip_realized_pnl_and_hit_rate():
    day0 = date(2026, 1, 2)
    day1 = day0 + timedelta(days=1)
    prices = {"AAA.TO": _series(day0, [100.0, 100.0, 100.0])}
    signals = [
        BacktestSignal(day0, "AAA.TO", 50.0),
        BacktestSignal(day1, "AAA.TO", -50.0),
    ]
    config = _config(commission_bps=10.0, commission_per_trade=1.0, slippage_bps=5.0)
    report = run_backtest(
        signals,
        prices,
        _series(day0, [100.0, 100.0, 100.0]),
        day0,
        day0 + timedelta(days=2),
        config,
    )
    sells = [t for t in report["trades"] if t["side"] == "sell"]
    assert len(sells) == 1
    assert sells[0]["realized_pnl"] < 0
    assert report["metrics"]["closed_trades"] == 1
    assert report["metrics"]["hit_rate_pct"] == pytest.approx(0.0)
    assert report["metrics"]["final_value"] < 1_000.0


def test_cash_interest_accrues_when_configured():
    day0 = date(2026, 1, 2)
    prices = {"AAA.TO": _series(day0, [100.0, 100.0, 100.0])}
    report = run_backtest(
        [],
        prices,
        _series(day0, [100.0, 100.0, 100.0]),
        day0,
        day0 + timedelta(days=2),
        _config(cash_annual_rate=0.05),
    )
    assert report["metrics"]["final_value"] > 1_000.0
    assert report["metrics"]["cash_return_pct"] > 0.0


# ---------------------------------------------------------------------------
# Rebalance cadence, warnings, reproducibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cadence", "expected_rebalances"),
    [("daily", 6), ("weekly", 3), ("monthly", 1)],
)
def test_rebalance_cadence(cadence, expected_rebalances):
    day0 = date(2026, 1, 5)  # Monday
    offsets = [0, 1, 2, 7, 8, 14]
    dates = [day0 + timedelta(days=offset) for offset in offsets]
    prices = {
        "AAA.TO": [Bar(date=d, close=100.0) for d in dates],
    }
    report = run_backtest(
        [],
        prices,
        [Bar(date=d, close=100.0) for d in dates],
        dates[0],
        dates[-1],
        _config(rebalance=cadence),
    )
    assert report["metrics"]["rebalances"] == expected_rebalances


def test_small_sample_warning_and_reproducibility():
    day0 = date(2026, 1, 2)
    prices = {"AAA.TO": _series(day0, [100.0, 101.0, 102.0, 103.0, 104.0])}
    bench = _series(day0, [100.0, 100.0, 100.0, 100.0, 100.0])
    signals = [BacktestSignal(day0, "AAA.TO", 50.0)]
    config = _config(rebalance="weekly")
    first = run_backtest(signals, prices, bench, day0, day0 + timedelta(days=4), config)
    second = run_backtest(signals, prices, bench, day0, day0 + timedelta(days=4), config)
    assert any("Sample too small" in w for w in first["warnings"])
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_metrics_include_risk_and_benchmark_fields():
    day0 = date(2026, 1, 2)
    closes = [100.0]
    for i in range(1, 70):
        closes.append(closes[-1] * (1.0 + (0.004 if i % 3 else -0.002)))
    bench_closes = [100.0 + min(i * 0.1, 4.0) for i in range(70)]
    prices = {"AAA.TO": _series(day0, closes)}
    bench = _series(day0, bench_closes)
    report = run_backtest(
        [BacktestSignal(day0 - timedelta(days=1), "AAA.TO", 50.0)],
        prices,
        bench,
        day0,
        day0 + timedelta(days=69),
        _config(rebalance="monthly"),
        benchmark_symbol="BENCH",
    )
    metrics = report["metrics"]
    for key in (
        "cagr_pct",
        "volatility_pct",
        "sharpe",
        "sortino",
        "max_drawdown_pct",
        "calmar",
        "exposure_pct",
        "alpha_pct",
        "beta",
        "benchmark_return_pct",
        "excess_return_pct",
        "turnover",
    ):
        assert key in metrics
    assert metrics["sharpe"] is not None
    assert metrics["max_drawdown_pct"] is not None
    assert metrics["exposure_pct"] == pytest.approx(100.0, abs=0.01)
    assert any("Long-only equal-weight" in a for a in report["assumptions"])


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------


def test_walk_forward_selects_training_winner_and_reports_oos():
    day0 = date(2026, 1, 1)
    dates = [day0 + timedelta(days=i) for i in range(40)]
    prices = {
        "A.TO": [Bar(date=d, close=100.0 * (1.01**i)) for i, d in enumerate(dates)],
        "B.TO": [Bar(date=d, close=100.0 * (0.99**i)) for i, d in enumerate(dates)],
    }
    bench = [Bar(date=d, close=100.0) for d in dates]
    signals = [
        BacktestSignal(day0 - timedelta(days=1), "A.TO", 20.0),
        BacktestSignal(day0 - timedelta(days=1), "B.TO", 10.0),
    ]
    report = walk_forward_backtest(
        signals,
        prices,
        bench,
        day0,
        dates[-1],
        _config(top_n=10),
        strategy="conviction",
        benchmark_symbol="BENCH",
        top_grid=(1, 2),
        train_days=20,
        test_days=10,
    )
    assert report["walk_forward"] is True
    assert len(report["folds"]) == 2
    assert all(fold["selected_top_n"] == 1 for fold in report["folds"])
    assert len(report["equity_curve"]) == 20
    assert report["metrics"]["trading_days"] == 20
    assert report["metrics"]["final_value"] > 1_000.0
    assert "1" in report["folds"][0]["train_metrics_by_top"]


def test_walk_forward_warns_when_sample_too_small():
    day0 = date(2026, 1, 2)
    prices = {"AAA.TO": _series(day0, [100.0 + i for i in range(10)])}
    report = walk_forward_backtest(
        [],
        prices,
        _series(day0, [100.0] * 10),
        day0,
        day0 + timedelta(days=9),
        _config(),
        top_grid=(1, 2),
        train_days=20,
        test_days=5,
    )
    assert report["folds"] == []
    assert report["equity_curve"] == []
    assert any("Sample too small for walk-forward" in w for w in report["warnings"])


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def test_load_backtest_data_converts_usd_to_cad_with_fx():
    day0 = date(2026, 1, 5)

    def signal_loader(strategy, since, until, source="auto"):
        return [BacktestSignal(day0, "AAA", 50.0)]

    def price_loader(tickers, start, end, **kwargs):
        return {
            "AAA": [Bar(day0, 100.0), Bar(day0 + timedelta(days=1), 110.0)],
            "SPY": [Bar(day0, 100.0), Bar(day0 + timedelta(days=1), 105.0)],
            "CAD=X": [
                Bar(day0, 1.30),
                Bar(day0 + timedelta(days=1), 1.40),
            ],
        }

    data = load_backtest_data(
        "conviction",
        day0,
        day0 + timedelta(days=1),
        benchmark="SPY",
        price_loader=price_loader,
        signal_loader=signal_loader,
    )
    assert data["benchmark"] == "SPY"
    assert data["fx_used"] is True
    aaa = [bar.close for bar in data["prices"]["AAA"]]
    spy = [bar.close for bar in data["prices"]["SPY"]]
    assert aaa == pytest.approx([130.0, 154.0])
    assert spy == pytest.approx([130.0, 147.0])
    assert [bar.close for bar in data["benchmark_bars"]] == pytest.approx([130.0, 147.0])


def test_load_backtest_data_warns_and_uses_fallback_fx_without_fx_history():
    day0 = date(2026, 1, 5)

    def price_loader(tickers, start, end, **kwargs):
        return {
            "AAA": [Bar(day0, 100.0), Bar(day0 + timedelta(days=1), 110.0)],
            "VFV.TO": [Bar(day0, 50.0), Bar(day0 + timedelta(days=1), 55.0)],
        }

    data = load_backtest_data(
        "conviction",
        day0,
        day0 + timedelta(days=1),
        price_loader=price_loader,
        signal_loader=lambda *a, **k: [BacktestSignal(day0, "AAA", 50.0)],
    )
    assert data["benchmark"] == "VFV.TO"
    assert data["fx_used"] is False
    assert [bar.close for bar in data["prices"]["AAA"]] == pytest.approx(
        [135.0, 148.5]
    )
    assert any("fallback rate" in w for w in data["warnings"])


def test_top_buys_and_trade_plan_signal_loaders(monkeypatch):
    day0 = date(2026, 1, 5)
    calls = []

    def fake_rows(table, params):
        calls.append(table)
        if table == "top_buys_runs":
            return [{"id": 7, "run_date": day0.isoformat()}]
        if table == "top_buys_picks":
            return [
                {"run_id": 7, "symbol": "A", "rank": 1, "score": 91.0, "verdict": "Strong Buy"},
                {"run_id": 7, "symbol": "B", "rank": 2, "score": 80.0, "verdict": "Buy"},
            ]
        if table == "trade_plans":
            return [
                {"run_date": day0.isoformat(), "ticker": "C.TO", "action": "Buy", "rank": 1},
                {"run_date": day0.isoformat(), "ticker": "D.TO", "action": "Hold", "rank": 2},
            ]
        return []

    monkeypatch.setattr(backtest, "_supabase_rows", fake_rows)
    top = load_top_buys_signals(day0, day0)
    assert [(s.ticker, s.rank) for s in top] == [("A", 1), ("B", 2)]
    assert top[0].score > top[1].score
    plans = load_trade_plan_signals(day0, day0)
    assert [s.ticker for s in plans] == ["C.TO"]
    assert plans[0].action == "Buy"
    assert calls == ["top_buys_runs", "top_buys_picks", "trade_plans"]
