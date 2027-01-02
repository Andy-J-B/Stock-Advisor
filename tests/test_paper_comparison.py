"""Tests for the dashboard strategy comparison (src/paper_comparison.py)."""

from __future__ import annotations

import json
from datetime import date

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from src import paper_comparison as comparison


def _snapshot(account: str, day: str, value: float, fx: float = 1.0):
    return {
        "account": account,
        "snapshot_date": day,
        "net_worth_cents": int(round(value * 100)),
        "fx_rate_e8": int(round(fx * 100_000_000)),
    }


def test_common_window_aligns_strategies_and_benchmark():
    result = comparison.build_strategy_comparison(
        real_curve=[
            (date(2026, 1, 1), 100.0),
            (date(2026, 1, 2), 110.0),
            (date(2026, 1, 3), 121.0),
        ],
        paper_accounts=[
            {"account": "PAPER", "kind": "paper", "currency": "CAD", "state": {}},
            {"account": "TRADE_PLAN", "kind": "paper", "currency": "CAD", "state": {}},
        ],
        paper_snapshots=[
            _snapshot("PAPER", "2026-01-01", 1000.0),
            _snapshot("PAPER", "2026-01-02", 1050.0),
            _snapshot("PAPER", "2026-01-03", 1102.5),
            _snapshot("TRADE_PLAN", "2026-01-02", 500.0),
            _snapshot("TRADE_PLAN", "2026-01-03", 525.0),
        ],
        benchmark_curve=[
            (date(2026, 1, 1), 100.0),
            (date(2026, 1, 2), 200.0),
            (date(2026, 1, 3), 210.0),
        ],
        benchmark_symbol="VFV.TO",
    )
    assert result["available"] is True
    assert result["start"] == "2026-01-02"
    assert result["end"] == "2026-01-03"
    assert result["days"] == 1
    by_key = {row["key"]: row for row in result["strategies"]}
    assert set(by_key) == {"REAL", "PAPER", "TRADE_PLAN"}
    assert by_key["REAL"]["label"] == "Real portfolio"
    assert by_key["PAPER"]["label"] == "Paper (technical)"
    assert by_key["TRADE_PLAN"]["label"] == "Trade plan"
    assert by_key["REAL"]["total_return"] == pytest.approx(0.10)
    assert by_key["PAPER"]["total_return"] == pytest.approx(0.05)
    assert by_key["TRADE_PLAN"]["total_return"] == pytest.approx(0.05)
    assert by_key["REAL"]["net_pnl_cad"] == pytest.approx(11.0)
    assert by_key["PAPER"]["net_pnl_cad"] == pytest.approx(52.5)
    assert result["benchmark"]["total_return"] == pytest.approx(0.05)
    assert by_key["REAL"]["excess_return"] == pytest.approx(0.05)
    assert by_key["PAPER"]["excess_return"] == pytest.approx(0.0)
    assert by_key["REAL"]["vs_real"] == pytest.approx(0.0)
    assert by_key["PAPER"]["vs_real"] == pytest.approx(-0.05)
    assert result["leader_key"] == "REAL"
    assert result["leader_label"] == "Real portfolio"
    assert result["chart"]["dates"] == ["2026-01-02", "2026-01-03"]
    chart = {series["key"]: series for series in result["chart"]["series"]}
    assert chart["REAL"]["values"] == pytest.approx([0.0, 10.0])
    assert chart["PAPER"]["values"] == pytest.approx([0.0, 5.0])
    assert chart["TRADE_PLAN"]["values"] == pytest.approx([0.0, 5.0])
    assert chart["BENCHMARK"]["values"] == pytest.approx([0.0, 5.0])


def test_predictions_paper_account_has_label_and_is_compared():
    assert comparison.strategy_label("PREDICTIONS") == "Predictions"
    result = comparison.build_strategy_comparison(
        real_curve=[
            (date(2026, 1, 1), 100.0),
            (date(2026, 1, 2), 110.0),
        ],
        paper_accounts=[
            {
                "account": "PREDICTIONS",
                "kind": "paper",
                "currency": "CAD",
                "state": {},
            }
        ],
        paper_snapshots=[
            _snapshot("PREDICTIONS", "2026-01-01", 1000.0),
            _snapshot("PREDICTIONS", "2026-01-02", 1040.0),
        ],
        benchmark_curve=[
            (date(2026, 1, 1), 100.0),
            (date(2026, 1, 2), 110.0),
        ],
        benchmark_symbol="VFV.TO",
    )
    assert result["available"] is True
    by_key = {row["key"]: row for row in result["strategies"]}
    assert set(by_key) == {"REAL", "PREDICTIONS"}
    assert by_key["PREDICTIONS"]["label"] == "Predictions"
    assert by_key["PREDICTIONS"]["total_return"] == pytest.approx(0.04)
    assert by_key["PREDICTIONS"]["excess_return"] == pytest.approx(-0.06)
    assert result["leader_key"] == "REAL"
    chart = {series["key"]: series for series in result["chart"]["series"]}
    assert chart["PREDICTIONS"]["values"] == pytest.approx([0.0, 4.0])


def test_three_strategy_comparison_includes_paper_trade_plan_and_predictions():
    result = comparison.build_strategy_comparison(
        real_curve=[
            (date(2026, 1, 1), 100.0),
            (date(2026, 1, 2), 110.0),
        ],
        paper_accounts=[
            {"account": "PAPER", "kind": "paper", "currency": "CAD", "state": {}},
            {
                "account": "TRADE_PLAN",
                "kind": "paper",
                "currency": "CAD",
                "state": {},
            },
            {
                "account": "PREDICTIONS",
                "kind": "paper",
                "currency": "CAD",
                "state": {},
            },
        ],
        paper_snapshots=[
            _snapshot("PAPER", "2026-01-01", 1000.0),
            _snapshot("PAPER", "2026-01-02", 1020.0),
            _snapshot("TRADE_PLAN", "2026-01-01", 1000.0),
            _snapshot("TRADE_PLAN", "2026-01-02", 1030.0),
            _snapshot("PREDICTIONS", "2026-01-01", 1000.0),
            _snapshot("PREDICTIONS", "2026-01-02", 1040.0),
        ],
        benchmark_curve=[
            (date(2026, 1, 1), 100.0),
            (date(2026, 1, 2), 105.0),
        ],
        benchmark_symbol="VFV.TO",
    )
    by_key = {row["key"]: row for row in result["strategies"]}
    assert set(by_key) == {"REAL", "PAPER", "TRADE_PLAN", "PREDICTIONS"}
    assert by_key["PAPER"]["total_return"] == pytest.approx(0.02)
    assert by_key["TRADE_PLAN"]["total_return"] == pytest.approx(0.03)
    assert by_key["PREDICTIONS"]["total_return"] == pytest.approx(0.04)
    assert by_key["PREDICTIONS"]["excess_return"] == pytest.approx(-0.01)
    assert result["leader_key"] == "REAL"
    assert {row["key"] for row in result["strategies"]} == {
        "REAL",
        "PAPER",
        "TRADE_PLAN",
        "PREDICTIONS",
    }


def test_paper_deposit_flow_excluded_from_twr_and_reported_in_net_pnl():
    state = {
        "transactions": [
            {
                "type": "deposit",
                "trade_date": "2026-01-01",
                "cash_delta_cents": 100_000,
            },
            {
                "type": "deposit",
                "trade_date": "2026-01-02",
                "cash_delta_cents": 50_000,
            },
        ]
    }
    result = comparison.build_strategy_comparison(
        paper_accounts=[
            {
                "account": "PAPER",
                "kind": "paper",
                "currency": "CAD",
                "state": json.dumps(state),
            }
        ],
        paper_snapshots=[
            _snapshot("PAPER", "2026-01-01", 1000.0),
            _snapshot("PAPER", "2026-01-02", 1600.0),
        ],
    )
    assert result["available"] is True
    strategy = result["strategies"][0]
    # 1600 end - 500 mid-day deposit = 1100 on a 1000 base -> 10% TWR.
    assert strategy["total_return"] == pytest.approx(0.10)
    assert strategy["net_pnl_cad"] == pytest.approx(100.0)


def test_paper_usd_flows_convert_with_snapshot_fx():
    state = {
        "transactions": [
            {
                "type": "deposit",
                "trade_date": "2026-01-02",
                "cash_delta_cents": 10_000_000,  # 100,000 USD
            }
        ]
    }
    result = comparison.build_strategy_comparison(
        paper_accounts=[
            {
                "account": "PAPER",
                "kind": "paper",
                "currency": "USD",
                "state": state,
            }
        ],
        paper_snapshots=[
            _snapshot("PAPER", "2026-01-01", 100_000.0, fx=1.3),
            _snapshot("PAPER", "2026-01-02", 230_000.0, fx=1.3),
        ],
    )
    strategy = result["strategies"][0]
    # 230,000 CAD end - 100,000 start - 130,000 CAD deposit = 0 P&L.
    assert strategy["net_pnl_cad"] == pytest.approx(0.0)
    assert strategy["total_return"] == pytest.approx(0.0)


def test_archived_paper_accounts_and_short_series_are_excluded():
    result = comparison.build_strategy_comparison(
        real_curve=[
            (date(2026, 1, 1), 100.0),
            (date(2026, 1, 2), 110.0),
        ],
        paper_accounts=[
            {"account": "PAPER", "kind": "paper", "currency": "CAD", "state": {}},
            {
                "account": "PAPER_ARCHIVED_20260101",
                "kind": "paper_archived",
                "currency": "CAD",
                "state": {},
            },
            {"account": "TRADE_PLAN", "kind": "paper", "currency": "CAD", "state": {}},
        ],
        paper_snapshots=[
            _snapshot("PAPER", "2026-01-01", 100.0),
            _snapshot("PAPER", "2026-01-02", 105.0),
            _snapshot("PAPER_ARCHIVED_20260101", "2026-01-01", 999.0),
            _snapshot("PAPER_ARCHIVED_20260101", "2026-01-02", 1999.0),
            _snapshot("TRADE_PLAN", "2026-01-02", 500.0),
        ],
    )
    keys = {row["key"] for row in result["strategies"]}
    assert keys == {"REAL", "PAPER"}
    assert any("Trade plan has fewer than two" in w for w in result["warnings"])
    assert all("ARCHIVED" not in row["label"] for row in result["strategies"])


def test_no_shared_data_returns_unavailable_with_warning():
    result = comparison.build_strategy_comparison(
        real_curve=[(date(2026, 1, 1), 100.0)],
        paper_snapshots=[_snapshot("PAPER", "2026-01-01", 1000.0)],
    )
    assert result["available"] is False
    assert result["strategies"] == []
    assert result["chart"] == {"dates": [], "series": []}
    assert any("fewer than two" in w for w in result["warnings"]) or any(
        "No real" in w for w in result["warnings"]
    )


def test_load_strategy_comparison_from_sql_tables():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE portfolio_snapshots ("
                "run_date text, net_worth_cad real, fx_usd_cad real)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE ledger_transactions ("
                "ledger_id text, trade_date text, account text, type text, "
                "cash_delta real)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE paper_accounts ("
                "account text, kind text, currency text, state text)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE paper_snapshots ("
                "account text, snapshot_date text, net_worth_cents integer, "
                "fx_rate_e8 integer)"
            )
        )
        conn.execute(text("CREATE TABLE paper_settings (key text, value text)"))
        conn.execute(
            text(
                "CREATE TABLE price_bars_daily ("
                "ticker text, date text, close real)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO portfolio_snapshots VALUES "
                "('2026-01-02', 1100.0, 1.35), "
                "('2026-01-03', 1210.0, 1.35)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO ledger_transactions VALUES "
                "('t1', '2026-01-02', 'CAD', 'deposit', 1000.0)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO paper_accounts VALUES "
                "('PAPER', 'paper', 'CAD', '{\"transactions\": []}'), "
                "('TRADE_PLAN', 'paper', 'CAD', '{\"transactions\": []}'), "
                "('PREDICTIONS', 'paper', 'CAD', '{\"transactions\": []}')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO paper_snapshots VALUES "
                "('PAPER', '2026-01-02', 100000, 135000000), "
                "('PAPER', '2026-01-03', 104000, 135000000), "
                "('TRADE_PLAN', '2026-01-02', 50000, 135000000), "
                "('TRADE_PLAN', '2026-01-03', 52500, 135000000), "
                "('PREDICTIONS', '2026-01-02', 100000, 135000000), "
                "('PREDICTIONS', '2026-01-03', 106000, 135000000)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO paper_settings VALUES ('paper_benchmark', 'VFV.TO')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO price_bars_daily VALUES "
                "('VFV.TO', '2026-01-02', 105.0), "
                "('VFV.TO', '2026-01-03', 110.0)"
            )
        )
    try:
        result = comparison.load_strategy_comparison(engine)
    finally:
        engine.dispose()
    assert result["available"] is True
    assert result["benchmark_symbol"] == "VFV.TO"
    assert result["start"] == "2026-01-02"
    assert result["end"] == "2026-01-03"
    by_key = {row["key"]: row for row in result["strategies"]}
    assert by_key["REAL"]["total_return"] == pytest.approx(0.10)
    assert by_key["PAPER"]["total_return"] == pytest.approx(0.04)
    assert by_key["TRADE_PLAN"]["total_return"] == pytest.approx(0.05)
    assert by_key["PREDICTIONS"]["total_return"] == pytest.approx(0.06)
    assert result["benchmark"]["total_return"] == pytest.approx(110.0 / 105.0 - 1.0)
