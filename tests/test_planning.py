"""Tests for deterministic trade plans and position sizing."""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from src import planning
from src.database import ALL_MODELS, db, init_db


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    monkeypatch.setattr(
        planning,
        "_sector_lookup_default",
        lambda ticker: "",
    )
    monkeypatch.setattr(planning, "_default_analyst_target", lambda ticker: None)
    monkeypatch.setattr(planning, "_default_lots", lambda ticker: [])
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _flat_history(n: int = 30, price: float = 100.0, spread: float = 1.0) -> pd.DataFrame:
    dates = pd.date_range("2026-01-02", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": [price] * n,
            "High": [price + spread] * n,
            "Low": [price - spread] * n,
            "Close": [price] * n,
            "Volume": [1_000_000] * n,
        },
        index=dates,
    )


def _limits(**overrides) -> dict:
    base = {
        "risk_per_trade_pct": 1.0,
        "max_position_pct": 10.0,
        "max_sector_pct": 25.0,
        "min_cash_pct": 5.0,
        "min_rr": 2.0,
        "earnings_warn_days": 7,
    }
    base.update(overrides)
    return base


def _base_kwargs(**overrides):
    kwargs = {
        "price": 100.0,
        "history": _flat_history(),
        "currency": "CAD",
        "fx_to_cad": 1.0,
        "net_worth_cad": 100_000.0,
        "cash_cad": 50_000.0,
        "risk": _limits(),
        "today": date(2026, 3, 2),
    }
    kwargs.update(overrides)
    return kwargs


def test_flat_history_plan_levels_and_size():
    plan = planning.build_trade_plan("TEST.TO", **_base_kwargs())

    assert plan.action == planning.BUY
    assert plan.entry_low == pytest.approx(100.0)
    assert plan.entry_high == pytest.approx(100.0)
    # 2xATR (96) vs swing low (98.505): the tighter (higher) stop wins.
    assert plan.stop == pytest.approx(98.505)
    assert plan.risk_per_share == pytest.approx(1.495)
    assert plan.target_1 == pytest.approx(102.99)
    assert plan.target_2 == pytest.approx(104.485)
    assert plan.rr == pytest.approx(2.0)
    # Risk budget $1,000 / 1.495 = 668 sh; max position 10% = $10,000 = 100 sh.
    assert plan.suggested_shares == 100
    assert plan.suggested_value_cad == pytest.approx(10_000.0)
    assert plan.risk_cad == pytest.approx(149.5)
    assert plan.risk_budget_cad == pytest.approx(1_000.0)
    assert any("max position" in note for note in plan.notes)
    assert plan.accepted is True


def test_risk_budget_can_bind_when_small():
    plan = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(risk=_limits(risk_per_trade_pct=0.001)),
    )
    assert plan.risk_budget_cad == pytest.approx(1.0)
    assert plan.suggested_shares == 0
    assert any("risk budget" in w for w in plan.warnings)


def test_sector_limit_binds():
    plan = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(
            sector="Technology",
            sector_exposure_cad=24_000.0,
        ),
    )
    # 25% limit - $24,000 = $1,000 room => 10 shares.
    assert plan.suggested_shares == 10
    assert any("sector limit" in n for n in plan.notes)


def test_cash_reserve_binds():
    plan = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(cash_cad=6_000.0),
    )
    # $6,000 cash - 5% reserve ($5,000) = $1,000 deployable => 10 shares.
    assert plan.suggested_shares == 10
    assert any("available cash" in n for n in plan.notes)


def test_existing_position_room_limits_add():
    plan = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(
            current_shares=95.0,
            current_value_cad=9_500.0,
            conviction=40.0,
        ),
    )
    assert plan.action == planning.ADD
    assert plan.suggested_shares == 5


def test_usd_position_sizes_in_cad_after_fx():
    plan = planning.build_trade_plan(
        "USDCO",
        **_base_kwargs(currency="USD", fx_to_cad=1.5),
    )
    # Max position $10,000 CAD / ($100 * 1.5) = 66 shares.
    assert plan.suggested_shares == 66
    assert plan.suggested_value_cad == pytest.approx(9_900.0)
    assert plan.risk_cad == pytest.approx(66 * 1.495 * 1.5)


def test_overweight_holding_trims_to_cap():
    plan = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(
            current_shares=200.0,
            current_value_cad=20_000.0,
            conviction=50.0,
        ),
    )
    assert plan.action == planning.TRIM
    # $20,000 - $10,000 cap = $10,000 excess => 100 shares.
    assert plan.suggested_shares == 100
    assert any("Position is 20.0%" in w for w in plan.warnings)


def test_negative_conviction_trims_a_quarter_when_not_overweight():
    plan = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(
            current_shares=100.0,
            current_value_cad=10_000.0,
            conviction=-40.0,
        ),
    )
    assert plan.action == planning.TRIM
    assert plan.suggested_shares == 25


def test_hold_and_watch_do_not_recommend_a_trade():
    hold = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(current_shares=10.0, current_value_cad=1_000.0, conviction=0.0),
    )
    assert hold.action == planning.HOLD
    assert hold.suggested_shares == 0

    watch = planning.build_trade_plan("WATCH.TO", **_base_kwargs(conviction=-10.0))
    assert watch.action == planning.WATCH
    assert watch.suggested_shares == 0

    avoid = planning.build_trade_plan("BAD.TO", **_base_kwargs(conviction=-60.0))
    assert avoid.action == planning.AVOID
    assert avoid.suggested_shares == 0


def test_insufficient_history_uses_explicit_fallback():
    plan = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(history=pd.DataFrame()),
    )
    assert plan.data_warning
    # Fallback ATR 2% => stop = 100 - 4 = 96, targets 108/112.
    assert plan.stop == pytest.approx(96.0)
    assert plan.target_1 == pytest.approx(108.0)
    assert plan.target_2 == pytest.approx(112.0)


def test_earnings_warning_only_inside_window():
    today = date(2026, 3, 2)
    soon = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(today=today, earnings_date=today + timedelta(days=3)),
    )
    assert soon.earnings_in_days == 3
    assert any("Earnings in 3d" in w for w in soon.warnings)

    later = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(today=today, earnings_date=today + timedelta(days=30)),
    )
    assert not any("Earnings" in w for w in later.warnings)


def test_earnings_blackout_blocks_new_buys_and_can_be_overridden():
    today = date(2026, 3, 2)
    earnings = today + timedelta(days=2)
    blocked = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(
            today=today,
            earnings_date=earnings,
            risk=_limits(earnings_block_days=3),
        ),
    )
    assert blocked.blocked_by_earnings is True
    assert blocked.action == planning.WATCH
    assert blocked.suggested_shares == 0
    assert any("Earnings blackout" in w for w in blocked.warnings)
    assert blocked.to_dict()["blocked_by_earnings"] is True

    overridden = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(
            today=today,
            earnings_date=earnings,
            risk=_limits(earnings_block_days=3),
            ignore_earnings_block=True,
        ),
    )
    assert overridden.blocked_by_earnings is False
    assert overridden.action == planning.BUY
    assert overridden.suggested_shares > 0


def test_earnings_blackout_downgrades_add_to_hold_for_held_names():
    today = date(2026, 3, 2)
    plan = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(
            today=today,
            earnings_date=today + timedelta(days=1),
            current_shares=10.0,
            current_value_cad=1_000.0,
            conviction=50.0,
            risk=_limits(earnings_block_days=3),
        ),
    )
    assert plan.blocked_by_earnings is True
    assert plan.action == planning.HOLD
    assert plan.suggested_shares == 0


def test_earnings_blackout_outside_window_or_disabled_allows_buy():
    today = date(2026, 3, 2)
    outside = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(
            today=today,
            earnings_date=today + timedelta(days=5),
            risk=_limits(earnings_block_days=3),
        ),
    )
    assert outside.blocked_by_earnings is False
    assert outside.action == planning.BUY
    assert outside.suggested_shares > 0

    disabled = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(
            today=today,
            earnings_date=today + timedelta(days=1),
            risk=_limits(earnings_block_days=0),
        ),
    )
    assert disabled.blocked_by_earnings is False
    assert disabled.action == planning.BUY


def test_analyst_target_extends_second_target():
    plan = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(analyst_target=120.0),
    )
    assert plan.target_2 == pytest.approx(120.0)
    assert "analyst target" in plan.target_basis


def test_resistance_between_2r_and_3r_becomes_first_target():
    history = _flat_history()
    history.loc[history.index[-1], "High"] = 103.0
    plan = planning.build_trade_plan("TEST.TO", **_base_kwargs(history=history))
    assert plan.resistance == pytest.approx(103.0)
    assert plan.target_1 == pytest.approx(103.0)
    assert plan.rr > 2.0


def test_tax_lot_note_picks_hifo_and_reports_term():
    lots = [
        {
            "acquired_date": "2024-01-10",
            "remaining_quantity": 10,
            "cost_per_share": 80.0,
        },
        {
            "acquired_date": "2026-02-01",
            "remaining_quantity": 5,
            "cost_per_share": 110.0,
        },
    ]
    plan = planning.build_trade_plan(
        "TEST.TO",
        **_base_kwargs(
            current_shares=15.0,
            current_value_cad=1_500.0,
            conviction=-40.0,
            lots=lots,
        ),
    )
    assert "HIFO" in plan.tax_note
    assert "2026-02-01" in plan.tax_note
    assert "short-term" in plan.tax_note
    assert "loss" in plan.tax_note

    no_lots = planning.build_trade_plan("TEST.TO", **_base_kwargs(lots=[]))
    assert no_lots.tax_note == "No open lots on record."


def test_tax_note_marks_long_term_and_gain():
    note = planning.tax_lot_note(
        [
            {
                "acquired_date": "2024-01-10",
                "remaining_quantity": 10,
                "cost_per_share": 80.0,
            }
        ],
        price=100.0,
        currency="CAD",
        today=date(2026, 3, 2),
    )
    assert "long-term" in note
    assert "+25.0%" in note
    assert "gain" in note


def test_build_context_aggregates_holdings_and_sector_exposure():
    snap = {
        "net_worth": 100_000.0,
        "cash": 20_000.0,
        "fx_usd_cad": 1.4,
        "rows": [
            {"ticker": "AAA", "shares": 10, "value_cad": 5_000.0, "return_cad": 500.0},
            {"ticker": "AAA", "shares": 5, "value_cad": 2_500.0, "return_cad": 0.0},
            {"ticker": "BBB", "shares": 20, "value_cad": 8_000.0, "return_cad": -200.0},
        ],
    }
    ctx = planning.build_context(
        snap,
        sector_lookup={"AAA": "Technology", "BBB": "Technology"},
    )
    assert ctx.holdings["AAA"]["shares"] == 15
    assert ctx.holdings["AAA"]["value_cad"] == 7_500.0
    assert ctx.exposure_for("technology") == pytest.approx(15_500.0)
    assert ctx.sectors["BBB"] == "Technology"
    assert ctx.risk["max_position_pct"] == 10.0


def test_plan_tickers_skips_failures(monkeypatch):
    ctx = planning.PlanContext(net_worth_cad=100_000, cash_cad=50_000, risk=_limits())

    def fake_plan(ticker, **kwargs):
        if ticker == "BAD":
            raise ValueError("no price")
        return planning.build_trade_plan(ticker, **_base_kwargs())

    monkeypatch.setattr(planning, "plan_ticker", fake_plan)
    plans = planning.plan_tickers(["GOOD", "BAD", "GOOD"], context=ctx)
    assert [p.ticker for p in plans] == ["GOOD"]


def test_plans_for_brief_uses_explicit_context_for_ci_holdings(monkeypatch):
    ctx = planning.PlanContext(
        net_worth_cad=100_000.0,
        cash_cad=50_000.0,
        fx_usd_cad=1.35,
        holdings={"AAA": {"shares": 10.0, "value_cad": 1_000.0, "cost_cad": 900.0}},
        risk=_limits(),
    )
    run = SimpleNamespace(
        scores=[
            SimpleNamespace(
                ticker="AAA",
                composite=-40.0,
                price=100.0,
                recommendation="Reduce / consider trimming",
                portfolio_weight=0.0,
                overexposed=False,
            ),
            SimpleNamespace(
                ticker="BBB",
                composite=30.0,
                price=50.0,
                recommendation="Add / accumulate",
                portfolio_weight=0.0,
                overexposed=False,
            ),
        ]
    )
    monkeypatch.setattr(
        planning,
        "build_context",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("local context used")),
    )
    seen = []

    def fake_plan_ticker(ticker, **kwargs):
        seen.append((ticker, kwargs["context"]))
        return SimpleNamespace(ticker=ticker)

    monkeypatch.setattr(planning, "plan_ticker", fake_plan_ticker)

    plans = planning.plans_for_brief(run, limit=5, context=ctx)

    # The held name is picked first even though its portfolio_weight was not
    # enriched on a fresh CI runner; the context carries the holdings.
    assert [p.ticker for p in plans] == ["AAA", "BBB"]
    assert all(context is ctx for _, context in seen)


def test_get_next_earnings_date_reads_calendar_and_caches(monkeypatch):
    from src import data_client

    future = date.today() + timedelta(days=10)

    class FakeTicker:
        def __init__(self, ticker):
            self.calendar = {"Earnings Date": [future]}

    monkeypatch.setattr(data_client.yf, "Ticker", FakeTicker)
    assert data_client.get_next_earnings_date("AAA") == future.isoformat()
    cached = data_client.get_next_earnings_date("AAA")
    assert cached == future.isoformat()


def test_get_next_earnings_date_falls_back_to_none(monkeypatch):
    from src import data_client

    class BoomTicker:
        def __init__(self, ticker):
            raise RuntimeError("offline")

    monkeypatch.setattr(data_client.yf, "Ticker", BoomTicker)
    monkeypatch.setattr(data_client, "cache_get", lambda key, ttl: None)
    monkeypatch.setattr(data_client, "get_ticker_info", lambda ticker: {})
    assert data_client.get_next_earnings_date("BBB") is None
