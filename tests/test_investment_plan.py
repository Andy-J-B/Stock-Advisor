"""Tests for the AI investment-plan builder (hermetic — no network/Gemini)."""

from datetime import date, datetime

import pytest

from src import config, investment_plan
from src.brief import BriefRun, TickerScore
from src.database import db, init_db


@pytest.fixture(autouse=True)
def fresh_db():
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db()
    yield
    db.close()
    db.init(original)


def _run() -> BriefRun:
    return BriefRun(
        run_date=date(2026, 12, 13),
        generated_at=datetime(2026, 12, 13, 20, 0),
        weights_used={},
        market={
            "indices": {
                "S&P 500": {"close": 5500.0, "chg_pct": -1.2},
                "NASDAQ": {"close": 18500.0, "chg_pct": -1.8},
            },
            "news": [
                {"title": "CPI cools more than expected", "publisher": "Reuters"},
                {"title": "Nvidia names new CEO", "publisher": "Bloomberg"},
            ],
        },
        scores=[
            TickerScore(
                ticker="MSFT",
                composite=42.0,
                recommendation="Add / accumulate",
                portfolio_weight=12.0,
            ),
            TickerScore(
                ticker="NVDA",
                composite=18.0,
                recommendation="Hold / watch",
            ),
        ],
    )


def _snap() -> dict:
    return {
        "rows": [
            {
                "ticker": "VFV.TO",
                "account": "CAD",
                "shares": 20,
                "price": 140.0,
                "day_pct": -0.8,
                "value_cad": 2800.0,
                "return_pct": 12.5,
            },
            {
                "ticker": "MSFT",
                "account": "USD",
                "shares": 5,
                "price": 400.0,
                "day_pct": 0.4,
                "value_cad": 2720.0,
                "return_pct": 8.0,
            },
        ],
        "net_worth": 29227.11,
        "invested": 5520.0,
        "cash": 23707.11,
        "cost": 4900.0,
        "day_chg": -12.0,
        "day_pct": -0.2,
        "return_pct": 9.0,
        "return_cad": 512.0,
        "all_time_pct": 3.1,
        "all_time_cad": 900.0,
        "fx_usd_cad": 1.36,
    }


def _status() -> dict:
    return {
        "run": {"run_date": "2026-12-13", "universe": "US, Canada"},
        "rows": [
            {
                "group_name": "US",
                "rank": 1,
                "symbol": "NVDA",
                "company": "NVIDIA",
                "price": 170.0,
                "day_pct": -2.5,
                "from_ath_pct": -12.0,
                "upside_pct": 30.0,
                "consensus": "Strong Buy",
            },
            {
                "group_name": "US",
                "rank": 2,
                "symbol": "MSFT",
                "company": "Microsoft",
                "price": 400.0,
                "day_pct": 0.4,
                "from_ath_pct": -6.0,
                "upside_pct": 15.0,
                "consensus": "Buy",
            },
        ],
    }


def test_classify_ticker_defaults():
    assert investment_plan.classify_ticker("SPY") == "core"
    assert investment_plan.classify_ticker("VFV.TO") == "core"
    assert investment_plan.classify_ticker("KILO.B.TO") == "gold"
    assert investment_plan.classify_ticker("NVDA") == "growth"
    assert investment_plan.classify_ticker("COST") == "defensive"
    assert investment_plan.classify_ticker("ZZZZ") == "other"


def test_build_prompt_includes_live_facts():
    prompt = investment_plan.build_prompt(_run(), _snap(), _status())
    assert "TOTAL COMBINED CASH AVAILABLE TO DEPLOY: $23,707.11 CAD" in prompt
    assert "about $17,431.70 USD" in prompt
    assert "CPI cools more than expected" in prompt
    assert "Nvidia names new CEO" in prompt
    assert "NVDA" in prompt and "from all-time high" in prompt.lower()
    assert "-12.0%" in prompt
    assert "core broad-market index ETFs: 30%" in prompt
    assert "gold: 10%" in prompt
    assert "growth / technology: 55%" in prompt
    assert "When you see ___" in prompt
    assert "Tranche | Trigger | Amount CAD | Tickers" in prompt
    assert "MSFT" in prompt and "VFV.TO" in prompt
    assert "Never recommend buying more than the cash available" in prompt


def test_status_rows_accepts_live_groups():
    groups = {
        "US": [
            {
                "symbol": "AAPL",
                "company": "Apple",
                "price": 200.0,
                "day_pct": 1.0,
                "ath": 250.0,
                "from_ath_pct": -20.0,
                "upside_pct": 10.0,
                "analysts": {"strong_buy": 5, "buy": 5, "hold": 2, "sell": 0, "strong_sell": 0},
            }
        ]
    }
    rows = investment_plan._status_rows(groups)
    assert rows[0]["symbol"] == "AAPL"
    assert rows[0]["group_name"] == "US"
    assert rows[0]["consensus"] == "Strong Buy"


def test_generate_plan_uses_gemini(monkeypatch):
    monkeypatch.setattr(
        investment_plan, "_gemini_or_none", lambda prompt: "## Market Read\nAI plan"
    )
    out = investment_plan.generate_plan(_run(), _snap(), _status())
    assert out == "## Market Read\nAI plan"


def test_generate_plan_fetches_live_status_when_missing(monkeypatch):
    called: dict = {}
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        investment_plan,
        "fetch_live_status",
        lambda **kwargs: called.update(kwargs) or _status(),
    )
    monkeypatch.setattr(
        investment_plan,
        "_gemini_or_none",
        lambda prompt: "## Market Read\nNVDA is below its ATH.",
    )
    out = investment_plan.generate_plan(_run(), _snap(), stock_status=None)
    assert called == {"us_n": 30, "ca_n": 5}
    assert "NVDA" in out


def test_generate_plan_skips_live_status_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def boom(**kwargs):  # pragma: no cover - must not be called
        raise AssertionError("live status should not be fetched without a Gemini key")

    monkeypatch.setattr(investment_plan, "fetch_live_status", boom)
    out = investment_plan.generate_plan(_run(), _snap(), stock_status=None)
    assert "## Market Read" in out


def test_generate_plan_falls_back_without_gemini(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    out = investment_plan.generate_plan(_run(), _snap(), _status())
    assert "## Market Read" in out
    assert "## Deployment Plan" in out
    assert "## What To Buy" in out
    assert "## Portfolio Split" in out
    assert "## Risk Rules" in out
    assert "$23,707.11" in out
    assert "When you see" in out
    assert "not personalised financial advice" in out


def test_local_plan_never_exceeds_cash(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    out = investment_plan.generate_plan(_run(), _snap(), _status())
    assert "$23,707.11" in out  # full plan references the cash pot
    import re

    tranche_total = re.search(r"Tranche total: \$([\d,]+\.\d{2})", out)
    assert tranche_total
    assert float(tranche_total.group(1).replace(",", "")) <= 23707.11
    max_single_buy = max(
        float(m.replace(",", ""))
        for m in re.findall(r"\| \$([\d,]+\.\d{2}) \|", out)
    )
    assert max_single_buy <= 23707.11


def test_generate_plan_no_cash_is_still_actionable(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    snap = dict(_snap())
    snap["cash"] = 0.0
    out = investment_plan.generate_plan(_run(), snap, _status())
    assert "No cash is available to deploy" in out
    assert "## Risk Rules" in out


def test_profile_defaults_and_overrides():
    profile = config.load_investment_plan_profile()
    assert profile["targets"]["growth"] == 55
    assert "KILO.B.TO" in profile["gold_tickers"]

    config.update_investment_plan_profile({"targets": {"growth": 60, "core": 25}})
    profile = config.load_investment_plan_profile()
    assert profile["targets"]["growth"] == 60
    assert profile["targets"]["core"] == 25
    assert profile["targets"]["gold"] == 10  # untouched default survives merge
