"""Tests for the nightly brief aggregation module."""

from datetime import date

import pandas as pd
import pytest
from src.database import init_db, db, ALL_MODELS
from src import brief


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    """Fresh in-memory DB for each test."""
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    # Enrichment backfills live prices; stub the network calls so scoring
    # tests stay hermetic (no yfinance / FX requests).
    monkeypatch.setattr(
        brief.data_client,
        "get_current_prices_batch",
        lambda tickers: {t: (0.0, 0.0) for t in tickers},
    )
    monkeypatch.setattr(brief.data_client, "get_usd_to_cad", lambda: 1.0)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


# ---------------------------------------------------------------------------
# Component scorers
# ---------------------------------------------------------------------------


def test_score_sentiment_no_news(monkeypatch):
    monkeypatch.setattr(brief.data_client, "get_ticker_news", lambda *a, **k: [])
    score, reason, headline = brief.score_sentiment("MSFT")
    assert score == 0.0
    assert "No news" in reason
    assert headline == ""


def test_score_sentiment_uses_finbert(monkeypatch):
    news = [
        {"title": "Company beats earnings expectations"},
        {"title": "Company announces new product line"},
    ]

    class FakeEngine:
        def score_batch(self, texts):
            return [
                {
                    "label": "positive",
                    "compound": 0.85,
                    "positive": 0.9,
                    "negative": 0.05,
                    "neutral": 0.05,
                },
                {
                    "label": "positive",
                    "compound": 0.70,
                    "positive": 0.8,
                    "negative": 0.1,
                    "neutral": 0.1,
                },
            ]

    monkeypatch.setattr(brief.data_client, "get_ticker_news", lambda *a, **k: news)
    monkeypatch.setattr(brief, "get_sentiment_engine", lambda: FakeEngine())

    score, reason, headline = brief.score_sentiment("MSFT")
    assert score > 0  # positive headlines yield positive score
    assert score <= 100
    assert "positive" in reason
    assert headline == news[0]["title"]


def test_score_technical_insufficient_data(monkeypatch):
    import pandas as pd

    monkeypatch.setattr(brief.data_client, "get_price_history", lambda *a, **k: pd.DataFrame())
    score, reason = brief.score_technical("MSFT")
    assert score == 0.0
    assert "Insufficient" in reason


def test_score_analyst_no_coverage(monkeypatch):
    import src.screener as screener

    monkeypatch.setattr(screener, "_analyst", lambda t: None)
    score, reason, breakdown = brief.score_analyst("MSFT")
    assert score == 0.0
    assert "No analyst coverage" in reason
    assert breakdown == ""


def test_score_analyst_uses_consensus(monkeypatch):
    import src.screener as screener

    data = {
        "current": 100.0,
        "target": 120.0,
        "strong_buy": 5,
        "buy": 10,
        "hold": 2,
        "sell": 0,
        "strong_sell": 0,
    }
    monkeypatch.setattr(screener, "_analyst", lambda t: data)
    score, reason, breakdown = brief.score_analyst("MSFT")
    assert score > 0
    assert "15 bull" in reason
    assert breakdown == "15 bull, 2 hold, 0 bear, 17 total"


def test_detect_anomaly_no_data(monkeypatch):
    import pandas as pd

    monkeypatch.setattr(brief.data_client, "get_price_history", lambda *a, **k: pd.DataFrame())
    flag, detail = brief.detect_anomaly("MSFT")
    assert flag is False
    assert detail == ""


# ---------------------------------------------------------------------------
# Composite score
# ---------------------------------------------------------------------------


def test_compute_composite_basic(monkeypatch):
    monkeypatch.setattr(brief, "score_sentiment", lambda t: (10.0, "news", "Headline A"))
    monkeypatch.setattr(brief, "score_technical", lambda t: (20.0, "tech"))
    monkeypatch.setattr(brief, "score_ml", lambda t: (30.0, "ml"))
    monkeypatch.setattr(brief, "score_analyst", lambda t: (40.0, "analyst", ""))
    monkeypatch.setattr(brief, "detect_anomaly", lambda t: (False, ""))

    weights = {"sentiment": 0.25, "technical": 0.20, "ml_pred": 0.30, "analyst": 0.25}
    result = brief.compute_composite("MSFT", weights)

    expected = 0.25 * 10 + 0.20 * 20 + 0.30 * 30 + 0.25 * 40
    assert result.composite == round(expected, 1)
    assert result.sentiment == 10.0
    assert result.technical == 20.0
    assert result.ml_pred == 30.0
    assert result.analyst == 40.0
    assert result.anomaly_flag is False
    assert result.top_headline == "Headline A"


def test_compute_composite_anomaly_penalty(monkeypatch):
    monkeypatch.setattr(brief, "score_sentiment", lambda t: (50.0, "news", ""))
    monkeypatch.setattr(brief, "score_technical", lambda t: (50.0, "tech"))
    monkeypatch.setattr(brief, "score_ml", lambda t: (50.0, "ml"))
    monkeypatch.setattr(brief, "score_analyst", lambda t: (50.0, "analyst", ""))
    monkeypatch.setattr(brief, "detect_anomaly", lambda t: (True, "Unusual volume"))

    weights = {"sentiment": 0.25, "technical": 0.20, "ml_pred": 0.30, "analyst": 0.25}
    result = brief.compute_composite("MSFT", weights)

    expected = 50.0 - 25.0  # all components = 50, minus 25 anomaly penalty
    assert result.composite == round(expected, 1)
    assert result.anomaly_flag is True
    assert result.anomaly_detail == "Unusual volume"
    assert "ANOMALY PENALTY" in result.reasoning


def test_compute_composite_clamps_to_100():
    result = brief.TickerScore(
        ticker="X",
        composite=150.0,
        sentiment=150,
        technical=120,
        ml_pred=140,
        analyst=130,
    )
    assert result.composite == 150.0  # dataclass doesn't clamp; compute does


def test_composite_clamped_in_compute(monkeypatch):
    monkeypatch.setattr(brief, "score_sentiment", lambda t: (100.0, "news", ""))
    monkeypatch.setattr(brief, "score_technical", lambda t: (100.0, "tech"))
    monkeypatch.setattr(brief, "score_ml", lambda t: (100.0, "ml"))
    monkeypatch.setattr(brief, "score_analyst", lambda t: (100.0, "analyst", ""))
    monkeypatch.setattr(brief, "detect_anomaly", lambda t: (False, ""))

    weights = {"sentiment": 0.25, "technical": 0.20, "ml_pred": 0.30, "analyst": 0.25}
    result = brief.compute_composite("MSFT", weights)
    assert result.composite <= 100.0


# ---------------------------------------------------------------------------
# run_brief
# ---------------------------------------------------------------------------


def test_run_brief_empty_portfolio():
    run = brief.run_brief(tickers=[])
    assert run.scores == []


def test_run_brief_defaults_run_date_to_market_clock(monkeypatch):
    monkeypatch.setattr(
        brief.market_calendar,
        "market_today",
        lambda now=None: date(2026, 12, 31),
    )
    assert brief.run_brief(tickers=[]).run_date == date(2026, 12, 31)

    run = brief.run_brief(tickers=[], run_date=date(2026, 12, 30))
    assert run.run_date == date(2026, 12, 30)


def test_fetch_trade_plans_default_uses_market_date(monkeypatch):
    import sys
    import types

    captured = {}

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return []

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, headers=None):
            captured["url"] = url
            return FakeResp()

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.Client = FakeClient
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    monkeypatch.setattr(
        brief, "_supabase_rest_config", lambda: ("https://db.example/rest/v1", "k")
    )
    monkeypatch.setattr(
        brief.market_calendar,
        "market_today",
        lambda now=None: date(2026, 12, 31),
    )

    assert brief.fetch_trade_plans() == []
    assert "run_date=eq.2026-12-31" in captured["url"]


def test_run_brief_scores_tickers(monkeypatch):
    monkeypatch.setattr(
        brief,
        "compute_composite",
        lambda t, w: brief.TickerScore(
            ticker=t,
            composite=50.0,
            sentiment=10.0,
            technical=20.0,
            ml_pred=30.0,
            analyst=40.0,
        ),
    )
    run = brief.run_brief(tickers=["AAPL", "MSFT"])
    assert len(run.scores) == 2
    assert {s.ticker for s in run.scores} == {"AAPL", "MSFT"}


def test_run_brief_handles_errors(monkeypatch):
    def boom(t, w):
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(brief, "compute_composite", boom)
    run = brief.run_brief(tickers=["MSFT"])
    assert len(run.scores) == 1
    assert run.scores[0].composite == 0.0
    assert "Error" in run.scores[0].reasoning


def test_run_brief_uses_holdings_and_watchlist(monkeypatch):
    from src.ledger import Ledger

    ledger = Ledger()
    acc = ledger.ensure_account("USD", "USD")
    ledger.record_buy(acc, "AAPL", 10, 150.0, currency="USD")
    from src.database import add_to_watchlist

    add_to_watchlist("NVDA")

    monkeypatch.setattr(
        brief,
        "compute_composite",
        lambda t, w: brief.TickerScore(
            ticker=t,
            composite=0.0,
        ),
    )

    run = brief.run_brief()
    assert {s.ticker for s in run.scores} == {"AAPL", "NVDA"}


# ---------------------------------------------------------------------------
# Persistence & notification fallbacks
# ---------------------------------------------------------------------------


def test_persist_without_env(monkeypatch):
    monkeypatch.setattr("os.getenv", lambda k, d="": "" if k == "DATABASE_URL" else d)
    run = brief.run_brief(tickers=[])
    assert brief.persist_to_supabase(run) is False


def test_notify_without_env(monkeypatch):
    monkeypatch.setattr("os.getenv", lambda k, d="": "")
    run = brief.run_brief(tickers=[])
    assert brief.notify_webhook(run) is False


def test_sync_watchlist_without_env(monkeypatch):
    monkeypatch.setattr("os.getenv", lambda k, d="": "")
    assert brief.sync_watchlist_to_supabase(["AAPL"]) is False


def test_fetch_brief_watchlist_without_env(monkeypatch):
    monkeypatch.setattr("os.getenv", lambda k, d="": "")
    assert brief.fetch_brief_watchlist() == []


# ---------------------------------------------------------------------------
# Market overview (index moves + top news)
# ---------------------------------------------------------------------------


def _fake_history(closes):
    idx = pd.date_range("2026-09-01", periods=len(closes), freq="D")
    return pd.DataFrame({"Close": closes}, index=idx)


def test_fetch_market_overview_best_effort(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(brief.data_client, "get_price_history", boom)
    monkeypatch.setattr(brief.data_client, "get_macro_news", boom)
    mkt = brief.fetch_market_overview()
    assert mkt == {"indices": {}, "news": []}


def test_fetch_market_overview_captures_data(monkeypatch):
    monkeypatch.setattr(
        brief.data_client,
        "get_price_history",
        lambda *a, **k: _fake_history([100.0, 101.5]),
    )
    monkeypatch.setattr(
        brief.data_client,
        "get_macro_news",
        lambda *a, **k: [{"title": "Markets rally", "publisher": "X", "link": "http://x"}],
    )
    mkt = brief.fetch_market_overview()
    assert mkt["indices"]["S&P 500"]["close"] == 101.5
    assert abs(mkt["indices"]["S&P 500"]["chg_pct"] - 1.5) < 1e-6
    assert mkt["news"][0]["title"] == "Markets rally"


def test_market_summary_lines_renders(monkeypatch):
    run = brief.run_brief(tickers=[])
    run.market = {
        "indices": {
            "S&P 500": {"close": 101.5, "chg_pct": 1.5},
            "NASDAQ": {"close": 2.0, "chg_pct": -0.5},
        },
        "news": [{"title": "Markets rally", "publisher": "X", "link": ""}],
    }
    lines = brief._market_summary_lines(run)
    joined = "\n".join(lines)
    assert "Markets —" in joined
    assert "S&P 500 +1.50%" in joined
    assert "📰 Markets rally" in joined


def test_market_summary_lines_empty(monkeypatch):
    run = brief.run_brief(tickers=[])
    assert brief._market_summary_lines(run) == []


# ---------------------------------------------------------------------------
# Rule-based action hints
# ---------------------------------------------------------------------------


def test_recommendation_bullish_no_position():
    s = brief.TickerScore(ticker="MSFT", composite=40.0)
    rec, over = brief._recommendation(s)
    assert rec == "Add / accumulate"
    assert not over


def test_recommendation_bullish_but_overexposed():
    s = brief.TickerScore(ticker="MSFT", composite=40.0, portfolio_weight=25.0)
    rec, over = brief._recommendation(s)
    assert "large position" in rec
    assert over


def test_recommendation_bearish_held():
    s = brief.TickerScore(ticker="MSFT", composite=-40.0, portfolio_weight=10.0)
    rec, over = brief._recommendation(s)
    assert "Reduce" in rec
    assert not over


def test_recommendation_bearish_no_position():
    s = brief.TickerScore(ticker="MSFT", composite=-40.0)
    rec, over = brief._recommendation(s)
    assert rec == "Avoid — no position"
    assert not over


def test_recommendation_overexposed_neutral():
    s = brief.TickerScore(ticker="MSFT", composite=5.0, portfolio_weight=30.0)
    rec, over = brief._recommendation(s)
    assert "Watch" in rec
    assert over


def test_recommendation_neutral():
    s = brief.TickerScore(ticker="MSFT", composite=5.0)
    rec, over = brief._recommendation(s)
    assert rec == "Hold / watch"


# ---------------------------------------------------------------------------
# Portfolio persistence (normalized snapshots + items + holdings)
# ---------------------------------------------------------------------------


class _CapResp:
    def __init__(self, json):
        self._json = json

    def raise_for_status(self):
        pass

    def json(self):
        return self._json


class _CapClient:
    """Records every REST call; returns a fake id from the snapshot upsert."""

    def __init__(self):
        self.calls = []  # (method, url, payload)

    def post(self, url, json=None, headers=None):
        self.calls.append(("post", url, json))
        if "on_conflict=run_date" in url and "portfolio_snapshots" in url:
            return _CapResp([{"id": 7}])
        return _CapResp([])

    def get(self, url, headers=None):
        return _CapResp([])

    def delete(self, url, headers=None):
        self.calls.append(("delete", url, None))
        return _CapResp([])


def _fake_snap():
    return {
        "rows": [
            {
                "ticker": "MU.NE",
                "account": "CAD",
                "shares": 100,
                "avg_price": 40.0,
                "price": 45.0,
                "day_pct": 2.5,
                "day_chg_cad": 110.0,
                "value_cad": 4500.0,
                "return_pct": 12.5,
                "return_cad": 500.0,
            },
            {
                "ticker": "MSFT.NE",
                "account": "CAD",
                "shares": 20,
                "avg_price": 30.0,
                "price": 32.0,
                "day_pct": 1.0,
                "day_chg_cad": 40.0,
                "value_cad": 640.0,
                "return_pct": 6.7,
                "return_cad": 40.0,
            },
        ],
        "net_worth": 60000.0,
        "invested": 5140.0,
        "cash": 54860.0,
        "cost": 4600.0,
        "day_chg": 150.0,
        "day_pct": 3.0,
        "return_pct": 11.7,
        "return_cad": 540.0,
        "all_time_pct": 9.0,
        "all_time_cad": 5000.0,
        "fx_usd_cad": 1.36,
    }


def test_persist_portfolio_snapshot_payloads():
    client = _CapClient()
    from datetime import date, datetime

    run = brief.BriefRun(
        run_date=date(2026, 9, 22),
        generated_at=datetime(2026, 9, 22, 21, 0),
        weights_used={},
    )
    brief._persist_portfolio_snapshot(
        client, "https://db.example/rest/v1", {"apikey": "k"}, 5, run, _fake_snap()
    )
    posts = [c for c in client.calls if c[0] == "post"]
    deletes = [c for c in client.calls if c[0] == "delete"]

    # Snapshot upserts by run_date (one entry per day, overwritten in place).
    assert posts[0][1].endswith("/portfolio_snapshots?on_conflict=run_date")
    assert posts[0][2]["run_id"] == 5
    assert posts[0][2]["net_worth_cad"] == 60000.0
    assert posts[1][1].endswith("/portfolio_snapshot_items?on_conflict=snapshot_id,account,ticker")
    items = posts[1][2]
    assert len(items) == 2
    assert items[0]["snapshot_id"] == 7 and items[0]["ticker"] == "MU.NE"
    assert items[0]["day_change_cad"] == 110.0 and items[0]["value_cad"] == 4500.0

    # Stale items pruned so a same-day overwrite never leaves old positions.
    assert any("snapshot_id=eq.7&ticker=not.in.(MU.NE,MSFT.NE)" in url for _, url, _ in deletes)


def test_persist_trade_plans_upserts_and_prunes():
    from datetime import date, datetime

    client = _CapClient()
    run = brief.BriefRun(
        run_date=date(2026, 9, 22),
        generated_at=datetime(2026, 9, 22, 21, 0),
        weights_used={},
    )
    plans = [
        {
            "ticker": "nvda",
            "action": "Buy",
            "price": "100.50",
            "currency": "USD",
            "entry_low": 98.0,
            "entry_high": 100.0,
            "stop": 95.0,
            "target_1": 110.0,
            "target_2": 115.0,
            "rr": 2.0,
            "suggested_shares": 12,
            "suggested_value_cad": 1688.4,
            "risk_cad": 84.0,
            "risk_budget_cad": 1000.0,
            "warnings": ["Earnings in 3d"],
            "notes": ["Size capped by max position."],
        },
        {"ticker": "MSFT", "action": "Trim", "suggested_shares": 5},
    ]
    brief._persist_trade_plans(
        client, "https://db.example/rest/v1", {"apikey": "k"}, run, 9, plans
    )
    posts = [c for c in client.calls if c[0] == "post"]
    deletes = [c for c in client.calls if c[0] == "delete"]

    assert len(posts) == 1
    assert posts[0][1].endswith("/trade_plans?on_conflict=run_id,ticker")
    payloads = posts[0][2]
    assert [p["ticker"] for p in payloads] == ["NVDA", "MSFT"]
    assert [p["rank"] for p in payloads] == [1, 2]
    assert payloads[0]["run_id"] == 9
    assert payloads[0]["run_date"] == "2026-09-22"
    assert payloads[0]["price"] == 100.5
    assert payloads[0]["suggested_shares"] == 12
    assert payloads[0]["suggested_value_cad"] == 1688.4
    assert payloads[0]["warnings"] == ["Earnings in 3d"]
    assert payloads[0]["notes"] == ["Size capped by max position."]
    assert payloads[1]["suggested_value_cad"] == 0.0
    assert any(
        "trade_plans?run_id=eq.9&ticker=not.in.(NVDA,MSFT)" in url
        for _, url, _ in deletes
    )


def test_persist_trade_plans_clears_when_empty():
    from datetime import date, datetime

    client = _CapClient()
    run = brief.BriefRun(
        run_date=date(2026, 9, 22),
        generated_at=datetime(2026, 9, 22, 21, 0),
        weights_used={},
    )
    brief._persist_trade_plans(
        client, "https://db.example/rest/v1", {"apikey": "k"}, run, 9, []
    )
    assert not [c for c in client.calls if c[0] == "post"]
    deletes = [c for c in client.calls if c[0] == "delete"]
    assert len(deletes) == 1
    assert deletes[0][1].endswith("/trade_plans?run_id=eq.9")


def test_fetch_trade_plans_reads_run_date_from_supabase(monkeypatch):
    import sys
    import types

    captured = {}

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return [
                {
                    "ticker": "NVDA",
                    "action": "Buy",
                    "run_date": "2026-09-22",
                    "rank": 1,
                },
                "not-a-row",
            ]

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, headers=None):
            captured["url"] = url
            captured["headers"] = headers
            return FakeResp()

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.Client = FakeClient
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    monkeypatch.setattr(
        brief, "_supabase_rest_config", lambda: ("https://db.example/rest/v1", "k")
    )

    rows = brief.fetch_trade_plans("2026-09-22")
    assert [row["ticker"] for row in rows] == ["NVDA"]
    assert captured["url"] == (
        "https://db.example/rest/v1/trade_plans"
        "?select=*&run_date=eq.2026-09-22&order=rank.asc,ticker.asc"
    )
    assert captured["headers"] == {"apikey": "k", "Accept": "application/json"}


def test_fetch_trade_plans_returns_empty_without_config_or_on_error(monkeypatch):
    monkeypatch.setattr(brief, "_supabase_rest_config", lambda: ("", ""))
    assert brief.fetch_trade_plans(date(2026, 9, 22)) == []

    import sys
    import types

    class FailingClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, headers=None):
            raise RuntimeError("offline")

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.Client = FailingClient
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    monkeypatch.setattr(
        brief, "_supabase_rest_config", lambda: ("https://db.example/rest/v1", "k")
    )
    assert brief.fetch_trade_plans(date(2026, 9, 22)) == []
    assert brief.fetch_trade_plans("not-a-date") == []


def test_persist_to_supabase_isolates_trade_plan_failure(monkeypatch, memory_db):
    from datetime import date, datetime

    run = brief.BriefRun(
        run_date=date(2026, 9, 22),
        generated_at=datetime(2026, 9, 22, 21, 0),
        weights_used={},
    )
    monkeypatch.setenv("DATABASE_URL", "postgresql://example/db")
    monkeypatch.setattr(
        brief,
        "_supabase_rest_config",
        lambda: ("https://db.example/rest/v1", "k"),
    )
    monkeypatch.setattr(brief, "_load_portfolio_snapshot", lambda *a: _fake_snap())
    monkeypatch.setattr(brief, "_persist_portfolio_snapshot", lambda *a, **k: None)
    monkeypatch.setattr(
        brief, "persist_price_bars_to_supabase", lambda *a, **k: 0
    )
    monkeypatch.setattr(
        brief,
        "_persist_trade_plans",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("missing table")),
    )

    class Client:
        def __init__(self, *a, **k):
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json=None, headers=None):
            self.calls.append(("post", url, json))
            if url.endswith("/brief_runs?on_conflict=run_date"):
                return _CapResp([{"id": 42}])
            return _CapResp([])

        def get(self, url, headers=None):
            return _CapResp([])

        def delete(self, url, headers=None):
            self.calls.append(("delete", url, None))
            return _CapResp([])

    import sys
    import types

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.Client = lambda *a, **k: Client()
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    assert brief.persist_to_supabase(run, plans=[{"ticker": "NVDA"}]) is True


def test_build_plans_for_snapshot_uses_snapshot_context(monkeypatch):
    from src import planning

    snap = {
        "net_worth": 100_000.0,
        "cash": 50_000.0,
        "fx_usd_cad": 1.35,
        "rows": [],
    }
    ctx = planning.PlanContext(net_worth_cad=100_000.0, cash_cad=50_000.0)
    seen = {}

    def fake_build_context(given, **kwargs):
        seen["snap"] = given
        return ctx

    def fake_plans(run, *, limit=5, context=None):
        seen["run"] = run
        seen["limit"] = limit
        seen["context"] = context
        return ["plan-1"]

    monkeypatch.setattr(planning, "build_context", fake_build_context)
    monkeypatch.setattr(planning, "plans_for_brief", fake_plans)

    from datetime import date, datetime

    run = brief.BriefRun(
        run_date=date(2026, 9, 22),
        generated_at=datetime(2026, 9, 22, 21, 0),
        weights_used={},
    )
    plans = brief._build_plans_for_snapshot(run, snap)
    assert plans == ["plan-1"]
    assert seen["snap"] is snap
    assert seen["run"] is run
    assert seen["limit"] == 5
    assert seen["context"] is ctx


def test_persist_to_supabase_writes_trade_plans(monkeypatch, memory_db):
    from datetime import date, datetime

    run = brief.BriefRun(
        run_date=date(2026, 9, 22),
        generated_at=datetime(2026, 9, 22, 21, 0),
        weights_used={},
    )
    monkeypatch.setenv("DATABASE_URL", "postgresql://example/db")
    monkeypatch.setattr(
        brief,
        "_supabase_rest_config",
        lambda: ("https://db.example/rest/v1", "k"),
    )
    monkeypatch.setattr(brief, "_load_portfolio_snapshot", lambda *a: _fake_snap())
    monkeypatch.setattr(brief, "_persist_portfolio_snapshot", lambda *a, **k: None)
    monkeypatch.setattr(
        brief, "persist_price_bars_to_supabase", lambda *a, **k: 0
    )

    class Client:
        def __init__(self, *a, **k):
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json=None, headers=None):
            self.calls.append(("post", url, json))
            if url.endswith("/brief_runs?on_conflict=run_date"):
                return _CapResp([{"id": 42}])
            return _CapResp([])

        def get(self, url, headers=None):
            return _CapResp([])

        def delete(self, url, headers=None):
            self.calls.append(("delete", url, None))
            return _CapResp([])

    client = Client()
    import sys
    import types

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.Client = lambda *a, **k: client
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    plans = [{"ticker": "NVDA", "action": "Buy", "suggested_shares": 3}]
    assert brief.persist_to_supabase(run, plans=plans) is True
    posts = [c for c in client.calls if c[0] == "post"]
    plan_posts = [c for c in posts if "trade_plans?on_conflict=run_id,ticker" in c[1]]
    assert len(plan_posts) == 1
    payload = plan_posts[0][2][0]
    assert payload["run_id"] == 42
    assert payload["ticker"] == "NVDA"
    assert payload["rank"] == 1
    assert any("trade_plans?run_id=eq.42" in c[1] for c in client.calls if c[0] == "delete")


def test_upsert_holdings_prunes_sold(monkeypatch, memory_db):
    from src.ledger import Ledger

    ledger = Ledger()
    acc = ledger.ensure_account("CAD", "CAD")
    ledger.record_buy(acc, "MU.NE", 100, 40.0, currency="CAD")

    deleted_urls = []

    class Client:
        def post(self, url, json=None, headers=None):
            return _CapResp([])

        def get(self, url, headers=None):
            return _CapResp([{"account": "CAD", "ticker": "VINTAGE.TO"}, {"account": "USD"}])

        def delete(self, url, headers=None):
            deleted_urls.append(url)
            return _CapResp([])

    brief._upsert_portfolio_holdings(
        Client(), "https://db.example/rest/v1", {"apikey": "k"}, _fake_snap()
    )
    # Keeps MU.NE, prunes the stale VINTAGE.TO (and wipes the empty USD account).
    assert any("not.in.(MU.NE)" in u for u in deleted_urls)
    assert any("account=eq.USD" in u and "not.in" not in u for u in deleted_urls)


def test_upsert_holdings_fresh_ci_does_not_wipe_remote_mirror():
    """A fresh CI runner has no real accounts; portfolio.load() fabricates
    USD/CAD placeholders. Those must never be mirrored (they would zero the
    remote cash baseline) and the pruning pass must never run."""
    client = _CapClient()
    brief._upsert_portfolio_holdings(
        client,
        "https://db.example/rest/v1",
        {"apikey": "k"},
        {"rows": [], "fx_usd_cad": 1.35},
    )
    assert client.calls == []


def test_upsert_holdings_fresh_ci_seeds_holdings_without_deleting():
    client = _CapClient()
    brief._upsert_portfolio_holdings(
        client, "https://db.example/rest/v1", {"apikey": "k"}, _fake_snap()
    )
    posts = [c for c in client.calls if c[0] == "post"]
    deletes = [c for c in client.calls if c[0] == "delete"]
    assert deletes == []
    # Holdings are re-seeded from the rebuilt snapshot; accounts are not
    # overwritten with zero placeholders.
    assert len(posts) == 1
    assert posts[0][1].endswith("/portfolio_holdings?on_conflict=account,ticker")
    assert {p["ticker"] for p in posts[0][2]} == {"MU.NE", "MSFT.NE"}
    assert not any("portfolio_accounts" in url for _, url, _ in posts)


def test_upsert_ledger_mirrors_transactions_lots_and_dividends():
    from src.ledger import Ledger

    ledger = Ledger()
    usd = ledger.ensure_account("USD", "USD")
    ledger.record_deposit(usd, 5000, "USD", "2026-01-01")
    ledger.record_buy(usd, "AAPL", 10, 100, currency="USD", trade_date="2026-01-02")
    ledger.record_sell("USD", "AAPL", 4, 150, currency="USD", trade_date="2026-02-01")
    ledger.record_dividend(
        "USD", "AAPL", 6, 0.5, currency="USD", pay_date="2026-03-01"
    )

    client = _CapClient()
    brief._upsert_ledger(
        client, "https://db.example/rest/v1", {"apikey": "k"}, {"fx_usd_cad": 1.25}
    )

    posts = {
        url.split("/")[-1].split("?")[0]: payload
        for method, url, payload in client.calls
        if method == "post"
    }

    txns = posts["ledger_transactions"]
    assert {t["type"] for t in txns} == {"deposit", "buy", "sell", "dividend"}
    buy = next(t for t in txns if t["type"] == "buy")
    assert buy["ledger_id"].startswith("USD:txn:")
    assert buy["ticker"] == "AAPL" and buy["quantity"] == 10.0
    assert buy["price"] == 100.0 and buy["cash_delta"] == -1000.0

    lots = posts["ledger_lots"]
    assert len(lots) == 1
    assert lots[0]["remaining_quantity"] == 6.0
    assert lots[0]["remaining_cost_basis"] == 600.0
    assert lots[0]["remaining_cost_basis_cad"] == 750.0  # USD lot × 1.25

    disposals = posts["ledger_disposals"]
    assert len(disposals) == 1
    assert disposals[0]["realized_pnl"] == 200.0
    assert disposals[0]["sell_ledger_id"].startswith("USD:txn:")

    dividends = posts["ledger_dividends"]
    assert len(dividends) == 1
    assert dividends[0]["net"] == 3.0 and dividends[0]["pay_date"] == "2026-03-01"


def test_upsert_ledger_skips_without_local_accounts():
    client = _CapClient()
    brief._upsert_ledger(
        client, "https://db.example/rest/v1", {"apikey": "k"}, {"fx_usd_cad": 1.25}
    )
    assert client.calls == []


def test_remote_derived_snapshot_rebuilds(monkeypatch):
    """CI path: no local holdings, rebuild the snapshot from remote tables."""
    from src import brief as b

    class Rec:
        def __init__(self, json):
            self._json = json

        def raise_for_status(self):
            pass

        def json(self):
            return self._json

    def fake_get(url, headers=None):
        if "/portfolio_accounts?select=" in url:
            return Rec(
                [
                    {"account": "CAD", "cash": 5000.0, "initial_cash": 10000.0},
                    {"account": "USD", "cash": 1000.0, "initial_cash": 2000.0},
                ]
            )
        return Rec([{"account": "CAD", "ticker": "MU.NE", "shares": 100, "avg_price": 40.0}])

    class FakeClient:
        def get(self, url, headers=None):
            return fake_get(url, headers)

    monkeypatch.setattr(b.data_client, "get_usd_to_cad", lambda: 1.35)
    monkeypatch.setattr(
        b.data_client, "get_current_prices_batch", lambda tks: {"MU.NE": (45.0, 43.5)}
    )
    snap = b._remote_derived_snapshot(FakeClient(), "https://db.example/rest/v1", {})
    assert snap is not None
    assert snap["rows"][0]["ticker"] == "MU.NE"
    assert snap["rows"][0]["value_cad"] == 4500.0
    assert snap["cash"] == pytest.approx(5000.0 + 1000.0 * 1.35)
    assert snap["net_worth"] == pytest.approx(4500.0 + 5000.0 + 1350.0)
    assert snap["all_time_cad"] == pytest.approx(snap["net_worth"] - 10000.0 - 2000.0 * 1.35)


def test_remote_derived_snapshot_none_when_empty(monkeypatch):
    from src import brief as b

    class Rec:
        def raise_for_status(self):
            pass

        def json(self):
            return []

    class FakeClient:
        def get(self, url, headers=None):
            return Rec()

    assert b._remote_derived_snapshot(FakeClient(), "https://db.example/rest/v1", {}) is None


def test_fetch_remote_portfolio_snapshot_mapping(monkeypatch):
    import sys
    import types

    monkeypatch.setattr(brief, "_supabase_rest_config", lambda: ("https://db.example/rest/v1", "k"))

    snapshots_resp = [
        {
            "id": 7,
            "net_worth_cad": 60000,
            "invested_cad": 5140,
            "cash_cad": 54860,
            "cost_cad": 4600,
            "day_change_cad": 150,
            "day_pct": 3.0,
            "return_pct": 11.7,
            "return_cad": 540,
            "all_time_pct": 9.0,
            "all_time_cad": 5000,
            "fx_usd_cad": 1.36,
        }
    ]
    items_resp = [
        {
            "ticker": "MU.NE",
            "account": "CAD",
            "shares": 100,
            "avg_price": 40.0,
            "price": 45.0,
            "day_change_pct": 2.5,
            "day_change_cad": 110.0,
            "value_cad": 4500.0,
            "return_pct": 12.5,
            "return_cad": 500.0,
        },
    ]

    class CapturingClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def get(self, url, headers=None):
            if "/portfolio_snapshots?" in url:
                assert "portfolio_snapshot_items(" not in url  # no embed
                return _CapResp(snapshots_resp)
            assert "snapshot_id=eq.7&order=value_cad.desc" in url
            return _CapResp(items_resp)

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.Client = CapturingClient
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    snap = brief.fetch_remote_portfolio_snapshot()
    assert snap is not None
    assert snap["net_worth"] == 60000 and snap["day_chg"] == 150
    assert snap["rows"][0]["ticker"] == "MU.NE"
    assert snap["rows"][0]["day_chg_cad"] == 110.0
    assert snap["fx_usd_cad"] == 1.36


def test_fetch_remote_portfolio_snapshot_unconfigured(monkeypatch):
    monkeypatch.setattr(brief, "_supabase_rest_config", lambda: ("", ""))
    assert brief.fetch_remote_portfolio_snapshot() is None


def _rec(json_):
    class Rec:
        def raise_for_status(self):
            pass

        def json(self):
            return json_

    return Rec()


def test_remote_derived_snapshot_recovers_missing_cash_baseline(monkeypatch):
    """Holdings mirrored but portfolio_accounts empty: cash/all-time must come
    from history instead of reporting the whole net worth as an all-time gain."""
    from src import brief as b

    history = [
        {
            "run_date": "2026-09-23",
            "net_worth_cad": 58288.86,
            "cash_cad": 27353.03,
            "all_time_cad": 5324.18,
        }
    ]

    def fake_get(url, headers=None):
        if "/portfolio_accounts?select=" in url:
            return _rec([])
        if "/portfolio_snapshots?" in url:
            return _rec(history)
        return _rec([{"account": "CAD", "ticker": "MU.NE", "shares": 100, "avg_price": 40.0}])

    class FakeClient:
        def get(self, url, headers=None):
            return fake_get(url, headers)

    monkeypatch.setattr(b.data_client, "get_usd_to_cad", lambda: 1.35)
    monkeypatch.setattr(
        b.data_client, "get_current_prices_batch", lambda tks: {"MU.NE": (45.0, 43.5)}
    )
    snap = b._remote_derived_snapshot(FakeClient(), "https://db.example/rest/v1", {})
    assert snap is not None
    assert snap["cash"] == pytest.approx(27353.03)
    assert snap["net_worth"] == pytest.approx(4500.0 + 27353.03)
    initial = 58288.86 - 5324.18
    assert snap["all_time_cad"] == pytest.approx(snap["net_worth"] - initial)
    assert snap["all_time_cad"] < snap["net_worth"]  # never the whole portfolio


def test_remote_derived_snapshot_all_time_zero_without_baseline(monkeypatch):
    """No accounts and no usable history: all-time must be 0, not net worth."""
    from src import brief as b

    def fake_get(url, headers=None):
        if "/portfolio_accounts?select=" in url:
            return _rec([{"account": "CAD", "cash": 100.0, "initial_cash": 0.0}])
        if "/portfolio_snapshots?" in url:
            return _rec([])
        return _rec([{"account": "CAD", "ticker": "MU.NE", "shares": 100, "avg_price": 40.0}])

    class FakeClient:
        def get(self, url, headers=None):
            return fake_get(url, headers)

    monkeypatch.setattr(b.data_client, "get_usd_to_cad", lambda: 1.0)
    monkeypatch.setattr(
        b.data_client, "get_current_prices_batch", lambda tks: {"MU.NE": (45.0, 43.5)}
    )
    snap = b._remote_derived_snapshot(FakeClient(), "https://db.example/rest/v1", {})
    assert snap["all_time_cad"] == 0.0
    assert snap["all_time_pct"] == 0.0


def test_remote_derived_snapshot_returns_none_for_wiped_mirror():
    """A wiped mirror (account rows zeroed, holdings pruned) is 'unknown', not
    a genuine cash-only portfolio, so the history fallback can rebuild it."""
    from src import brief as b

    def fake_get(url, headers=None):
        if "/portfolio_accounts?select=" in url:
            return _rec(
                [
                    {"account": "CAD", "cash": 0.0, "initial_cash": 0.0},
                    {"account": "USD", "cash": 0.0, "initial_cash": 0.0},
                ]
            )
        return _rec([])

    class FakeClient:
        def get(self, url, headers=None):
            return fake_get(url, headers)

    assert b._remote_derived_snapshot(FakeClient(), "https://db.example/rest/v1", {}) is None


def test_remote_derived_snapshot_allows_genuine_cash_only_portfolio(monkeypatch):
    """No holdings but real cash is a valid cash-only portfolio, not a wipe."""
    from src import brief as b

    def fake_get(url, headers=None):
        if "/portfolio_accounts?select=" in url:
            return _rec([{"account": "CAD", "cash": 5000.0, "initial_cash": 10000.0}])
        return _rec([])

    class FakeClient:
        def get(self, url, headers=None):
            return fake_get(url, headers)

    monkeypatch.setattr(b.data_client, "get_usd_to_cad", lambda: 1.0)
    monkeypatch.setattr(b.data_client, "get_current_prices_batch", lambda tks: {})
    snap = b._remote_derived_snapshot(FakeClient(), "https://db.example/rest/v1", {})
    assert snap is not None
    assert snap["rows"] == []
    assert snap["cash"] == 5000.0
    assert snap["net_worth"] == 5000.0


def test_fetch_remote_portfolio_snapshot_skips_baselineless_row(monkeypatch):
    """A snapshot written while portfolio_accounts was empty (cash 0 and
    all_time == net worth) must not be emailed when a good row exists."""
    import sys
    import types

    monkeypatch.setattr(brief, "_supabase_rest_config", lambda: ("https://db.example/rest/v1", "k"))

    snapshots_resp = [
        {
            "id": 12,
            "net_worth_cad": 30685.39,
            "invested_cad": 30685.39,
            "cash_cad": 0.0,
            "cost_cad": 29121.26,
            "day_change_cad": 40.0,
            "day_pct": 0.13,
            "return_pct": 5.4,
            "return_cad": 1564.13,
            "all_time_pct": 0.0,
            "all_time_cad": 30685.39,
            "fx_usd_cad": 1.4188,
        },
        {
            "id": 15,
            "net_worth_cad": 58152.63,
            "invested_cad": 31034.46,
            "cash_cad": 27118.17,
            "cost_cad": 29375.27,
            "day_change_cad": 92.83,
            "day_pct": 0.30,
            "return_pct": 5.65,
            "return_cad": 1659.19,
            "all_time_pct": 9.75,
            "all_time_cad": 5168.00,
            "fx_usd_cad": 1.4198,
        },
    ]

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def get(self, url, headers=None):
            if "/portfolio_snapshots?" in url:
                return _CapResp(snapshots_resp)
            if "snapshot_id=eq.12" in url:
                return _CapResp(
                    [
                        {
                            "ticker": "MU.NE",
                            "account": "CAD",
                            "shares": 29,
                            "avg_price": 38.09,
                            "price": 47.05,
                            "day_change_pct": 0.92,
                            "day_change_cad": 12.4,
                            "value_cad": 1364.45,
                            "return_pct": 23.52,
                            "return_cad": 260.4,
                        }
                    ]
                )
            assert "snapshot_id=eq.15&order=value_cad.desc" in url
            return _CapResp(
                [
                    {
                        "ticker": "KILO-B.TO",
                        "account": "CAD",
                        "shares": 87,
                        "avg_price": 65.58,
                        "price": 70.06,
                        "day_change_pct": 0.20,
                        "day_change_cad": 12.18,
                        "value_cad": 6095.22,
                        "return_pct": 6.83,
                        "return_cad": 389.76,
                    }
                ]
            )

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.Client = FakeClient
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    snap = brief.fetch_remote_portfolio_snapshot()
    assert snap is not None
    assert snap["net_worth"] == pytest.approx(58152.63)
    assert snap["cash"] == pytest.approx(27118.17)
    assert snap["all_time_cad"] == pytest.approx(5168.00)
    assert snap["rows"][0]["ticker"] == "KILO-B.TO"
