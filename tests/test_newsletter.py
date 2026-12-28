"""Tests for the daily email newsletter module (hermetic — no SMTP/network)."""

from datetime import date, datetime

import pytest

from src import newsletter
from src.database import db, init_db

from src.brief import TickerScore, BriefRun


@pytest.fixture(autouse=True)
def fresh_db():
    """Keep the investment-plan profile lookup off the real data/portfolio.db."""
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db()
    yield
    db.close()
    db.init(original)


def _fake_run() -> BriefRun:
    return BriefRun(
        run_date=date(2026, 9, 14),
        generated_at=datetime(2026, 9, 14, 21, 30),
        weights_used={"sentiment": 0.25, "technical": 0.25, "ml_pred": 0.25, "analyst": 0.25},
        market={
            "indices": {
                "S&P 500": {"close": 5500.0, "chg_pct": 0.85},
                "NASDAQ": {"close": 18500.0, "chg_pct": -0.4},
            },
            "news": [{"title": "Rates steady", "publisher": "Reuters", "link": ""}],
        },
        scores=[
            TickerScore(
                ticker="MSFT",
                composite=42.0,
                sentiment=30.0,
                technical=40.0,
                ml_pred=50.0,
                analyst=50.0,
                top_headline="MSFT cloud grows",
                analyst_breakdown="10 bull, 1 hold, 0 bear, 11 total",
                signal_agreement="High agreement",
                recommendation="Add / accumulate",
                price=400,
                day_change_pct=1.2,
            ),
            TickerScore(
                ticker="VCE.TO",
                composite=-45.0,
                sentiment=0.0,
                technical=-30.0,
                ml_pred=-60.0,
                analyst=0.0,
                anomaly_flag=True,
                anomaly_detail="Unusual activity in VCE.TO (1 day):\n  2026-05-06: vol z=2.8",
                signal_agreement="Conflicted",
                recommendation="Reduce / consider trimming",
                portfolio_weight=16.0,
                price=76.9,
                day_change_pct=-2.1,
            ),
            TickerScore(
                ticker="WATCHX",
                composite=5.0,
                sentiment=5.0,
                technical=0.0,
                ml_pred=0.0,
                analyst=10.0,
                signal_agreement="Moderate",
                recommendation="Hold / watch",
                price=10.0,
                day_change_pct=0.0,
            ),
        ],
    )


def _fake_snapshot() -> dict:
    return {
        "rows": [
            {
                "ticker": "VCE.TO",
                "account": "CAD",
                "shares": 50,
                "avg_price": 70.0,
                "price": 76.9,
                "day_pct": -2.1,
                "day_chg_cad": -82.0,
                "value_cad": 3845.0,
                "return_pct": 9.9,
                "return_cad": 345.0,
            },
        ],
        "net_worth": 50000.0,
        "invested": 3845.0,
        "cash": 46155.0,
        "cost": 3500.0,
        "day_chg": -82.0,
        "day_pct": -0.16,
        "return_pct": 9.9,
        "return_cad": 345.0,
        "all_time_pct": 8.1,
        "all_time_cad": 3750.0,
        "fx_usd_cad": 1.36,
    }


def _fake_funds() -> dict:
    return {
        "MSFT": {
            "formatted_market_cap": "2.50B",
            "trailingPE": "30.10",
            "forwardPE": "28.00",
            "priceToBook": "12.00",
            "dividendYield": "0.80%",
            "fiftyTwoWeekHigh": "420.00",
            "fiftyTwoWeekLow": "300.00",
            "targetMeanPrice": "450.00",
        },
    }


def _fake_top_buys() -> dict:
    return {
        "run": {
            "run_date": "2026-09-14",
            "universe": "sp500",
            "narrative": "### MSFT\n**Quality** compounder.\n- Durable moat\n- Reasonable PEG",
        },
        "picks": [
            {
                "rank": 1,
                "symbol": "MSFT",
                "company": "Microsoft",
                "sector": "Technology",
                "price": 400.0,
                "target": 450.0,
                "upside": 0.125,
                "score": 78.0,
                "verdict": "Strong Buy",
                "tags": ["Quality", "Revisions up"],
                "score_reasons": ["Strong ROE and margins", "Reasonable PEG"],
                "risk_flags": ["high beta"],
            },
            {
                "rank": 2,
                "symbol": "JPM",
                "company": "JPMorgan",
                "sector": "Financials",
                "price": 200.0,
                "target": 220.0,
                "upside": 0.10,
                "score": 66.0,
                "verdict": "Buy",
                "tags": ["Value"],
                "score_reasons": ["Cheap on tangible book"],
                "risk_flags": [],
            },
        ],
    }


def _fake_stock_status() -> dict:
    return {
        "run": {"run_date": "2026-09-14", "universe": "US, Canada"},
        "rows": [
            {
                "group_name": "US", "rank": 1, "symbol": "NVDA",
                "company": "NVIDIA", "currency": "USD", "price": 180.0,
                "day_pct": 2.5, "market_cap": 4.4e12, "from_ath_pct": -8.0,
                "upside_pct": 25.0, "consensus": "Strong Buy",
            },
            {
                "group_name": "US", "rank": 2, "symbol": "MSFT",
                "company": "Microsoft", "currency": "USD", "price": 400.0,
                "day_pct": 0.4, "market_cap": 3.0e12, "from_ath_pct": -12.5,
                "upside_pct": 12.0, "consensus": "Buy",
            },
            {
                "group_name": "Canada", "rank": 1, "symbol": "RY.TO",
                "company": "Royal Bank", "currency": "CAD", "price": 180.0,
                "day_pct": -0.3, "market_cap": 2.5e11, "from_ath_pct": -4.0,
                "upside_pct": 8.0, "consensus": "Hold",
            },
        ],
    }


# ---------------------------------------------------------------------------
# Bucketing + rendering
# ---------------------------------------------------------------------------


def test_classify_buckets():
    b = newsletter._classify(_fake_run())
    assert len(b["buys"]) == 1 and b["buys"][0]["ticker"] == "MSFT"
    assert len(b["alerts"]) == 1 and b["alerts"][0]["ticker"] == "VCE.TO"
    assert len(b["watch"]) == 1 and b["watch"][0]["ticker"] == "WATCHX"
    assert len(b["invested"]) == 1 and b["invested"][0]["ticker"] == "VCE.TO"


def test_plan_brief_and_newsletter_surface_events(monkeypatch):
    run = _fake_run()
    run.events = [
        {
            "date": "2026-09-15",
            "ticker": "MSFT",
            "flag": "earnings in 2 days",
            "detail": "Scheduled earnings release",
        },
        {
            "date": "2026-09-17",
            "ticker": None,
            "flag": "FOMC in 3 days",
            "detail": "FOMC rate decision",
        },
    ]
    html = newsletter.render_email(run, _fake_snapshot(), _fake_funds())
    assert "Upcoming Events" in html
    assert "earnings in 2 days" in html
    assert "FOMC in 3 days" in html
    assert "MSFT" in html

    empty = _fake_run()
    assert "Upcoming Events" not in newsletter.render_email(
        empty, _fake_snapshot(), _fake_funds()
    )


def test_render_email_contains_sections():
    html = newsletter.render_email(
        _fake_run(),
        _fake_snapshot(),
        _fake_funds(),
        company_news={"MSFT": [{"title": "MSFT up", "link": ""}]},
    )
    assert "Executive Summary" in html
    assert "Market Snapshot" in html
    assert "Top Stocks To Consider" in html
    assert "Watch Out" in html
    assert "Valuation Snapshot" in html
    assert "Company News" in html
    assert "MSFT" in html
    assert "VCE.TO" in html
    assert "informational purposes only" in html


def test_render_email_enriches_market_headlines():
    run = _fake_run()
    news_items = [
        {
            "title": "Chip & AI stocks rally",
            "publisher": "Reuters",
            "link": "https://example.com/chips",
            "summary": "Semis led the <b>market</b> higher.",
            "published_at": "2026-09-14T12:00:00Z",
        }
    ]
    for publisher in ("Reuters", "Wire", "Other"):
        for n in range(1, 4):
            news_items.append(
                {
                    "title": f"{publisher} story {n}",
                    "publisher": publisher,
                    "link": f"https://example.com/{publisher.lower()}/{n}",
                }
            )
    run.market["news"] = news_items
    html = newsletter.render_email(run, _fake_snapshot(), _fake_funds())
    assert "https://example.com/chips" in html
    assert "Chip &amp; AI stocks rally" in html
    assert "Semis led the market higher." in html
    assert "Reuters" in html
    assert "Wire story 1" in html
    assert "Other story 1" in html
    assert "Wire story 3" not in html  # 2 per publisher fills the 6-headline cap


def test_render_email_empty_data():
    run = BriefRun(run_date=date(2026, 9, 14), generated_at=datetime.now(), weights_used={})
    snap = {k: v for k, v in _fake_snapshot().items()}
    snap["rows"] = []
    html = newsletter.render_email(run, snap, {})
    assert "No equity positions" in html


def test_render_email_includes_top_buys_section():
    html = newsletter.render_email(
        _fake_run(), _fake_snapshot(), _fake_funds(), top_buys=_fake_top_buys()
    )
    assert "Top Buys — Multi-Factor Screen" in html
    assert "Avg Score" in html and "72/100" in html
    assert "Strong Buy" in html
    assert "Strong ROE and margins" in html
    assert "high beta" in html
    assert "AI Investment Case" in html
    assert "Durable moat" in html
    assert "**" not in html  # light Markdown stripped for email


def test_render_email_omits_top_buys_when_empty():
    html = newsletter.render_email(_fake_run(), _fake_snapshot(), _fake_funds())
    assert "Top Buys — Multi-Factor Screen" not in html


def test_render_email_includes_stock_status_section():
    html = newsletter.render_email(
        _fake_run(), _fake_snapshot(), _fake_funds(),
        stock_status=_fake_stock_status(),
    )
    assert "Market Leaders — Stock Status" in html
    assert "Avg From ATH" in html and "-8%" in html
    assert "Avg Upside" in html and "+15%" in html
    assert "NVDA" in html and "RY.TO" in html
    assert "$4.4T" in html
    assert "Strong Buy" in html
    assert "Canada" in html
    assert "highest intraday price on record" in html


def test_render_email_omits_stock_status_when_empty():
    html = newsletter.render_email(_fake_run(), _fake_snapshot(), _fake_funds())
    assert "Market Leaders — Stock Status" not in html


def test_render_email_includes_track_record_section():
    html = newsletter.render_email(
        _fake_run(),
        _fake_snapshot(),
        _fake_funds(),
        track_record_summary={
            "horizon_days": 30,
            "observations": 42,
            "hit_rate": 55.5,
            "mean_excess_pct": 1.25,
            "ic": 0.08,
            "sample_warning": False,
        },
    )
    assert "Track Record — Rolling Signal Quality" in html
    assert "42" in html
    assert "55.5%" in html
    assert "not to over-fit" in html


def test_render_email_omits_track_record_when_empty():
    html = newsletter.render_email(_fake_run(), _fake_snapshot(), _fake_funds())
    assert "Track Record — Rolling Signal Quality" not in html


def test_render_email_includes_investment_plan():
    plan = "## Market Read\nLeaders are **8%** below ATH.\n\n| Tranche | Amount |\n|---|---|\n| 1 | $1,000 |"
    html = newsletter.render_email(
        _fake_run(), _fake_snapshot(), _fake_funds(), investment_plan_markdown=plan
    )
    assert "Investment Plan — AI Allocation" in html
    assert "Market Read" in html
    assert "<strong>8%</strong>" in html  # Markdown rendered, not stripped
    assert "<table>" in html
    assert "not personalised financial advice" in html
    assert "## Market Read" not in html


def test_render_email_omits_investment_plan_when_empty():
    html = newsletter.render_email(_fake_run(), _fake_snapshot(), _fake_funds())
    assert "Investment Plan — AI Allocation" not in html


def test_markdown_to_html_escapes_raw_html():
    out = newsletter._markdown_to_html("**bold** <script>alert(1)</script>")
    assert "<strong>bold</strong>" in out
    assert "<script>" not in out


def test_exec_summary_rules_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    text = newsletter._exec_summary(_fake_run(), {"indices": {}, "news": []}, _fake_snapshot())
    assert "MSFT" in text and "VCE.TO" in text


def test_recipients_default(monkeypatch):
    monkeypatch.delenv("EMAIL_TO", raising=False)
    assert newsletter.recipients() == [newsletter.DEFAULT_RECIPIENT]


def test_recipients_csv(monkeypatch):
    monkeypatch.setenv("EMAIL_TO", "a@x.com, b@y.com")
    assert newsletter.recipients() == ["a@x.com", "b@y.com"]  # dict.fromkeys? no — split
    assert "b@y.com" in newsletter.recipients()


def test_fundamentals_fallback(monkeypatch):
    monkeypatch.setattr(newsletter.data_client, "get_ticker_info", lambda t: {})
    funds = newsletter._fundamentals(["MSFT", "ZZZ"])
    assert funds["MSFT"]["formatted_market_cap"] == "N/A"
    assert funds["ZZZ"]["trailingPE"] == "N/A"


def test_fundamentals_dividend_cap(monkeypatch):
    def fake_info(t):
        return {
            "marketCap": 1234e6,
            "trailingPE": 15.0,
            "dividendYield": 0.71,  # bogus CDR/ETF yield -> clamped to N/A
            "fiftyTwoWeekHigh": 12.5,
        }

    monkeypatch.setattr(newsletter.data_client, "get_ticker_info", fake_info)
    funds = newsletter._fundamentals(["ABC.TO"])
    assert funds["ABC.TO"]["dividendYield"] == "N/A"
    assert funds["ABC.TO"]["formatted_market_cap"] == "1.23B"
    assert funds["ABC.TO"]["trailingPE"] == "15.00"


def test_fund_table_flat_renders_values():
    out = newsletter._fund_table_flat(_fake_funds())
    assert "2.50B" in out and "30.10" in out and "450.00" in out
    assert "Market Cap" in out and "P/E (trailing)" in out


def test_render_email_modern_layout():
    html = newsletter.render_email(_fake_run(), _fake_snapshot(), _fake_funds())
    assert 'class="card"' in html  # rounded card container
    assert ".thead" in html  # gray header rows
    assert "prefers-color-scheme: dark" in html  # dark-mode media query
    assert "max-width: 640px" in html  # responsive media query
    assert "MIMEText" not in html


def test_rec_pill_kinds():
    assert "pill buy" in newsletter._rec_pill("Add / accumulate")
    assert "pill alert" in newsletter._rec_pill("Avoid — no position")
    assert "pill watch" in newsletter._rec_pill("Hold / watch")
    assert "pill muted" in newsletter._rec_pill(None)


def test_ticker_info_retries_on_empty(monkeypatch):
    calls = {"n": 0, "stored": None}

    class FakeTicker:
        def __init__(self, t):
            self.t = t

        @property
        def info(self):
            calls["n"] += 1
            if calls["n"] < 2:
                return {}  # simulate a transient Yahoo rate-limit
            return {"marketCap": 1e9, "trailingPE": 20.0}

    monkeypatch.setattr(newsletter.data_client, "cache_get", lambda k, ttl: None)
    monkeypatch.setattr(
        newsletter.data_client, "cache_set", lambda k, v: calls.__setitem__("stored", v)
    )
    monkeypatch.setattr(newsletter.data_client.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(newsletter.data_client.time, "sleep", lambda s: None)

    info = newsletter.data_client.get_ticker_info("ZZZ")
    assert info["marketCap"] == 1e9
    assert calls["n"] == 2  # second attempt succeeded
    assert calls["stored"]["trailingPE"] == 20.0


# ---------------------------------------------------------------------------
# Delivery
# ---------------------------------------------------------------------------


def test_send_email_with_smtp(monkeypatch):
    sent = {}

    class FakeSMTP:
        def __init__(self, *a, **k):
            self.entered = False

        def __enter__(self):
            self.entered = True
            return self

        def __exit__(self, *a):
            pass

        def ehlo(self):
            pass

        def has_extn(self, name):
            return name == "starttls"

        def starttls(self):
            pass

        def login(self, user, password):
            assert user == "me@gmail.com"
            assert password == "app-secret"

        def sendmail(self, frm, to, msg):
            sent["from"] = frm
            sent["to"] = to

    monkeypatch.setattr(newsletter.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setenv("SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "me@gmail.com")
    monkeypatch.setenv("SMTP_PASSWORD", "app-secret")
    monkeypatch.setenv("EMAIL_TO", "080.abae@gmail.com")

    assert newsletter.send_email("<html><body>hi</body></html>") is True
    assert sent["to"] == ["080.abae@gmail.com"]


def test_send_email_not_configured(monkeypatch):
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("SMTP_USER", raising=False)
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)
    assert newsletter.send_email("<html></html>") is False


def _fake_plan(ticker: str = "MSFT"):
    import pandas as pd

    from src import planning

    dates = pd.date_range("2026-01-02", periods=30, freq="B")
    history = pd.DataFrame(
        {
            "Open": [400.0] * 30,
            "High": [402.0] * 30,
            "Low": [398.0] * 30,
            "Close": [400.0] * 30,
            "Volume": [1_000_000] * 30,
        },
        index=dates,
    )
    return planning.build_trade_plan(
        ticker,
        price=400.0,
        history=history,
        currency="USD",
        fx_to_cad=1.35,
        net_worth_cad=50_000.0,
        cash_cad=10_000.0,
        conviction=40.0,
        risk={"risk_per_trade_pct": 1.0, "max_position_pct": 10.0, "min_cash_pct": 5.0},
        today=date(2026, 9, 14),
    )


def test_render_email_includes_trade_plan_section():
    html = newsletter.render_email(
        _fake_run(),
        _fake_snapshot(),
        _fake_funds(),
        trade_plans=[_fake_plan("MSFT")],
    )
    assert "Action Plan — Entry, Stop" in html
    assert "MSFT" in html
    assert "R:R" in html
    assert "Entry zone" in html


def test_render_email_omits_trade_plan_section_when_empty():
    html = newsletter.render_email(_fake_run(), _fake_snapshot(), _fake_funds())
    assert "Action Plan — Entry, Stop" not in html


def _fake_zone(ticker="NVDA"):
    from src import watchlist_zones

    return watchlist_zones.build_zone(
        ticker,
        {
            "price": 100.0,
            "currency": "USD",
            "action": "Buy",
            "entry_low": 95.0,
            "entry_high": 97.0,
            "stop": 90.0,
            "target_1": 105.0,
            "target_2": 112.0,
            "rr": 2.5,
            "accepted": True,
        },
        conviction=30.0,
    )


def test_render_email_includes_watchlist_zones_section():
    html = newsletter.render_email(
        _fake_run(),
        _fake_snapshot(),
        _fake_funds(),
        watchlist_zones=[_fake_zone("NVDA")],
    )
    assert "Watchlist — Entry Zones &amp; Buy Triggers" in html
    assert "95.00–97.00" in html
    assert "pulls back into 95.00–97.00" in html
    assert "alerts add --type entry_zone" in html


def test_render_email_omits_watchlist_zones_section_when_empty():
    html = newsletter.render_email(
        _fake_run(), _fake_snapshot(), _fake_funds(), watchlist_zones=[]
    )
    assert "Watchlist — Entry Zones &amp; Buy Triggers" not in html
    assert newsletter._watchlist_zones_section([]) == ""


def test_watchlist_zones_section_caps_rows_and_escapes():
    zones = [
        {
            "ticker": f"T{i}",
            "price": 10.0,
            "currency": "USD",
            "entry_low": 9.0,
            "entry_high": 9.5,
            "stop": 8.0,
            "target_1": 12.0,
            "target_2": None,
            "conviction": -5.0,
            "conviction_label": "watch",
            "buy_trigger": "Buy if <pullback>",
        }
        for i in range(11)
    ]
    section = newsletter._watchlist_zones_section(zones)
    assert "T9" in section
    assert "T10" not in section
    assert "+1 more watchlist name(s)" in section
    assert "&lt;pullback&gt;" in section


def test_run_newsletter_preview(monkeypatch, tmp_path):
    snapshot_calls = []
    monkeypatch.setattr(
        newsletter.portfolio,
        "log_daily_snapshot",
        lambda: snapshot_calls.append(True),
    )
    monkeypatch.setattr(newsletter.brief, "run_brief", lambda fetch_market=False: _fake_run())
    monkeypatch.setattr(newsletter.brief, "fetch_remote_portfolio_snapshot", lambda: None)
    monkeypatch.setattr(
        newsletter.portfolio, "snapshot", lambda: {k: v for k, v in _fake_snapshot().items()}
    )
    monkeypatch.setattr(newsletter.data_client, "get_ticker_info", lambda t: {})
    monkeypatch.setattr(newsletter.data_client, "get_ticker_news_batch", lambda t, limit=3: {})
    monkeypatch.setattr(newsletter.screener, "fetch_screen", lambda run_date=None: None)
    monkeypatch.setattr(
        newsletter.market_leaders, "fetch_snapshot", lambda run_date=None: None
    )
    # Keep the investment plan hermetic even if GEMINI_API_KEY is exported.
    monkeypatch.setattr(
        newsletter.investment_plan, "fetch_live_status", lambda **kwargs: None
    )
    monkeypatch.setattr(
        newsletter.investment_plan, "_gemini_or_none", lambda prompt: None
    )
    monkeypatch.setattr(
        newsletter.planning, "plans_for_brief", lambda run, limit=5: [_fake_plan("MSFT")]
    )
    monkeypatch.setattr(
        newsletter.watchlist_zones,
        "build_watchlist_zones",
        lambda limit=None: [_fake_zone("NVDA")],
    )
    monkeypatch.chdir(tmp_path)

    ok = newsletter.run_newsletter(send=False)
    assert ok is False  # preview-only path
    assert snapshot_calls == [True]
    previews = list(tmp_path.glob("data/newsletter_*.html"))
    assert len(previews) == 1
    text = previews[0].read_text()
    assert "Executive Summary" in text
    assert "Investment Plan — AI Allocation" in text
    assert "Action Plan — Entry, Stop" in text
    assert "Watchlist — Entry Zones &amp; Buy Triggers" in text
    assert "Market Read" in text


def _fake_performance_summary():
    return {
        "start": "2026-01-02",
        "end": "2026-09-14",
        "twr": 0.1032,
        "xirr": 0.1415,
        "max_drawdown": -0.0725,
        "benchmark_label": "SPY",
        "benchmark_return": 0.081,
        "excess_return": 0.0222,
        "currency_adjusted": True,
    }


def test_render_email_includes_performance_section():
    html = newsletter.render_email(
        _fake_run(),
        _fake_snapshot(),
        _fake_funds(),
        performance_summary=_fake_performance_summary(),
    )
    assert "Performance vs Benchmark" in html
    assert "+10.32%" in html
    assert "+14.15%" in html
    assert "SPY" in html
    assert "+2.22%" in html
    assert "−7.25%" in html
    assert "benchmark in CAD" in html


def test_render_email_omits_performance_section_when_empty():
    html = newsletter.render_email(_fake_run(), _fake_snapshot(), _fake_funds())
    assert "Performance vs Benchmark" not in html


def test_run_newsletter_includes_performance_when_snapshots_exist(monkeypatch, tmp_path):
    from src import performance_report
    from src.database import PortfolioSnapshot

    PortfolioSnapshot.create(
        snapshot_date="2026-01-02",
        account=None,
        net_worth_cents=100_000,
        invested_cents=100_000,
        cash_cents=0,
        cost_basis_cents=100_000,
    )
    PortfolioSnapshot.create(
        snapshot_date="2026-01-03",
        account=None,
        net_worth_cents=110_000,
        invested_cents=110_000,
        cash_cents=0,
        cost_basis_cents=100_000,
    )
    monkeypatch.setattr(newsletter.brief, "run_brief", lambda fetch_market=False: _fake_run())
    monkeypatch.setattr(newsletter.brief, "fetch_remote_portfolio_snapshot", lambda: None)
    monkeypatch.setattr(
        newsletter.portfolio, "snapshot", lambda: {k: v for k, v in _fake_snapshot().items()}
    )
    monkeypatch.setattr(newsletter.data_client, "get_ticker_info", lambda t: {})
    monkeypatch.setattr(newsletter.data_client, "get_ticker_news_batch", lambda t, limit=3: {})
    monkeypatch.setattr(newsletter.screener, "fetch_screen", lambda run_date=None: None)
    monkeypatch.setattr(
        newsletter.market_leaders, "fetch_snapshot", lambda run_date=None: None
    )
    monkeypatch.setattr(
        newsletter.investment_plan, "fetch_live_status", lambda **kwargs: None
    )
    monkeypatch.setattr(
        newsletter.investment_plan, "_gemini_or_none", lambda prompt: None
    )
    monkeypatch.setattr(
        newsletter.planning, "plans_for_brief", lambda run, limit=5: []
    )
    monkeypatch.setattr(
        newsletter.watchlist_zones, "build_watchlist_zones", lambda limit=None: []
    )
    seen = {}

    def fake_report(**kwargs):
        seen.update(kwargs)
        return {
            "start": "2026-01-02",
            "end": "2026-01-03",
            "twr": 0.10,
            "xirr": 0.10,
            "max_drawdown": 0.0,
            "benchmark": {
                "label": "XIU.TO",
                "total_return": 0.05,
                "excess_return": 0.05,
                "currency_adjusted": True,
            },
        }

    monkeypatch.setattr(performance_report, "build_performance_report", fake_report)
    monkeypatch.chdir(tmp_path)

    assert newsletter.run_newsletter(send=False) is False
    previews = list(tmp_path.glob("data/newsletter_*.html"))
    assert len(previews) == 1
    text = previews[0].read_text()
    assert "Performance vs Benchmark" in text
    assert "XIU.TO" in text
    assert "+5.00%" in text
    assert "snap" in seen
