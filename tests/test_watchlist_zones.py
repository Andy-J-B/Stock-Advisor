"""Tests for watchlist entry zones and buy triggers (P1.5)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src import alerts, planning, watchlist_zones
from src.database import (
    ALL_MODELS,
    Recommendation,
    add_to_watchlist,
    db,
    init_db,
)


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    for name in (
        "DATABASE_REST_URL",
        "SUPABASE_PUBLISHABLE_KEY",
        "SUPABASE_ANON_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _history(n: int = 30, price: float = 100.0) -> pd.DataFrame:
    dates = pd.date_range("2026-01-02", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": [price] * n,
            "High": [price + 1] * n,
            "Low": [price - 1] * n,
            "Close": [price] * n,
            "Volume": [1_000_000] * n,
        },
        index=dates,
    )


def _plan(
    ticker: str = "NVDA",
    *,
    price: float = 100.0,
    conviction: float | None = None,
    accepted: bool = True,
):
    kwargs = {
        "price": price,
        "history": _history(price=price),
        "currency": "USD",
        "fx_to_cad": 1.4,
        "net_worth_cad": 100_000.0,
        "cash_cad": 50_000.0,
        "conviction": conviction,
        "today": date(2026, 3, 2),
    }
    return planning.build_trade_plan(ticker, **kwargs, risk={"min_rr": 2.0 if accepted else 9.0})


class _FakeResponse:
    def __init__(self, payload=None, status=200):
        self.payload = [] if payload is None else payload
        self.status = status

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    def json(self):
        return self.payload


class _FakeClient:
    def __init__(self, handlers=None):
        self.handlers = list(handlers or [])
        self.calls = []

    def _handle(self, method, url, **kwargs):
        self.calls.append({"method": method, "url": url, **kwargs})
        for predicate, result in self.handlers:
            if isinstance(predicate, tuple):
                if predicate[0] != method or predicate[1] not in url:
                    continue
            elif not predicate(method, url, kwargs):
                continue
            return result() if callable(result) else result
        return _FakeResponse([])

    def get(self, url, **kwargs):
        return self._handle("get", url, **kwargs)

    def post(self, url, **kwargs):
        return self._handle("post", url, **kwargs)

    def delete(self, url, **kwargs):
        return self._handle("delete", url, **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ---------------------------------------------------------------------------
# Pure zone model / buy trigger
# ---------------------------------------------------------------------------


def test_zone_status_above_in_and_below():
    assert watchlist_zones.zone_status(110.0, 100.0, 104.0) == (
        "above",
        5.77,
    )
    assert watchlist_zones.zone_status(102.0, 100.0, 104.0) == ("in_zone", 0.0)
    assert watchlist_zones.zone_status(95.0, 100.0, 104.0) == ("below", 5.0)
    assert watchlist_zones.zone_status(None, 100.0, 104.0) == (
        "unavailable",
        None,
    )
    assert watchlist_zones.zone_status(100.0, None, 104.0) == (
        "unavailable",
        None,
    )


def test_build_zone_from_plan_and_buy_trigger():
    plan = _plan("NVDA", price=100.0, conviction=30.0)
    zone = watchlist_zones.build_zone("nvda", plan, conviction=30.0)
    assert zone.ticker == "NVDA"
    assert zone.price == pytest.approx(100.0)
    assert zone.entry_low == pytest.approx(plan.entry_low)
    assert zone.entry_high == pytest.approx(plan.entry_high)
    assert zone.stop == pytest.approx(plan.stop)
    assert zone.target_1 == pytest.approx(plan.target_1)
    assert zone.target_2 == pytest.approx(plan.target_2)
    assert zone.conviction == 30.0
    assert zone.conviction_label == "buy"
    assert zone.zone_status == "in_zone"
    assert "entry zone" in zone.buy_trigger
    assert "conviction" in zone.buy_trigger
    assert "stop" in zone.buy_trigger
    data = zone.to_dict()
    assert data["ticker"] == "NVDA"
    assert data["conviction_label"] == "buy"
    assert data["zone_status"] == "in_zone"

    # Above-zone pullback phrasing with low conviction.
    pullback = watchlist_zones.build_zone(
        "NVDA", plan, conviction=-10.0
    )
    assert pullback.conviction_label == "watch"
    assert "pulls back into" in pullback.buy_trigger or "holds the" in pullback.buy_trigger
    assert "conviction reaches +25" in pullback.buy_trigger
    assert "now -10.0" in pullback.buy_trigger

    # Mapping plans are accepted too.
    as_mapping = {
        "ticker": "MSFT",
        "price": 120.0,
        "currency": "USD",
        "action": "Watch",
        "entry_low": 100.0,
        "entry_high": 104.0,
        "stop": 95.0,
        "target_1": 115.0,
        "target_2": 125.0,
        "rr": 2.5,
        "accepted": True,
    }
    mapped = watchlist_zones.build_zone("MSFT", as_mapping, conviction=30.0)
    assert mapped.zone_status == "above"
    assert mapped.distance_pct == pytest.approx(15.38)
    assert "pulls back into 100.00–104.00" in mapped.buy_trigger
    assert "2.5" not in mapped.buy_trigger

    below = watchlist_zones.build_zone(
        "MSFT",
        {**as_mapping, "price": 90.0},
        conviction=-40.0,
    )
    assert below.zone_status == "below"
    assert "Not yet a buy" in below.buy_trigger
    assert "reclaims 104.00" in below.buy_trigger

    rejected = watchlist_zones.build_zone(
        "MSFT",
        {**as_mapping, "accepted": False, "rr": 1.2},
        conviction=30.0,
    )
    assert "Stand aside" in rejected.buy_trigger
    assert "below the plan minimum" in rejected.buy_trigger


def test_build_zone_handles_missing_plan_and_no_conviction():
    broken = watchlist_zones.build_zone(
        "AAPL", None, conviction=None, error="no price data"
    )
    assert broken.zone_status == "unavailable"
    assert broken.price is None
    assert "No plan yet" in broken.buy_trigger
    assert broken.data_warning == "no price data"
    assert "no price data" in broken.warnings

    plan = _plan("AAPL", price=100.0)
    no_score = watchlist_zones.build_zone("AAPL", plan, conviction=None)
    assert no_score.conviction_label == "unknown"
    assert "conviction score is available" in no_score.buy_trigger


def test_zone_status_with_plan_above_zone():
    # A support below price creates an entry zone below current price.
    dates = pd.date_range("2026-01-02", periods=30, freq="B")
    closes = [100.0 + i * 0.5 for i in range(30)]
    frame = pd.DataFrame(
        {
            "Open": closes,
            "High": [c + 0.5 for c in closes],
            "Low": [c - 0.5 for c in closes],
            "Close": closes,
            "Volume": [1_000_000] * 30,
        },
        index=dates,
    )
    plan = planning.build_trade_plan(
        "AAPL",
        price=closes[-1],
        history=frame,
        currency="USD",
        net_worth_cad=100_000.0,
        cash_cad=50_000.0,
        conviction=30.0,
        today=date(2026, 3, 2),
    )
    zone = watchlist_zones.build_zone("AAPL", plan, conviction=30.0)
    assert zone.zone_status == "above"
    assert zone.distance_pct is not None and zone.distance_pct > 0
    assert "pulls back into" in zone.buy_trigger
    assert "stays at +25" in zone.buy_trigger


# ---------------------------------------------------------------------------
# Builder / conviction lookup
# ---------------------------------------------------------------------------


def test_build_watchlist_zones_uses_watchlist_and_isolates_failures(monkeypatch):
    add_to_watchlist("NVDA")
    add_to_watchlist("MSFT")
    seen = []

    def fake_plan(ticker, **kwargs):
        seen.append((ticker, kwargs))
        if ticker == "MSFT":
            raise RuntimeError("history down")
        return _plan(ticker, price=100.0, conviction=kwargs.get("conviction"))

    zones = watchlist_zones.build_watchlist_zones(
        convictions={"NVDA": 35.0},
        plan_fn=fake_plan,
        context_fn=lambda: planning.PlanContext(net_worth_cad=100_000.0),
    )
    assert sorted(z.ticker for z in zones) == ["MSFT", "NVDA"]
    by_ticker = {z.ticker: z for z in zones}
    assert by_ticker["NVDA"].conviction == 35.0
    assert by_ticker["NVDA"].entry_low is not None
    assert by_ticker["MSFT"].zone_status == "unavailable"
    assert "history down" in by_ticker["MSFT"].data_warning
    nvda_call = next(kw for ticker, kw in seen if ticker == "NVDA")
    assert nvda_call["conviction"] == 35.0
    assert nvda_call["fetch_lots"] is False


def test_build_watchlist_zones_empty_and_limit():
    assert watchlist_zones.build_watchlist_zones() == []
    add_to_watchlist("AAPL")
    add_to_watchlist("MSFT")
    plans = {
        "AAPL": _plan("AAPL"),
        "MSFT": _plan("MSFT"),
    }
    zones = watchlist_zones.build_watchlist_zones(
        convictions={"AAPL": 30.0, "MSFT": 30.0},
        plan_fn=lambda ticker, **kwargs: plans[ticker],
        context_fn=lambda: planning.PlanContext(),
        limit=1,
    )
    assert [z.ticker for z in zones] == ["AAPL"]


def test_latest_conviction_scores_local_and_remote_fallback(monkeypatch):
    Recommendation.create(
        ticker="AAPL",
        run_date="2026-12-22",
        action="Hold",
        score=10.0,
        rationale="{}",
    )
    Recommendation.create(
        ticker="AAPL",
        run_date="2026-12-23",
        action="Add",
        score=42.0,
        rationale="{}",
    )
    # No REST config: only the local score is returned.
    assert watchlist_zones.latest_conviction_scores(["AAPL", "MSFT"]) == {
        "AAPL": 42.0
    }

    monkeypatch.setenv("DATABASE_REST_URL", "https://example.supabase.co/rest/v1")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "pk")
    fake = _FakeClient(
        [
            (
                ("get", "/brief_runs"),
                _FakeResponse(
                    [
                        {"id": 2, "run_date": "2026-12-24"},
                        {"id": 1, "run_date": "2026-12-23"},
                    ]
                ),
            ),
            (
                ("get", "/ticker_scores"),
                _FakeResponse(
                    [
                        {"run_id": 2, "ticker": "MSFT", "composite": -15.0},
                        {"run_id": 1, "ticker": "MSFT", "composite": 5.0},
                        {"run_id": 2, "ticker": "AAPL", "composite": 99.0},
                    ]
                ),
            ),
        ]
    )
    monkeypatch.setattr(watchlist_zones.httpx, "Client", lambda **kwargs: fake)
    scores = watchlist_zones.latest_conviction_scores(["AAPL", "MSFT"])
    assert scores == {"AAPL": 42.0, "MSFT": -15.0}

    failing = _FakeClient(
        [
            (
                ("get", "/brief_runs"),
                lambda: _FakeResponse([], status=500),
            )
        ]
    )
    monkeypatch.setattr(watchlist_zones.httpx, "Client", lambda **kwargs: failing)
    assert watchlist_zones.latest_conviction_scores(["MSFT"]) == {}


def test_persist_zones_to_supabase_and_unconfigured(monkeypatch):
    plan = _plan("NVDA", price=100.0, conviction=30.0)
    zone = watchlist_zones.build_zone("NVDA", plan, conviction=30.0)
    assert watchlist_zones.persist_zones_to_supabase([zone]) is False

    monkeypatch.setenv("DATABASE_REST_URL", "https://example.supabase.co/rest/v1")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "pk")
    fake = _FakeClient(
        [
            (("post", "/watchlist_zones"), _FakeResponse([])),
            (("delete", "/watchlist_zones"), _FakeResponse([])),
        ]
    )
    monkeypatch.setattr(watchlist_zones.httpx, "Client", lambda **kwargs: fake)
    assert watchlist_zones.persist_zones_to_supabase([zone]) is True
    post = fake.calls[0]
    assert post["url"].endswith("/watchlist_zones?on_conflict=ticker")
    assert post["headers"]["Prefer"] == "resolution=merge-duplicates"
    payload = post["json"][0]
    assert payload["ticker"] == "NVDA"
    assert payload["entry_low"] == pytest.approx(zone.entry_low)
    assert payload["buy_trigger"] == zone.buy_trigger
    delete = fake.calls[1]
    assert delete["method"] == "delete"
    assert "ticker=not.in.(NVDA)" in delete["url"]

    failing = _FakeClient(
        [
            (
                ("post", "/watchlist_zones"),
                lambda: _FakeResponse([], status=500),
            )
        ]
    )
    monkeypatch.setattr(watchlist_zones.httpx, "Client", lambda **kwargs: failing)
    assert watchlist_zones.persist_zones_to_supabase([zone]) is False
    # Unavailable zones are not posted.
    broken = watchlist_zones.build_zone("BAD", None)
    assert watchlist_zones.persist_zones_to_supabase([broken]) is False


# ---------------------------------------------------------------------------
# Alert integration: entry_zone rule kind
# ---------------------------------------------------------------------------


def test_entry_zone_alert_kind_triggers_inside_zone():
    rule = alerts.create_rule(
        kind="entry_zone", ticker="AAPL", mirror=False
    )
    assert rule.threshold is None
    assert alerts.rule_to_dict(rule)["threshold_text"] == "plan zone"
    levels = {
        "entry_low": 95.0,
        "entry_high": 97.0,
        "stop": 90.0,
        "target_1": 105.0,
    }
    inside = alerts.evaluate_rule(
        rule,
        now="2026-12-23T15:00:00Z",
        quote_fn=lambda _t: (96.0, 99.0),
        plan_fn=lambda _t: levels,
    )
    assert inside["triggered"] is True
    assert "entered buy zone 95.00–97.00" in inside["message"]
    assert inside["context"]["entry_low"] == 95.0
    assert inside["context"]["stop"] == 90.0

    above = alerts.evaluate_rule(
        rule,
        now="2026-12-23T15:00:00Z",
        quote_fn=lambda _t: (100.0, 99.0),
        plan_fn=lambda _t: levels,
    )
    assert above["triggered"] is False

    no_levels = alerts.evaluate_rule(
        rule,
        now="2026-12-23T15:00:00Z",
        quote_fn=lambda _t: (96.0, 99.0),
        plan_fn=lambda _t: {"stop": 90.0},
    )
    assert no_levels["triggered"] is False
    assert any("entry zone unavailable" in w for w in no_levels["warnings"])

    plan_down = alerts.evaluate_rule(
        rule,
        now="2026-12-23T15:00:00Z",
        quote_fn=lambda _t: (96.0, 99.0),
        plan_fn=lambda _t: (_ for _ in ()).throw(RuntimeError("no history")),
    )
    assert plan_down["triggered"] is False
    assert any("trade plan unavailable" in w for w in plan_down["warnings"])

    quote_down = alerts.evaluate_rule(
        rule,
        now="2026-12-23T15:00:00Z",
        quote_fn=lambda _t: (_ for _ in ()).throw(RuntimeError("provider down")),
        plan_fn=lambda _t: levels,
    )
    assert quote_down["triggered"] is False
    assert any("price fetch failed" in w for w in quote_down["warnings"])


def test_entry_zone_alert_fires_once_with_cooldown(monkeypatch):
    alerts.create_rule(
        kind="entry_zone",
        ticker="AAPL",
        cooldown_minutes=30,
        mirror=False,
    )
    delivered = []

    def _deliver(message, subject=None):
        delivered.append(message)
        return {"delivered": True, "attempted": True, "channels": ["webhook"]}

    levels = {
        "entry_low": 95.0,
        "entry_high": 97.0,
        "stop": 90.0,
        "target_1": 105.0,
    }
    kwargs = {
        "market_open_fn": lambda ticker, now: (True, ""),
        "quote_fn": lambda ticker: (96.0, 99.0),
        "plan_fn": lambda ticker: levels,
        "deliver_fn": _deliver,
    }
    first = alerts.check_alerts(now="2026-12-23T15:00:00Z", **kwargs)
    assert len(first["fired"]) == 1
    assert len(delivered) == 1
    second = alerts.check_alerts(now="2026-12-23T15:10:00Z", **kwargs)
    assert second["fired"] == []
    assert len(second["cooldowns"]) == 1
    assert len(delivered) == 1
