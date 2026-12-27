"""Tests for P0.3 alert rules, evaluation, cooldown and delivery."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from src import alerts
from src.database import (
    ALL_MODELS,
    AlertEvent,
    AlertRule,
    Setting,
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
        "NOTIFY_WEBHOOK_URL",
        "DATABASE_REST_URL",
        "SUPABASE_PUBLISHABLE_KEY",
        "SUPABASE_ANON_KEY",
        "SMTP_HOST",
        "SMTP_PORT",
        "SMTP_USER",
        "SMTP_PASSWORD",
        "EMAIL_FROM",
        "EMAIL_FROM_NAME",
        "EMAIL_TO",
        "ALERTS_EMAIL",
    ):
        monkeypatch.delenv(name, raising=False)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _rule(kind: str, ticker: str | None = "AAPL", threshold=None):
    return SimpleNamespace(
        id=1,
        kind=kind,
        ticker=ticker,
        threshold=threshold,
        severity="warning",
        cooldown_minutes=0,
    )


def _history(closes: list[float], volumes: list[float] | None = None):
    frame = pd.DataFrame({"Close": closes})
    for col in ("Open", "High", "Low"):
        frame[col] = frame["Close"]
    frame["Volume"] = volumes if volumes is not None else [1000.0] * len(closes)
    return frame


def _oscillating_closes(up_bias: bool) -> list[float]:
    closes = [100.0]
    for index in range(39):
        delta = 2.0 if index % 2 == 0 else -0.5
        if not up_bias:
            delta = -2.0 if index % 2 == 0 else 0.5
        closes.append(closes[-1] + delta)
    return closes


class _FakeResponse:
    def __init__(self, payload=None, status: int = 200):
        self.payload = [] if payload is None else payload
        self.status = status

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    def json(self):
        return self.payload


class _FakeClient:
    """Small httpx.Client stand-in used by delivery and mirror tests."""

    def __init__(self, handlers=None):
        self.handlers = list(handlers or [])
        self.calls: list[dict] = []

    def _handle(self, method: str, url: str, **kwargs):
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

    def patch(self, url, **kwargs):
        return self._handle("patch", url, **kwargs)

    def delete(self, url, **kwargs):
        return self._handle("delete", url, **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ---------------------------------------------------------------------------
# Rule CRUD / validation
# ---------------------------------------------------------------------------


def test_create_rule_validation_and_crud():
    with pytest.raises(ValueError, match="Unknown alert type"):
        alerts.create_rule(kind="nonsense", ticker="AAPL", mirror=False)
    with pytest.raises(ValueError, match="--ticker is required"):
        alerts.create_rule(kind="price_above", threshold=10, mirror=False)
    with pytest.raises(ValueError, match="portfolio-level"):
        alerts.create_rule(
            kind="concentration_breach", ticker="AAPL", mirror=False
        )
    with pytest.raises(ValueError, match="threshold is required"):
        alerts.create_rule(kind="price_above", ticker="AAPL", mirror=False)
    with pytest.raises(ValueError, match="must be positive"):
        alerts.create_rule(
            kind="price_above", ticker="AAPL", threshold=0, mirror=False
        )
    with pytest.raises(ValueError, match="RSI thresholds"):
        alerts.create_rule(
            kind="rsi_overbought", ticker="AAPL", threshold=120, mirror=False
        )
    with pytest.raises(ValueError, match="percent"):
        alerts.create_rule(
            kind="drawdown_breach", threshold=150, mirror=False
        )
    with pytest.raises(ValueError, match="Invalid severity"):
        alerts.create_rule(
            kind="price_above",
            ticker="AAPL",
            threshold=10,
            severity="urgent",
            mirror=False,
        )
    with pytest.raises(ValueError, match="cooldown"):
        alerts.create_rule(
            kind="price_above",
            ticker="AAPL",
            threshold=10,
            cooldown_minutes=-5,
            mirror=False,
        )

    defaulted = alerts.create_rule(
        kind="conviction_flip", ticker="aapl", mirror=False
    )
    assert defaulted.ticker == "AAPL"
    assert defaulted.threshold == 25.0
    assert defaulted.severity == "warning"
    assert defaulted.cooldown_minutes == 60

    portfolio = alerts.create_rule(kind="drawdown_breach", mirror=False)
    assert portfolio.ticker is None
    assert portfolio.severity == "critical"
    assert alerts.rule_to_dict(portfolio)["threshold_text"] == "configured limit"

    noted = alerts.create_rule(
        kind="price_above",
        ticker="MSFT",
        threshold=500,
        severity="info",
        cooldown_minutes=15,
        note=" breakout ",
        params={"direction": "up"},
        mirror=False,
    )
    data = alerts.rule_to_dict(noted)
    assert data["note"] == "breakout"
    assert data["params"] == {"direction": "up"}
    assert "MSFT" in alerts.describe_rule(noted)
    assert [rule.id for rule in alerts.list_rules()] == [
        defaulted.id,
        portfolio.id,
        noted.id,
    ]
    assert [rule.id for rule in alerts.list_rules(include_disabled=False)] == [
        defaulted.id,
        portfolio.id,
        noted.id,
    ]

    paused = alerts.set_rule_enabled(noted.id, False)
    assert paused.enabled is False
    assert [
        rule.id for rule in alerts.list_rules(include_disabled=False)
    ] == [defaulted.id, portfolio.id]
    with pytest.raises(ValueError, match="not found"):
        alerts.get_rule(9999)

    AlertEvent.create(rule=noted, kind=noted.kind, message="kept for audit")
    assert alerts.remove_rule(noted.id) is True
    assert alerts.remove_rule(noted.id) is False
    kept = AlertEvent.select().first()
    assert kept is not None
    assert kept.rule_id is None


def test_stop_and_target_thresholds_resolve_from_plan(monkeypatch):
    monkeypatch.setattr(
        alerts,
        "resolve_plan_levels",
        lambda ticker: {
            "stop": 95.0,
            "target_1": 125.0,
            "target_2": 150.0,
            "action": "add",
        },
    )
    stop = alerts.create_rule(kind="stop_hit", ticker="AAPL", mirror=False)
    target = alerts.create_rule(kind="target_hit", ticker="AAPL", mirror=False)
    assert stop.threshold == 95.0
    assert target.threshold == 125.0
    assert stop.severity == "critical"
    assert target.severity == "info"

    def _boom(_ticker):
        raise RuntimeError("no plan")

    monkeypatch.setattr(alerts, "resolve_plan_levels", _boom)
    with pytest.raises(ValueError, match="could not load trade plan"):
        alerts.create_rule(kind="stop_hit", ticker="AAPL", mirror=False)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def test_price_and_pct_rules_and_data_failures():
    now = "2026-12-23T15:00:00Z"
    above = alerts.evaluate_rule(
        _rule("price_above", threshold=100.0),
        now=now,
        quote_fn=lambda _t: (105.0, 99.0),
    )
    assert above["triggered"] is True
    assert "above threshold" in above["message"]
    assert alerts.evaluate_rule(
        _rule("price_above", threshold=100.0),
        now=now,
        quote_fn=lambda _t: (95.0, 99.0),
    )["triggered"] is False

    below = alerts.evaluate_rule(
        _rule("price_below", threshold=100.0),
        now=now,
        quote_fn=lambda _t: (95.0, 99.0),
    )
    assert below["triggered"] is True
    assert "below threshold" in below["message"]
    assert alerts.evaluate_rule(
        _rule("price_below", threshold=100.0),
        now=now,
        quote_fn=lambda _t: {"price": 105.0, "previous_close": 99.0},
    )["triggered"] is False

    moved = alerts.evaluate_rule(
        _rule("pct_move", threshold=5.0),
        now=now,
        quote_fn=lambda _t: (106.0, 100.0),
    )
    assert moved["triggered"] is True
    assert moved["context"]["pct_change"] == 6.0
    assert alerts.evaluate_rule(
        _rule("pct_move", threshold=5.0),
        now=now,
        quote_fn=lambda _t: (104.0, 100.0),
    )["triggered"] is False

    no_prev = alerts.evaluate_rule(
        _rule("pct_move", threshold=5.0),
        now=now,
        quote_fn=lambda _t: (106.0, 0.0),
    )
    assert no_prev["triggered"] is False
    assert any("previous close unavailable" in w for w in no_prev["warnings"])

    failed = alerts.evaluate_rule(
        _rule("price_above", threshold=100.0),
        now=now,
        quote_fn=lambda _t: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert failed["triggered"] is False
    assert failed["price"] is None
    assert any("price fetch failed" in w for w in failed["warnings"])

    empty = alerts.evaluate_rule(
        _rule("price_above", threshold=100.0),
        now=now,
        quote_fn=lambda _t: (0.0, 0.0),
    )
    assert empty["triggered"] is False
    assert any("price unavailable" in w for w in empty["warnings"])


def test_stop_target_and_plan_fallback():
    now = "2026-12-23T15:00:00Z"
    stop = alerts.evaluate_rule(
        _rule("stop_hit", threshold=90.0),
        now=now,
        quote_fn=lambda _t: (89.0, 90.0),
    )
    assert stop["triggered"] is True
    assert "hit stop" in stop["message"]
    assert alerts.evaluate_rule(
        _rule("stop_hit", threshold=90.0),
        now=now,
        quote_fn=lambda _t: (91.0, 90.0),
    )["triggered"] is False

    target = alerts.evaluate_rule(
        _rule("target_hit", threshold=120.0),
        now=now,
        quote_fn=lambda _t: (121.0, 119.0),
    )
    assert target["triggered"] is True
    assert "hit target" in target["message"]

    plan = SimpleNamespace(stop=88.0, target_1=130.0)
    from_plan = alerts.evaluate_rule(
        _rule("target_hit"),
        now=now,
        quote_fn=lambda _t: (130.0, 125.0),
        plan_fn=lambda _t: plan,
    )
    assert from_plan["triggered"] is True
    assert from_plan["context"]["threshold"] == 130.0

    broken = alerts.evaluate_rule(
        _rule("stop_hit"),
        now=now,
        quote_fn=lambda _t: (10.0, 10.0),
        plan_fn=lambda _t: (_ for _ in ()).throw(RuntimeError("no history")),
    )
    assert broken["triggered"] is False
    assert any("trade plan unavailable" in w for w in broken["warnings"])


def test_rsi_and_volume_spike_rules():
    now = "2026-12-23T15:00:00Z"
    hot_frame = _history(_oscillating_closes(up_bias=True))
    cold_frame = _history(_oscillating_closes(up_bias=False))

    hot = alerts.evaluate_rule(
        _rule("rsi_overbought", threshold=65.0),
        now=now,
        history_fn=lambda _t: hot_frame,
    )
    assert hot["triggered"] is True
    assert hot["context"]["rsi"] >= 65.0
    assert alerts.evaluate_rule(
        _rule("rsi_overbought", threshold=65.0),
        now=now,
        history_fn=lambda _t: cold_frame,
    )["triggered"] is False

    cold = alerts.evaluate_rule(
        _rule("rsi_oversold", threshold=35.0),
        now=now,
        history_fn=lambda _t: cold_frame,
    )
    assert cold["triggered"] is True
    assert cold["context"]["rsi"] <= 35.0
    assert alerts.evaluate_rule(
        _rule("rsi_oversold", threshold=35.0),
        now=now,
        history_fn=lambda _t: hot_frame,
    )["triggered"] is False

    missing = alerts.evaluate_rule(
        _rule("rsi_overbought"),
        now=now,
        history_fn=lambda _t: pd.DataFrame(),
    )
    assert missing["triggered"] is False
    assert any("price history unavailable" in w for w in missing["warnings"])

    volume_frame = _history([100.0] * 21, [1000.0] * 20 + [5000.0])
    spike = alerts.evaluate_rule(
        _rule("volume_spike", threshold=3.0),
        now=now,
        history_fn=lambda _t: volume_frame,
    )
    assert spike["triggered"] is True
    assert spike["context"]["ratio"] == 5.0
    assert alerts.evaluate_rule(
        _rule("volume_spike", threshold=3.0),
        now=now,
        history_fn=lambda _t: _history([100.0] * 21, [1000.0] * 20 + [1500.0]),
    )["triggered"] is False

    too_short = alerts.evaluate_rule(
        _rule("volume_spike"),
        now=now,
        history_fn=lambda _t: _history([100.0] * 10),
    )
    assert too_short["triggered"] is False
    assert any("volume history too short" in w for w in too_short["warnings"])

    no_volume = alerts.evaluate_rule(
        _rule("volume_spike"),
        now=now,
        history_fn=lambda _t: pd.DataFrame({"Close": [100.0] * 25}),
    )
    assert no_volume["triggered"] is False
    assert any("missing Volume" in w for w in no_volume["warnings"])


def test_conviction_and_event_rules():
    now = datetime(2026, 12, 26, 15, 0, tzinfo=timezone.utc)
    flip = alerts.evaluate_rule(
        _rule("conviction_flip", threshold=25.0),
        now=now,
        conviction_fn=lambda _t: [30.0, -5.0],
    )
    assert flip["triggered"] is True
    assert flip["context"]["delta"] == 35.0
    assert alerts.evaluate_rule(
        _rule("conviction_flip", threshold=25.0),
        now=now,
        conviction_fn=lambda _t: [10.0, 5.0],
    )["triggered"] is False
    cross = alerts.evaluate_rule(
        _rule("conviction_flip", threshold=50.0),
        now=now,
        conviction_fn=lambda _t: [26.0, 0.0],
    )
    assert cross["triggered"] is True
    assert cross["context"]["crossed"] == ["+25"]
    short = alerts.evaluate_rule(
        _rule("conviction_flip"),
        now=now,
        conviction_fn=lambda _t: [10.0],
    )
    assert short["triggered"] is False
    assert any("need 2" in w for w in short["warnings"])

    earnings = alerts.evaluate_rule(
        _rule("earnings_tomorrow"),
        now=now,
        events_fn=lambda _t: {"earnings_date": "2026-12-27"},
    )
    assert earnings["triggered"] is True
    assert "earnings tomorrow" in earnings["message"]
    assert alerts.evaluate_rule(
        _rule("earnings_tomorrow"),
        now=now,
        events_fn=lambda _t: {"earnings_date": "2026-12-28"},
    )["triggered"] is False
    dividend = alerts.evaluate_rule(
        _rule("ex_dividend_tomorrow"),
        now=now,
        events_fn=lambda _t: {"ex_dividend_date": "2026-12-27"},
    )
    assert dividend["triggered"] is True
    failed = alerts.evaluate_rule(
        _rule("earnings_tomorrow"),
        now=now,
        events_fn=lambda _t: (_ for _ in ()).throw(RuntimeError("down")),
    )
    assert failed["triggered"] is False
    assert any("corporate events unavailable" in w for w in failed["warnings"])


def test_portfolio_breach_rules():
    now = "2026-12-23T15:00:00Z"
    snapshot = {
        "net_worth": 100_000.0,
        "rows": [
            {"ticker": "AAPL", "value_cad": 15_000.0},
            {"ticker": "MSFT", "value_cad": 14_000.0},
            {"ticker": "GOOG", "value_cad": 13_000.0},
            {"ticker": "NVDA", "value_cad": 12_000.0},
            {"ticker": "SHOP.TO", "value_cad": 10_000.0},
        ],
    }
    limits = {"max_position_pct": 10.0, "max_top5_pct": 60.0}
    breach = alerts.evaluate_rule(
        _rule("concentration_breach", ticker=None),
        now=now,
        portfolio_fn=lambda: snapshot,
        limits_fn=lambda: limits,
    )
    assert breach["triggered"] is True
    assert "Concentration breach" in breach["message"]
    assert "top 5 positions" in breach["message"]

    custom = alerts.evaluate_rule(
        _rule("concentration_breach", ticker=None, threshold=20.0),
        now=now,
        portfolio_fn=lambda: snapshot,
        limits_fn=lambda: limits,
    )
    assert custom["triggered"] is False

    safe_snapshot = {
        "net_worth": 100_000.0,
        "rows": [{"ticker": "AAPL", "value_cad": 5_000.0}],
    }
    assert alerts.evaluate_rule(
        _rule("concentration_breach", ticker=None),
        now=now,
        portfolio_fn=lambda: safe_snapshot,
        limits_fn=lambda: limits,
    )["triggered"] is False
    failed = alerts.evaluate_rule(
        _rule("concentration_breach", ticker=None),
        now=now,
        portfolio_fn=lambda: (_ for _ in ()).throw(RuntimeError("ledger down")),
    )
    assert failed["triggered"] is False
    assert any("concentration skipped" in w for w in failed["warnings"])

    drawdown = alerts.evaluate_rule(
        _rule("drawdown_breach", ticker=None),
        now=now,
        equity_fn=lambda: [100.0, 120.0, 80.0],
        limits_fn=lambda: limits,
    )
    assert drawdown["triggered"] is True
    assert "33.3%" in drawdown["message"]
    assert alerts.evaluate_rule(
        _rule("drawdown_breach", ticker=None),
        now=now,
        equity_fn=lambda: [100.0, 110.0, 100.0],
        limits_fn=lambda: limits,
    )["triggered"] is False
    # Exactly at the limit is not a breach.
    assert alerts.evaluate_rule(
        _rule("drawdown_breach", ticker=None, threshold=25.0),
        now=now,
        equity_fn=lambda: [100.0, 75.0],
    )["triggered"] is False
    short_curve = alerts.evaluate_rule(
        _rule("drawdown_breach", ticker=None),
        now=now,
        equity_fn=lambda: [100.0],
    )
    assert short_curve["triggered"] is False
    assert any("need at least 2" in w for w in short_curve["warnings"])


# ---------------------------------------------------------------------------
# Market hours and suppression settings
# ---------------------------------------------------------------------------


def test_market_open_checks():
    assert alerts.is_market_open_for_ticker(
        "AAPL", "2026-12-23T15:00:00Z"
    )[0] is True
    assert alerts.is_market_open_for_ticker(
        "AAPL", "2026-12-23T14:30:00Z"
    )[0] is True
    assert alerts.is_market_open_for_ticker(
        "AAPL", "2026-12-23T13:30:00Z"
    )[0] is False
    assert alerts.is_market_open_for_ticker(
        "AAPL", "2026-12-23T21:00:00Z"
    )[0] is False
    assert alerts.is_market_open_for_ticker(
        "AAPL", "2026-12-26T15:00:00Z"
    )[0] is False
    assert alerts.is_market_open_for_ticker(
        "AAPL", "2026-12-25T15:00:00Z"
    )[0] is False
    # Canada Day: NYSE open, TSX closed.
    assert alerts.is_market_open_for_ticker(
        "AAPL", "2026-07-01T15:00:00Z"
    )[0] is True
    assert alerts.is_market_open_for_ticker(
        "VFV.TO", "2026-07-01T15:00:00Z"
    )[0] is False
    assert alerts.is_market_open_for_ticker(
        "VFV.TO", "2026-12-23T15:00:00Z"
    )[0] is True


def test_market_open_calendar_failure_is_safe(monkeypatch):
    from src import market_calendar

    monkeypatch.setattr(
        market_calendar,
        "market_day_status",
        lambda day=None: (_ for _ in ()).throw(RuntimeError("calendar missing")),
    )
    is_open, reason = alerts.is_market_open_for_ticker(
        "AAPL", "2026-12-23T15:00:00Z"
    )
    assert is_open is False
    assert "calendar unavailable" in reason


def test_alert_settings_mute_and_quiet_hours():
    defaults = alerts.load_alert_settings()
    assert defaults["mute_all"] is False
    assert defaults["quiet_start"] == ""
    assert defaults["timezone"] == "America/Toronto"

    updated = alerts.update_alert_settings(
        {
            "mute_all": True,
            "quiet_start": "22:00",
            "quiet_end": "07:00",
            "timezone": "UTC",
        }
    )
    assert updated["mute_all"] is True
    assert updated["quiet_start"] == "22:00"
    assert updated["quiet_end"] == "07:00"
    assert updated["timezone"] == "UTC"
    assert alerts.is_quiet_time(
        datetime(2026, 12, 23, 23, 0, tzinfo=timezone.utc), updated
    )
    assert alerts.is_quiet_time(
        datetime(2026, 12, 24, 6, 59, tzinfo=timezone.utc), updated
    )
    assert not alerts.is_quiet_time(
        datetime(2026, 12, 24, 7, 0, tzinfo=timezone.utc), updated
    )
    assert not alerts.is_quiet_time(
        datetime(2026, 12, 23, 15, 0, tzinfo=timezone.utc), updated
    )
    assert "muted" in (alerts.suppression_reason(
        datetime(2026, 12, 23, 15, 0, tzinfo=timezone.utc), updated
    ) or "")
    no_mute = alerts.update_alert_settings({"mute_all": False})
    assert "quiet hours" in (alerts.suppression_reason(
        datetime(2026, 12, 23, 23, 0, tzinfo=timezone.utc), no_mute
    ) or "")

    # Partial update preserves quiet hours; prefixed setting keys work.
    partial = alerts.update_alert_settings({"alerts_mute_all": "false"})
    assert partial["mute_all"] is False
    assert partial["quiet_start"] == "22:00"
    assert partial["quiet_end"] == "07:00"

    cleared = alerts.update_alert_settings({"quiet_start": "", "quiet_end": ""})
    assert cleared["quiet_start"] == ""
    assert cleared["quiet_end"] == ""

    with pytest.raises(ValueError, match="both --start and --end"):
        alerts.update_alert_settings({"quiet_start": "22:00"})
    with pytest.raises(ValueError, match="HH:MM"):
        alerts.update_alert_settings({"quiet_start": "22:00", "quiet_end": "25:99"})
    with pytest.raises(ValueError, match="Unknown timezone"):
        alerts.update_alert_settings({"timezone": "Mars/Olympus"})
    with pytest.raises(ValueError, match="Unknown alert setting"):
        alerts.update_alert_settings({"bogus": True})


# ---------------------------------------------------------------------------
# Checker: idempotency, dry-run, suppression, no-channel fallback
# ---------------------------------------------------------------------------


def test_check_alerts_cooldown_idempotency_and_dry_run():
    rule = alerts.create_rule(
        kind="price_above",
        ticker="AAPL",
        threshold=100.0,
        cooldown_minutes=30,
        mirror=False,
    )
    delivered: list[tuple[str, str | None]] = []

    def _deliver(message, subject=None):
        delivered.append((message, subject))
        return {
            "delivered": True,
            "webhook": True,
            "email": False,
            "channels": ["webhook"],
            "attempted": True,
        }

    kwargs = {
        "market_open_fn": lambda ticker, now: (True, ""),
        "quote_fn": lambda ticker: (105.0, 100.0),
        "deliver_fn": _deliver,
    }
    first = alerts.check_alerts(now="2026-12-23T15:00:00Z", **kwargs)
    assert first["evaluated"] == 1
    assert first["triggered"] == 1
    assert len(first["fired"]) == 1
    assert len(delivered) == 1
    assert "AAPL" in delivered[0][0]
    assert AlertEvent.select().count() == 1
    rule = alerts.get_rule(rule.id)
    assert rule.last_fired_at == "2026-12-23T15:00:00Z"

    second = alerts.check_alerts(now="2026-12-23T15:10:00Z", **kwargs)
    assert second["triggered"] == 1
    assert second["fired"] == []
    assert len(second["cooldowns"]) == 1
    assert second["cooldowns"][0]["remaining_minutes"] == 20.0
    assert len(delivered) == 1
    assert AlertEvent.select().count() == 1

    third = alerts.check_alerts(now="2026-12-23T15:31:00Z", **kwargs)
    assert len(third["fired"]) == 1
    assert len(delivered) == 2
    assert AlertEvent.select().count() == 2

    # A dry run never sends or records, and still honors cooldown.
    dry_inside = alerts.check_alerts(
        now="2026-12-23T15:40:00Z", dry_run=True, **kwargs
    )
    assert dry_inside["would_fire"] == []
    assert len(dry_inside["cooldowns"]) == 1
    assert len(delivered) == 2
    assert AlertEvent.select().count() == 2

    dry_outside = alerts.check_alerts(
        now="2026-12-23T16:30:00Z", dry_run=True, **kwargs
    )
    assert len(dry_outside["would_fire"]) == 1
    assert dry_outside["fired"] == []
    assert dry_outside["delivery"] is None
    assert len(delivered) == 2
    assert AlertEvent.select().count() == 2


def test_check_alerts_market_closed_and_suppression():
    rule = alerts.create_rule(
        kind="price_above",
        ticker="AAPL",
        threshold=100.0,
        mirror=False,
    )
    calls = {"quote": 0}

    def _quote(_ticker):
        calls["quote"] += 1
        return (200.0, 190.0)

    closed = alerts.check_alerts(
        now="2026-12-26T15:00:00Z",
        market_open_fn=lambda ticker, now: (False, "weekend"),
        quote_fn=_quote,
        deliver_fn=lambda *a, **k: {"delivered": True, "attempted": True},
    )
    assert closed["evaluated"] == 0
    assert len(closed["skipped"]) == 1
    assert calls["quote"] == 0

    alerts.update_alert_settings({"mute_all": True})
    muted = alerts.check_alerts(
        now="2026-12-23T15:00:00Z",
        market_open_fn=lambda ticker, now: (True, ""),
        quote_fn=_quote,
        deliver_fn=lambda *a, **k: {"delivered": True, "attempted": True},
    )
    assert muted["suppressed"] == "all alerts are muted"
    assert muted["evaluated"] == 0
    assert calls["quote"] == 0

    alerts.update_alert_settings(
        {"mute_all": False, "quiet_start": "22:00", "quiet_end": "07:00", "timezone": "UTC"}
    )
    quiet = alerts.check_alerts(
        now="2026-12-23T23:00:00Z",
        market_open_fn=lambda ticker, now: (True, ""),
        quote_fn=_quote,
        deliver_fn=lambda *a, **k: {"delivered": True, "attempted": True},
    )
    assert quiet["suppressed"].startswith("quiet hours")
    assert quiet["evaluated"] == 0

    # Outside quiet hours the same rule evaluates and fires.
    open_run = alerts.check_alerts(
        now="2026-12-23T15:00:00Z",
        market_open_fn=lambda ticker, now: (True, ""),
        quote_fn=_quote,
        deliver_fn=lambda *a, **k: {
            "delivered": True,
            "attempted": True,
            "channels": ["webhook"],
        },
    )
    assert open_run["suppressed"] is None
    assert len(open_run["fired"]) == 1
    assert rule.id == open_run["fired"][0]["rule_id"]


def test_check_alerts_failed_data_and_no_channel_fallback():
    alerts.create_rule(
        kind="stop_hit", ticker="AAPL", threshold=100.0, mirror=False
    )
    failed = alerts.check_alerts(
        now="2026-12-23T15:00:00Z",
        market_open_fn=lambda ticker, now: (True, ""),
        quote_fn=lambda _t: (_ for _ in ()).throw(RuntimeError("provider down")),
    )
    assert failed["triggered"] == 0
    assert failed["fired"] == []
    assert any("price fetch failed" in w for w in failed["warnings"])
    assert AlertEvent.select().count() == 0

    no_channel = alerts.check_alerts(
        now="2026-12-23T15:00:00Z",
        market_open_fn=lambda ticker, now: (True, ""),
        quote_fn=lambda _t: (90.0, 95.0),
    )
    assert len(no_channel["fired"]) == 1
    assert no_channel["fired"][0]["delivered"] is False
    assert no_channel["delivery"]["attempted"] is False
    assert any(
        "No notification channel configured" in w
        for w in no_channel["warnings"]
    )
    event = AlertEvent.select().first()
    assert event.delivered is False
    assert json.loads(event.details)["threshold"] == 100.0


def test_check_alerts_combined_message_and_persistence_hook(monkeypatch):
    alerts.create_rule(
        kind="price_above", ticker="AAPL", threshold=100.0, mirror=False
    )
    alerts.create_rule(
        kind="price_below", ticker="MSFT", threshold=300.0, mirror=False
    )
    delivered: list[tuple[str, str | None]] = []

    def _deliver(message, subject=None):
        delivered.append((message, subject))
        return {"delivered": True, "attempted": True, "channels": ["webhook"]}

    remote_ids = iter([71, 72])
    fake = _FakeClient(
        handlers=[
            (
                ("post", "/alert_events"),
                lambda: _FakeResponse([{"id": next(remote_ids)}]),
            ),
            (("patch", "/alert_rules"), lambda: _FakeResponse([])),
        ]
    )
    monkeypatch.setenv("DATABASE_REST_URL", "https://example.supabase.co/rest/v1")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "pk")
    monkeypatch.setattr(alerts.httpx, "Client", lambda **kwargs: fake)
    # Avoid mirroring rules during creation; persistence happens on check.
    for rule in AlertRule.select():
        rule.remote_id = rule.id
        rule.save()

    report = alerts.check_alerts(
        now="2026-12-23T15:00:00Z",
        persist=True,
        market_open_fn=lambda ticker, now: (True, ""),
        quote_fn=lambda ticker: (105.0, 100.0)
        if ticker == "AAPL"
        else (295.0, 300.0),
        deliver_fn=_deliver,
    )
    assert len(report["fired"]) == 2
    assert len(delivered) == 1
    message, subject = delivered[0]
    assert "[WARNING]" in message
    assert "AAPL" in message and "MSFT" in message
    assert subject == "Stock Advisor Alerts: 2 triggered"
    event_posts = [c for c in fake.calls if c["method"] == "post"]
    assert len(event_posts) == 2
    assert event_posts[0]["json"]["rule_id"] is not None
    stamped = AlertEvent.select().where(AlertEvent.remote_id.is_null(False))
    assert sorted(event.remote_id for event in stamped) == [71, 72]


# ---------------------------------------------------------------------------
# Delivery
# ---------------------------------------------------------------------------


def test_webhook_payload_and_delivery_channels(monkeypatch):
    fake = _FakeClient(
        handlers=[(("post", "discord"), lambda: _FakeResponse([]))]
    )
    monkeypatch.setattr(alerts.httpx, "Client", lambda **kwargs: fake)
    assert alerts.send_webhook(
        "hello", webhook_url="https://discord.com/api/webhooks/abc"
    )
    assert fake.calls[0]["json"] == {"content": "hello"}

    fake2 = _FakeClient(handlers=[(("post", "hooks.slack"), lambda: _FakeResponse([]))])
    monkeypatch.setattr(alerts.httpx, "Client", lambda **kwargs: fake2)
    assert alerts.send_webhook(
        "hello", webhook_url="https://hooks.slack.com/services/abc"
    )
    assert fake2.calls[0]["json"] == {"text": "hello"}

    failing = _FakeClient(
        handlers=[
            (
                ("post", "discord"),
                lambda: _FakeResponse([], status=500),
            )
        ]
    )
    monkeypatch.setattr(alerts.httpx, "Client", lambda **kwargs: failing)
    assert alerts.send_webhook(
        "hello", webhook_url="https://discord.com/api/webhooks/abc"
    ) is False

    monkeypatch.setattr(alerts.httpx, "Client", lambda **kwargs: _FakeClient())
    assert alerts.deliver_alert("hello")["attempted"] is False

    monkeypatch.setenv("NOTIFY_WEBHOOK_URL", "https://discord.com/api/webhooks/abc")
    monkeypatch.setenv("ALERTS_EMAIL", "0")
    monkeypatch.setattr(alerts.httpx, "Client", lambda **kwargs: fake)
    result = alerts.deliver_alert("hello", subject="subj")
    assert result["delivered"] is True
    assert result["channels"] == ["webhook"]
    assert result["attempted"] is True

    monkeypatch.setenv("ALERTS_EMAIL", "1")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_USER", "user@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "secret")
    monkeypatch.setattr(alerts, "send_email_alert", lambda message, subject=None: True)
    both = alerts.deliver_alert("hello", subject="subj")
    assert both["delivered"] is True
    assert both["webhook"] is True
    assert both["email"] is True
    assert both["channels"] == ["webhook", "email"]

    monkeypatch.setenv("NOTIFY_WEBHOOK_URL", "")
    monkeypatch.setattr(alerts, "send_email_alert", lambda message, subject=None: False)
    email_only = alerts.deliver_alert("hello")
    assert email_only["attempted"] is True
    assert email_only["delivered"] is False


def test_rule_test_dry_run_and_delivery(monkeypatch):
    rule = alerts.create_rule(
        kind="price_above", ticker="AAPL", threshold=100.0, mirror=False
    )
    dry = alerts.test_rule(rule.id, dry_run=True)
    assert dry["dry_run"] is True
    assert dry["ok"] is True
    assert dry["delivery"]["attempted"] is False
    assert "TEST" in dry["message"]

    calls = []
    monkeypatch.setattr(
        alerts,
        "deliver_alert",
        lambda message, subject=None: calls.append((message, subject))
        or {"delivered": True, "attempted": True, "channels": ["webhook"]},
    )
    sent = alerts.test_rule(rule.id)
    assert sent["ok"] is True
    assert len(calls) == 1
    assert calls[0][1].startswith("Stock Advisor alert test:")


# ---------------------------------------------------------------------------
# Supabase mirror / pull and remote fallbacks
# ---------------------------------------------------------------------------


def test_mirror_rule_settings_event_and_pull(monkeypatch):
    rule = alerts.create_rule(
        kind="price_above",
        ticker="AAPL",
        threshold=200.0,
        cooldown_minutes=30,
        params={"source": "test"},
        mirror=False,
    )
    fake = _FakeClient(
        handlers=[
            (
                ("post", "/alert_rules"),
                lambda: _FakeResponse([{"id": 7}]),
            ),
            (("patch", "/alert_rules"), lambda: _FakeResponse([])),
            (
                ("post", "/alert_events"),
                lambda: _FakeResponse([{"id": 55}]),
            ),
            (("post", "/alert_settings"), lambda: _FakeResponse([])),
        ]
    )
    monkeypatch.setenv("DATABASE_REST_URL", "https://example.supabase.co/rest/v1")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "pk")

    assert alerts.mirror_rule_to_supabase(rule, client=fake) is True
    assert rule.remote_id == 7
    post_call = fake.calls[0]
    assert post_call["url"].endswith("/alert_rules")
    assert post_call["json"]["ticker"] == "AAPL"
    assert post_call["json"]["params"] == {"source": "test"}

    assert alerts.mirror_rule_to_supabase(rule, client=fake) is True
    patch_call = fake.calls[1]
    assert patch_call["method"] == "patch"
    assert "id=eq.7" in patch_call["url"]

    monkeypatch.setattr(alerts.httpx, "Client", lambda **kwargs: fake)
    assert alerts.mirror_settings_to_supabase(
        {
            "mute_all": True,
            "quiet_start": "22:00",
            "quiet_end": "07:00",
            "timezone": "UTC",
        }
    )
    settings_posts = [
        c for c in fake.calls if c["method"] == "post" and "/alert_settings" in c["url"]
    ]
    assert len(settings_posts) == 4
    assert settings_posts[0]["params"] == {"on_conflict": "key"}
    assert settings_posts[0]["headers"]["Prefer"] == "resolution=merge-duplicates"

    event_remote_id = alerts.persist_event_to_supabase(
        {
            "ticker": "AAPL",
            "kind": "price_above",
            "fired_at": "2026-12-23T15:00:00Z",
            "severity": "warning",
            "price": 205.0,
            "message": "hit",
            "delivered": True,
            "channels": ["webhook"],
            "context": {"threshold": 200.0},
        },
        rule,
    )
    assert event_remote_id == 55
    event_payload = [
        c for c in fake.calls if c["method"] == "post" and "/alert_events" in c["url"]
    ][0]["json"]
    assert event_payload["rule_id"] == 7
    assert event_payload["channels"] == ["webhook"]
    assert event_payload["details"] == {"threshold": 200.0}

    # Fresh-runner pull: rules, settings, events plus stale-rule cleanup.
    stale = AlertRule.create(
        ticker="OLD",
        kind="price_above",
        threshold=1.0,
        remote_id=99,
    )
    AlertEvent.create(rule=stale, kind="price_above", message="old")

    pull_fake = _FakeClient(
        handlers=[
            (
                ("get", "/alert_rules"),
                lambda: _FakeResponse(
                    [
                        {
                            "id": 11,
                            "ticker": "aapl",
                            "kind": "price_above",
                            "threshold": 200,
                            "severity": "warning",
                            "cooldown_minutes": 30,
                            "enabled": True,
                            "note": "remote",
                            "params": {"x": 1},
                            "last_fired_at": None,
                        },
                        {
                            "id": 12,
                            "ticker": None,
                            "kind": "concentration_breach",
                            "threshold": None,
                            "severity": "critical",
                            "cooldown_minutes": 60,
                            "enabled": True,
                            "note": None,
                            "params": {},
                            "last_fired_at": None,
                        },
                    ]
                ),
            ),
            (
                ("get", "/alert_settings"),
                lambda: _FakeResponse(
                    [
                        {"key": "alerts_mute_all", "value": "false"},
                        {"key": "alerts_timezone", "value": "UTC"},
                    ]
                ),
            ),
            (
                ("get", "/alert_events"),
                lambda: _FakeResponse(
                    [
                        {
                            "id": 21,
                            "rule_id": 11,
                            "ticker": "AAPL",
                            "kind": "price_above",
                            "fired_at": "2026-12-23T15:00:00+00:00",
                            "severity": "warning",
                            "price": 205,
                            "message": "hit",
                            "delivered": True,
                            "channels": ["webhook"],
                            "details": {"x": 1},
                        },
                        {
                            "id": 22,
                            "rule_id": 999,
                            "ticker": "MSFT",
                            "kind": "price_above",
                            "fired_at": "2026-12-23T14:00:00+00:00",
                            "severity": "warning",
                            "price": 500,
                            "message": "orphan",
                            "delivered": False,
                            "channels": [],
                            "details": {},
                        },
                    ]
                ),
            ),
        ]
    )
    monkeypatch.setattr(alerts.httpx, "Client", lambda **kwargs: pull_fake)
    # Remove local copies so the pull creates fresh rows like a CI runner.
    AlertEvent.delete().execute()
    AlertRule.delete().execute()
    stale = AlertRule.create(
        ticker="OLD", kind="price_above", threshold=1.0, remote_id=99
    )
    AlertEvent.create(rule=stale, kind="price_above", message="old")
    Setting.delete().where(
        Setting.key.in_(
            [
                "alerts_mute_all",
                "alerts_quiet_start",
                "alerts_quiet_end",
                "alerts_timezone",
            ]
        )
    ).execute()

    pulled = alerts.pull_from_supabase()
    assert pulled["ok"] is True
    assert pulled["rules"] == 2
    assert pulled["settings"] == 2
    assert pulled["events"] == 2
    assert pulled["warnings"] == []
    assert AlertRule.select().count() == 2
    old = AlertRule.get_or_none(AlertRule.remote_id == 99)
    assert old is None
    local_rule = AlertRule.get(AlertRule.remote_id == 11)
    assert local_rule.ticker == "AAPL"
    assert json.loads(local_rule.params) == {"x": 1}
    assert alerts.load_alert_settings()["timezone"] == "UTC"
    local_event = AlertEvent.get(AlertEvent.remote_id == 21)
    assert local_event.rule_id == local_rule.id
    assert json.loads(local_event.channels) == ["webhook"]
    orphan = AlertEvent.get(AlertEvent.remote_id == 22)
    assert orphan.rule_id is None
    # Pulled event prevents a duplicate firing on a fresh runner.
    assert alerts.cooldown_remaining(local_rule, "2026-12-23T15:10:00Z") == 20.0

    # Pulling again updates instead of duplicating.
    pulled_again = alerts.pull_from_supabase()
    assert pulled_again["ok"] is True
    assert AlertRule.select().count() == 2
    assert AlertEvent.select().count() == 3  # includes the detached old event


def test_pull_unconfigured_and_secret_optional():
    result = alerts.pull_from_supabase()
    assert result["ok"] is False
    assert result["skipped"] is True
    assert alerts.push_to_supabase()["skipped"] is True


def test_default_remote_fallbacks(monkeypatch):
    monkeypatch.setenv("DATABASE_REST_URL", "https://example.supabase.co/rest/v1")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "pk")
    fake = _FakeClient(
        handlers=[
            (
                ("get", "/portfolio_snapshots"),
                lambda: _FakeResponse(
                    [
                        {"run_date": "2026-12-22", "net_worth_cad": 100.0},
                        {"run_date": "2026-12-23", "net_worth_cad": 120.0},
                    ]
                ),
            ),
            (
                ("get", "/brief_runs"),
                lambda: _FakeResponse(
                    [
                        {"id": 2, "run_date": "2026-12-24"},
                        {"id": 1, "run_date": "2026-12-23"},
                    ]
                ),
            ),
            (
                ("get", "/ticker_scores"),
                lambda: _FakeResponse(
                    [
                        {"run_id": 2, "composite": 30.0},
                        {"run_id": 1, "composite": 10.0},
                    ]
                ),
            ),
        ]
    )
    monkeypatch.setattr(alerts.httpx, "Client", lambda **kwargs: fake)
    assert alerts._default_equity_curve() == [100.0, 120.0]
    assert alerts._default_conviction_scores("AAPL") == [30.0, 10.0]

    from src import brief, portfolio

    monkeypatch.setattr(
        portfolio,
        "snapshot",
        lambda: {"rows": [], "cash": 0, "invested": 0, "net_worth": 0},
    )
    remote_snap = {"rows": [{"ticker": "AAPL", "value_cad": 1.0}], "net_worth": 1.0}
    monkeypatch.setattr(
        brief, "fetch_remote_portfolio_snapshot", lambda: remote_snap
    )
    assert alerts._default_portfolio_snapshot() == remote_snap
