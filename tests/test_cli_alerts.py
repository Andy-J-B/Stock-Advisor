"""CLI tests for `alerts` (P0.3)."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from main import app, console
from src import alerts
from src.database import ALL_MODELS, AlertEvent, AlertRule, db, init_db


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    monkeypatch.setattr(console, "_width", 240)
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
        "EMAIL_TO",
        "ALERTS_EMAIL",
    ):
        monkeypatch.delenv(name, raising=False)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _add_rule(ticker="AAPL", kind="price_above", threshold="100"):
    result = CliRunner().invoke(
        app,
        [
            "alerts",
            "add",
            "--ticker",
            ticker,
            "--type",
            kind,
            "--threshold",
            threshold,
            "--cooldown",
            "30",
        ],
    )
    assert result.exit_code == 0, result.output
    return AlertRule.select().order_by(AlertRule.id.desc()).first()


def test_alerts_cli_add_list_pause_resume_remove():
    result = CliRunner().invoke(
        app,
        [
            "alerts",
            "add",
            "--ticker",
            "aapl",
            "--type",
            "price_above",
            "--threshold",
            "200",
            "--severity",
            "warning",
            "--cooldown",
            "30",
            "--note",
            "breakout",
            "--params",
            '{"x": 1}',
        ],
    )
    assert result.exit_code == 0
    assert "Added alert rule #1" in result.output
    assert "AAPL price_above" in result.output
    rule = AlertRule.get_by_id(1)
    assert rule.ticker == "AAPL"
    assert rule.threshold == 200.0
    assert rule.cooldown_minutes == 30
    assert rule.note == "breakout"
    assert json.loads(rule.params) == {"x": 1}

    listed_json = CliRunner().invoke(app, ["alerts", "list", "--json"])
    assert listed_json.exit_code == 0
    payload = json.loads(listed_json.output)
    assert len(payload) == 1
    assert payload[0]["ticker"] == "AAPL"
    assert payload[0]["kind"] == "price_above"
    assert payload[0]["threshold"] == 200.0

    listed = CliRunner().invoke(app, ["alerts", "list"])
    assert listed.exit_code == 0
    assert "Alert Rules (1)" in listed.output
    assert "price_above" in listed.output
    assert "active" in listed.output
    assert "Mute all: off" in listed.output

    paused = CliRunner().invoke(app, ["alerts", "pause", "1"])
    assert paused.exit_code == 0
    assert "Paused alert rule #1" in paused.output
    assert AlertRule.get_by_id(1).enabled is False
    active_only = CliRunner().invoke(
        app, ["alerts", "list", "--json", "--active-only"]
    )
    assert json.loads(active_only.output) == []

    resumed = CliRunner().invoke(app, ["alerts", "resume", "1"])
    assert resumed.exit_code == 0
    assert AlertRule.get_by_id(1).enabled is True
    paused_with_flag = CliRunner().invoke(
        app, ["alerts", "pause", "1", "--resume"]
    )
    assert paused_with_flag.exit_code == 0
    assert AlertRule.get_by_id(1).enabled is True

    removed = CliRunner().invoke(app, ["alerts", "remove", "1"])
    assert removed.exit_code == 0
    assert "Removed alert rule #1" in removed.output
    assert AlertRule.select().count() == 0
    missing = CliRunner().invoke(app, ["alerts", "remove", "1"])
    assert missing.exit_code == 1
    assert "not found" in missing.output


def test_alerts_cli_add_validation_and_plan_levels(monkeypatch):
    bad_kind = CliRunner().invoke(
        app, ["alerts", "add", "--type", "bogus", "--ticker", "AAPL"]
    )
    assert bad_kind.exit_code == 1
    assert "Unknown alert type" in bad_kind.output

    missing_id = CliRunner().invoke(app, ["alerts", "remove"])
    assert missing_id.exit_code == 1
    assert "Rule id required" in missing_id.output

    bad_id = CliRunner().invoke(app, ["alerts", "pause", "abc"])
    assert bad_id.exit_code == 1
    assert "Rule id must be an integer" in bad_id.output

    bad_json = CliRunner().invoke(
        app,
        [
            "alerts",
            "add",
            "--type",
            "price_above",
            "--ticker",
            "AAPL",
            "--threshold",
            "10",
            "--params",
            "{bad",
        ],
    )
    assert bad_json.exit_code == 1
    assert "not valid JSON" in bad_json.output

    unknown_action = CliRunner().invoke(app, ["alerts", "wat"])
    assert unknown_action.exit_code == 1
    assert "Unknown alerts action" in unknown_action.output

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
    made = CliRunner().invoke(
        app,
        ["alerts", "add", "--ticker", "AAPL", "--type", "stop_hit", "--json"],
    )
    assert made.exit_code == 0
    data = json.loads(made.output)
    assert data["kind"] == "stop_hit"
    assert data["threshold"] == 95.0
    assert data["severity"] == "critical"


def test_alerts_cli_mute_and_quiet_hours():
    muted = CliRunner().invoke(app, ["alerts", "mute"])
    assert muted.exit_code == 0
    assert "All alerts muted" in muted.output
    assert alerts.load_alert_settings()["mute_all"] is True

    unmuted = CliRunner().invoke(app, ["alerts", "unmute", "--json"])
    assert unmuted.exit_code == 0
    assert json.loads(unmuted.output)["mute_all"] is False

    quiet = CliRunner().invoke(
        app,
        [
            "alerts",
            "quiet-hours",
            "--start",
            "22:00",
            "--end",
            "07:00",
            "--timezone",
            "UTC",
        ],
    )
    assert quiet.exit_code == 0
    assert "Quiet hours: 22:00" in quiet.output
    settings = alerts.load_alert_settings()
    assert settings["quiet_start"] == "22:00"
    assert settings["quiet_end"] == "07:00"
    assert settings["timezone"] == "UTC"

    missing_end = CliRunner().invoke(
        app, ["alerts", "quiet-hours", "--start", "22:00"]
    )
    assert missing_end.exit_code == 1
    assert "both --start HH:MM and --end HH:MM" in missing_end.output

    bad_time = CliRunner().invoke(
        app,
        ["alerts", "quiet-hours", "--start", "22:00", "--end", "99:00"],
    )
    assert bad_time.exit_code == 1
    assert "HH:MM" in bad_time.output

    cleared = CliRunner().invoke(
        app, ["alerts", "quiet-hours", "--clear", "--json"]
    )
    assert cleared.exit_code == 0
    payload = json.loads(cleared.output)
    assert payload["quiet_start"] == ""
    assert payload["quiet_end"] == ""


def test_alerts_cli_check_dry_run_and_real_check(monkeypatch):
    rule = _add_rule()
    monkeypatch.setattr(alerts, "_default_quote", lambda ticker: (105.0, 100.0))

    def _must_not_send(*args, **kwargs):
        raise AssertionError("dry run must not deliver")

    monkeypatch.setattr(alerts, "deliver_alert", _must_not_send)
    dry = CliRunner().invoke(
        app,
        [
            "alerts",
            "check",
            "--dry-run",
            "--now",
            "2026-12-23T15:00:00Z",
        ],
    )
    assert dry.exit_code == 0, dry.output
    assert "Alert check (dry run)" in dry.output
    assert "Would Fire (dry run)" in dry.output
    assert "AAPL" in dry.output
    assert "Dry run — no alerts were sent or recorded" in dry.output
    assert AlertEvent.select().count() == 0
    assert alerts.get_rule(rule.id).last_fired_at is None

    dry_json = CliRunner().invoke(
        app,
        [
            "alerts",
            "check",
            "--dry-run",
            "--json",
            "--now",
            "2026-12-23T15:00:00Z",
        ],
    )
    assert dry_json.exit_code == 0
    payload = json.loads(dry_json.output)
    assert payload["dry_run"] is True
    assert len(payload["would_fire"]) == 1
    assert payload["fired"] == []
    assert payload["would_fire"][0]["ticker"] == "AAPL"

    sent: list[tuple[str, str | None]] = []

    def _deliver(message, subject=None):
        sent.append((message, subject))
        return {
            "delivered": True,
            "webhook": True,
            "email": False,
            "channels": ["webhook"],
            "attempted": True,
        }

    monkeypatch.setattr(alerts, "deliver_alert", _deliver)
    real = CliRunner().invoke(
        app, ["alerts", "check", "--now", "2026-12-23T15:00:00Z"]
    )
    assert real.exit_code == 0, real.output
    assert "Fired Alerts" in real.output
    assert "Delivered via webhook" in real.output
    assert len(sent) == 1
    assert AlertEvent.select().count() == 1
    assert alerts.get_rule(rule.id).last_fired_at == "2026-12-23T15:00:00Z"

    cooled = CliRunner().invoke(
        app, ["alerts", "check", "--now", "2026-12-23T15:10:00Z"]
    )
    assert cooled.exit_code == 0
    assert "Cooldown skip" in cooled.output
    assert len(sent) == 1
    assert AlertEvent.select().count() == 1

    # Market-closed check skips evaluation and never calls providers.
    monkeypatch.setattr(
        alerts, "_default_quote", lambda ticker: (_ for _ in ()).throw(
            AssertionError("closed market must skip quote")
        )
    )
    closed = CliRunner().invoke(
        app,
        ["alerts", "check", "--dry-run", "--now", "2026-12-26T15:00:00Z"],
    )
    assert closed.exit_code == 0, closed.output
    assert "Market-closed skips: 1" in closed.output


def test_alerts_cli_check_failed_data_and_suppression(monkeypatch):
    _add_rule()
    monkeypatch.setattr(
        alerts,
        "_default_quote",
        lambda ticker: (_ for _ in ()).throw(RuntimeError("provider down")),
    )
    failed = CliRunner().invoke(
        app, ["alerts", "check", "--now", "2026-12-23T15:00:00Z"]
    )
    assert failed.exit_code == 0
    assert "price fetch failed" in failed.output
    assert AlertEvent.select().count() == 0

    CliRunner().invoke(app, ["alerts", "mute"])
    muted = CliRunner().invoke(
        app, ["alerts", "check", "--now", "2026-12-23T15:00:00Z"]
    )
    assert muted.exit_code == 0
    assert "Alert check suppressed: all alerts are muted" in muted.output

    CliRunner().invoke(app, ["alerts", "unmute"])
    CliRunner().invoke(
        app,
        [
            "alerts",
            "quiet-hours",
            "--start",
            "22:00",
            "--end",
            "07:00",
            "--timezone",
            "UTC",
        ],
    )
    quiet = CliRunner().invoke(
        app,
        ["alerts", "check", "--now", "2026-12-23T23:00:00Z"],
    )
    assert quiet.exit_code == 0
    assert "Alert check suppressed: quiet hours" in quiet.output


def test_alerts_cli_check_forwards_pull_and_persist(monkeypatch):
    captured: list[dict] = []

    def _fake_check(**kwargs):
        captured.append(kwargs)
        return {
            "checked_at": "2026-12-23T15:00:00Z",
            "dry_run": kwargs.get("dry_run", False),
            "suppressed": None,
            "rules_total": 0,
            "evaluated": 0,
            "triggered": 0,
            "would_fire": [],
            "fired": [],
            "cooldowns": [],
            "skipped": [],
            "warnings": [],
            "delivery": None,
        }

    monkeypatch.setattr(alerts, "check_alerts", _fake_check)
    dry = CliRunner().invoke(
        app,
        [
            "alerts",
            "check",
            "--dry-run",
            "--pull",
            "--persist",
            "--now",
            "2026-12-23T15:00:00Z",
        ],
    )
    assert dry.exit_code == 0
    assert captured[-1]["dry_run"] is True
    assert captured[-1]["pull"] is True
    assert captured[-1]["persist"] is False
    assert captured[-1]["now"] == "2026-12-23T15:00:00Z"

    real = CliRunner().invoke(
        app,
        ["alerts", "check", "--pull", "--persist", "--now", "2026-12-23T15:00:00Z"],
    )
    assert real.exit_code == 0
    assert captured[-1]["persist"] is True
    assert "No active alert conditions triggered." in real.output


def test_alerts_cli_test_and_events(monkeypatch):
    _add_rule()
    dry = CliRunner().invoke(app, ["alerts", "test", "1", "--dry-run"])
    assert dry.exit_code == 0
    assert "[TEST]" in dry.output
    assert "Dry run — no notification was sent" in dry.output

    original_deliver = alerts.deliver_alert
    monkeypatch.setattr(
        alerts,
        "deliver_alert",
        lambda message, subject=None: {
            "delivered": True,
            "attempted": True,
            "webhook": True,
            "email": False,
            "channels": ["webhook"],
        },
    )
    sent = CliRunner().invoke(app, ["alerts", "test", "1"])
    assert sent.exit_code == 0
    assert "Test notification delivered via webhook" in sent.output

    sent_json = CliRunner().invoke(app, ["alerts", "test", "1", "--json"])
    assert sent_json.exit_code == 0
    payload = json.loads(sent_json.output)
    assert payload["ok"] is True
    assert payload["delivery"]["channels"] == ["webhook"]

    monkeypatch.setattr(alerts, "deliver_alert", original_deliver)
    no_channel = CliRunner().invoke(app, ["alerts", "test", "1"])
    assert no_channel.exit_code == 1
    assert "No notification channel configured" in no_channel.output

    AlertEvent.create(
        ticker="AAPL",
        kind="price_above",
        fired_at="2026-12-23T15:00:00Z",
        severity="warning",
        price=105.0,
        message="AAPL price 105.00 above threshold 100.00",
        delivered=True,
        channels=json.dumps(["webhook"]),
        details=json.dumps({"threshold": 100.0}),
    )
    events = CliRunner().invoke(app, ["alerts", "events"])
    assert events.exit_code == 0
    assert "Recent Alert Events (1)" in events.output
    assert "price_above" in events.output
    events_json = CliRunner().invoke(app, ["alerts", "events", "--json"])
    assert events_json.exit_code == 0
    payload = json.loads(events_json.output)
    assert payload[0]["ticker"] == "AAPL"
    assert payload[0]["channels"] == ["webhook"]
