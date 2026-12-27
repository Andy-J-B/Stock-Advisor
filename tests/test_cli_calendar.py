"""CLI tests for `calendar`, calendar flags in `brief`, and blackout settings."""

from __future__ import annotations

import json
from datetime import date, datetime

import pytest
from typer.testing import CliRunner

from main import app, console
from src import event_calendar, planning
from src.brief import BriefRun, TickerScore
from src.config import load_risk_settings
from src.database import ALL_MODELS, Setting, db, init_db


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    Setting.get_or_create(
        key="risk_allocation",
        defaults={
            "value": json.dumps(
                {"conservative": 30, "moderate": 40, "aggressive": 30}
            )
        },
    )
    monkeypatch.setattr(console, "_width", 240)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _sample_report():
    return {
        "as_of": "2026-12-26",
        "start": "2026-12-26",
        "end": "2027-01-09",
        "days": 14,
        "events": [
            {
                "date": "2026-12-28",
                "days_away": 2,
                "kind": "earnings",
                "label": "Earnings",
                "title": "Earnings",
                "ticker": "NVDA",
                "detail": "Scheduled earnings release",
                "source": "yfinance",
                "split_factor": None,
                "flag": "earnings in 2 days",
            },
            {
                "date": "2027-01-08",
                "days_away": 13,
                "kind": "macro",
                "label": "Macro",
                "title": "Jobs report",
                "ticker": None,
                "detail": "Employment Situation release",
                "source": "BLS",
                "split_factor": None,
                "flag": "Jobs report in 13 days",
            },
        ],
        "warnings": ["Sample warning."],
        "counts": {"earnings": 1, "macro": 1},
        "macro_coverage_end": "2028-01-26",
    }


def test_calendar_cli_rich_output_and_args(monkeypatch):
    seen = {}

    def fake_build(tickers, **kwargs):
        seen["tickers"] = tickers
        seen.update(kwargs)
        return _sample_report()

    monkeypatch.setattr(event_calendar, "build_calendar", fake_build)
    result = CliRunner().invoke(
        app,
        ["calendar", "--days", "14", "--tickers", "nvda, aapl"],
    )
    assert result.exit_code == 0
    out = result.output
    assert "Calendar — 2026-12-26 → 2027-01-09" in out
    assert "NVDA" in out
    assert "earnings in 2 days" in out
    assert "Jobs report in 13 days" in out
    assert "Sample warning." in out
    assert "Yahoo Finance estimates" in out
    assert seen["tickers"] == ["NVDA", "AAPL"]
    assert seen["days"] == 14
    assert seen["include_macro"] is True


def test_calendar_cli_defaults_to_holdings_and_watchlist(monkeypatch):
    seen = {}
    monkeypatch.setattr(event_calendar, "default_tickers", lambda: ["AAA.TO"])
    monkeypatch.setattr(
        event_calendar,
        "build_calendar",
        lambda tickers, **kwargs: seen.update({"tickers": tickers, **kwargs})
        or _sample_report(),
    )
    result = CliRunner().invoke(app, ["calendar", "--no-macro"])
    assert result.exit_code == 0
    assert seen["tickers"] == ["AAA.TO"]
    assert seen["include_macro"] is False
    assert seen["days"] == 14


def test_calendar_cli_json_macro_only(monkeypatch):
    monkeypatch.setattr(
        event_calendar,
        "build_calendar",
        lambda tickers, **kwargs: {
            **_sample_report(),
            "events": _sample_report()["events"][1:],
            "warnings": [],
        },
    )
    result = CliRunner().invoke(
        app,
        ["calendar", "--days", "14", "--tickers", "", "--json"],
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["days"] == 14
    assert payload["events"][0]["title"] == "Jobs report"
    assert payload["warnings"] == []


def test_calendar_cli_macro_schedule_offline():
    result = CliRunner().invoke(
        app,
        ["calendar", "--days", "14", "--tickers", "", "--json"],
    )
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["days"] == 14
    assert payload["events"]
    # On the environment's 2026-12-26 as-of date the Jan 8 2027 jobs report
    # is inside a 14-day window and uses the canonical flag wording.
    if payload["as_of"] <= "2026-12-26":
        assert any(
            e["title"] == "Jobs report"
            and e["flag"] == "Jobs report in 13 days"
            for e in payload["events"]
        )


def test_calendar_cli_rejects_negative_days():
    result = CliRunner().invoke(app, ["calendar", "--days", "-1"])
    assert result.exit_code == 1
    assert "--days must be zero or positive" in result.output


def _event_run() -> BriefRun:
    return BriefRun(
        run_date=date(2026, 12, 26),
        generated_at=datetime(2026, 12, 26, 18, 0),
        weights_used={},
        scores=[TickerScore(ticker="NVDA", composite=42.0, price=100.0)],
        events=[
            {
                "date": "2026-12-27",
                "days_away": 1,
                "kind": "ex_dividend",
                "label": "Ex-dividend",
                "ticker": "NVDA",
                "flag": "ex-dividend tomorrow",
                "detail": "Ex-dividend date",
            },
            {
                "date": "2026-12-28",
                "days_away": 2,
                "kind": "earnings",
                "label": "Earnings",
                "ticker": "NVDA",
                "flag": "earnings in 2 days",
                "detail": "Scheduled earnings release",
            },
            {
                "date": "2026-12-29",
                "days_away": 3,
                "kind": "macro",
                "label": "Macro",
                "ticker": None,
                "flag": "FOMC in 3 days",
                "detail": "FOMC rate decision",
            },
        ],
    )


def test_brief_cli_renders_upcoming_event_flags(monkeypatch):
    monkeypatch.setattr("src.brief.run_brief", lambda **_: _event_run())
    monkeypatch.setattr(planning, "plans_for_brief", lambda run, limit=5: [])
    monkeypatch.setattr("main.portfolio.log_daily_snapshot", lambda: None)
    result = CliRunner().invoke(app, ["brief"])
    assert result.exit_code == 0
    out = result.output
    assert "Upcoming Events" in out
    assert "earnings in 2 days" in out
    assert "ex-dividend tomorrow" in out
    assert "FOMC in 3 days" in out
    assert "Macro" in out


def test_settings_cli_earnings_calendar_options():
    result = CliRunner().invoke(
        app,
        [
            "settings",
            "--earnings-block-days",
            "3",
            "--earnings-warn-days",
            "5",
        ],
    )
    assert result.exit_code == 0
    assert "Earnings warning window" in result.output
    assert "5d before earnings" in result.output
    assert "Earnings buy block" in result.output
    assert "3d before earnings" in result.output
    limits = load_risk_settings()
    assert limits["earnings_block_days"] == 3.0
    assert limits["earnings_warn_days"] == 5.0

    # 0 is explicitly allowed to disable the blackout.
    disabled = CliRunner().invoke(app, ["settings", "--earnings-block-days", "0"])
    assert disabled.exit_code == 0
    assert load_risk_settings()["earnings_block_days"] == 0.0
    assert "disabled" in disabled.output

    negative = CliRunner().invoke(app, ["settings", "--earnings-block-days", "-1"])
    assert negative.exit_code == 1
    assert "earnings_block_days" in negative.output


def test_calendar_cli_shows_active_blackout_rule(monkeypatch):
    from src.config import update_risk_settings

    update_risk_settings({"earnings_block_days": 3})
    monkeypatch.setattr(
        event_calendar,
        "build_calendar",
        lambda tickers, **kwargs: _sample_report(),
    )
    result = CliRunner().invoke(app, ["calendar", "--tickers", "", "--days", "14"])
    assert result.exit_code == 0
    assert "Earnings buy block active" in result.output
    assert "3d before earnings" in result.output
