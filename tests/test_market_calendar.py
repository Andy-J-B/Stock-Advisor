"""Tests for the NYSE/TSX trading-day guard."""

from __future__ import annotations

from datetime import date, datetime, timezone

from src import market_calendar


def test_market_today_uses_new_york_clock_not_runner_utc():
    # 00:06 UTC on Jan 1 is still 19:06 EST on Dec 31 — a trading day.
    assert market_calendar.market_today(
        datetime(2027, 1, 1, 0, 6, tzinfo=timezone.utc)
    ) == date(2026, 12, 31)
    # Summer DST: 03:30 UTC on Jul 2 is still 23:30 EDT on Jul 1.
    assert market_calendar.market_today(
        datetime(2026, 7, 2, 3, 30, tzinfo=timezone.utc)
    ) == date(2026, 7, 1)
    # Naive datetimes are treated as UTC.
    assert market_calendar.market_today(
        datetime(2027, 1, 1, 1, 0)
    ) == date(2026, 12, 31)


def test_default_guard_uses_market_date(monkeypatch, tmp_path):
    out = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr(
        market_calendar, "market_today", lambda now=None: date(2026, 12, 24)
    )
    assert market_calendar.main(["--github-output"]) == 0
    text = out.read_text()
    assert "should_run=true" in text
    assert "is_trading_day=true" in text


def test_christmas_closed():
    status = market_calendar.market_day_status(date(2026, 12, 25))
    assert status.us_open is False
    assert status.ca_open is False
    assert status.trading_day is False
    assert status.reason == "NYSE and TSX closed"


def test_boxing_day_tsx_only_closed():
    status = market_calendar.market_day_status(date(2026, 12, 28))
    assert status.us_open is True
    assert status.ca_open is False
    assert status.trading_day is False
    assert status.reason == "TSX closed"


def test_thanksgiving_us_only_closed():
    status = market_calendar.market_day_status(date(2026, 11, 26))
    assert status.us_open is False
    assert status.ca_open is True
    assert status.trading_day is False
    assert status.reason == "NYSE closed"


def test_canada_day_tsx_only_closed():
    status = market_calendar.market_day_status(date(2026, 7, 1))
    assert status.us_open is True
    assert status.ca_open is False
    assert status.trading_day is False


def test_good_friday_closed_both():
    assert market_calendar.is_trading_day(date(2026, 4, 3)) is False


def test_regular_trading_days_open():
    for day in (date(2026, 12, 24), date(2026, 12, 29), date(2026, 1, 2)):
        assert market_calendar.is_trading_day(day) is True, day


def test_weekend_closed():
    status = market_calendar.market_day_status(date(2026, 12, 26))
    assert status.us_open is False
    assert status.ca_open is False
    assert status.trading_day is False
    assert status.reason == "weekend"


def test_cli_github_output_on_holiday(tmp_path, monkeypatch):
    out = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert market_calendar.main(["--date", "2026-12-25", "--github-output"]) == 0
    text = out.read_text()
    assert "should_run=false" in text
    assert "is_trading_day=false" in text
    assert "reason=NYSE and TSX closed" in text


def test_cli_force_overrides_holiday(tmp_path, monkeypatch):
    out = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert (
        market_calendar.main(
            ["--date", "2026-12-25", "--github-output", "--force"]
        )
        == 0
    )
    assert "should_run=true" in out.read_text()


def test_cli_regular_day(tmp_path, monkeypatch):
    out = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert market_calendar.main(["--date", "2026-12-24", "--github-output"]) == 0
    text = out.read_text()
    assert "should_run=true" in text
    assert "is_trading_day=true" in text


def test_cli_rejects_bad_date(capsys):
    assert market_calendar.main(["--date", "not-a-date"]) == 2
    assert "Invalid --date" in capsys.readouterr().err
