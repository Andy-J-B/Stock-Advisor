"""Tests for the earnings / dividend / macro event calendar (P1.4)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from src import data_client, event_calendar
from src.event_calendar import (
    CalendarEvent,
    KIND_DIVIDEND_PAY,
    KIND_EARNINGS,
    KIND_EX_DIVIDEND,
    KIND_MACRO,
    KIND_SPLIT,
    build_calendar,
    countdown_phrase,
    flag_lines,
    macro_events,
)


TODAY = date(2026, 12, 26)


# ---------------------------------------------------------------------------
# Countdown phrasing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "days", "title", "expected"),
    [
        (KIND_EARNINGS, 0, "Earnings", "earnings today"),
        (KIND_EARNINGS, 1, "Earnings", "earnings tomorrow"),
        (KIND_EARNINGS, 2, "Earnings", "earnings in 2 days"),
        (KIND_EX_DIVIDEND, 1, "Ex-dividend", "ex-dividend tomorrow"),
        (KIND_DIVIDEND_PAY, 4, "Dividend pay", "dividend pay date in 4 days"),
        (KIND_SPLIT, 5, "Split", "split in 5 days"),
        (KIND_MACRO, 0, "FOMC", "FOMC today"),
        (KIND_MACRO, 3, "FOMC", "FOMC in 3 days"),
        (KIND_MACRO, 3, "Jobs report", "Jobs report in 3 days"),
    ],
)
def test_countdown_phrase(kind, days, title, expected):
    assert countdown_phrase(kind, days, title) == expected


def test_calendar_event_flag_and_dict():
    event = CalendarEvent(
        date=TODAY + timedelta(days=2),
        kind=KIND_EARNINGS,
        title="Earnings",
        ticker="NVDA",
        detail="Scheduled earnings release",
        source="yfinance",
    )
    payload = event.to_dict(TODAY)
    assert payload["date"] == "2026-12-28"
    assert payload["days_away"] == 2
    assert payload["flag"] == "earnings in 2 days"
    assert payload["label"] == "Earnings"
    assert payload["ticker"] == "NVDA"


# ---------------------------------------------------------------------------
# Calendar building
# ---------------------------------------------------------------------------


def test_build_calendar_filters_window_dedupes_and_sorts():
    calls = []

    def loader(ticker):
        calls.append(ticker)
        if ticker == "NVDA":
            return {
                "earnings_date": "2026-12-28",
                "ex_dividend_date": "2026-12-27",
                "dividend_pay_date": "2026-12-31",
                "split_date": "2027-01-05",
            }
        if ticker == "OLD":
            return {
                "earnings_date": "2026-12-01",  # in the past -> excluded
                "ex_dividend_date": "2026-12-25",  # yesterday -> excluded
            }
        return {}

    report = build_calendar(
        ["NVDA", "nvda", "OLD", "EMPTY"],
        days=7,
        today=TODAY,
        include_macro=False,
        corporate_loader=loader,
    )
    # Duplicate tickers collapse before provider lookups.
    assert calls == ["NVDA", "OLD", "EMPTY"]
    flags = [(e["date"], e["ticker"], e["flag"]) for e in report["events"]]
    assert flags == [
        ("2026-12-27", "NVDA", "ex-dividend tomorrow"),
        ("2026-12-28", "NVDA", "earnings in 2 days"),
        ("2026-12-31", "NVDA", "dividend pay date in 5 days"),
    ]
    assert report["start"] == "2026-12-26"
    assert report["end"] == "2027-01-02"
    assert report["days"] == 7
    assert report["counts"] == {
        "ex_dividend": 1,
        "earnings": 1,
        "dividend_pay": 1,
    }
    assert report["warnings"] == []


def test_build_calendar_isolates_loader_failure():
    def loader(ticker):
        if ticker == "BAD":
            raise RuntimeError("provider down")
        return {"earnings_date": "2026-12-28"}

    report = build_calendar(
        ["BAD", "GOOD"],
        days=7,
        today=TODAY,
        include_macro=False,
        corporate_loader=loader,
    )
    assert [e["ticker"] for e in report["events"]] == ["GOOD"]
    assert any("Corporate events unavailable for BAD" in w for w in report["warnings"])


def test_build_calendar_includes_macro_events_and_flags():
    report = build_calendar(
        [],
        days=35,
        today=TODAY,
        include_macro=True,
        corporate_loader=lambda ticker: {},
    )
    flags = {e["title"]: e["flag"] for e in report["events"]}
    # Jobs report Jan 8, CPI Jan 13, FOMC Jan 27 2027.
    assert flags["Jobs report"] == "Jobs report in 13 days"
    assert flags["CPI"] == "CPI in 18 days"
    assert flags["FOMC"] == "FOMC in 32 days"
    # Sorted by date, macro allowed alongside corporate data.
    dates = [e["date"] for e in report["events"]]
    assert dates == sorted(dates)
    assert all(e["kind"] == KIND_MACRO for e in report["events"])


def test_build_calendar_can_exclude_macro():
    report = build_calendar(
        [],
        days=35,
        today=TODAY,
        include_macro=False,
        corporate_loader=lambda ticker: {},
    )
    assert report["events"] == []


def test_build_calendar_warns_beyond_macro_coverage():
    report = build_calendar(
        [],
        days=600,
        today=TODAY,
        include_macro=True,
        corporate_loader=lambda ticker: {},
    )
    assert any("Macro schedule coverage ends" in w for w in report["warnings"])


def test_build_calendar_rejects_negative_days():
    with pytest.raises(ValueError, match="days must be zero or positive"):
        build_calendar([], days=-1, today=TODAY, corporate_loader=lambda t: {})


def test_macro_events_filters_inclusive_window():
    events = macro_events(date(2027, 1, 27), date(2027, 1, 27))
    assert len(events) == 1
    assert events[0].title == "FOMC"
    assert events[0].date == date(2027, 1, 27)


def test_flag_lines_formats_ticker_and_macro():
    events = [
        {
            "date": "2026-12-27",
            "ticker": "NVDA",
            "flag": "ex-dividend tomorrow",
        },
        {
            "date": "2026-12-29",
            "ticker": None,
            "flag": "FOMC in 3 days",
        },
    ]
    assert flag_lines(events) == [
        "NVDA: ex-dividend tomorrow (2026-12-27)",
        "FOMC in 3 days (2026-12-29)",
    ]
    assert event_calendar.brief_flags(events, limit=1) == [
        "NVDA: ex-dividend tomorrow (2026-12-27)"
    ]


# ---------------------------------------------------------------------------
# yfinance corporate event parsing
# ---------------------------------------------------------------------------


def test_extract_corporate_events_parses_calendar_info_and_splits():
    calendar = {
        "Earnings Date": [TODAY + timedelta(days=10)],
        "Ex-Dividend Date": [TODAY + timedelta(days=2)],
        "Dividend Date": [TODAY + timedelta(days=20)],
    }
    # Split date in the future through the history feed.
    splits = {TODAY + timedelta(days=5): 2.0}
    result = data_client.extract_corporate_events(
        calendar,
        {},
        splits=splits,
        today=TODAY,
    )
    assert result["earnings_date"] == (TODAY + timedelta(days=10)).isoformat()
    assert result["ex_dividend_date"] == (TODAY + timedelta(days=2)).isoformat()
    assert result["dividend_pay_date"] == (TODAY + timedelta(days=20)).isoformat()
    assert result["split_date"] == (TODAY + timedelta(days=5)).isoformat()
    assert result["split_factor"] == 2.0
    assert result["source"] == "yfinance"


def test_extract_corporate_events_falls_back_to_info_and_ignores_past():
    from datetime import datetime, timezone

    future_ts = int(
        datetime(2027, 1, 15, 12, 0, tzinfo=timezone.utc).timestamp()
    )
    future_ms = int(
        datetime(2027, 2, 15, 12, 0, tzinfo=timezone.utc).timestamp() * 1000
    )
    result = data_client.extract_corporate_events(
        {"Earnings Date": [TODAY - timedelta(days=5)]},
        {
            "earningsTimestampStart": future_ts,
            "exDividendDate": future_ts,
            "dividendDate": future_ms,
        },
        today=TODAY,
    )
    assert result["earnings_date"] == "2027-01-15"
    assert result["ex_dividend_date"] == "2027-01-15"
    assert result["dividend_pay_date"] == "2027-02-15"
    assert result["split_date"] is None


def test_get_corporate_events_caches_and_isolates_failure(monkeypatch):
    cache = {}
    future = (TODAY + timedelta(days=8)).isoformat()

    class FakeTicker:
        def __init__(self, ticker):
            if ticker == "BOOM":
                raise RuntimeError("offline")
            self.calendar = {
                "Earnings Date": [TODAY + timedelta(days=8)],
                "Ex-Dividend Date": [TODAY + timedelta(days=4)],
                "Dividend Date": [TODAY + timedelta(days=12)],
            }
            self.splits = {}

    monkeypatch.setattr(data_client.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(data_client, "cache_get", lambda key, ttl: cache.get(key))
    monkeypatch.setattr(
        data_client,
        "cache_set",
        lambda key, value: cache.__setitem__(key, value),
    )
    monkeypatch.setattr(data_client, "get_ticker_info", lambda ticker: {})

    result = data_client.get_corporate_events("AAA")
    assert result["earnings_date"] == future
    assert result["ticker"] == "AAA"
    # Second call comes from the in-memory cache.
    assert data_client.get_corporate_events("AAA") == result

    broken = data_client.get_corporate_events("BOOM")
    assert broken["earnings_date"] is None
    assert broken["ex_dividend_date"] is None
    assert broken["dividend_pay_date"] is None
    assert broken["split_date"] is None
