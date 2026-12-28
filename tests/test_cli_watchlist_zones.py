"""CLI tests for `watchlist zones` (P1.5)."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from main import app, console
from src import watchlist_zones
from src.database import ALL_MODELS, add_to_watchlist, db, init_db


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    monkeypatch.setattr(console, "_width", 240)
    monkeypatch.setattr("main._maybe_sync_watchlist", lambda: None)
    for name in (
        "DATABASE_REST_URL",
        "SUPABASE_PUBLISHABLE_KEY",
        "SUPABASE_ANON_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "src.brief.fetch_brief_watchlist", lambda: []
    )
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _zones():
    first = watchlist_zones.build_zone(
        "NVDA",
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
    second = watchlist_zones.build_zone(
        "MSFT",
        {
            "price": 420.0,
            "currency": "USD",
            "action": "Watch",
            "entry_low": 390.0,
            "entry_high": 400.0,
            "stop": 375.0,
            "target_1": 430.0,
            "target_2": 450.0,
            "rr": 2.0,
            "accepted": True,
        },
        conviction=-5.0,
    )
    return [first, second]


def test_watchlist_zones_table_and_json(monkeypatch):
    add_to_watchlist("NVDA")
    add_to_watchlist("MSFT")
    monkeypatch.setattr(
        watchlist_zones, "build_watchlist_zones", lambda **kwargs: _zones()
    )

    result = CliRunner().invoke(app, ["watchlist", "zones"])
    assert result.exit_code == 0, result.output
    assert "Watchlist Entry Zones (2)" in result.output
    assert "NVDA" in result.output
    assert "MSFT" in result.output
    assert "95.00–97.00" in result.output
    assert "+30.0 (buy)" in result.output
    assert "pulls back into 95.00–97.00" in result.output
    assert "alerts add --type entry_zone" in result.output

    as_json = CliRunner().invoke(app, ["watchlist", "zones", "--json"])
    assert as_json.exit_code == 0
    payload = json.loads(as_json.output)
    assert [row["ticker"] for row in payload] == ["NVDA", "MSFT"]
    assert payload[0]["entry_low"] == 95.0
    assert payload[0]["conviction_label"] == "buy"
    assert "buy_trigger" in payload[0]


def test_watchlist_zones_empty_and_limit(monkeypatch):
    empty = CliRunner().invoke(app, ["watchlist", "zones"])
    assert empty.exit_code == 0
    assert "Watchlist is empty" in empty.output

    captured = {}

    def _fake_build(**kwargs):
        captured.update(kwargs)
        return _zones()

    monkeypatch.setattr(watchlist_zones, "build_watchlist_zones", _fake_build)
    result = CliRunner().invoke(app, ["watchlist", "zones", "--limit", "1"])
    assert result.exit_code == 0
    assert captured["limit"] == 1
    assert "Watchlist Entry Zones (2)" in result.output

    bad = CliRunner().invoke(app, ["watchlist", "zones", "--limit", "-1"])
    assert bad.exit_code == 1
    assert "--limit" in bad.output

    called = {"build": False}

    def _track(**kwargs):
        called["build"] = True
        return _zones()

    monkeypatch.setattr(watchlist_zones, "build_watchlist_zones", _track)
    all_rows = CliRunner().invoke(app, ["watchlist", "zones"])
    assert all_rows.exit_code == 0
    assert called["build"] is True


def test_watchlist_zones_persist_and_failure(monkeypatch):
    monkeypatch.setattr(
        watchlist_zones, "build_watchlist_zones", lambda **kwargs: _zones()
    )
    seen = []

    def _persist(zones):
        seen.append([z.ticker for z in zones])
        return True

    monkeypatch.setattr(watchlist_zones, "persist_zones_to_supabase", _persist)
    ok = CliRunner().invoke(app, ["watchlist", "zones", "--persist"])
    assert ok.exit_code == 0
    assert "Watchlist zones persisted to Supabase" in ok.output
    assert seen == [["NVDA", "MSFT"]]

    monkeypatch.setattr(
        watchlist_zones, "persist_zones_to_supabase", lambda zones: False
    )
    failed = CliRunner().invoke(app, ["watchlist", "zones", "--persist"])
    assert failed.exit_code == 0
    assert "not persisted" in failed.output

    failed_json = CliRunner().invoke(
        app, ["watchlist", "zones", "--persist", "--json"]
    )
    assert failed_json.exit_code == 0
    assert json.loads(failed_json.output)[0]["ticker"] == "NVDA"


def test_watchlist_show_add_remove_still_work():
    added = CliRunner().invoke(
        app, ["watchlist", "add", "--ticker", "NVDA,MSFT"]
    )
    assert added.exit_code == 0
    assert "Added NVDA" in added.output
    shown = CliRunner().invoke(app, ["watchlist", "show"])
    assert shown.exit_code == 0
    assert "NVDA" in shown.output
    assert "MSFT" in shown.output
    removed = CliRunner().invoke(
        app, ["watchlist", "remove", "--ticker", "NVDA"]
    )
    assert removed.exit_code == 0
    assert "Removed NVDA" in removed.output
    bad = CliRunner().invoke(app, ["watchlist", "add"])
    assert bad.exit_code == 1
    assert "Provide --ticker" in bad.output
    bad_remove = CliRunner().invoke(app, ["watchlist", "remove"])
    assert bad_remove.exit_code == 1
