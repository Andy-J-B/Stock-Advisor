"""CLI holiday guard: --persist refuses to write on non-trading days."""

from __future__ import annotations

from datetime import date

import pytest
from typer.testing import CliRunner

import main
from main import app, console
from src import market_calendar
from src.database import ALL_MODELS, db, init_db


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    monkeypatch.setattr(console, "_width", 200)
    monkeypatch.setattr(
        market_calendar,
        "market_day_status",
        lambda day=None: market_calendar.MarketDayStatus(
            day=day or date(2026, 12, 25), us_open=False, ca_open=False
        ),
    )
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def test_brief_persist_blocked_on_holiday(monkeypatch):
    monkeypatch.setattr(
        "src.brief.run_brief",
        lambda **kwargs: pytest.fail("brief should not run on a holiday persist"),
    )
    result = CliRunner().invoke(app, ["brief", "--persist"])
    assert result.exit_code == 1
    assert "Refusing to persist" in result.output
    assert "NYSE and TSX closed" in result.output


def test_top_buys_persist_blocked_on_holiday(monkeypatch):
    monkeypatch.setattr(
        "src.screener.screen",
        lambda **kwargs: pytest.fail("screen should not run on a holiday persist"),
    )
    result = CliRunner().invoke(app, ["top-buys", "--persist"])
    assert result.exit_code == 1
    assert "Refusing to persist" in result.output


def test_stock_status_persist_blocked_on_holiday(monkeypatch):
    monkeypatch.setattr(
        "src.market_leaders.get_market_leaders",
        lambda **kwargs: pytest.fail("stock-status should not run on a holiday persist"),
    )
    result = CliRunner().invoke(app, ["stock-status", "--persist"])
    assert result.exit_code == 1
    assert "Refusing to persist" in result.output


def test_force_bypasses_guard(monkeypatch):
    monkeypatch.setattr(
        market_calendar,
        "market_day_status",
        lambda day=None: pytest.fail("force must not consult the calendar"),
    )
    assert main._require_trading_day_for_persist(True) is None


def test_non_persist_brief_not_blocked(monkeypatch):
    from datetime import datetime

    from src.brief import BriefRun

    monkeypatch.setattr(
        "src.brief.run_brief",
        lambda **kwargs: BriefRun(
            run_date=date(2026, 12, 25),
            generated_at=datetime(2026, 12, 25, 17, 0),
            weights_used={},
            scores=[],
        ),
    )
    result = CliRunner().invoke(app, ["brief"])
    assert result.exit_code == 0
    assert "No tickers to score" in result.output
