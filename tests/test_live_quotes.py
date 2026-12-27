"""Tests for the dashboard live-quote helpers."""

import pytest

from src import live_quotes


class _FakeTicker:
    def __init__(self, ticker, *, fast=None, info=None, fast_exc=None, info_exc=None):
        self.ticker = ticker
        self._fast = fast or {}
        self._info = info or {}
        self._fast_exc = fast_exc
        self._info_exc = info_exc

    @property
    def fast_info(self):
        if self._fast_exc:
            raise self._fast_exc
        return self._fast

    @property
    def info(self):
        if self._info_exc:
            raise self._info_exc
        return self._info


def _patch_yf(monkeypatch, table):
    monkeypatch.setattr(live_quotes.yf, "Ticker", lambda symbol: table[symbol])


def test_fetch_live_quotes_reads_fast_info(monkeypatch):
    _patch_yf(
        monkeypatch,
        {
            "MSFT": _FakeTicker(
                "MSFT",
                fast={
                    "lastPrice": 110.0,
                    "previousClose": 100.0,
                    "currency": "USD",
                },
            ),
            "RY.TO": _FakeTicker(
                "RY.TO",
                fast={
                    "lastPrice": 50.0,
                    "regularMarketPreviousClose": 49.0,
                    "currency": "CAD",
                },
            ),
        },
    )

    quotes = live_quotes.fetch_live_quotes(["msft", "MSFT", " ry.to ", ""])

    assert set(quotes) == {"MSFT", "RY.TO"}
    assert quotes["MSFT"]["price"] == 110.0
    assert quotes["MSFT"]["previous_close"] == 100.0
    assert quotes["MSFT"]["day_change"] == 10.0
    assert quotes["MSFT"]["day_pct"] == pytest.approx(10.0)
    assert quotes["RY.TO"]["currency"] == "CAD"
    assert quotes["RY.TO"]["day_pct"] == pytest.approx((50.0 / 49.0 - 1) * 100, abs=1e-3)


def test_fetch_live_quotes_falls_back_to_info_and_omits_failures(monkeypatch):
    _patch_yf(
        monkeypatch,
        {
            "AAPL": _FakeTicker(
                "AAPL",
                fast={},
                info={
                    "currentPrice": 200.0,
                    "previousClose": 190.0,
                    "currency": "USD",
                },
            ),
            "BAD": _FakeTicker("BAD", fast_exc=RuntimeError("offline"), info_exc=RuntimeError()),
        },
    )

    quotes = live_quotes.fetch_live_quotes(["AAPL", "BAD"])

    assert quotes["AAPL"]["price"] == 200.0
    assert quotes["AAPL"]["day_pct"] == pytest.approx((200.0 / 190.0 - 1) * 100, abs=1e-3)
    assert "BAD" not in quotes


def test_fetch_ticker_stats_ignores_empty_info(monkeypatch):
    _patch_yf(
        monkeypatch,
        {
            "BOGUS": _FakeTicker("BOGUS", info={"shortName": "BOGUS"}),
            "OFFLINE": _FakeTicker("OFFLINE", info_exc=RuntimeError("timeout")),
        },
    )

    assert live_quotes.fetch_ticker_stats(["BOGUS", "OFFLINE"]) == {}


def test_fetch_ticker_stats_parses_fields(monkeypatch):
    _patch_yf(
        monkeypatch,
        {
            "MSFT": _FakeTicker(
                "MSFT",
                info={
                    "shortName": "Microsoft Corporation",
                    "sector": "Technology",
                    "industry": "Software",
                    "currency": "USD",
                    "marketCap": 3_000_000_000_000,
                    "trailingPE": 30.5,
                    "forwardPE": 25.0,
                    "dividendYield": 0.8,
                    "fiftyTwoWeekHigh": 400.0,
                    "fiftyTwoWeekLow": 300.0,
                    "52WeekChange": 0.123,
                    "volume": 20_000_000,
                    "averageVolume": 22_000_000,
                    "beta": 0.95,
                    "targetMeanPrice": 420.0,
                },
            ),
            "EMPTY": _FakeTicker("EMPTY", info={}),
        },
    )

    stats = live_quotes.fetch_ticker_stats(["MSFT", "EMPTY"])

    assert set(stats) == {"MSFT"}
    msft = stats["MSFT"]
    assert msft["name"] == "Microsoft Corporation"
    assert msft["pe"] == 30.5
    assert msft["forward_pe"] == 25.0
    assert msft["dividend_yield"] == 0.8
    assert msft["high_52w"] == 400.0
    assert msft["low_52w"] == 300.0
    assert msft["fifty_two_week_change_pct"] == pytest.approx(12.3)
    assert msft["target_mean"] == 420.0


def test_fetch_ticker_stats_includes_country_and_quote_type(monkeypatch):
    _patch_yf(
        monkeypatch,
        {
            "VFV.TO": _FakeTicker(
                "VFV.TO",
                info={
                    "shortName": "Vanguard S&P 500 Index ETF",
                    "sector": "",
                    "country": "Canada",
                    "quoteType": "ETF",
                    "currency": "CAD",
                    "beta": 1.0,
                },
            )
        },
    )
    stats = live_quotes.fetch_ticker_stats(["VFV.TO"])
    assert stats["VFV.TO"]["country"] == "Canada"
    assert stats["VFV.TO"]["quote_type"] == "ETF"


def test_fetch_fx_uses_primary_then_fallback(monkeypatch):
    class _Resp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self._payload

    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise RuntimeError("primary down")
        return _Resp({"usd": {"cad": 1.41}})

    monkeypatch.setattr(live_quotes.httpx, "get", fake_get)

    assert live_quotes.fetch_fx_usd_cad(fallback=1.35) == 1.41
    assert len(calls) == 2


def test_fetch_fx_returns_fallback_when_offline(monkeypatch):
    def fake_get(url, timeout):
        raise RuntimeError("offline")

    monkeypatch.setattr(live_quotes.httpx, "get", fake_get)

    assert live_quotes.fetch_fx_usd_cad(fallback=1.32) == 1.32


def _holding(ticker, *, shares=10.0, avg_price=100.0, **extra):
    row = {
        "ticker": ticker,
        "account": "CAD",
        "shares": shares,
        "avg_price": avg_price,
    }
    row.update(extra)
    return row


def test_reprice_portfolio_converts_usd_and_cad_to_cad():
    holdings = [
        _holding("MSFT", shares=10, avg_price=100, account="USD", currency="USD"),
        _holding("RY.TO", shares=20, avg_price=50, account="CAD", currency="CAD"),
    ]
    quotes = {
        "MSFT": {
            "price": 120.0,
            "previous_close": 110.0,
            "currency": "USD",
        },
        "RY.TO": {
            "price": 55.0,
            "previous_close": 54.0,
            "currency": "CAD",
        },
    }

    result = live_quotes.reprice_portfolio(
        holdings, quotes, 1.4, cash_cad=500.0, initial_cad=1000.0
    )

    msft = next(r for r in result["rows"] if r["ticker"] == "MSFT")
    ry = next(r for r in result["rows"] if r["ticker"] == "RY.TO")
    assert msft["value_cad"] == pytest.approx(10 * 120 * 1.4)
    assert msft["cost_cad"] == pytest.approx(10 * 100 * 1.4)
    assert msft["return_cad"] == pytest.approx(280.0)
    assert msft["day_chg_cad"] == pytest.approx(10 * 10 * 1.4)
    assert ry["value_cad"] == pytest.approx(20 * 55)
    assert ry["cost_cad"] == pytest.approx(20 * 50)
    assert ry["day_chg_cad"] == pytest.approx(20 * 1)

    assert result["invested"] == pytest.approx(1680 + 1100)
    assert result["cash"] == pytest.approx(500)
    assert result["net_worth"] == pytest.approx(3280)
    assert result["cost"] == pytest.approx(1400 + 1000)
    assert result["return_cad"] == pytest.approx(380)
    assert result["day_chg"] == pytest.approx(140 + 20)
    assert result["day_pct"] == pytest.approx(160 / (2780 - 160) * 100)
    assert result["all_time_cad"] == pytest.approx(2280)
    assert result["all_time_pct"] == pytest.approx(228.0)
    assert result["live_count"] == 2
    assert result["missing"] == []


def test_reprice_portfolio_uses_cost_basis_cad_when_present():
    holdings = [
        _holding(
            "AAPL",
            shares=5,
            avg_price=100,
            currency="USD",
            cost_basis_cad=900.0,
        )
    ]
    quotes = {"AAPL": {"price": 200.0, "previous_close": 190.0, "currency": "USD"}}

    result = live_quotes.reprice_portfolio(holdings, quotes, 1.5)

    row = result["rows"][0]
    assert row["cost_cad"] == pytest.approx(900)
    assert row["value_cad"] == pytest.approx(5 * 200 * 1.5)
    assert row["return_cad"] == pytest.approx(600)


def test_reprice_portfolio_falls_back_to_snapshot_then_cost():
    holdings = [
        _holding(
            "FALLBACK",
            shares=2,
            avg_price=80,
            currency="CAD",
            fallback_price=100.0,
            fallback_day_pct=25.0,
        ),
        _holding("NOPRICE", shares=3, avg_price=40, currency="CAD"),
    ]

    result = live_quotes.reprice_portfolio(holdings, {}, 1.35)

    fallback = next(r for r in result["rows"] if r["ticker"] == "FALLBACK")
    noprice = next(r for r in result["rows"] if r["ticker"] == "NOPRICE")
    assert fallback["price"] == 100.0
    assert fallback["price_source"] == "snapshot"
    # previous close derived from the snapshot day % => 100 / 1.25 = 80
    assert fallback["previous_close"] == pytest.approx(80.0)
    assert fallback["day_chg_cad"] == pytest.approx(2 * 20)
    assert noprice["price"] == 40.0
    assert noprice["price_source"] == "cost"
    assert noprice["value_cad"] == pytest.approx(120.0)
    assert noprice["day_chg_cad"] == 0.0
    assert result["live_count"] == 0
    assert result["missing"] == ["FALLBACK", "NOPRICE"]


def test_pnl_color_green_red_and_neutral():
    assert live_quotes.PNL_GREEN in live_quotes.pnl_color(1.2)
    assert live_quotes.PNL_RED in live_quotes.pnl_color(-0.5)
    assert live_quotes.pnl_color(0) == ""
    assert live_quotes.pnl_color(None) == ""
    assert live_quotes.pnl_color("not-a-number") == ""


def test_build_holdings_table_merges_stats_and_derived_metrics():
    rows = [
        {
            "ticker": "MSFT",
            "account": "USD",
            "currency": "USD",
            "shares": 10,
            "avg_price": 300,
            "price": 200.0,
            "day_pct": 2.5,
            "day_chg_cad": 7.0,
            "value_cad": 2800.0,
            "return_cad": -1400.0,
            "return_pct": -33.3,
            "price_source": "live",
        },
        {
            "ticker": "NOSTATS",
            "account": "CAD",
            "currency": "CAD",
            "shares": 2,
            "avg_price": 10,
            "price": 12.0,
            "day_pct": 0.0,
            "day_chg_cad": 0.0,
            "value_cad": 24.0,
            "return_cad": 4.0,
            "return_pct": 20.0,
            "price_source": "snapshot",
        },
    ]
    stats = {
        "MSFT": {
            "name": "Microsoft Corporation",
            "sector": "Technology",
            "high_52w": 250.0,
            "low_52w": 100.0,
            "target_mean": 220.0,
            "pe": 30.0,
            "forward_pe": 25.0,
            "dividend_yield": 0.8,
            "market_cap": 3e12,
            "beta": 0.9,
            "fifty_two_week_change_pct": 12.0,
        }
    }

    table = live_quotes.build_holdings_table(rows, stats)

    msft, nostats = table
    assert msft["Ticker"] == "MSFT"
    assert msft["Company"] == "Microsoft Corporation"
    assert msft["Sector"] == "Technology"
    assert msft["% from 52w High"] == pytest.approx((200 / 250 - 1) * 100)
    assert msft["Upside %"] == pytest.approx((220 / 200 - 1) * 100)
    assert msft["P/E"] == 30.0
    assert msft["Market Cap"] == 3e12
    assert msft["Price Source"] == "live"
    assert nostats["Company"] == "NOSTATS"
    assert nostats["% from 52w High"] is None
    assert nostats["Upside %"] is None
    assert nostats["P/E"] is None


def test_reprice_portfolio_infers_currency_from_ticker_suffix():
    holdings = [
        _holding("TD.TO", shares=1, avg_price=50),
        _holding("VOO", shares=1, avg_price=100),
    ]
    quotes = {
        "TD.TO": {"price": 60.0, "previous_close": 60.0},
        "VOO": {"price": 110.0, "previous_close": 110.0},
    }

    result = live_quotes.reprice_portfolio(holdings, quotes, 1.5)

    rows = {r["ticker"]: r for r in result["rows"]}
    assert rows["TD.TO"]["currency"] == "CAD"
    assert rows["TD.TO"]["value_cad"] == pytest.approx(60.0)
    assert rows["VOO"]["currency"] == "USD"
    assert rows["VOO"]["value_cad"] == pytest.approx(165.0)
