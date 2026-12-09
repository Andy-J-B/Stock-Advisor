"""Tests for outcome tracking / track record evaluation."""

import json
from datetime import date, timedelta

import pytest

from src import track_record
from src.database import ALL_MODELS, db, init_db
from src.track_record import (
    Bar,
    Outcome,
    Signal,
    evaluate_signals,
    summarize,
    spearman,
)


@pytest.fixture(autouse=True)
def memory_db():
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _bars(start: date, closes: list[float], lows: list[float] | None = None) -> list[Bar]:
    out = []
    for i, close in enumerate(closes):
        low = lows[i] if lows else close
        out.append(Bar(date=start + timedelta(days=i), close=close, low=low))
    return out


def _signal(
    run_date: date,
    ticker: str = "AAA",
    composite: float = 50.0,
    action: str = "add",
) -> Signal:
    return Signal(
        run_date=run_date,
        ticker=ticker,
        composite=composite,
        action=action,
        sentiment=20.0,
        technical=10.0,
        ml_pred=30.0,
        analyst=15.0,
    )


def test_entry_uses_first_close_after_signal():
    start = date(2026, 1, 2)
    signal = _signal(start)
    prices = {"AAA": _bars(start, [100.0, 110.0, 121.0])}
    bench = {"SPY": _bars(start, [100.0, 105.0, 110.0])}

    outcomes = evaluate_signals([signal], prices, bench, horizons=[1])

    assert len(outcomes) == 1
    outcome = outcomes[0]
    # Signal-day close (100) must not be used as the entry.
    assert outcome.entry_price == 110.0
    assert outcome.entry_date == start + timedelta(days=1)
    assert outcome.exit_date == start + timedelta(days=2)
    assert outcome.return_pct == pytest.approx(10.0)
    assert outcome.benchmark_return_pct == pytest.approx((110 / 105 - 1) * 100)
    assert outcome.excess_return_pct == pytest.approx(
        10.0 - (110 / 105 - 1) * 100
    )
    assert outcome.hit is True


def test_horizon_not_elapsed_is_skipped():
    start = date(2026, 1, 2)
    signal = _signal(start)
    prices = {"AAA": _bars(start, [100.0, 110.0])}  # only the entry bar
    bench = {"SPY": _bars(start, [100.0, 105.0])}

    assert evaluate_signals([signal], prices, bench, horizons=[1]) == []


def test_missing_ticker_price_is_skipped_not_zeroed():
    signal = _signal(date(2026, 1, 2))
    bench = {"SPY": _bars(date(2026, 1, 2), [100.0, 101.0, 102.0])}

    assert evaluate_signals([signal], {}, bench, horizons=[1]) == []


def test_bearish_call_hits_when_it_underperforms_benchmark():
    start = date(2026, 1, 2)
    signal = _signal(start, composite=-60.0, action="sell")
    prices = {"AAA": _bars(start, [100.0, 100.0, 95.0])}
    bench = {"SPY": _bars(start, [100.0, 100.0, 102.0])}

    outcome = evaluate_signals([signal], prices, bench, horizons=[1])[0]

    assert outcome.return_pct == pytest.approx(-5.0)
    assert outcome.excess_return_pct < 0
    assert outcome.hit is True  # bearish call + underperformance = correct


def test_max_adverse_excursion_uses_intraday_low():
    start = date(2026, 1, 2)
    signal = _signal(start)
    prices = {"AAA": _bars(start, [100.0, 100.0, 105.0], lows=[100.0, 90.0, 104.0])}
    bench = {"SPY": _bars(start, [100.0, 100.0, 101.0])}

    outcome = evaluate_signals([signal], prices, bench, horizons=[1])[0]

    assert outcome.max_adverse_excursion_pct == pytest.approx(-10.0)


def test_spearman_is_rank_based_and_handles_ties():
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [30, 20, 10]) == pytest.approx(-1.0)
    # Ties get average ranks; correlation is still defined.
    assert spearman([1, 1, 2, 3], [1, 2, 3, 4]) is not None


def test_default_benchmark_matches_currency():
    assert track_record.default_benchmark_for("NVDA") == "SPY"
    assert track_record.default_benchmark_for("RY.TO") == "XIU.TO"


def test_benchmark_return_is_converted_into_ticker_currency():
    start = date(2026, 1, 2)
    signal = _signal(start, ticker="AAA")
    prices = {"AAA": _bars(start, [100.0, 100.0, 110.0])}
    # CAD benchmark rises 5%; CAD weakens from 1.30 to 1.40 CAD/USD.
    bench = {"XIU.TO": _bars(start, [100.0, 100.0, 105.0])}
    fx = _bars(start, [1.30, 1.30, 1.40])

    outcome = evaluate_signals(
        [signal],
        prices,
        bench,
        horizons=[1],
        benchmark_override="XIU.TO",
        fx_bars=fx,
    )[0]

    # A CAD return converted to USD: (1.05) * (1.30/1.40) - 1.
    expected = (1.05 * (1.30 / 1.40) - 1.0) * 100.0
    assert outcome.fx_adjusted is True
    assert outcome.benchmark_return_pct == pytest.approx(expected)


def _outcome(i: int, composite: float, ret: float, horizon: int = 7) -> Outcome:
    return Outcome(
        run_date=date(2026, 1, 1),
        ticker=f"T{i:02d}",
        horizon_days=horizon,
        entry_date=date(2026, 1, 2),
        exit_date=date(2026, 1, 9),
        entry_price=100.0,
        exit_price=100.0 + ret,
        return_pct=ret,
        benchmark_return_pct=0.0,
        excess_return_pct=ret,
        max_adverse_excursion_pct=-abs(ret) / 2,
        hit=ret > 0,
        benchmark="SPY",
        action="add",
        composite=composite,
    )


def test_summary_reports_ic_decile_and_sample_warning():
    outcomes = [_outcome(i, composite=i, ret=i - 10) for i in range(20)]
    stats = summarize(outcomes)[0]

    assert stats["observations"] == 20
    assert stats["ic"] == pytest.approx(1.0)
    assert stats["decile_spread_pct"] > 0
    assert stats["sample_warning"] is True

    large = [_outcome(i, composite=i, ret=i - 30) for i in range(30)]
    assert summarize(large)[0]["sample_warning"] is False


def test_grouping_by_action_and_horizon():
    outcomes = [
        _outcome(1, 50, 2.0, horizon=7),
        _outcome(2, 40, 1.0, horizon=7),
        _outcome(3, -50, -2.0, horizon=30),
    ]
    by_horizon = summarize(outcomes, group_by="horizon")
    assert {row["group"] for row in by_horizon} == {"7d", "30d"}

    by_action = summarize(outcomes, group_by="action")
    assert [row["group"] for row in by_action] == ["add"]


def test_persist_outcomes_local_updates_recommendation():
    from src.database import Recommendation, SignalOutcome

    run_date = date(2026, 1, 2)
    Recommendation.create(
        ticker="AAA",
        run_date=run_date.isoformat(),
        action="add",
        score=50.0,
        rationale="{}",
    )
    outcome = evaluate_signals(
        [_signal(run_date)],
        {"AAA": _bars(run_date, [100.0, 100.0, 110.0])},
        {"SPY": _bars(run_date, [100.0, 100.0, 101.0])},
        horizons=[1],
    )[0]

    written = track_record.persist_outcomes_local([outcome])

    assert written == 1
    assert SignalOutcome.select().count() == 1
    rec = Recommendation.get(Recommendation.ticker == "AAA")
    stored = json.loads(rec.outcome_1d)
    assert stored["horizon_days"] == 1
    assert stored["return_pct"] == pytest.approx(10.0)


def test_load_signals_local_reads_component_breakdown():
    from src.database import Recommendation

    Recommendation.create(
        ticker="AAA",
        run_date="2026-01-02",
        action="add",
        score=42.0,
        rationale='{"components": {"sentiment": 5, "technical": 6, "ml": 7, "analyst": 8}}',
    )

    signals = track_record.load_signals_local(date(2026, 1, 1))

    assert len(signals) == 1
    assert signals[0].composite == 42.0
    assert signals[0].sentiment == 5.0
    assert signals[0].ml_pred == 7.0


def test_pending_outcome_reports_progress_until_horizon_elapses():
    start = date(2026, 1, 2)
    signal = _signal(start)
    # Signal day + entry day + two bars after entry; a 7d horizon is still open.
    prices = {"AAA": _bars(start, [100.0, 110.0, 112.0, 113.0])}
    bench = {"SPY": _bars(start, [100.0, 105.0, 106.0, 107.0])}

    outcomes = evaluate_signals(
        [signal], prices, bench, horizons=[7], include_pending=True
    )

    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert outcome.status == "pending"
    assert outcome.is_complete is False
    assert outcome.bars_elapsed == 2
    assert outcome.entry_price == 110.0
    assert outcome.exit_price is None
    assert outcome.return_pct is None
    assert outcome.hit is None


def test_pending_without_entry_bar_has_no_entry_price():
    start = date(2026, 1, 2)
    signal = _signal(start)
    prices = {"AAA": _bars(start, [100.0])}  # signal day only; entry not stored yet
    bench = {"SPY": _bars(start, [100.0])}

    outcome = evaluate_signals(
        [signal], prices, bench, horizons=[1], include_pending=True
    )[0]

    assert outcome.status == "pending"
    assert outcome.bars_elapsed == 0
    assert outcome.entry_date is None
    assert outcome.entry_price is None


def test_pending_rows_are_ignored_by_summary_and_ic():
    complete = [_outcome(i, composite=i, ret=i - 5) for i in range(5)]
    pending = Outcome(
        run_date=date(2026, 1, 1),
        ticker="PEND",
        horizon_days=7,
        entry_date=date(2026, 1, 2),
        exit_date=None,
        entry_price=100.0,
        exit_price=None,
        return_pct=None,
        benchmark_return_pct=None,
        excess_return_pct=None,
        max_adverse_excursion_pct=None,
        hit=None,
        benchmark="SPY",
        status="pending",
        bars_elapsed=2,
    )

    stats = summarize([*complete, pending])[0]
    assert stats["observations"] == 5

    ic = track_record.model_ic([*complete, pending], horizon=7)
    assert ic[0]["observations"] == 5


def _seed_prices(closes_by_symbol: dict[str, list[float]], start_index: int = 0) -> None:
    from src.database import Instrument, PriceBar

    base = date(2026, 1, 2)
    for symbol, closes in closes_by_symbol.items():
        instrument, _ = Instrument.get_or_create(
            symbol=symbol,
            exchange="",
            defaults={"currency": "USD"},
        )
        for offset, close in enumerate(closes, start=start_index):
            PriceBar.create(
                instrument=instrument,
                date=(base + timedelta(days=offset)).isoformat(),
                close=close,
                low=close,
            )


def test_evaluate_and_store_writes_pending_then_completes_once():
    from src.database import Recommendation, SignalOutcome

    Recommendation.create(
        ticker="AAA",
        run_date="2026-01-02",
        action="add",
        score=50.0,
        rationale="{}",
    )
    # Signal day + entry day only, so the 7d exit is not available yet.
    _seed_prices({"AAA": [100.0, 100.0], "SPY": [100.0, 100.0]})

    first = track_record.evaluate_and_store(
        since=date(2026, 1, 1),
        horizons=[7],
        source="local",
        allow_live=False,
        persist=True,
    )
    assert first == []  # nothing has matured
    row = SignalOutcome.get(SignalOutcome.ticker == "AAA")
    assert row.status == "pending"
    assert row.bars_elapsed == 0

    # Add the remaining bars through the 7d exit.
    _seed_prices(
        {"AAA": [102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
         "SPY": [100.5, 101.0, 101.5, 102.0, 102.5, 103.0, 103.5]},
        start_index=2,
    )

    second = track_record.evaluate_and_store(
        since=date(2026, 1, 1),
        horizons=[7],
        source="local",
        allow_live=False,
        persist=True,
    )
    assert len(second) == 1
    assert second[0].is_complete
    row = SignalOutcome.get(SignalOutcome.ticker == "AAA")
    assert row.status == "complete"
    assert row.bars_elapsed == 7
    assert row.return_pct == pytest.approx((108.0 / 100.0 - 1.0) * 100.0)


def test_evaluate_and_store_skips_unchanged_complete(monkeypatch):
    from src.database import Recommendation, SignalOutcome

    Recommendation.create(
        ticker="AAA",
        run_date="2026-01-02",
        action="add",
        score=50.0,
        rationale="{}",
    )
    _seed_prices(
        {
            "AAA": [100.0, 100.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
            "SPY": [100.0, 100.0, 100.5, 101.0, 101.5, 102.0, 102.5, 103.0, 103.5],
        }
    )

    first = track_record.evaluate_and_store(
        since=date(2026, 1, 1),
        horizons=[7],
        source="local",
        allow_live=False,
        persist=True,
    )
    assert len(first) == 1
    assert first[0].is_complete

    calls = []

    def _spy(rows):
        calls.append(list(rows))
        return 0

    monkeypatch.setattr(track_record, "persist_outcomes", _spy)
    second = track_record.evaluate_and_store(
        since=date(2026, 1, 1),
        horizons=[7],
        source="local",
        allow_live=False,
        persist=True,
    )

    assert len(second) == 1
    assert second[0].is_complete
    assert calls == []  # unchanged complete outcome was not recomputed or rewritten
    assert SignalOutcome.select().count() == 1


def test_evaluate_and_store_returns_only_requested_horizons():
    from src.database import Recommendation

    Recommendation.create(
        ticker="AAA",
        run_date="2026-01-02",
        action="add",
        score=50.0,
        rationale="{}",
    )
    _seed_prices(
        {
            "AAA": [100.0, 100.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
            "SPY": [100.0, 100.0, 100.5, 101.0, 101.5, 102.0, 102.5, 103.0, 103.5],
        }
    )

    both = track_record.evaluate_and_store(
        since=date(2026, 1, 1),
        horizons=[1, 7],
        source="local",
        allow_live=False,
        persist=True,
    )
    assert {o.horizon_days for o in both} == {1, 7}

    only_one = track_record.evaluate_and_store(
        since=date(2026, 1, 1),
        horizons=[1],
        source="local",
        allow_live=False,
        persist=False,
    )
    assert {o.horizon_days for o in only_one} == {1}


def test_evaluate_and_store_local_end_to_end():
    from src.database import Instrument, PriceBar, Recommendation, SignalOutcome

    Recommendation.create(
        ticker="AAA",
        run_date="2026-01-02",
        action="add",
        score=50.0,
        rationale="{}",
    )
    for symbol, closes in {
        "AAA": [100.0, 100.0, 110.0],
        "SPY": [100.0, 100.0, 101.0],
    }.items():
        instrument = Instrument.create(symbol=symbol, exchange="", currency="USD")
        for i, close in enumerate(closes):
            PriceBar.create(
                instrument=instrument,
                date=(date(2026, 1, 2) + timedelta(days=i)).isoformat(),
                close=close,
                low=close,
            )

    outcomes = track_record.evaluate_and_store(
        since=date(2026, 1, 1),
        horizons=[1],
        source="local",
        allow_live=False,
        persist=True,
    )

    assert len(outcomes) == 1
    assert outcomes[0].ticker == "AAA"
    assert SignalOutcome.select().count() == 1

