"""Tests for the multi-predictor track-record dimension."""

from datetime import date, timedelta

import pytest

from src.database import ALL_MODELS, db, init_db
from src.track_record import (
    Bar,
    Signal,
    evaluate_and_store,
    evaluate_signals,
    fetch_outcomes_local,
    persist_outcomes_local,
    summarize,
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


def _bars(start: date, closes: list[float]) -> list[Bar]:
    return [
        Bar(date=start + timedelta(days=i), close=close, low=close)
        for i, close in enumerate(closes)
    ]


def _signal(
    run_date: date,
    *,
    predictor: str,
    direction: int,
    ticker: str = "AAA",
    horizon_days: int = 1,
) -> Signal:
    return Signal(
        run_date=run_date,
        ticker=ticker,
        composite=direction * 100.0,
        action=None,
        predictor=predictor,
        direction=direction,
        tier="research",
        horizon_days=horizon_days,
        score=direction * 100.0,
    )


def test_neutral_direction_is_a_no_call_not_a_miss():
    start = date(2026, 1, 2)
    signal = _signal(start, predictor="model", direction=0)
    prices = {"AAA": _bars(start, [100.0, 110.0, 121.0])}
    bench = {"SPY": _bars(start, [100.0, 105.0, 110.0])}

    outcomes = evaluate_signals([signal], prices, bench, horizons=[1])

    assert len(outcomes) == 1
    assert outcomes[0].hit is None
    stats = summarize(outcomes)[0]
    assert stats["observations"] == 1
    assert stats["directional_observations"] == 0
    assert stats["flat_observations"] == 1
    assert stats["hit_rate"] is None


def test_flat_rows_do_not_drag_the_hit_rate_down():
    start = date(2026, 1, 2)
    prices = {"AAA": _bars(start, [100.0, 110.0, 121.0])}
    bench = {"SPY": _bars(start, [100.0, 105.0, 110.0])}
    signals = [
        _signal(start, predictor="model", direction=1),
        _signal(start, predictor="model", direction=-1),
        _signal(start, predictor="model", direction=0),
    ]

    outcomes = evaluate_signals(signals, prices, bench, horizons=[1])
    stats = summarize(outcomes)[0]

    assert stats["observations"] == 3
    assert stats["directional_observations"] == 2
    assert stats["flat_observations"] == 1
    # One hit (bullish beats benchmark) and one miss (bearish does not).
    assert stats["hit_rate"] == pytest.approx(50.0)


def test_predictors_are_evaluated_and_grouped_independently():
    start = date(2026, 1, 2)
    prices = {"AAA": _bars(start, [100.0, 110.0, 121.0])}
    bench = {"SPY": _bars(start, [100.0, 105.0, 110.0])}
    signals = [
        _signal(start, predictor="quant_alg.tree_direction", direction=1),
        _signal(start, predictor="quant_alg.ma_rule", direction=-1),
    ]

    outcomes = evaluate_signals(signals, prices, bench, horizons=[1])
    assert len(outcomes) == 2
    by_predictor = {
        row["group"]: row for row in summarize(outcomes, group_by="predictor")
    }
    assert by_predictor["quant_alg.tree_direction"]["hit_rate"] == pytest.approx(100.0)
    assert by_predictor["quant_alg.ma_rule"]["hit_rate"] == pytest.approx(0.0)
    # Every outcome is keyed by predictor, so neither eclipses the other.
    assert len({(o.run_date, o.ticker, o.predictor) for o in outcomes}) == 2


def test_persist_and_fetch_roundtrip_keeps_predictor_fields():
    start = date(2026, 1, 2)
    prices = {"AAA": _bars(start, [100.0, 110.0, 121.0])}
    bench = {"SPY": _bars(start, [100.0, 105.0, 110.0])}
    signals = [
        _signal(start, predictor="model.a", direction=1),
        _signal(start, predictor="model.b", direction=0),
    ]
    outcomes = evaluate_signals(signals, prices, bench, horizons=[1])

    assert persist_outcomes_local(outcomes) == 2

    stored = {
        (o.run_date, o.ticker, o.predictor): o
        for o in fetch_outcomes_local(since=start)
    }
    assert set(stored) == {
        (start, "AAA", "model.a"),
        (start, "AAA", "model.b"),
    }
    assert stored[(start, "AAA", "model.a")].hit is True
    assert stored[(start, "AAA", "model.b")].hit is None
    assert stored[(start, "AAA", "model.b")].tier == "research"


def test_evaluate_and_store_accepts_imported_signals():
    start = date(2026, 1, 2)
    prices = {"AAA": _bars(start, [100.0, 110.0, 121.0])}
    bench = {"SPY": _bars(start, [100.0, 105.0, 110.0])}
    signals = [_signal(start, predictor="model.a", direction=1)]

    # Exercise the orchestration path without touching the network: provide the
    # signals and patch the price loaders used by evaluate_and_store.
    from src import track_record

    monkey = {
        "load_price_bars": lambda tickers, *a, **k: (
            prices if "AAA" in tickers else bench
        ),
    }
    originals = {name: getattr(track_record, name) for name in monkey}
    try:
        for name, fn in monkey.items():
            setattr(track_record, name, fn)
        outcomes = evaluate_and_store(
            since=start,
            horizons=[1],
            source="local",
            allow_live=False,
            persist=False,
            signals=signals,
        )
    finally:
        for name, fn in originals.items():
            setattr(track_record, name, fn)

    assert len(outcomes) == 1
    assert outcomes[0].predictor == "model.a"
    assert outcomes[0].hit is True
