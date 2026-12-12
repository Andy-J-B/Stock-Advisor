"""Outcome tracking and track record for conviction signals.

The nightly brief stores a conviction score per ticker per day.  This module
answers the only question that matters for improving the system: *was the
advice right?*

For every historical signal it measures the forward return, the return of a
configurable benchmark over the same window, the excess return, the maximum
adverse excursion and whether the call was directionally correct.  It then
aggregates those observations into hit rates, mean/median excess return, the
information coefficient (Spearman rank correlation between score and forward
return) and a top/bottom decile spread.

Price bars come from ``price_bars_daily`` in Supabase (written by the nightly
brief), with the local SQLite ``price_bar`` table and a live yfinance fetch as
best-effort fallbacks.  Missing prices are always skipped and logged — never
treated as zero.

No lookahead: a signal dated *t* enters at the first close strictly after
*t* and exits ``horizon`` trading days later.
"""

from __future__ import annotations

import ast
import bisect
import json
import logging
import math
import os
import statistics
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from collections.abc import Mapping
from typing import Any, Iterable, Sequence

log = logging.getLogger(__name__)

DEFAULT_HORIZONS: tuple[int, ...] = (1, 7, 30)
MIN_OBSERVATIONS = 30
BENCHMARK_US = "SPY"
BENCHMARK_CA = "XIU.TO"
FX_SYMBOL = "CAD=X"  # CAD per USD (yfinance)
CAD_SUFFIXES = (".TO", ".V", ".NE", ".CN")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Signal:
    run_date: date
    ticker: str
    composite: float
    action: str | None = None
    sentiment: float | None = None
    technical: float | None = None
    ml_pred: float | None = None
    analyst: float | None = None
    run_id: int | None = None
    # Multi-source dimension (m005). Composite signals keep the defaults.
    predictor: str = "composite"
    direction: int | None = None
    probability_up: float | None = None
    tier: str = "composite"
    model_id: str | None = None
    snapshot_id: str | None = None
    # Imported predictions are already per-horizon; ``None`` means "all".
    horizon_days: int | None = None
    score: float | None = None


@dataclass
class Bar:
    date: date
    close: float
    low: float | None = None


PENDING = "pending"
COMPLETE = "complete"


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


@dataclass
class Outcome:
    run_date: date
    ticker: str
    horizon_days: int
    entry_date: date | None
    exit_date: date | None
    entry_price: float | None
    exit_price: float | None
    return_pct: float | None
    benchmark_return_pct: float | None
    excess_return_pct: float | None
    max_adverse_excursion_pct: float | None
    hit: bool | None
    benchmark: str
    action: str | None = None
    composite: float = 0.0
    sentiment: float | None = None
    technical: float | None = None
    ml_pred: float | None = None
    analyst: float | None = None
    run_id: int | None = None
    fx_adjusted: bool = False
    status: str = COMPLETE
    bars_elapsed: int = 0
    # Multi-source dimension (m005).
    predictor: str = "composite"
    score: float | None = None
    probability_up: float | None = None
    tier: str = "composite"
    model_id: str | None = None
    snapshot_id: str | None = None
    direction: int | None = None

    @property
    def is_complete(self) -> bool:
        return self.status == COMPLETE

    def to_payload(self) -> dict[str, Any]:
        """Serialisable row matching the Supabase ``signal_outcomes`` schema."""
        return {
            "run_date": self.run_date.isoformat(),
            "ticker": self.ticker,
            "action": self.action,
            "composite": self.composite,
            "horizon_days": self.horizon_days,
            "entry_date": self.entry_date.isoformat() if self.entry_date else None,
            "exit_date": self.exit_date.isoformat() if self.exit_date else None,
            "entry_price": _round(self.entry_price, 6),
            "exit_price": _round(self.exit_price, 6),
            "return_pct": _round(self.return_pct, 4),
            "benchmark_return_pct": _round(self.benchmark_return_pct, 4),
            "excess_return_pct": _round(self.excess_return_pct, 4),
            "max_adverse_excursion_pct": _round(self.max_adverse_excursion_pct, 4),
            "hit": None if self.hit is None else bool(self.hit),
            "benchmark": self.benchmark,
            "sentiment": self.sentiment,
            "technical": self.technical,
            "ml_pred": self.ml_pred,
            "analyst": self.analyst,
            "status": self.status,
            "bars_elapsed": self.bars_elapsed,
            "predictor": self.predictor,
            "score": self.score,
            "probability_up": self.probability_up,
            "tier": self.tier,
            "model_id": self.model_id,
            "direction": self.direction,
        }


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def currency_of(ticker: str) -> str:
    return "CAD" if ticker.upper().endswith(CAD_SUFFIXES) else "USD"


def default_benchmark_for(ticker: str) -> str:
    """Use a same-currency benchmark by default (no FX guesswork)."""
    return BENCHMARK_CA if currency_of(ticker) == "CAD" else BENCHMARK_US


def _derive_action(composite: float, recommendation: str | None = None) -> str:
    """Map a score/legacy recommendation text to a canonical action."""
    text = (recommendation or "").lower()
    if "avoid" in text or "sell" in text:
        return "sell"
    if "trim" in text or "reduce" in text:
        return "trim"
    if "add" in text or "accumulate" in text or "buy" in text:
        return "add"
    if "hold" in text or "watch" in text:
        return "hold"
    if composite >= 25:
        return "add"
    if composite <= -25:
        return "sell"
    return "hold"


def _direction(action: str | None, composite: float) -> int:
    """+1 for bullish calls, -1 for bearish calls."""
    text = (action or "").lower()
    if text in ("add", "buy", "accumulate"):
        return 1
    if text in ("trim", "reduce", "sell", "avoid"):
        return -1
    return 1 if composite >= 0 else -1


def _signal_direction(signal: Signal) -> int:
    """Explicit model direction wins; otherwise derive it from the composite.

    An imported prediction may legitimately be ``0`` (no call). Composite
    signals predate the column and always resolve to ``+1``/``-1`` exactly as
    they did before, so their track record is unchanged.
    """
    if signal.direction is not None:
        direction = int(signal.direction)
        if direction in (-1, 0, 1):
            return direction
    return _direction(signal.action, signal.composite)


def _merge_bars(*groups: Iterable[Bar]) -> list[Bar]:
    by_date: dict[date, Bar] = {}
    for group in groups:
        for bar in group or []:
            by_date[bar.date] = bar
    return sorted(by_date.values(), key=lambda b: b.date)


def _first_after(bars: Sequence[Bar], when: date) -> int | None:
    for i, bar in enumerate(bars):
        if bar.date > when:
            return i
    return None


def _on_or_after(bars: Sequence[Bar], when: date) -> int | None:
    for i, bar in enumerate(bars):
        if bar.date >= when:
            return i
    return None


# ---------------------------------------------------------------------------
# Supabase REST helpers
# ---------------------------------------------------------------------------


def _supabase_config() -> tuple[str, str]:
    rest_url = os.getenv("DATABASE_REST_URL", "").rstrip("/")
    api_key = os.getenv("SUPABASE_PUBLISHABLE_KEY", os.getenv("SUPABASE_ANON_KEY", ""))
    return rest_url, api_key


def _rest_get_all(
    table: str,
    params: dict[str, Any] | None = None,
    page_size: int = 1000,
) -> list[dict[str, Any]]:
    """Read every row matching *params* (PostgREST caps a single page)."""
    import httpx

    rest_url, api_key = _supabase_config()
    if not rest_url or not api_key:
        return []

    rows: list[dict[str, Any]] = []
    offset = 0
    headers = {"apikey": api_key, "Accept": "application/json"}
    try:
        with httpx.Client(timeout=30) as client:
            while True:
                query = dict(params or {})
                query["limit"] = page_size
                query["offset"] = offset
                resp = client.get(f"{rest_url}/{table}", params=query, headers=headers)
                resp.raise_for_status()
                batch = resp.json()
                if not isinstance(batch, list) or not batch:
                    break
                rows.extend(batch)
                if len(batch) < page_size:
                    break
                offset += page_size
    except Exception as exc:
        log.warning("Could not read %s from Supabase: %s", table, exc)
    return rows


def _rest_upsert(table: str, rows: list[dict[str, Any]], on_conflict: str) -> int:
    import httpx

    rest_url, api_key = _supabase_config()
    if not rest_url or not api_key or not rows:
        return 0

    headers = {
        "apikey": api_key,
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates",
    }
    written = 0
    try:
        with httpx.Client(timeout=60) as client:
            for i in range(0, len(rows), 500):
                batch = rows[i : i + 500]
                resp = client.post(
                    f"{rest_url}/{table}?on_conflict={on_conflict}",
                    json=batch,
                    headers=headers,
                )
                resp.raise_for_status()
                written += len(batch)
    except Exception as exc:
        log.warning("Could not write %s to Supabase: %s", table, exc)
    return written


# ---------------------------------------------------------------------------
# Signal loading
# ---------------------------------------------------------------------------


def load_signals_supabase(
    since: date,
    ticker: str | None = None,
) -> list[Signal]:
    """Load historical scores from ``brief_runs`` + ``ticker_scores``."""
    runs = _rest_get_all(
        "brief_runs",
        {
            "select": "id,run_date",
            "run_date": f"gte.{since.isoformat()}",
            "order": "run_date.asc",
        },
    )
    run_dates = {
        int(r["id"]): _as_date(r.get("run_date"))
        for r in runs
        if r.get("id") is not None
    }
    run_dates = {k: v for k, v in run_dates.items() if v is not None}
    if not run_dates:
        return []

    signals: list[Signal] = []
    run_ids = list(run_dates)
    for start in range(0, len(run_ids), 50):
        batch = run_ids[start : start + 50]
        params: dict[str, Any] = {
            "select": (
                "run_id,ticker,composite,sentiment,technical,ml_pred,analyst,"
                "recommendation"
            ),
            "run_id": f"in.({','.join(str(i) for i in batch)})",
            "order": "ticker.asc",
        }
        if ticker:
            params["ticker"] = f"eq.{ticker.upper()}"
        rows = _rest_get_all("ticker_scores", params)
        if not rows and start == 0:
            # Older deployments may not have the enrichment column yet.
            params["select"] = (
                "run_id,ticker,composite,sentiment,technical,ml_pred,analyst"
            )
            rows = _rest_get_all("ticker_scores", params)
        for row in rows:
            run_date = run_dates.get(int(row.get("run_id") or 0))
            if run_date is None or not row.get("ticker"):
                continue
            composite = float(row.get("composite") or 0.0)
            signals.append(
                Signal(
                    run_date=run_date,
                    ticker=str(row["ticker"]),
                    composite=composite,
                    action=_derive_action(composite, row.get("recommendation")),
                    sentiment=_num(row.get("sentiment")),
                    technical=_num(row.get("technical")),
                    ml_pred=_num(row.get("ml_pred")),
                    analyst=_num(row.get("analyst")),
                    run_id=int(row.get("run_id") or 0) or None,
                )
            )
    return signals


def load_signals_local(since: date, ticker: str | None = None) -> list[Signal]:
    """Load historical signals from the local SQLite ``recommendation`` table."""
    from src.database import Recommendation, init_db

    init_db()
    query = Recommendation.select().where(Recommendation.run_date >= since.isoformat())
    if ticker:
        query = query.where(Recommendation.ticker == ticker.upper())
    signals: list[Signal] = []
    for rec in query:
        run_date = _as_date(rec.run_date)
        if run_date is None:
            continue
        components: dict[str, Any] = {}
        try:
            rationale = json.loads(rec.rationale) if rec.rationale else {}
        except (TypeError, ValueError):
            try:
                rationale = ast.literal_eval(rec.rationale) if rec.rationale else {}
            except (TypeError, ValueError, SyntaxError):
                rationale = {}
        if isinstance(rationale, dict):
            components = rationale.get("components") or {}
        signals.append(
            Signal(
                run_date=run_date,
                ticker=rec.ticker,
                composite=float(rec.score or 0.0),
                action=rec.action or _derive_action(float(rec.score or 0.0)),
                sentiment=_num(components.get("sentiment")),
                technical=_num(components.get("technical")),
                ml_pred=_num(components.get("ml")),
                analyst=_num(components.get("analyst")),
            )
        )
    return signals


def load_signals(
    since: date,
    ticker: str | None = None,
    source: str = "auto",
) -> list[Signal]:
    """Load signals from Supabase, local SQLite, or both (auto)."""
    if source in ("auto", "supabase"):
        signals = load_signals_supabase(since, ticker=ticker)
        if signals or source == "supabase":
            return signals
    return load_signals_local(since, ticker=ticker)


def _num(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Price loading
# ---------------------------------------------------------------------------


def _bars_from_frame(frame) -> list[Bar]:
    bars: list[Bar] = []
    for idx, row in frame.iterrows():
        when = idx.date() if hasattr(idx, "date") else _as_date(idx)
        close = row.get("Close")
        if when is None or close is None:
            continue
        try:
            close_f = float(close)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(close_f) or close_f <= 0:
            continue
        low = row.get("Low")
        try:
            low_f = float(low) if low is not None else None
        except (TypeError, ValueError):
            low_f = None
        bars.append(Bar(date=when, close=close_f, low=low_f))
    return sorted(bars, key=lambda b: b.date)


def load_price_bars_supabase(
    tickers: Sequence[str],
    start: date,
    end: date,
) -> dict[str, list[Bar]]:
    """Read daily closes from the Supabase ``price_bars_daily`` table."""
    result: dict[str, list[Bar]] = {}
    tickers = [t for t in dict.fromkeys(tickers) if t]
    for i in range(0, len(tickers), 40):
        batch = tickers[i : i + 40]
        rows = _rest_get_all(
            "price_bars_daily",
            {
                "select": "ticker,date,close,low",
                "ticker": f"in.({','.join(batch)})",
                "and": f"(date.gte.{start.isoformat()},date.lte.{end.isoformat()})",
                "order": "date.asc",
            },
        )
        for row in rows:
            ticker = row.get("ticker")
            when = _as_date(row.get("date"))
            close = _num(row.get("close"))
            if not ticker or when is None or close is None or close <= 0:
                continue
            result.setdefault(str(ticker), []).append(
                Bar(date=when, close=close, low=_num(row.get("low")))
            )
    for bars in result.values():
        bars.sort(key=lambda b: b.date)
    return result


def load_price_bars_local(
    tickers: Sequence[str],
    start: date,
    end: date,
) -> dict[str, list[Bar]]:
    """Read daily closes from the local SQLite ``price_bar`` table."""
    from src.database import Instrument, PriceBar, init_db

    init_db()
    result: dict[str, list[Bar]] = {}
    wanted = {t for t in tickers if t}
    if not wanted:
        return result
    query = (
        PriceBar.select(PriceBar, Instrument)
        .join(Instrument)
        .where(
            (Instrument.symbol.in_(list(wanted)))
            & (PriceBar.date >= start.isoformat())
            & (PriceBar.date <= end.isoformat())
        )
        .order_by(PriceBar.date.asc())
    )
    for bar in query:
        when = _as_date(bar.date)
        if when is None or bar.close is None:
            continue
        result.setdefault(bar.instrument.symbol, []).append(
            Bar(date=when, close=float(bar.close), low=bar.low)
        )
    return result


def _period_for(start: date) -> str:
    days = (date.today() - start).days
    if days > 5 * 365:
        return "10y"
    if days > 2 * 365:
        return "5y"
    if days > 365:
        return "2y"
    return "1y"


def load_price_bars_live(
    tickers: Sequence[str],
    start: date,
) -> dict[str, list[Bar]]:
    """Best-effort live fetch (used only when stored bars are missing)."""
    from src import data_client

    result: dict[str, list[Bar]] = {}
    period = _period_for(start)
    for ticker in dict.fromkeys(tickers):
        if not ticker:
            continue
        try:
            frame = data_client.get_price_history(ticker, period=period)
        except Exception as exc:
            log.warning("Live price fetch failed for %s: %s", ticker, exc)
            continue
        if frame is None or frame.empty:
            continue
        result[ticker] = _bars_from_frame(frame)
    return result


def load_price_bars(
    tickers: Sequence[str],
    start: date,
    end: date,
    source: str = "auto",
    allow_live: bool = True,
    log_missing: bool = True,
) -> dict[str, list[Bar]]:
    """Load bars from Supabase, then local SQLite, then live (in auto mode)."""
    wanted = [t for t in dict.fromkeys(tickers) if t]
    if not wanted:
        return {}

    result: dict[str, list[Bar]] = {}
    if source in ("auto", "supabase"):
        result = load_price_bars_supabase(wanted, start, end)
    if source in ("auto", "local"):
        local = load_price_bars_local(wanted, start, end)
        for ticker, bars in local.items():
            result[ticker] = _merge_bars(result.get(ticker, []), bars)

    missing = [t for t in wanted if not result.get(t)]
    if missing and allow_live and source != "supabase":
        log.info("Fetching live bars for %d ticker(s) missing stored prices", len(missing))
        live = load_price_bars_live(missing, start)
        for ticker, bars in live.items():
            result[ticker] = _merge_bars(result.get(ticker, []), bars)

    if log_missing:
        for ticker in wanted:
            if not result.get(ticker):
                log.warning("No price bars for %s — its signals will be skipped.", ticker)
    return result


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _fx_adjust(
    benchmark_return_pct: float,
    ticker_currency: str,
    benchmark_currency: str,
    entry_date: date,
    exit_date: date,
    fx_bars: Sequence[Bar] | None,
) -> tuple[float, bool]:
    """Convert a benchmark return into the ticker's currency when needed.

    ``fx_bars`` holds CAD-per-USD closes (the ``CAD=X`` series).  If the series
    is unavailable we return the raw return and flag that it was not adjusted
    rather than silently mixing currencies.
    """
    if ticker_currency == benchmark_currency:
        return benchmark_return_pct, False
    if not fx_bars:
        return benchmark_return_pct, False

    i_entry = _on_or_after(fx_bars, entry_date)
    i_exit = _on_or_after(fx_bars, exit_date)
    if i_entry is None or i_exit is None:
        return benchmark_return_pct, False
    fx_entry = fx_bars[i_entry].close
    fx_exit = fx_bars[i_exit].close
    if fx_entry <= 0 or fx_exit <= 0:
        return benchmark_return_pct, False

    growth = 1.0 + benchmark_return_pct / 100.0
    if benchmark_currency == "USD" and ticker_currency == "CAD":
        growth *= fx_exit / fx_entry
    elif benchmark_currency == "CAD" and ticker_currency == "USD":
        growth *= fx_entry / fx_exit
    return (growth - 1.0) * 100.0, True


def _outcome_key(outcome: Outcome) -> tuple[str, str, int, str, str]:
    return (
        outcome.run_date.isoformat(),
        outcome.ticker,
        outcome.horizon_days,
        outcome.predictor,
        outcome.benchmark,
    )


def _bar_matches(price: float | None, bar: Bar) -> bool:
    return price is not None and abs(float(price) - bar.close) < 1e-9


def _unchanged(prior: Outcome, entry: Bar, exit_bar: Bar) -> bool:
    """True when a stored complete outcome still matches the current bars."""
    return (
        prior.status == COMPLETE
        and prior.entry_date == entry.date
        and prior.exit_date == exit_bar.date
        and _bar_matches(prior.entry_price, entry)
        and _bar_matches(prior.exit_price, exit_bar)
    )


def _pending_outcome(
    signal: Signal,
    horizon: int,
    benchmark: str,
    entry: Bar | None,
    bars_elapsed: int,
) -> Outcome:
    """A row for a horizon that has not matured yet (no exit price)."""
    return Outcome(
        run_date=signal.run_date,
        ticker=signal.ticker,
        horizon_days=int(horizon),
        entry_date=entry.date if entry else None,
        exit_date=None,
        entry_price=entry.close if entry else None,
        exit_price=None,
        return_pct=None,
        benchmark_return_pct=None,
        excess_return_pct=None,
        max_adverse_excursion_pct=None,
        hit=None,
        benchmark=benchmark,
        action=signal.action,
        composite=signal.composite,
        sentiment=signal.sentiment,
        technical=signal.technical,
        ml_pred=signal.ml_pred,
        analyst=signal.analyst,
        run_id=signal.run_id,
        status=PENDING,
        bars_elapsed=bars_elapsed,
        predictor=signal.predictor,
        score=signal.score,
        probability_up=signal.probability_up,
        tier=signal.tier,
        model_id=signal.model_id,
        snapshot_id=signal.snapshot_id,
        direction=_signal_direction(signal),
    )


def evaluate_signals(
    signals: Sequence[Signal],
    prices: dict[str, list[Bar]],
    benchmark_prices: dict[str, list[Bar]],
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    benchmark_override: str | None = None,
    fx_bars: Sequence[Bar] | None = None,
    include_pending: bool = False,
    known: dict[tuple[str, str, int, str, str], Outcome] | None = None,
) -> list[Outcome]:
    """Measure forward outcomes for every signal/horizon.

    Only matured horizons are returned by default.  With ``include_pending`` the
    still-in-progress horizons are also returned with ``status="pending"`` and
    ``bars_elapsed`` set.  When ``known`` holds previously stored outcomes, a
    complete row whose entry/exit bars are unchanged is skipped (not recomputed
    or re-persisted), and a still-pending row with the same progress is skipped.
    """
    outcomes: list[Outcome] = []
    missing_benchmarks: set[str] = set()
    bar_dates = {ticker: [b.date for b in bars] for ticker, bars in prices.items()}
    bench_dates = {
        ticker: [b.date for b in bars] for ticker, bars in benchmark_prices.items()
    }
    # Imported predictions repeat the same (ticker, run_date) across horizons and
    # predictors; locate the entry bar once per pair.
    entry_cache: dict[tuple[str, date], tuple[int | None, int]] = {}
    for signal in signals:
        bars = prices.get(signal.ticker) or []
        if not bars:
            continue
        benchmark = benchmark_override or default_benchmark_for(signal.ticker)
        bench_bars = benchmark_prices.get(benchmark) or []
        if not bench_bars:
            if benchmark not in missing_benchmarks:
                log.warning(
                    "No benchmark bars for %s — signals using it will be skipped.",
                    benchmark,
                )
                missing_benchmarks.add(benchmark)
            continue

        cache_key = (signal.ticker, signal.run_date)
        if cache_key in entry_cache:
            entry_idx, elapsed = entry_cache[cache_key]
            entry = bars[entry_idx] if entry_idx is not None else None
        else:
            entry_idx = bisect.bisect_right(bar_dates[signal.ticker], signal.run_date)
            if entry_idx >= len(bars):
                entry_idx = None
                entry = None
                elapsed = 0
            else:
                entry = bars[entry_idx]
                elapsed = len(bars) - 1 - entry_idx
            entry_cache[cache_key] = (entry_idx, elapsed)
        direction = _signal_direction(signal)
        sig_horizons = (
            [int(signal.horizon_days)] if signal.horizon_days else horizons
        )

        for horizon in sig_horizons:
            horizon = int(horizon)
            key = (
                signal.run_date.isoformat(),
                signal.ticker,
                horizon,
                signal.predictor,
                benchmark,
            )
            prior = known.get(key) if known else None

            if entry is None or elapsed < horizon:
                if prior is not None and prior.status == COMPLETE:
                    # A complete row must never be downgraded to pending.
                    continue
                if not include_pending:
                    if entry is None:
                        log.debug(
                            "No entry bar after %s for %s", signal.run_date, signal.ticker
                        )
                    else:
                        log.debug(
                            "Horizon %s not elapsed for %s (%s); skipped.",
                            horizon,
                            signal.ticker,
                            signal.run_date,
                        )
                    continue
                if (
                    prior is not None
                    and prior.status == PENDING
                    and prior.bars_elapsed == elapsed
                ):
                    # Progress has not changed since the last nightly run.
                    continue
                outcomes.append(
                    _pending_outcome(signal, horizon, benchmark, entry, elapsed)
                )
                continue

            exit_bar = bars[entry_idx + horizon]
            if entry.close <= 0 or exit_bar.close <= 0:
                continue
            if prior is not None and _unchanged(prior, entry, exit_bar):
                # Already evaluated against these exact bars — skip the work
                # and the write.
                continue

            b_entry_idx = bisect.bisect_left(bench_dates[benchmark], entry.date)
            b_exit_idx = bisect.bisect_left(bench_dates[benchmark], exit_bar.date)
            if b_entry_idx >= len(bench_bars):
                b_entry_idx = None
            if b_exit_idx >= len(bench_bars):
                b_exit_idx = None
            if b_entry_idx is None or b_exit_idx is None:
                log.warning(
                    "Benchmark %s has no bars covering %s–%s — skipped.",
                    benchmark,
                    entry.date,
                    exit_bar.date,
                )
                continue
            b_entry = bench_bars[b_entry_idx]
            b_exit = bench_bars[b_exit_idx]
            if b_entry.close <= 0:
                continue

            raw_return = (exit_bar.close / entry.close - 1.0) * 100.0
            raw_benchmark = (b_exit.close / b_entry.close - 1.0) * 100.0
            bench_return, fx_adjusted = _fx_adjust(
                raw_benchmark,
                currency_of(signal.ticker),
                currency_of(benchmark),
                entry.date,
                exit_bar.date,
                fx_bars,
            )

            window = bars[entry_idx : entry_idx + horizon + 1]
            lows = [
                b.low if b.low is not None else b.close
                for b in window
                if (b.low is not None or b.close is not None)
            ]
            min_low = min(lows) if lows else entry.close
            mae = (min_low / entry.close - 1.0) * 100.0
            excess = raw_return - bench_return
            hit = None if direction == 0 else direction * excess > 0

            outcomes.append(
                Outcome(
                    run_date=signal.run_date,
                    ticker=signal.ticker,
                    horizon_days=horizon,
                    entry_date=entry.date,
                    exit_date=exit_bar.date,
                    entry_price=entry.close,
                    exit_price=exit_bar.close,
                    return_pct=raw_return,
                    benchmark_return_pct=bench_return,
                    excess_return_pct=excess,
                    max_adverse_excursion_pct=mae,
                    hit=hit,
                    benchmark=benchmark,
                    action=signal.action,
                    composite=signal.composite,
                    sentiment=signal.sentiment,
                    technical=signal.technical,
                    ml_pred=signal.ml_pred,
                    analyst=signal.analyst,
                    run_id=signal.run_id,
                    fx_adjusted=fx_adjusted,
                    status=COMPLETE,
                    bars_elapsed=horizon,
                    predictor=signal.predictor,
                    score=signal.score,
                    probability_up=signal.probability_up,
                    tier=signal.tier,
                    model_id=signal.model_id,
                    snapshot_id=signal.snapshot_id,
                    direction=direction,
                )
            )
    return outcomes


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _ranks(values: Sequence[float]) -> list[float]:
    """Average ranks (1-based), handling ties like scipy's default."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman rank correlation without a scipy dependency."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return None
    return cov / (dx * dy)


def _score_of(outcome: Outcome) -> float:
    """Generic signal score for IC/deciles (``composite`` is the default)."""
    return float(outcome.score) if outcome.score is not None else outcome.composite


def _decile_spread(outcomes: Sequence[Outcome]) -> float | None:
    """Mean forward return of the top score decile minus the bottom decile."""
    rows = [o for o in outcomes if o.is_complete and o.return_pct is not None]
    if len(rows) < 2:
        return None
    ordered = sorted(rows, key=_score_of)
    bucket = max(1, len(ordered) // 10)
    bottom = ordered[:bucket]
    top = ordered[-bucket:]
    bottom_mean = statistics.mean(o.return_pct for o in bottom)
    top_mean = statistics.mean(o.return_pct for o in top)
    return top_mean - bottom_mean


def summarize(
    outcomes: Sequence[Outcome],
    group_by: str | None = None,
) -> list[dict[str, Any]]:
    """Aggregate outcomes overall or by action/horizon/ticker/benchmark."""
    outcomes = [o for o in outcomes if o.is_complete]
    if not outcomes:
        return []

    if group_by:
        groups: dict[str, list[Outcome]] = {}
        for outcome in outcomes:
            if group_by == "action":
                key = outcome.action or "unknown"
            elif group_by == "horizon":
                key = f"{outcome.horizon_days}d"
            elif group_by == "ticker":
                key = outcome.ticker
            elif group_by == "benchmark":
                key = outcome.benchmark
            elif group_by == "predictor":
                key = outcome.predictor
            elif group_by == "predictor_horizon":
                key = f"{outcome.predictor} {outcome.horizon_days}d"
            elif group_by == "tier":
                key = outcome.tier
            else:
                key = "all"
            groups.setdefault(str(key), []).append(outcome)
        return [
            _stats(label, rows)
            for label, rows in sorted(groups.items(), key=lambda kv: kv[0])
        ]

    return [
        _stats(f"{horizon}d", [o for o in outcomes if o.horizon_days == horizon])
        for horizon in sorted({o.horizon_days for o in outcomes})
    ]


def _as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value)[:10]
    if text in ("", "None", "NaT", "nan"):
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    return None if number is None else int(number)


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return None if math.isnan(float(value)) else bool(value)
    text = str(value).strip().lower()
    if text in ("", "none", "nan", "nat"):
        return None
    return text in {"true", "1", "t", "yes"}


def outcomes_from_records(records: Iterable[Mapping[str, Any]]) -> list[Outcome]:
    """Build ``Outcome`` objects from dashboard/SQL rows.

    The dashboard reads ``signal_outcomes`` as a DataFrame; the shared
    analytics (``summarize``, calibration) live on ``Outcome``. This adapter
    keeps one implementation of the statistics instead of duplicating it in
    Streamlit, and it tolerates both the legacy shape (no predictor columns)
    and the m005 shape.
    """
    out: list[Outcome] = []
    for row in records:
        run_date = _as_date(row.get("run_date"))
        ticker = row.get("ticker")
        if run_date is None or not ticker:
            continue
        horizon = _as_int(row.get("horizon_days"))
        out.append(
            Outcome(
                run_date=run_date,
                ticker=str(ticker),
                horizon_days=horizon if horizon is not None else 1,
                entry_date=_as_date(row.get("entry_date")),
                exit_date=_as_date(row.get("exit_date")),
                entry_price=_as_float(row.get("entry_price")),
                exit_price=_as_float(row.get("exit_price")),
                return_pct=_as_float(row.get("return_pct")),
                benchmark_return_pct=_as_float(row.get("benchmark_return_pct")),
                excess_return_pct=_as_float(row.get("excess_return_pct")),
                max_adverse_excursion_pct=_as_float(
                    row.get("max_adverse_excursion_pct")
                ),
                hit=_as_bool(row.get("hit")),
                benchmark=str(row.get("benchmark") or BENCHMARK_US),
                action=row.get("action"),
                composite=_as_float(row.get("composite")) or 0.0,
                status=str(row.get("status") or COMPLETE),
                bars_elapsed=_as_int(row.get("bars_elapsed")) or 0,
                predictor=str(row.get("predictor") or "composite"),
                score=_as_float(row.get("score")),
                probability_up=_as_float(row.get("probability_up")),
                tier=str(row.get("tier") or "composite"),
                model_id=row.get("model_id"),
                snapshot_id=row.get("snapshot_id"),
                direction=_as_int(row.get("direction")),
            )
        )
    return out


def probability_metrics(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    """Brier score and calibration summary for rows that carry P(up).

    Only complete rows with a usable probability and forward return count.
    ``brier`` is the mean squared error of the probability against the realized
    up/down outcome; 0.25 is a coin flip, lower is better.
    """
    rows = [
        o
        for o in outcomes
        if o.is_complete
        and o.probability_up is not None
        and o.return_pct is not None
    ]
    if not rows:
        return {"observations": 0, "brier": None, "mean_probability": None,
                "observed_up_rate": None, "base_rate_up": None}
    probs = [float(o.probability_up) for o in rows]
    realized = [1.0 if o.return_pct > 0 else 0.0 for o in rows]
    return {
        "observations": len(rows),
        "brier": statistics.mean((p - y) ** 2 for p, y in zip(probs, realized)),
        "mean_probability": statistics.mean(probs),
        "observed_up_rate": statistics.mean(realized) * 100.0,
        "base_rate_up": statistics.mean(realized) * 100.0,
    }


def calibration_bins(
    outcomes: Sequence[Outcome], n_bins: int = 10
) -> list[dict[str, Any]]:
    """Reliability table: predicted P(up) bucket vs realized up rate."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    rows = [
        o
        for o in outcomes
        if o.is_complete
        and o.probability_up is not None
        and o.return_pct is not None
    ]
    if not rows:
        return []
    buckets: dict[int, list[Outcome]] = {}
    for outcome in rows:
        p = min(max(float(outcome.probability_up), 0.0), 1.0)
        idx = min(int(p * n_bins), n_bins - 1)
        buckets.setdefault(idx, []).append(outcome)

    table: list[dict[str, Any]] = []
    for idx in sorted(buckets):
        group = buckets[idx]
        lo, hi = idx / n_bins, (idx + 1) / n_bins
        probs = [float(o.probability_up) for o in group]
        realised = [1.0 if o.return_pct > 0 else 0.0 for o in group]
        table.append(
            {
                "bucket": f"{lo:.0%}-{hi:.0%}",
                "n": len(group),
                "mean_predicted": statistics.mean(probs),
                "observed_up_rate": statistics.mean(realised) * 100.0,
                "brier": statistics.mean(
                    (p - y) ** 2 for p, y in zip(probs, realised)
                ),
            }
        )
    return table


def _mean_daily_ic(rows: Sequence[Outcome]) -> float | None:
    """Average cross-sectional Spearman IC across signal dates.

    Pooled IC mixes time-series and cross-sectional variation and is distorted
    when predictors disagree on how often they call (many ``score == 0`` rows).
    The daily mean is the fair head-to-head statistic.
    """
    by_day: dict[date, list[Outcome]] = {}
    for outcome in rows:
        by_day.setdefault(outcome.run_date, []).append(outcome)
    ics: list[float] = []
    for day_rows in by_day.values():
        if len(day_rows) < 5:
            continue
        scores = [_score_of(o) for o in day_rows]
        if len(set(scores)) < 2:
            continue
        ic = spearman(scores, [o.return_pct for o in day_rows])
        if ic is not None:
            ics.append(ic)
    return statistics.mean(ics) if ics else None


def _stats(label: str, outcomes: Sequence[Outcome]) -> dict[str, Any]:
    rows = [o for o in outcomes if o.is_complete and o.return_pct is not None]
    n = len(rows)
    if n == 0:
        return {
            "group": label,
            "observations": 0,
            "directional_observations": 0,
            "flat_observations": 0,
            "directional_coverage_pct": None,
            "hit_rate": None,
            "mean_return_pct": None,
            "median_return_pct": None,
            "mean_excess_pct": None,
            "median_excess_pct": None,
            "mean_strategy_excess_pct": None,
            "mean_mae_pct": None,
            "ic": None,
            "daily_ic": None,
            "decile_spread_pct": None,
            "best": None,
            "worst": None,
            "sample_warning": True,
        }

    returns = [o.return_pct for o in rows]
    excess = [o.excess_return_pct for o in rows]
    maes = [o.max_adverse_excursion_pct for o in rows]
    # ``hit is None`` means either a no-call (direction 0) or a legacy row with
    # no evaluable direction. Neither may be counted as a miss.
    directional = [o for o in rows if o.hit is not None]
    hits = [1.0 if o.hit else 0.0 for o in directional]
    directions = [
        o.direction if o.direction is not None else _direction(o.action, o.composite)
        for o in rows
    ]
    strategy_returns = [d * e for d, e in zip(directions, excess)]
    best = max(rows, key=lambda o: o.excess_return_pct)
    worst = min(rows, key=lambda o: o.excess_return_pct)

    return {
        "group": label,
        "observations": n,
        "directional_observations": len(directional),
        "flat_observations": n - len(directional),
        "directional_coverage_pct": (len(directional) / n * 100.0) if n else None,
        "hit_rate": statistics.mean(hits) * 100.0 if hits else None,
        "mean_return_pct": statistics.mean(returns),
        "median_return_pct": statistics.median(returns),
        "mean_excess_pct": statistics.mean(excess),
        "median_excess_pct": statistics.median(excess),
        "mean_strategy_excess_pct": statistics.mean(strategy_returns),
        "mean_mae_pct": statistics.mean(maes),
        "ic": spearman([_score_of(o) for o in rows], returns),
        "daily_ic": _mean_daily_ic(rows),
        "decile_spread_pct": _decile_spread(rows),
        "best": best,
        "worst": worst,
        "sample_warning": len(directional) < MIN_OBSERVATIONS,
    }


MODEL_FIELDS: tuple[tuple[str, str], ...] = (
    ("composite", "composite"),
    ("sentiment", "sentiment"),
    ("technical", "technical"),
    ("ml_pred", "ml_pred"),
    ("analyst", "analyst"),
)


def model_ic(
    outcomes: Sequence[Outcome],
    horizon: int | None = None,
) -> list[dict[str, Any]]:
    """Information coefficient for each model component at one horizon."""
    rows = [
        o
        for o in outcomes
        if o.is_complete
        and o.return_pct is not None
        and (horizon is None or o.horizon_days == horizon)
    ]
    result: list[dict[str, Any]] = []
    for label, attr in MODEL_FIELDS:
        pairs = [
            (float(getattr(o, attr)), o.return_pct)
            for o in rows
            if getattr(o, attr) is not None
        ]
        ic = spearman([p[0] for p in pairs], [p[1] for p in pairs]) if pairs else None
        result.append({"model": label, "observations": len(pairs), "ic": ic})
    return result


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def persist_outcomes_local(outcomes: Sequence[Outcome]) -> int:
    """Upsert outcomes into the local SQLite ``signal_outcome`` table.

    Rows are written in batches (the backfill is hundreds of thousands of rows),
    with a per-row fallback so one bad value cannot drop the whole run.
    """
    from src.database import Recommendation, SignalOutcome, db, init_db

    if not outcomes:
        return 0
    init_db()
    payloads = [outcome.to_payload() for outcome in outcomes]
    fields = list(payloads[0])
    written = 0
    for start in range(0, len(payloads), 1000):
        chunk = payloads[start : start + 1000]
        try:
            with db.atomic():
                SignalOutcome.replace_many(chunk, fields=fields).execute()
                written += len(chunk)
        except Exception as exc:
            log.warning("Batch insert failed (%s); retrying row by row", exc)
            for payload in chunk:
                try:
                    SignalOutcome.replace(**payload).execute()
                    written += 1
                except Exception as row_exc:
                    log.warning(
                        "Could not persist outcome for %s: %s",
                        payload.get("ticker"),
                        row_exc,
                    )

    # Mirror the composite outcome onto its recommendation row (best effort).
    # Imported model rows must never overwrite the composite JSON fields.
    for outcome in outcomes:
        if not outcome.is_complete or outcome.predictor != "composite":
            continue
        field = {1: "outcome_1d", 7: "outcome_7d", 30: "outcome_30d"}.get(
            outcome.horizon_days
        )
        if field:
            try:
                Recommendation.update(
                    {field: json.dumps(outcome.to_payload())}
                ).where(
                    (Recommendation.ticker == outcome.ticker)
                    & (Recommendation.run_date == outcome.run_date.isoformat())
                ).execute()
            except Exception:
                pass
    return written


def persist_outcomes_supabase(outcomes: Sequence[Outcome]) -> int:
    """Upsert outcomes into Supabase and refresh ``recommendations`` JSON fields."""
    payloads = [o.to_payload() for o in outcomes]
    written = _rest_upsert(
        "signal_outcomes",
        payloads,
        on_conflict="run_date,ticker,horizon_days,predictor,benchmark",
    )
    if not written:
        return 0

    # Mirror 1/7/30-day outcomes onto the matching recommendation row when one
    # exists.  This is best-effort: the normalized table is the source of truth.
    field_for = {1: "outcome_1d", 7: "outcome_7d", 30: "outcome_30d"}
    rest_url, api_key = _supabase_config()
    if not rest_url or not api_key:
        return written

    import httpx

    headers = {"apikey": api_key, "Content-Type": "application/json"}
    updates: dict[tuple[int, str], dict[str, Any]] = {}
    for outcome in outcomes:
        if not outcome.is_complete:
            continue
        if outcome.predictor != "composite":
            continue
        field = field_for.get(outcome.horizon_days)
        if field is None or outcome.run_id is None:
            continue
        updates.setdefault((outcome.run_id, outcome.ticker), {})[field] = outcome.to_payload()

    try:
        with httpx.Client(timeout=30) as client:
            for (run_id, ticker), payload in updates.items():
                client.patch(
                    f"{rest_url}/recommendations",
                    params={"run_id": f"eq.{run_id}", "ticker": f"eq.{ticker}"},
                    json=payload,
                    headers=headers,
                )
    except Exception as exc:
        log.debug("Could not mirror outcomes onto recommendations: %s", exc)
    return written


def persist_outcomes(
    outcomes: Sequence[Outcome],
    local: bool = True,
    supabase: bool = True,
) -> int:
    written = 0
    if local:
        written = max(written, persist_outcomes_local(outcomes))
    if supabase:
        written = max(written, persist_outcomes_supabase(outcomes))
    return written


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _load_fx_bars(start: date, end: date, source: str, allow_live: bool) -> list[Bar]:
    bars = load_price_bars(
        [FX_SYMBOL],
        start,
        end,
        source=source,
        allow_live=allow_live,
    ).get(FX_SYMBOL, [])
    return bars


def _remember(known: dict[tuple[str, str, int, str, str], Outcome], outcome: Outcome) -> None:
    key = _outcome_key(outcome)
    prior = known.get(key)
    # A complete row always wins over a pending one for the same key.
    if prior is not None and prior.is_complete and not outcome.is_complete:
        return
    known[key] = outcome


def _load_known_outcomes(
    since: date,
    ticker: str | None,
    source: str,
    horizons: Sequence[int] | None = None,
    benchmark: str | None = None,
) -> dict[tuple[str, str, int, str, str], Outcome]:
    """Load previously stored outcomes so mature rows can be skipped."""
    allowed = {int(h) for h in horizons} if horizons else None
    known: dict[tuple[str, str, int, str, str], Outcome] = {}

    def remember(outcome: Outcome) -> None:
        if allowed is not None and outcome.horizon_days not in allowed:
            return
        if benchmark and outcome.benchmark != benchmark:
            return
        _remember(known, outcome)

    if source in ("auto", "supabase"):
        for outcome in fetch_outcomes_supabase(since=since, ticker=ticker):
            remember(outcome)
    if source in ("auto", "local"):
        for outcome in fetch_outcomes_local(since=since, ticker=ticker):
            remember(outcome)
    return known


def evaluate_and_store(
    since: date | None = None,
    ticker: str | None = None,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    benchmark: str | None = None,
    source: str = "auto",
    allow_live: bool = True,
    persist: bool = True,
    signals: Sequence[Signal] | None = None,
    predictors: Sequence[str] | None = None,
    until: date | None = None,
) -> list[Outcome]:
    """Load signals, evaluate them against stored prices, and persist.

    ``signals`` lets a caller supply imported snapshot predictions instead of
    loading the composite recommendations. ``predictors`` filters the resulting
    signal set (e.g. ``["quant_alg.tree_direction"]``).

    Already-matured outcomes whose entry/exit bars are unchanged are skipped:
    they are neither recomputed nor re-written.  Horizons still waiting for
    their exit bar are stored as ``pending`` rows with a ``bars_elapsed`` counter.
    The return value contains the complete outcomes only, so callers can keep
    summarising exactly as before.
    """
    if since is None:
        since = date.today() - timedelta(days=365)

    if signals is None:
        signals = load_signals(since, ticker=ticker, source=source)
    if until is not None:
        signals = [s for s in signals if s.run_date <= until]
    if predictors:
        allowed = {str(p) for p in predictors}
        signals = [s for s in signals if s.predictor in allowed]
    if not signals:
        log.info("No signals found since %s — nothing to evaluate.", since)
        return []

    # Imported predictions declare their own horizon; make sure the known-outcome
    # preload covers it even if the caller asked for a narrower list.
    horizon_set = {int(h) for h in horizons}
    horizon_set.update(
        int(s.horizon_days) for s in signals if s.horizon_days is not None
    )
    horizons = sorted(horizon_set)

    tickers = {s.ticker for s in signals}
    benchmarks = {benchmark or default_benchmark_for(t) for t in tickers}
    start = min(s.run_date for s in signals) - timedelta(days=7)
    end = date.today() + timedelta(days=1)

    prices = load_price_bars(tickers, start, end, source=source, allow_live=allow_live)
    bench_prices = load_price_bars(
        benchmarks,
        start,
        end,
        source=source,
        allow_live=allow_live,
        log_missing=False,
    )

    needs_fx = any(
        currency_of(t) != currency_of(benchmark or default_benchmark_for(t))
        for t in tickers
    )
    fx_bars = _load_fx_bars(start, end, source, allow_live) if needs_fx else None

    known = _load_known_outcomes(
        since, ticker, source, horizons=horizons, benchmark=benchmark
    )
    fresh = evaluate_signals(
        signals,
        prices,
        bench_prices,
        horizons=horizons,
        benchmark_override=benchmark,
        fx_bars=fx_bars,
        include_pending=True,
        known=known,
    )

    # Keep every already-complete outcome for reporting, then overlay the ones
    # that were newly evaluated (or whose exit bar changed).  Restrict to the
    # signals actually in this run so stored rows for other tickers cannot leak
    # into a filtered report.
    signal_keys = {
        (s.run_date.isoformat(), s.ticker, s.predictor) for s in signals
    }
    complete = {
        key: row
        for key, row in known.items()
        if row.is_complete and (key[0], key[1], key[3]) in signal_keys
    }
    pending = 0
    for outcome in fresh:
        if outcome.is_complete:
            complete[_outcome_key(outcome)] = outcome
        else:
            pending += 1

    if persist and fresh:
        written = persist_outcomes(
            fresh,
            local=source in ("auto", "local"),
            supabase=source in ("auto", "supabase"),
        )
        log.info(
            "Persisted %d new/updated outcome rows (%d pending).", written, pending
        )
    log.info(
        "Evaluated %d signals: %d complete, %d pending in progress.",
        len(signals),
        len(complete),
        pending,
    )
    return list(complete.values())


# ---------------------------------------------------------------------------
# Read-side helpers (dashboard + newsletter)
# ---------------------------------------------------------------------------


def _outcome_from_row(row: dict[str, Any]) -> Outcome | None:
    run_date = _as_date(row.get("run_date"))
    if run_date is None:
        return None
    status = str(row.get("status") or COMPLETE)
    try:
        bars_elapsed = int(row.get("bars_elapsed") or 0)
    except (TypeError, ValueError):
        bars_elapsed = 0
    try:
        return Outcome(
            run_date=run_date,
            ticker=str(row.get("ticker") or ""),
            horizon_days=int(row.get("horizon_days") or 0),
            entry_date=_as_date(row.get("entry_date")),
            exit_date=_as_date(row.get("exit_date")),
            entry_price=_num(row.get("entry_price")),
            exit_price=_num(row.get("exit_price")),
            return_pct=_num(row.get("return_pct")),
            benchmark_return_pct=_num(row.get("benchmark_return_pct")),
            excess_return_pct=_num(row.get("excess_return_pct")),
            max_adverse_excursion_pct=_num(row.get("max_adverse_excursion_pct")),
            hit=None if row.get("hit") is None else bool(row.get("hit")),
            benchmark=str(row.get("benchmark") or BENCHMARK_US),
            action=row.get("action"),
            composite=float(row.get("composite") or 0.0),
            sentiment=_num(row.get("sentiment")),
            technical=_num(row.get("technical")),
            ml_pred=_num(row.get("ml_pred")),
            analyst=_num(row.get("analyst")),
            status=status,
            bars_elapsed=bars_elapsed,
            predictor=str(row.get("predictor") or "composite"),
            score=_num(row.get("score")),
            probability_up=_num(row.get("probability_up")),
            tier=str(row.get("tier") or "composite"),
            model_id=row.get("model_id"),
            direction=(
                int(row["direction"]) if row.get("direction") is not None else None
            ),
        )
    except (TypeError, ValueError):
        return None


def fetch_outcomes_supabase(
    since: date | None = None,
    ticker: str | None = None,
) -> list[Outcome]:
    """Read persisted outcomes from Supabase (used by dashboard/newsletter)."""
    if since is None:
        since = date.today() - timedelta(days=180)
    params: dict[str, Any] = {
        "select": (
            "run_date,ticker,action,composite,horizon_days,entry_date,exit_date,"
            "entry_price,exit_price,return_pct,benchmark_return_pct,"
            "excess_return_pct,max_adverse_excursion_pct,hit,benchmark,"
            "sentiment,technical,ml_pred,analyst,status,bars_elapsed,"
            "predictor,score,probability_up,tier,model_id,direction"
        ),
        "run_date": f"gte.{since.isoformat()}",
        "order": "run_date.asc",
    }
    if ticker:
        params["ticker"] = f"eq.{ticker.upper()}"
    rows = _rest_get_all("signal_outcomes", params)
    outcomes: list[Outcome] = []
    for row in rows:
        outcome = _outcome_from_row(row)
        if outcome is not None:
            outcomes.append(outcome)
    return outcomes


def fetch_outcomes_local(
    since: date | None = None,
    ticker: str | None = None,
) -> list[Outcome]:
    from src.database import SignalOutcome, init_db

    if since is None:
        since = date.today() - timedelta(days=180)
    init_db()
    query = SignalOutcome.select().where(SignalOutcome.run_date >= since.isoformat())
    if ticker:
        query = query.where(SignalOutcome.ticker == ticker.upper())
    outcomes: list[Outcome] = []
    for row in query:
        outcome = _outcome_from_row(
            {
                "run_date": row.run_date,
                "ticker": row.ticker,
                "action": row.action,
                "composite": row.composite,
                "horizon_days": row.horizon_days,
                "entry_date": row.entry_date,
                "exit_date": row.exit_date,
                "entry_price": row.entry_price,
                "exit_price": row.exit_price,
                "return_pct": row.return_pct,
                "benchmark_return_pct": row.benchmark_return_pct,
                "excess_return_pct": row.excess_return_pct,
                "max_adverse_excursion_pct": row.max_adverse_excursion_pct,
                "hit": row.hit,
                "benchmark": row.benchmark,
                "sentiment": row.sentiment,
                "technical": row.technical,
                "ml_pred": row.ml_pred,
                "analyst": row.analyst,
                "status": row.status,
                "bars_elapsed": row.bars_elapsed,
                "predictor": row.predictor,
                "score": row.score,
                "probability_up": row.probability_up,
                "tier": row.tier,
                "model_id": row.model_id,
                "direction": row.direction,
            }
        )
        if outcome is not None:
            outcomes.append(outcome)
    return outcomes


def fetch_outcomes(
    since: date | None = None,
    ticker: str | None = None,
    source: str = "auto",
) -> list[Outcome]:
    """Read stored outcomes from Supabase, falling back to local SQLite."""
    if source in ("auto", "supabase"):
        outcomes = fetch_outcomes_supabase(since=since, ticker=ticker)
        if outcomes or source == "supabase":
            return outcomes
    return fetch_outcomes_local(since=since, ticker=ticker)


def compact_summary(
    outcomes: Sequence[Outcome],
    horizon: int = 30,
) -> dict[str, Any] | None:
    """One small, honest summary for the newsletter (or None when empty)."""
    rows = [o for o in outcomes if o.is_complete and o.horizon_days == horizon]
    if not rows:
        return None
    stats = _stats(f"{horizon}d", rows)
    return {
        "horizon_days": horizon,
        "observations": stats["observations"],
        "hit_rate": stats["hit_rate"],
        "mean_excess_pct": stats["mean_excess_pct"],
        "ic": stats["ic"],
        "sample_warning": stats["sample_warning"],
    }
