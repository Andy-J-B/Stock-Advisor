"""Event-driven, long-only daily backtesting.

The engine is intentionally deterministic and brokerage-free: it models a
single CAD-denominated portfolio that selects the top-N ranked signals at each
rebalance, holds equal weights, and pays commission, slippage and (for
non-CAD listings) an FX spread.

No-lookahead contract
---------------------
A signal is stamped with the date its score became known (for example, the
nightly brief's ``run_date`` after the close).  At a rebalance on trading day
``t`` the engine only uses signals with ``run_date < t`` and executes at the
close of ``t``.  Signals stamped on or after ``t`` are invisible to that
decision.  Missing prices are forward-filled for valuation only; trades require
an actual bar on the rebalance date.

The price data is adjusted into CAD by :func:`load_backtest_data` using the
stored ``CAD=X`` series (or a documented fallback rate).  Dividends, taxes and
corporate actions are not modeled; results are price-return backtests and may
carry survivorship bias because the persisted universe is not point-in-time
index membership.
"""

from __future__ import annotations

import bisect
import logging
import math
import statistics
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Any, Iterable, Mapping, Sequence

from src.instruments import infer_currency
from src.track_record import Bar

log = logging.getLogger(__name__)

MIN_SAMPLE_DAYS = 60
TRADING_DAYS_PER_YEAR = 252
VALID_STRATEGIES = ("conviction", "top-buys", "trade-plans")
VALID_REBALANCE = ("daily", "weekly", "monthly")
DEFAULT_BENCHMARK_CANDIDATES = ("VFV.TO", "SPY", "XIU.TO")
FX_SYMBOL = "CAD=X"
FX_FALLBACK = 1.35


@dataclass(frozen=True)
class BacktestSignal:
    """A point-in-time long-only signal."""

    run_date: date
    ticker: str
    score: float
    action: str | None = None
    rank: int | None = None


@dataclass
class BacktestConfig:
    """Execution, cost and portfolio settings for one backtest run."""

    initial_capital: float = 10_000.0
    top_n: int = 10
    rebalance: str = "weekly"
    min_score: float = 0.0
    commission_bps: float = 10.0
    commission_per_trade: float = 0.0
    slippage_bps: float = 5.0
    fx_spread_bps: float = 10.0
    cash_annual_rate: float = 0.0
    risk_free_rate: float = 0.0
    base_currency: str = "CAD"

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_capital) or self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive.")
        if int(self.top_n) < 1:
            raise ValueError("top_n must be at least 1.")
        self.top_n = int(self.top_n)
        if self.rebalance not in VALID_REBALANCE:
            raise ValueError(
                f"rebalance must be one of {', '.join(VALID_REBALANCE)}."
            )
        for name in (
            "min_score",
            "commission_bps",
            "commission_per_trade",
            "slippage_bps",
            "fx_spread_bps",
            "cash_annual_rate",
            "risk_free_rate",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
            if name != "min_score" and value < 0:
                raise ValueError(f"{name} must be non-negative.")
            setattr(self, name, value)
        self.base_currency = (self.base_currency or "CAD").upper()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_date(value: Any) -> date | None:
    if isinstance(value, date) and not hasattr(value, "hour"):
        return value
    if hasattr(value, "date") and callable(value.date):
        try:
            return value.date()
        except Exception:
            return None
    if isinstance(value, str) and value:
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def _normalise_bars(bars: Iterable[Any] | None) -> list[Bar]:
    by_date: dict[date, Bar] = {}
    for bar in bars or []:
        when = _as_date(getattr(bar, "date", None))
        if when is None:
            continue
        try:
            close = float(getattr(bar, "close", None))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(close) or close <= 0:
            continue
        low_raw = getattr(bar, "low", None)
        try:
            low = float(low_raw) if low_raw is not None else None
        except (TypeError, ValueError):
            low = None
        by_date[when] = Bar(date=when, close=close, low=low)
    return [by_date[d] for d in sorted(by_date)]


class _Series:
    """Sorted close series with exact-date and forward-filled lookups."""

    def __init__(self, bars: Sequence[Bar]) -> None:
        self.bars = list(bars)
        self.by_date = {bar.date: bar for bar in self.bars}
        self.dates = [bar.date for bar in self.bars]
        self.closes = [bar.close for bar in self.bars]

    def exact(self, when: date) -> Bar | None:
        return self.by_date.get(when)

    def last_close(self, when: date) -> float | None:
        idx = bisect.bisect_right(self.dates, when) - 1
        if idx < 0:
            return None
        return self.closes[idx]

    def first_close_on_or_after(self, when: date) -> float | None:
        idx = bisect.bisect_left(self.dates, when)
        if idx >= len(self.closes):
            return None
        return self.closes[idx]


def _rebalance_dates(calendar: Sequence[date], cadence: str) -> set[date]:
    if cadence == "daily":
        return set(calendar)
    out: set[date] = set()
    seen: set[Any] = set()
    for when in calendar:
        if cadence == "weekly":
            key: Any = when.isocalendar()[:2]
        elif cadence == "monthly":
            key = (when.year, when.month)
        else:
            raise ValueError(f"Unsupported rebalance cadence: {cadence}")
        if key not in seen:
            seen.add(key)
            out.add(when)
    return out


def _execution_price(
    raw_close: float, side: str, ticker: str, config: BacktestConfig
) -> float:
    slippage = config.slippage_bps / 10_000.0
    fx_cost = (
        config.fx_spread_bps / 10_000.0
        if infer_currency(ticker) != config.base_currency
        else 0.0
    )
    adjustment = slippage + fx_cost
    if side == "buy":
        return raw_close * (1.0 + adjustment)
    return raw_close * (1.0 - adjustment)


def _fee(notional: float, config: BacktestConfig) -> float:
    if notional <= 0:
        return 0.0
    return notional * config.commission_bps / 10_000.0 + config.commission_per_trade


def _empty_report(
    *,
    strategy: str,
    start: date,
    end: date,
    config: BacktestConfig,
    benchmark: str,
    warnings: list[str],
    assumptions: list[str],
    walk_forward: bool = False,
    folds: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "strategy": strategy,
        "walk_forward": walk_forward,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "rebalance": config.rebalance,
        "top_n": config.top_n,
        "benchmark": benchmark,
        "config": _config_dict(config),
        "metrics": _empty_metrics(config),
        "equity_curve": [],
        "trades": [],
        "folds": folds or [],
        "warnings": list(warnings),
        "assumptions": list(assumptions),
    }


def _config_dict(config: BacktestConfig) -> dict[str, Any]:
    return {
        "initial_capital": config.initial_capital,
        "top_n": config.top_n,
        "rebalance": config.rebalance,
        "min_score": config.min_score,
        "commission_bps": config.commission_bps,
        "commission_per_trade": config.commission_per_trade,
        "slippage_bps": config.slippage_bps,
        "fx_spread_bps": config.fx_spread_bps,
        "cash_annual_rate": config.cash_annual_rate,
        "risk_free_rate": config.risk_free_rate,
        "base_currency": config.base_currency,
    }


def _empty_metrics(config: BacktestConfig) -> dict[str, Any]:
    return {
        "initial_capital": config.initial_capital,
        "final_value": config.initial_capital,
        "total_return_pct": 0.0,
        "cagr_pct": None,
        "volatility_pct": None,
        "sharpe": None,
        "sortino": None,
        "max_drawdown_pct": None,
        "calmar": None,
        "hit_rate_pct": None,
        "closed_trades": 0,
        "trade_count": 0,
        "turnover": None,
        "exposure_pct": None,
        "alpha_pct": None,
        "beta": None,
        "benchmark_return_pct": None,
        "excess_return_pct": None,
        "cash_return_pct": 0.0,
        "cash_final": config.initial_capital,
        "fees_paid": 0.0,
        "execution_cost": 0.0,
        "total_costs": 0.0,
        "trading_days": 0,
        "signal_dates": 0,
        "rebalances": 0,
    }


def _assumptions(config: BacktestConfig, benchmark: str) -> list[str]:
    return [
        (
            "Signals dated t are eligible at rebalances strictly after t and "
            "execute at that rebalance date's close (no same-day lookahead)."
        ),
        (
            "Long-only equal-weight top-N selection; no leverage, shorting or "
            "dividends/taxes/corporate-action modeling (price return only)."
        ),
        (
            "Persisted universes are not point-in-time index membership, so "
            "survivorship bias is possible; treat results as research, not proof."
        ),
        (
            f"Costs: {config.commission_bps:.1f} bps commission"
            + (
                f" + ${config.commission_per_trade:.2f}/trade"
                if config.commission_per_trade
                else ""
            )
            + f", {config.slippage_bps:.1f} bps slippage, and "
            f"{config.fx_spread_bps:.1f} bps FX spread on non-{config.base_currency} "
            f"tickers. Benchmark: {benchmark or 'none'} (in {config.base_currency})."
        ),
    ]


# ---------------------------------------------------------------------------
# Pure metrics
# ---------------------------------------------------------------------------


def _sample_stdev(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    value = statistics.stdev(values)
    return value if math.isfinite(value) else None


def _max_drawdown_pct(equities: Sequence[float], initial: float) -> float | None:
    if not equities:
        return None
    peak = max(initial, equities[0])
    worst = 0.0
    for equity in equities:
        if equity > peak:
            peak = equity
        if peak > 0:
            drawdown = equity / peak - 1.0
            if drawdown < worst:
                worst = drawdown
    return worst * 100.0


def _beta_alpha(
    returns: Sequence[float],
    benchmark_returns: Sequence[float],
    risk_free_rate: float,
) -> tuple[float | None, float | None]:
    if len(returns) < 3 or len(returns) != len(benchmark_returns):
        return None, None
    mean_b = statistics.fmean(benchmark_returns)
    mean_p = statistics.fmean(returns)
    var_b = sum((b - mean_b) ** 2 for b in benchmark_returns) / (
        len(benchmark_returns) - 1
    )
    if var_b <= 1e-18:
        return None, None
    cov = sum(
        (p - mean_p) * (b - mean_b)
        for p, b in zip(returns, benchmark_returns)
    ) / (len(returns) - 1)
    beta = cov / var_b
    daily_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    alpha_annual = (
        (mean_p - daily_rf) - beta * (mean_b - daily_rf)
    ) * TRADING_DAYS_PER_YEAR
    return beta, alpha_annual * 100.0


def _metrics_from_curve(
    curve: Sequence[dict[str, Any]],
    trades: Sequence[dict[str, Any]],
    config: BacktestConfig,
    *,
    signal_dates: int,
    rebalances: int,
) -> dict[str, Any]:
    metrics = _empty_metrics(config)
    metrics["signal_dates"] = int(signal_dates)
    metrics["rebalances"] = int(rebalances)
    metrics["trade_count"] = len(trades)
    metrics["fees_paid"] = sum(float(t.get("fees") or 0.0) for t in trades)
    metrics["execution_cost"] = sum(
        float(t.get("slippage_cost") or 0.0) for t in trades
    )
    metrics["total_costs"] = metrics["fees_paid"] + metrics["execution_cost"]
    closed = [
        float(t["realized_pnl"])
        for t in trades
        if t.get("side") == "sell" and t.get("realized_pnl") is not None
    ]
    metrics["closed_trades"] = len(closed)
    if closed:
        metrics["hit_rate_pct"] = 100.0 * sum(1 for pnl in closed if pnl > 0) / len(
            closed
        )

    if not curve:
        return metrics

    equities = [float(row["equity"]) for row in curve]
    dates = [_as_date(row["date"]) for row in curve]
    valid_dates = [d for d in dates if d is not None]
    initial = float(config.initial_capital)
    final = equities[-1]
    metrics["final_value"] = final
    metrics["trading_days"] = len(curve)
    metrics["cash_final"] = float(curve[-1].get("cash", 0.0))
    metrics["total_return_pct"] = (final / initial - 1.0) * 100.0

    returns: list[float] = []
    prev = initial
    for equity in equities:
        returns.append(equity / prev - 1.0 if prev > 0 else 0.0)
        prev = equity
    vol = _sample_stdev(returns)
    metrics["volatility_pct"] = (
        vol * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
        if vol is not None
        else None
    )

    calendar_days = (
        (valid_dates[-1] - valid_dates[0]).days
        if len(valid_dates) >= 2
        else 0
    )
    if calendar_days > 0:
        if final > 0:
            metrics["cagr_pct"] = (
                (final / initial) ** (365.25 / calendar_days) - 1.0
            ) * 100.0
        else:
            metrics["cagr_pct"] = -100.0

    stdev = _sample_stdev(returns)
    daily_rf = config.risk_free_rate / TRADING_DAYS_PER_YEAR
    if stdev and stdev > 0:
        mean_excess = statistics.fmean(returns) - daily_rf
        metrics["sharpe"] = (
            mean_excess / stdev * math.sqrt(TRADING_DAYS_PER_YEAR)
        )
        downside = [min(0.0, r - daily_rf) for r in returns]
        downside_dev = math.sqrt(
            sum(x * x for x in downside) / len(downside)
        ) * math.sqrt(TRADING_DAYS_PER_YEAR)
        if downside_dev > 0:
            metrics["sortino"] = (
                statistics.fmean(returns) - daily_rf
            ) * TRADING_DAYS_PER_YEAR / downside_dev

    max_dd = _max_drawdown_pct(equities, initial)
    metrics["max_drawdown_pct"] = max_dd
    if (
        metrics["cagr_pct"] is not None
        and max_dd is not None
        and max_dd < 0
    ):
        metrics["calmar"] = metrics["cagr_pct"] / abs(max_dd)

    exposures = [
        float(row.get("invested", 0.0)) / float(row["equity"]) * 100.0
        for row in curve
        if float(row.get("equity", 0.0)) > 0
    ]
    if exposures:
        metrics["exposure_pct"] = statistics.fmean(exposures)

    if calendar_days > 0:
        avg_equity = statistics.fmean(equities)
        if avg_equity > 0:
            traded = sum(abs(float(t.get("notional") or 0.0)) for t in trades)
            years = calendar_days / 365.25
            metrics["turnover"] = traded / 2.0 / avg_equity / years
        metrics["cash_return_pct"] = (
            (1.0 + config.cash_annual_rate) ** (calendar_days / 365.25) - 1.0
        ) * 100.0

    # Benchmark comparison.
    bench_equities_raw = [row.get("benchmark_equity") for row in curve]
    if all(value is not None for value in bench_equities_raw):
        bench_equities = [float(v) for v in bench_equities_raw]
        if bench_equities[0] and bench_equities[0] > 0:
            metrics["benchmark_return_pct"] = (
                bench_equities[-1] / bench_equities[0] - 1.0
            ) * 100.0
        if metrics["benchmark_return_pct"] is not None:
            metrics["excess_return_pct"] = (
                metrics["total_return_pct"] - metrics["benchmark_return_pct"]
            )
        bench_returns: list[float] = [0.0]
        for idx in range(1, len(bench_equities)):
            prev_b = bench_equities[idx - 1]
            bench_returns.append(
                bench_equities[idx] / prev_b - 1.0 if prev_b > 0 else 0.0
            )
        beta, alpha = _beta_alpha(returns, bench_returns, config.risk_free_rate)
        metrics["beta"] = beta
        metrics["alpha_pct"] = alpha
    return metrics


# ---------------------------------------------------------------------------
# Core event-driven engine
# ---------------------------------------------------------------------------


@dataclass
class _Position:
    shares: float = 0.0
    cost_basis: float = 0.0

    @property
    def avg_cost(self) -> float:
        return self.cost_basis / self.shares if self.shares > 1e-12 else 0.0


def _make_trade(
    *,
    when: date,
    ticker: str,
    side: str,
    shares: float,
    raw_close: float,
    fill: float,
    fees: float,
    config: BacktestConfig,
    realized_pnl: float | None = None,
    signal: BacktestSignal | None = None,
) -> dict[str, Any]:
    notional = shares * fill
    # Slippage/FX impact relative to the unadjusted close.
    execution_cost = abs(fill - raw_close) * shares
    row: dict[str, Any] = {
        "date": when.isoformat(),
        "ticker": ticker,
        "side": side,
        "shares": shares,
        "price": raw_close,
        "fill_price": fill,
        "notional": notional,
        "fees": fees,
        "slippage_cost": execution_cost,
        "signal_score": signal.score if signal else None,
        "signal_date": signal.run_date.isoformat() if signal else None,
    }
    row["realized_pnl"] = realized_pnl
    row["_fx_cost_note"] = (
        "includes FX spread" if infer_currency(ticker) != config.base_currency else ""
    )
    return row


def run_backtest(
    signals: Sequence[BacktestSignal] | None,
    prices: Mapping[str, Sequence[Bar]] | None,
    benchmark_bars: Sequence[Bar] | None,
    start: date,
    end: date,
    config: BacktestConfig | None = None,
    *,
    strategy: str = "strategy",
    benchmark_symbol: str = "benchmark",
    extra_warnings: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run a deterministic event-driven backtest and return a report dict."""
    config = config or BacktestConfig()
    if not isinstance(start, date) or not isinstance(end, date):
        raise ValueError("start and end must be dates.")
    if start > end:
        raise ValueError("start must be on or before end.")

    warnings: list[str] = list(extra_warnings or [])
    assumptions = _assumptions(config, benchmark_symbol)
    if strategy not in VALID_STRATEGIES and strategy != "strategy":
        warnings.append(
            f"Unknown strategy label {strategy!r}; treating it as a generic signal set."
        )

    normalised_prices: dict[str, list[Bar]] = {}
    for raw_ticker, raw_bars in (prices or {}).items():
        ticker = str(raw_ticker or "").strip().upper()
        if not ticker:
            continue
        bars = [b for b in _normalise_bars(raw_bars) if b.date <= end]
        if bars:
            normalised_prices[ticker] = bars

    bench = _Series([b for b in _normalise_bars(benchmark_bars) if b.date <= end])
    series_by_ticker = {
        ticker: _Series(bars) for ticker, bars in normalised_prices.items()
    }

    calendar_set: set[date] = set()
    for bars in normalised_prices.values():
        for bar in bars:
            if start <= bar.date <= end:
                calendar_set.add(bar.date)
    for bar in bench.bars:
        if start <= bar.date <= end:
            calendar_set.add(bar.date)
    calendar = sorted(calendar_set)
    if not calendar:
        warnings.append(
            "No price bars available in the requested period; cannot run a backtest."
        )
        return _empty_report(
            strategy=strategy,
            start=start,
            end=end,
            config=config,
            benchmark=benchmark_symbol,
            warnings=warnings,
            assumptions=assumptions,
        )

    clean_signals: list[BacktestSignal] = []
    for raw in signals or []:
        ticker = str(getattr(raw, "ticker", "") or "").strip().upper()
        when = _as_date(getattr(raw, "run_date", None))
        try:
            score = float(getattr(raw, "score", None))
        except (TypeError, ValueError):
            continue
        if not ticker or when is None or not math.isfinite(score):
            continue
        if when > end:
            continue
        clean_signals.append(
            BacktestSignal(
                run_date=when,
                ticker=ticker,
                score=score,
                action=getattr(raw, "action", None),
                rank=getattr(raw, "rank", None),
            )
        )
    clean_signals.sort(
        key=lambda s: (s.run_date, s.ticker, s.score, s.rank or 0)
    )
    signal_dates = len({s.run_date for s in clean_signals})
    if not clean_signals:
        warnings.append(
            f"No historical signals are available for strategy {strategy!r}; "
            "portfolio remains in cash."
        )
    elif signal_dates == 1:
        warnings.append(
            "Only one signal date is available; the backtest has very little "
            "signal history and results are not representative."
        )
    if len(calendar) < MIN_SAMPLE_DAYS:
        warnings.append(
            f"Sample too small: only {len(calendar)} trading days "
            f"(minimum {MIN_SAMPLE_DAYS} recommended for reliable statistics)."
        )

    # Signals present in the data but without any price bars are skipped.
    missing_price_tickers = sorted(
        {s.ticker for s in clean_signals if s.ticker not in series_by_ticker}
    )
    if missing_price_tickers:
        warnings.append(
            "No price history for signal ticker(s): "
            + ", ".join(missing_price_tickers[:12])
            + ("..." if len(missing_price_tickers) > 12 else "")
        )

    rebalance_dates = _rebalance_dates(calendar, config.rebalance)
    bench_start = bench.first_close_on_or_after(calendar[0])
    if bench_start is None:
        warnings.append(
            "Benchmark price history unavailable; benchmark and alpha/beta "
            "metrics are omitted."
        )

    initial = float(config.initial_capital)
    cash = initial
    positions: dict[str, _Position] = {}
    trades: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = []
    latest: dict[str, BacktestSignal] = {}
    signal_index = 0
    rebalances = 0
    daily_cash_factor = (
        (1.0 + config.cash_annual_rate) ** (1.0 / TRADING_DAYS_PER_YEAR)
        if config.cash_annual_rate
        else 1.0
    )

    def _mark_price(ticker: str, when: date) -> float | None:
        series = series_by_ticker.get(ticker)
        return series.last_close(when) if series else None

    for day_index, when in enumerate(calendar):
        if day_index > 0 and daily_cash_factor != 1.0:
            cash *= daily_cash_factor

        # Ingest signals strictly before today's close.
        while (
            signal_index < len(clean_signals)
            and clean_signals[signal_index].run_date < when
        ):
            sig = clean_signals[signal_index]
            prior = latest.get(sig.ticker)
            if (
                prior is None
                or sig.run_date > prior.run_date
                or (
                    sig.run_date == prior.run_date
                    and (sig.score, sig.rank or 0) >= (prior.score, prior.rank or 0)
                )
            ):
                latest[sig.ticker] = sig
            signal_index += 1

        if when in rebalance_dates:
            rebalances += 1
            candidates = [
                sig
                for sig in latest.values()
                if sig.score > config.min_score
                and sig.ticker in series_by_ticker
                and series_by_ticker[sig.ticker].exact(when) is not None
            ]
            candidates.sort(key=lambda s: (-s.score, s.ticker))
            selected = candidates[: config.top_n]
            selected_map = {sig.ticker: sig for sig in selected}
            weight = 1.0 / len(selected) if selected else 0.0

            # Value the portfolio before trading (forward-fill stale names).
            pre_equity = cash
            for ticker, pos in positions.items():
                mark = _mark_price(ticker, when)
                if mark is not None:
                    pre_equity += pos.shares * mark

            # Sells first so proceeds are available for buys.
            for ticker in sorted(list(positions)):
                pos = positions[ticker]
                series = series_by_ticker.get(ticker)
                exact = series.exact(when) if series else None
                if exact is None or pos.shares <= 1e-12:
                    continue
                target_value = pre_equity * weight if ticker in selected_map else 0.0
                target_shares = target_value / exact.close if exact.close > 0 else 0.0
                shares_to_sell = pos.shares - min(pos.shares, target_shares)
                if shares_to_sell <= 1e-9:
                    continue
                raw = exact.close
                fill = _execution_price(raw, "sell", ticker, config)
                notional = shares_to_sell * fill
                fees = _fee(notional, config)
                proceeds = notional - fees
                cost_portion = pos.cost_basis * (shares_to_sell / pos.shares)
                realized = proceeds - cost_portion
                cash += proceeds
                pos.cost_basis -= cost_portion
                pos.shares -= shares_to_sell
                if pos.shares <= 1e-9:
                    positions.pop(ticker, None)
                trades.append(
                    _make_trade(
                        when=when,
                        ticker=ticker,
                        side="sell",
                        shares=shares_to_sell,
                        raw_close=raw,
                        fill=fill,
                        fees=fees,
                        config=config,
                        realized_pnl=realized,
                        signal=selected_map.get(ticker),
                    )
                )

            # Buys: target equal weight of pre-trade equity, scaled to cash.
            desired_buys: list[tuple[str, float, float, float, float, BacktestSignal]] = []
            for sig in selected:
                ticker = sig.ticker
                exact = series_by_ticker[ticker].exact(when)
                if exact is None:
                    continue
                pos = positions.get(ticker)
                current_shares = pos.shares if pos else 0.0
                target_value = pre_equity * weight
                target_shares = target_value / exact.close if exact.close > 0 else 0.0
                extra_shares = target_shares - current_shares
                if extra_shares <= 1e-9:
                    continue
                raw = exact.close
                fill = _execution_price(raw, "buy", ticker, config)
                est_notional = extra_shares * fill
                est_fee = _fee(est_notional, config)
                desired_buys.append(
                    (
                        ticker,
                        extra_shares,
                        raw,
                        fill,
                        est_notional + est_fee,
                        sig,
                    )
                )

            total_desired_cost = sum(item[4] for item in desired_buys)
            scale = 1.0
            if total_desired_cost > cash and total_desired_cost > 0:
                scale = max(0.0, cash / total_desired_cost)
                # Flat per-trade commissions can make the scaled total slightly
                # exceed cash; iterate a few times then hard-cap below.
                for _ in range(4):
                    scaled_total = 0.0
                    for ticker, shares, raw, fill, _est, _sig in desired_buys:
                        buy_shares = shares * scale
                        if buy_shares <= 1e-12:
                            continue
                        notional = buy_shares * fill
                        scaled_total += notional + _fee(notional, config)
                    if scaled_total <= cash * (1.0 + 1e-12):
                        break
                    if scaled_total <= 0:
                        scale = 0.0
                        break
                    scale *= cash / scaled_total * (1.0 - 1e-12)

            for ticker, shares, raw, fill, _est, sig in desired_buys:
                buy_shares = shares * scale
                if buy_shares <= 1e-12:
                    continue
                notional = buy_shares * fill
                fees = _fee(notional, config)
                total_cost = notional + fees
                if total_cost > cash:
                    # Last-resort affordability check (floating-point dust).
                    affordable = max(0.0, cash - fees)
                    if fill <= 0 or affordable <= 0:
                        continue
                    buy_shares = affordable / fill
                    notional = buy_shares * fill
                    fees = _fee(notional, config)
                    total_cost = notional + fees
                    if total_cost > cash:
                        buy_shares *= max(0.0, cash / total_cost)
                        notional = buy_shares * fill
                        fees = _fee(notional, config)
                        total_cost = notional + fees
                    if buy_shares <= 1e-12:
                        continue
                cash -= total_cost
                pos = positions.setdefault(ticker, _Position())
                pos.shares += buy_shares
                pos.cost_basis += total_cost
                trades.append(
                    _make_trade(
                        when=when,
                        ticker=ticker,
                        side="buy",
                        shares=buy_shares,
                        raw_close=raw,
                        fill=fill,
                        fees=fees,
                        config=config,
                        signal=sig,
                    )
                )

        # Mark-to-market using the latest close on or before this date.
        invested = 0.0
        for ticker, pos in positions.items():
            mark = _mark_price(ticker, when)
            if mark is not None:
                invested += pos.shares * mark
        equity = cash + invested
        bench_close = bench.last_close(when)
        bench_equity = (
            initial * bench_close / bench_start
            if bench_start and bench_close is not None
            else None
        )
        curve.append(
            {
                "date": when.isoformat(),
                "equity": equity,
                "cash": cash,
                "invested": invested,
                "exposure_pct": (invested / equity * 100.0 if equity > 0 else 0.0),
                "benchmark_equity": bench_equity,
            }
        )

    # Strip the internal FX note from trade payloads for a clean JSON schema.
    clean_trades = [
        {k: v for k, v in trade.items() if not k.startswith("_")}
        for trade in trades
    ]
    metrics = _metrics_from_curve(
        curve,
        clean_trades,
        config,
        signal_dates=signal_dates,
        rebalances=rebalances,
    )
    return {
        "strategy": strategy,
        "walk_forward": False,
        "start": calendar[0].isoformat(),
        "end": calendar[-1].isoformat(),
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "rebalance": config.rebalance,
        "top_n": config.top_n,
        "benchmark": benchmark_symbol,
        "config": _config_dict(config),
        "metrics": metrics,
        "equity_curve": curve,
        "trades": clean_trades,
        "folds": [],
        "warnings": warnings,
        "assumptions": assumptions,
    }


# ---------------------------------------------------------------------------
# Walk-forward parameter selection
# ---------------------------------------------------------------------------


def _slice_bars(
    bars: Mapping[str, Sequence[Bar]] | Sequence[Bar] | None,
    start: date,
    end: date,
    *,
    mapping: bool = True,
) -> Any:
    if mapping:
        out: dict[str, list[Bar]] = {}
        for ticker, series in (bars or {}).items():
            out[str(ticker).upper()] = [
                b for b in _normalise_bars(series) if b.date <= end
            ]
        return out
    return [b for b in _normalise_bars(bars) if b.date <= end]


def walk_forward_backtest(
    signals: Sequence[BacktestSignal] | None,
    prices: Mapping[str, Sequence[Bar]] | None,
    benchmark_bars: Sequence[Bar] | None,
    start: date,
    end: date,
    config: BacktestConfig | None = None,
    *,
    strategy: str = "strategy",
    benchmark_symbol: str = "benchmark",
    top_grid: Sequence[int] = (5, 10, 15),
    train_days: int = 126,
    test_days: int = 21,
    extra_warnings: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Select top-N on rolling training windows and evaluate out-of-sample.

    Each fold picks the candidate with the highest training Sharpe (falling
    back to total return, then the lowest top-N on ties), then runs that fixed
    parameter on the immediately following test window.  Test daily returns are
    chain-linked into one out-of-sample curve so the reported metrics are not
    an in-sample optimization result.
    """
    config = config or BacktestConfig()
    if not isinstance(start, date) or not isinstance(end, date) or start > end:
        raise ValueError("start and end must be valid dates with start <= end.")
    train_days = int(train_days)
    test_days = int(test_days)
    if train_days < 5 or test_days < 1:
        raise ValueError("train_days must be >= 5 and test_days >= 1.")
    grid = sorted({int(n) for n in top_grid if int(n) >= 1})
    if not grid:
        raise ValueError("top_grid must contain at least one positive integer.")

    warnings: list[str] = list(extra_warnings or [])
    assumptions = _assumptions(config, benchmark_symbol)

    normalised_prices: dict[str, list[Bar]] = {}
    for raw_ticker, raw_bars in (prices or {}).items():
        ticker = str(raw_ticker or "").strip().upper()
        bars = [b for b in _normalise_bars(raw_bars) if b.date <= end]
        if ticker and bars:
            normalised_prices[ticker] = bars
    bench_series = _Series(
        [b for b in _normalise_bars(benchmark_bars) if b.date <= end]
    )
    calendar_set: set[date] = set()
    for bars in normalised_prices.values():
        for bar in bars:
            if start <= bar.date <= end:
                calendar_set.add(bar.date)
    for bar in bench_series.bars:
        if start <= bar.date <= end:
            calendar_set.add(bar.date)
    calendar = sorted(calendar_set)
    if not calendar:
        warnings.append(
            "No price bars available in the requested period; cannot run walk-forward."
        )
        return _empty_report(
            strategy=strategy,
            start=start,
            end=end,
            config=config,
            benchmark=benchmark_symbol,
            warnings=warnings,
            assumptions=assumptions,
            walk_forward=True,
        )

    if len(calendar) <= train_days:
        warnings.append(
            "Sample too small for walk-forward: need more than "
            f"{train_days} trading days (have {len(calendar)}); no folds were run."
        )
        return _empty_report(
            strategy=strategy,
            start=start,
            end=end,
            config=config,
            benchmark=benchmark_symbol,
            warnings=warnings,
            assumptions=assumptions,
            walk_forward=True,
        )

    folds: list[dict[str, Any]] = []
    combined_trades: list[dict[str, Any]] = []
    combined_curve: list[dict[str, Any]] = []
    oos_equity = float(config.initial_capital)
    first_oos_date: date | None = None
    first_bench_close: float | None = None
    signal_dates = len({s.run_date for s in (signals or [])})
    total_rebalances = 0

    cursor = 0
    while cursor + train_days < len(calendar):
        train_dates = calendar[cursor : cursor + train_days]
        test_dates = calendar[cursor + train_days : cursor + train_days + test_days]
        if not test_dates:
            break
        train_start, train_end = train_dates[0], train_dates[-1]
        test_start, test_end = test_dates[0], test_dates[-1]

        param_scores: dict[int, dict[str, Any]] = {}
        best_top: int | None = None
        best_key: tuple[float, float, int] | None = None
        for candidate in grid:
            cfg = replace(config, top_n=candidate)
            # Training sees only bars up to its last date.
            train_prices = _slice_bars(normalised_prices, train_start, train_end)
            train_bench = _slice_bars(
                bench_series.bars, train_start, train_end, mapping=False
            )
            train_report = run_backtest(
                signals,
                train_prices,
                train_bench,
                train_start,
                train_end,
                cfg,
                strategy=strategy,
                benchmark_symbol=benchmark_symbol,
            )
            train_metrics = train_report["metrics"]
            sharpe = train_metrics.get("sharpe")
            total_return = train_metrics.get("total_return_pct")
            key = (
                float(sharpe) if sharpe is not None else -1e9,
                float(total_return) if total_return is not None else -1e9,
                -candidate,
            )
            param_scores[candidate] = {
                "sharpe": sharpe,
                "total_return_pct": total_return,
                "max_drawdown_pct": train_metrics.get("max_drawdown_pct"),
            }
            if best_key is None or key > best_key:
                best_key = key
                best_top = candidate

        assert best_top is not None
        test_cfg = replace(config, top_n=best_top)
        test_prices = _slice_bars(normalised_prices, test_start, test_end)
        test_bench = _slice_bars(
            bench_series.bars, test_start, test_end, mapping=False
        )
        test_report = run_backtest(
            signals,
            test_prices,
            test_bench,
            test_start,
            test_end,
            test_cfg,
            strategy=strategy,
            benchmark_symbol=benchmark_symbol,
        )
        test_curve = test_report["equity_curve"]
        test_rebalances = int(test_report["metrics"].get("rebalances") or 0)
        total_rebalances += test_rebalances

        # Chain-link the test window's daily returns into the OOS curve.
        for row_index, row in enumerate(test_curve):
            test_equity = float(row["equity"])
            if row_index == 0:
                day_return = test_equity / float(config.initial_capital) - 1.0
            else:
                prior_test = float(test_curve[row_index - 1]["equity"])
                day_return = test_equity / prior_test - 1.0 if prior_test > 0 else 0.0
            oos_equity *= 1.0 + day_return
            when = _as_date(row["date"])
            if when is None:
                continue
            if first_oos_date is None:
                first_oos_date = when
                first_bench_close = bench_series.last_close(when)
            bench_close = bench_series.last_close(when)
            bench_equity = (
                float(config.initial_capital) * bench_close / first_bench_close
                if first_bench_close and bench_close is not None
                else None
            )
            exposure = float(row.get("exposure_pct") or 0.0)
            invested = oos_equity * exposure / 100.0
            combined_curve.append(
                {
                    "date": row["date"],
                    "equity": oos_equity,
                    "cash": oos_equity - invested,
                    "invested": invested,
                    "exposure_pct": exposure,
                    "benchmark_equity": bench_equity,
                }
            )

        combined_trades.extend(test_report.get("trades") or [])
        folds.append(
            {
                "fold": len(folds) + 1,
                "train_start": train_start.isoformat(),
                "train_end": train_end.isoformat(),
                "test_start": test_start.isoformat(),
                "test_end": test_end.isoformat(),
                "selected_top_n": best_top,
                "train_metrics_by_top": {
                    str(k): v for k, v in param_scores.items()
                },
                "test_return_pct": test_report["metrics"].get("total_return_pct"),
                "test_sharpe": test_report["metrics"].get("sharpe"),
            }
        )
        cursor += test_days

    if not folds:
        warnings.append(
            "Sample too small for walk-forward; no test windows were produced."
        )
        return _empty_report(
            strategy=strategy,
            start=start,
            end=end,
            config=config,
            benchmark=benchmark_symbol,
            warnings=warnings,
            assumptions=assumptions,
            walk_forward=True,
        )

    metrics = _metrics_from_curve(
        combined_curve,
        combined_trades,
        config,
        signal_dates=signal_dates,
        rebalances=total_rebalances,
    )
    if len(combined_curve) < MIN_SAMPLE_DAYS:
        warnings.append(
            f"Out-of-sample sample too small: only {len(combined_curve)} trading "
            f"days (minimum {MIN_SAMPLE_DAYS} recommended)."
        )
    return {
        "strategy": strategy,
        "walk_forward": True,
        "start": combined_curve[0]["date"],
        "end": combined_curve[-1]["date"],
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "rebalance": config.rebalance,
        "top_n": config.top_n,
        "benchmark": benchmark_symbol,
        "config": _config_dict(config),
        "metrics": metrics,
        "equity_curve": combined_curve,
        "trades": combined_trades,
        "folds": folds,
        "warnings": warnings,
        "assumptions": assumptions,
    }


# ---------------------------------------------------------------------------
# Signal / price loaders (best-effort, injectable for tests)
# ---------------------------------------------------------------------------


def _supabase_rows(
    table: str, params: Mapping[str, Any]
) -> list[dict[str, Any]]:
    try:
        from src import track_record

        rows = track_record._rest_get_all(table, dict(params))
        return rows if isinstance(rows, list) else []
    except Exception as exc:
        log.warning("Could not read %s from Supabase: %s", table, exc)
        return []


def load_conviction_signals(
    since: date, until: date, source: str = "auto"
) -> list[BacktestSignal]:
    from src import track_record

    raw = track_record.load_signals(since, source=source)
    out: list[BacktestSignal] = []
    for sig in raw:
        if sig.run_date > until:
            continue
        out.append(
            BacktestSignal(
                run_date=sig.run_date,
                ticker=str(sig.ticker).upper(),
                score=float(sig.composite or 0.0),
                action=sig.action,
            )
        )
    return out


def load_top_buys_signals(since: date, until: date) -> list[BacktestSignal]:
    runs = _supabase_rows(
        "top_buys_runs",
        {
            "select": "id,run_date",
            "and": f"(run_date.gte.{since.isoformat()},run_date.lte.{until.isoformat()})",
            "order": "run_date.asc",
        },
    )
    run_dates = {
        int(row["id"]): _as_date(row.get("run_date"))
        for row in runs
        if row.get("id") is not None
    }
    run_dates = {k: v for k, v in run_dates.items() if v is not None}
    if not run_dates:
        return []
    out: list[BacktestSignal] = []
    ids = list(run_dates)
    for start in range(0, len(ids), 50):
        batch = ids[start : start + 50]
        picks = _supabase_rows(
            "top_buys_picks",
            {
                "select": "run_id,symbol,rank,score,verdict",
                "run_id": f"in.({','.join(str(i) for i in batch)})",
                "order": "run_id.asc,rank.asc",
            },
        )
        for row in picks:
            run_date = run_dates.get(int(row.get("run_id") or 0))
            ticker = str(row.get("symbol") or "").strip().upper()
            if run_date is None or not ticker:
                continue
            try:
                rank = int(row.get("rank") or 9999)
            except (TypeError, ValueError):
                rank = 9999
            # Persisted rank is canonical.  Encode it as a positive score so
            # the engine's top-N selection preserves the screen order.
            out.append(
                BacktestSignal(
                    run_date=run_date,
                    ticker=ticker,
                    score=float(10_000 - rank),
                    action=str(row.get("verdict") or "buy"),
                    rank=rank,
                )
            )
    return out


def load_trade_plan_signals(since: date, until: date) -> list[BacktestSignal]:
    rows = _supabase_rows(
        "trade_plans",
        {
            "select": "run_date,ticker,action,rank,conviction",
            "and": f"(run_date.gte.{since.isoformat()},run_date.lte.{until.isoformat()})",
            "order": "run_date.asc,rank.asc",
        },
    )
    out: list[BacktestSignal] = []
    for row in rows:
        ticker = str(row.get("ticker") or "").strip().upper()
        when = _as_date(row.get("run_date"))
        action = str(row.get("action") or "")
        if not ticker or when is None:
            continue
        lowered = action.lower()
        if not any(word in lowered for word in ("buy", "add", "accumulate")):
            continue
        try:
            rank = int(row.get("rank") or 9999)
        except (TypeError, ValueError):
            rank = 9999
        out.append(
            BacktestSignal(
                run_date=when,
                ticker=ticker,
                score=float(10_000 - rank),
                action=action,
                rank=rank,
            )
        )
    return out


def load_signals_for_strategy(
    strategy: str,
    since: date,
    until: date,
    source: str = "auto",
) -> list[BacktestSignal]:
    if strategy == "conviction":
        return load_conviction_signals(since, until, source=source)
    if strategy == "top-buys":
        return load_top_buys_signals(since, until)
    if strategy == "trade-plans":
        return load_trade_plan_signals(since, until)
    raise ValueError(
        f"Unknown strategy {strategy!r}; choose one of {', '.join(VALID_STRATEGIES)}."
    )


def _convert_to_cad(
    bars: Sequence[Bar],
    ticker: str,
    fx_series: _Series | None,
    fallback_rate: float,
) -> list[Bar]:
    if infer_currency(ticker) == "CAD":
        return list(bars)
    out: list[Bar] = []
    for bar in bars:
        fx = fx_series.last_close(bar.date) if fx_series else None
        rate = fx if fx is not None else fallback_rate
        out.append(Bar(date=bar.date, close=bar.close * rate, low=None))
    return out


def load_backtest_data(
    strategy: str,
    start: date,
    end: date,
    *,
    benchmark: str | None = None,
    source: str = "auto",
    allow_live: bool = True,
    price_loader=None,
    signal_loader=None,
) -> dict[str, Any]:
    """Load signals and CAD-adjusted prices for a backtest.

    ``price_loader`` and ``signal_loader`` can be injected in tests.  The
    default price loader uses :func:`src.track_record.load_price_bars`
    (Supabase -> local SQLite -> live yfinance fallback).
    """
    from src import performance_report, track_record

    warnings: list[str] = []
    since = start - timedelta(days=10)
    loader = signal_loader or load_signals_for_strategy
    try:
        signals = list(loader(strategy, since, end, source))
    except TypeError:
        try:
            signals = list(loader(strategy, since, end))
        except Exception as exc:
            log.warning("Signal loader failed: %s", exc)
            signals = []
    except Exception as exc:
        log.warning("Signal loader failed: %s", exc)
        signals = []
    signals = [s for s in signals if s.run_date <= end]

    benchmark_candidates: list[str] = []
    if benchmark:
        benchmark_candidates = [benchmark.strip().upper()]
    else:
        default_bench = performance_report.default_us_benchmark().upper()
        for candidate in (default_bench, *DEFAULT_BENCHMARK_CANDIDATES):
            if candidate not in benchmark_candidates:
                benchmark_candidates.append(candidate)

    tickers = sorted(
        {
            *(s.ticker for s in signals if s.ticker),
            *benchmark_candidates,
            FX_SYMBOL,
        }
    )
    fetch_start = start - timedelta(days=10)
    loader = price_loader or track_record.load_price_bars
    try:
        raw_prices = loader(
            tickers,
            fetch_start,
            end,
            source=source,
            allow_live=allow_live,
        )
    except TypeError:
        # Simple injected loaders may only accept (tickers, start, end).
        try:
            raw_prices = loader(tickers, fetch_start, end)
        except Exception as exc:
            log.warning("Price loader failed: %s", exc)
            raw_prices = {}
    except Exception as exc:
        log.warning("Price loader failed: %s", exc)
        raw_prices = {}
    if not isinstance(raw_prices, Mapping):
        raw_prices = {}

    prices_by_ticker: dict[str, list[Bar]] = {}
    for raw_ticker, bars in raw_prices.items():
        ticker = str(raw_ticker or "").strip().upper()
        if not ticker:
            continue
        clean = _normalise_bars(bars)
        if clean:
            prices_by_ticker[ticker] = clean

    fx_bars = prices_by_ticker.get(FX_SYMBOL) or []
    fx_series = _Series(fx_bars) if fx_bars else None
    if not fx_series:
        usd_present = any(
            infer_currency(t) != "CAD"
            for t in [
                *(s.ticker for s in signals),
                *(b for b in benchmark_candidates if b in prices_by_ticker),
            ]
        )
        if usd_present:
            warnings.append(
                f"No {FX_SYMBOL} history found; converted USD prices with "
                f"fallback rate {FX_FALLBACK:.2f} CAD/USD."
            )

    converted: dict[str, list[Bar]] = {}
    for ticker, bars in prices_by_ticker.items():
        if ticker == FX_SYMBOL:
            continue
        converted[ticker] = _convert_to_cad(
            bars, ticker, fx_series, FX_FALLBACK
        )

    chosen_benchmark = ""
    for candidate in benchmark_candidates:
        if converted.get(candidate):
            chosen_benchmark = candidate
            break
    if not chosen_benchmark:
        warnings.append(
            "No benchmark price bars found for "
            + ", ".join(benchmark_candidates)
            + "; benchmark comparison will be omitted."
        )
    benchmark_bars = converted.get(chosen_benchmark, []) if chosen_benchmark else []

    missing_prices = sorted(
        {
            s.ticker
            for s in signals
            if s.ticker and s.ticker not in converted
        }
    )
    if missing_prices:
        warnings.append(
            "No price bars loaded for signal ticker(s): "
            + ", ".join(missing_prices[:12])
            + ("..." if len(missing_prices) > 12 else "")
        )
    if not signals:
        warnings.append(
            f"No historical signals found for strategy {strategy!r} in the "
            "requested period (and the 10-day warmup)."
        )

    return {
        "signals": signals,
        "prices": converted,
        "benchmark_bars": benchmark_bars,
        "benchmark": chosen_benchmark,
        "warnings": warnings,
        "fx_used": bool(fx_series),
    }
