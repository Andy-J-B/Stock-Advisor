"""Portfolio performance math: XIRR, true TWR, benchmarks and attribution.

All return math in this module is pure and unit-tested with synthetic inputs.
Returns are expressed as decimals unless a name ends in ``_pct`` (percentage
points), matching the convention in the rest of the reporting modules.

Sign conventions
----------------
* XIRR cash flows are from the *investor's* point of view: money put into the
  portfolio (deposits) is negative, money taken out (withdrawals) is positive,
  and the terminal portfolio value is the final positive flow.
* TWR external flows are positive when money is contributed to the portfolio
  and negative when it is withdrawn.  A flow on the same date as an equity
  point is assumed to arrive at the end of that day (after the market close).
"""

from __future__ import annotations

import math
from datetime import date, datetime
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping, Sequence


def _as_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _clean_series(points: Iterable[tuple[Any, Any]]) -> list[tuple[date, float]]:
    """Sort, convert dates and keep the last value per calendar day."""
    by_date: dict[date, float] = {}
    for raw_date, raw_value in points or []:
        if raw_value is None:
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value):
            continue
        by_date[_as_date(raw_date)] = value
    return sorted(by_date.items(), key=lambda item: item[0])


def _flows_by_date(
    flows: Iterable[tuple[Any, Any]] | Mapping[Any, Any] | None,
) -> list[tuple[date, float]]:
    if not flows:
        return []
    items = flows.items() if isinstance(flows, Mapping) else flows
    by_date: dict[date, float] = {}
    for raw_date, raw_amount in items:
        if raw_amount is None:
            continue
        amount = float(raw_amount)
        if not amount:
            continue
        key = _as_date(raw_date)
        by_date[key] = by_date.get(key, 0.0) + amount
    return sorted(by_date.items(), key=lambda item: item[0])


# ---------------------------------------------------------------------------
# Basic return statistics (kept compatible with the old helper names)
# ---------------------------------------------------------------------------


def compute_returns(values: list[float]) -> dict[str, Any]:
    if not values or len(values) < 2:
        return {"total_return": 0.0, "daily_returns": []}
    daily: list[float] = []
    for i in range(1, len(values)):
        prev = values[i - 1]
        cur = values[i]
        daily.append(0.0 if prev == 0 else (cur - prev) / prev)
    total = (values[-1] - values[0]) / values[0] if values[0] != 0 else 0.0
    return {"total_return": total, "daily_returns": daily}


def sharpe_ratio(daily_returns: list[float], risk_free_rate: float = 0.04) -> float:
    if not daily_returns:
        return 0.0
    try:
        import numpy as np

        arr = np.array(daily_returns, dtype=float)
        excess = arr - (risk_free_rate / 252.0)
        std = arr.std(ddof=1)
        if std == 0 or math.isnan(float(std)):
            return 0.0
        return float((excess.mean() / std) * np.sqrt(252))
    except Exception:
        if len(daily_returns) < 2:
            return 0.0
        mu = mean(daily_returns) - (risk_free_rate / 252.0)
        try:
            sd = pstdev(daily_returns)
        except Exception:
            return 0.0
        if sd == 0:
            return 0.0
        return (mu / sd) * 15.87  # sqrt(252) approx


def sortino_ratio(daily_returns: list[float], risk_free_rate: float = 0.04) -> float:
    if not daily_returns:
        return 0.0
    try:
        import numpy as np

        arr = np.array(daily_returns, dtype=float)
        excess = arr - (risk_free_rate / 252.0)
        downside = arr[arr < 0]
        if len(downside) == 0:
            return 0.0
        std = downside.std(ddof=1)
        if std == 0 or math.isnan(float(std)):
            return 0.0
        return float((excess.mean() / std) * np.sqrt(252))
    except Exception:
        return sharpe_ratio(daily_returns, risk_free_rate)


def drawdown_series(values: Sequence[float]) -> list[float]:
    """Negative percentage drawdown from the running peak for each value."""
    out: list[float] = []
    peak = 0.0
    for raw in values or []:
        value = float(raw)
        if value > peak:
            peak = value
        out.append((value / peak - 1.0) if peak > 0 else 0.0)
    return out


def max_drawdown(values: Sequence[float]) -> float:
    """Maximum drawdown as a negative decimal (0.0 when no history)."""
    if not values:
        return 0.0
    return min(drawdown_series(values))


# ---------------------------------------------------------------------------
# XIRR (money-weighted return)
# ---------------------------------------------------------------------------


def xnpv(rate: float, cash_flows: Iterable[tuple[Any, Any]]) -> float:
    """Net present value of dated flows at an annual effective *rate*."""
    if rate <= -1.0:
        raise ValueError("rate must be greater than -100%.")
    flows = [
        (_as_date(d), float(a))
        for d, a in cash_flows
        if a is not None and float(a) != 0.0
    ]
    if not flows:
        return 0.0
    flows.sort(key=lambda item: item[0])
    t0 = flows[0][0]
    total = 0.0
    for when, amount in flows:
        years = (when - t0).days / 365.0
        total += amount / ((1.0 + rate) ** years)
    return total


def xirr_flows_from_valuation(
    equity_curve: Iterable[tuple[Any, Any]],
    external_flows: Iterable[tuple[Any, Any]] | Mapping[Any, Any] | None = None,
) -> list[tuple[date, float]]:
    """Investor-perspective XIRR flows anchored on dated portfolio valuations.

    The first valuation is the initial capital outflow, deposits/withdrawals
    strictly after it become investor flows (TWR sign convention: positive
    contribution -> negative XIRR flow), and the last valuation is the terminal
    inflow.  Anchoring on valuations avoids double-counting flows that happened
    before the window started and keeps XIRR well-defined when ledger history
    begins mid-history (for example after a legacy migration).
    """
    points = _clean_series(equity_curve)
    if len(points) < 2:
        return []
    start_date, start_value = points[0]
    end_date, end_value = points[-1]
    flows = _flows_by_date(external_flows)
    out: list[tuple[date, float]] = []
    if start_value > 0:
        out.append((start_date, -float(start_value)))
    for when, amount in flows:
        if start_date < when <= end_date:
            out.append((when, -float(amount)))
    if end_value > 0:
        out.append((end_date, float(end_value)))
    return out


def _xnpv_and_derivative(
    rate: float, flows: Sequence[tuple[date, float]]
) -> tuple[float, float]:
    t0 = flows[0][0]
    base = 1.0 + rate
    value = 0.0
    deriv = 0.0
    for when, amount in flows:
        years = (when - t0).days / 365.0
        disc = base**years
        value += amount / disc
        if years:
            deriv -= years * amount / (disc * base)
    return value, deriv


def xirr(
    cash_flows: Iterable[tuple[Any, Any]],
    guess: float = 0.1,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> float | None:
    """Annualized money-weighted return (IRR with actual/365 dates).

    Negative amounts are contributions, positive amounts are distributions or
    the terminal value.  Returns ``None`` when no solution exists (for example
    only one flow or all flows of the same sign).
    """
    flows = [
        (_as_date(d), float(a))
        for d, a in cash_flows
        if a is not None and float(a) != 0.0
    ]
    if len(flows) < 2:
        return None
    flows.sort(key=lambda item: item[0])
    if flows[0][0] == flows[-1][0]:
        return None
    if not (any(a < 0 for _, a in flows) and any(a > 0 for _, a in flows)):
        return None

    # Newton-Raphson first (fast when it behaves).
    rate = guess
    for _ in range(max_iter):
        if rate <= -0.999999:
            break
        try:
            value, deriv = _xnpv_and_derivative(rate, flows)
        except (OverflowError, ZeroDivisionError):
            break
        if abs(value) < tol:
            return rate
        if deriv == 0 or not math.isfinite(deriv):
            break
        step = value / deriv
        new_rate = rate - step
        if not math.isfinite(new_rate) or new_rate <= -1.0:
            break
        if abs(new_rate - rate) < 1e-12:
            return new_rate if abs(xnpv(new_rate, flows)) < 1e-6 else None
        rate = new_rate

    # Robust bracketing fallback: scan a wide grid for a sign change.
    grid = [
        -0.9999,
        -0.999,
        -0.99,
        -0.95,
        -0.9,
        -0.8,
        -0.7,
        -0.6,
        -0.5,
        -0.4,
        -0.3,
        -0.2,
        -0.1,
        -0.05,
        0.0,
        0.02,
        0.05,
        0.1,
        0.15,
        0.2,
        0.3,
        0.5,
        0.75,
        1.0,
        1.5,
        2.0,
        3.0,
        5.0,
        10.0,
        20.0,
        50.0,
        100.0,
        500.0,
        1000.0,
    ]

    def _f(r: float) -> float:
        try:
            return xnpv(r, flows)
        except (OverflowError, ZeroDivisionError, ValueError):
            return float("nan")

    brackets: list[tuple[float, float]] = []
    prev_rate = grid[0]
    prev_val = _f(prev_rate)
    for cur_rate in grid[1:]:
        cur_val = _f(cur_rate)
        if math.isfinite(prev_val) and math.isfinite(cur_val):
            if prev_val == 0:
                brackets.append((prev_rate, prev_rate))
            elif prev_val * cur_val < 0:
                brackets.append((prev_rate, cur_rate))
        prev_rate, prev_val = cur_rate, cur_val
    if not brackets and math.isfinite(prev_val) and prev_val == 0:
        brackets.append((prev_rate, prev_rate))
    if not brackets:
        return None

    # Prefer the bracket closest to the requested guess.
    lo, hi = min(brackets, key=lambda b: min(abs(b[0] - guess), abs(b[1] - guess)))
    if lo == hi:
        return lo
    f_lo = _f(lo)
    for _ in range(200):
        mid = (lo + hi) / 2.0
        f_mid = _f(mid)
        if not math.isfinite(f_mid):
            return None
        if abs(f_mid) < tol or (hi - lo) < 1e-12:
            return mid
        if f_lo * f_mid <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2.0


# ---------------------------------------------------------------------------
# True time-weighted return (chained around external flows)
# ---------------------------------------------------------------------------


def twr_series(
    equity_curve: Iterable[tuple[Any, Any]],
    external_flows: Iterable[tuple[Any, Any]] | Mapping[Any, Any] | None = None,
) -> list[tuple[date, float]]:
    """Cumulative TWR growth index (starts at 1.0) from daily valuations.

    External flows occurring between two valuations are attributed to the end
    of the later valuation day, so weekend/holiday flows are handled without
    needing a price point on the flow date.
    """
    points = _clean_series(equity_curve)
    if not points:
        return []
    flows = _flows_by_date(external_flows)
    index = 1.0
    out: list[tuple[date, float]] = [(points[0][0], index)]
    prev_date, prev_value = points[0]
    flow_idx = 0
    # Skip flows on or before the first valuation; they are already reflected
    # in the starting net worth.
    while flow_idx < len(flows) and flows[flow_idx][0] <= prev_date:
        flow_idx += 1

    for when, value in points[1:]:
        period_flow = 0.0
        while flow_idx < len(flows) and flows[flow_idx][0] <= when:
            period_flow += flows[flow_idx][1]
            flow_idx += 1
        if prev_value > 0:
            period_return = (value - period_flow) / prev_value - 1.0
            if period_return > -1.0:
                index *= 1.0 + period_return
            else:
                index = 0.0
        out.append((when, index))
        prev_date, prev_value = when, value
    return out


def true_twr(
    equity_curve: Iterable[tuple[Any, Any]],
    external_flows: Iterable[tuple[Any, Any]] | Mapping[Any, Any] | None = None,
) -> float:
    """Cumulative time-weighted return as a decimal."""
    series = twr_series(equity_curve, external_flows)
    if len(series) < 2:
        return 0.0
    return series[-1][1] - 1.0


def time_weighted_return(
    equity_curve: list[tuple[date, float]],
    external_flows: Iterable[tuple[Any, Any]] | Mapping[Any, Any] | None = None,
) -> float:
    """Backwards-compatible wrapper around :func:`true_twr`."""
    return true_twr(equity_curve, external_flows)


def annualized_return(
    total_return: float, start: date | str, end: date | str
) -> float | None:
    """CAGR from a cumulative return; ``None`` for non-positive windows."""
    days = (_as_date(end) - _as_date(start)).days
    if days <= 0:
        return None
    growth = 1.0 + total_return
    if growth <= 0:
        return None
    return growth ** (365.0 / days) - 1.0


def money_weighted_return_simple(
    cash_flows: list[tuple[date, float]], values: list[tuple[date, float]]
) -> float | None:
    """Build investor flows + terminal value and return XIRR.

    Kept for callers of the old helper; prefer :func:`xirr` directly.
    ``cash_flows`` follow the TWR sign convention (positive = contribution),
    so they are negated here.
    """
    flows = [(_as_date(d), -float(amount)) for d, amount in cash_flows]
    if values:
        last_date, last_value = values[-1]
        flows.append((_as_date(last_date), float(last_value)))
    return xirr(flows)


# ---------------------------------------------------------------------------
# Currency-adjusted benchmarks
# ---------------------------------------------------------------------------


def convert_prices_to_cad(
    prices: Iterable[tuple[Any, Any]],
    fx_prices: Iterable[tuple[Any, Any]] | None,
    currency: str = "USD",
) -> tuple[list[tuple[date, float]], bool]:
    """Convert a price series into CAD using a CAD-per-USD series.

    Returns ``(converted_prices, was_currency_adjusted)``.  When the source is
    already CAD or no FX series is available the prices are returned unchanged
    and the flag reports whether the series is in CAD terms.
    """
    series = _clean_series(prices)
    source = (currency or "USD").upper()
    if source == "CAD":
        return series, True
    fx = _clean_series(fx_prices or [])
    if not fx or source != "USD":
        return series, False

    fx_dates = [d for d, _ in fx]
    fx_values = [v for _, v in fx]
    out: list[tuple[date, float]] = []
    pointer = -1
    for when, price in series:
        # Advance to the last FX date on or before this price date.
        while pointer + 1 < len(fx_dates) and fx_dates[pointer + 1] <= when:
            pointer += 1
        if pointer < 0:
            rate = fx_values[0]
        else:
            rate = fx_values[pointer]
        out.append((when, price * rate))
    return out, True


def blend_benchmark_series(
    curves: Mapping[str, Iterable[tuple[Any, Any]]],
    weights: Mapping[str, float],
) -> list[tuple[date, float]]:
    """Blend normalized price curves into a weighted benchmark index."""
    normalized: dict[str, list[tuple[date, float]]] = {}
    active_weights: dict[str, float] = {}
    for symbol, raw in curves.items():
        points = _clean_series(raw)
        if not points or points[0][1] <= 0:
            continue
        weight = float(weights.get(symbol, 0.0))
        if weight <= 0:
            continue
        base = points[0][1]
        normalized[symbol] = [(d, v / base) for d, v in points]
        active_weights[symbol] = weight
    if not normalized:
        return []
    total_weight = sum(active_weights.values())
    if total_weight <= 0:
        return []
    active_weights = {s: w / total_weight for s, w in active_weights.items()}
    start = max(points[0][0] for points in normalized.values())
    end = max(points[-1][0] for points in normalized.values())
    all_dates = sorted(
        {d for points in normalized.values() for d, _ in points if start <= d <= end}
    )
    if not all_dates:
        return []

    pointers = {s: -1 for s in normalized}
    out: list[tuple[date, float]] = []
    for when in all_dates:
        value = 0.0
        usable = True
        for symbol, points in normalized.items():
            p = pointers[symbol]
            while p + 1 < len(points) and points[p + 1][0] <= when:
                p += 1
            pointers[symbol] = p
            if p < 0:
                usable = False
                break
            value += active_weights[symbol] * points[p][1]
        if usable:
            out.append((when, value))
    return out


def series_total_return(points: Iterable[tuple[Any, Any]]) -> float:
    clean = _clean_series(points)
    if len(clean) < 2 or clean[0][1] == 0:
        return 0.0
    return clean[-1][1] / clean[0][1] - 1.0


def monthly_returns_from_series(
    points: Iterable[tuple[Any, Any]],
) -> list[dict[str, Any]]:
    """Monthly returns from a dated price or cumulative wealth index."""
    clean = _clean_series(points)
    if len(clean) < 2:
        return []
    month_end: dict[str, float] = {}
    month_first: dict[str, float] = {}
    for when, value in clean:
        key = when.strftime("%Y-%m")
        month_end[key] = value
        month_first.setdefault(key, value)
    ordered = sorted(month_end)
    out: list[dict[str, Any]] = []
    previous = None
    for i, month in enumerate(ordered):
        end_value = month_end[month]
        base = previous if previous is not None else month_first[month]
        ret = end_value / base - 1.0 if base else 0.0
        out.append({"month": month, "return": ret})
        previous = end_value
    return out


def monthly_returns(
    equity_curve: Iterable[tuple[Any, Any]],
    external_flows: Iterable[tuple[Any, Any]] | Mapping[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """Monthly TWR returns from an equity curve plus external flows."""
    return monthly_returns_from_series(twr_series(equity_curve, external_flows))


# ---------------------------------------------------------------------------
# P&L decomposition
# ---------------------------------------------------------------------------


def pnl_decomposition(
    realized_pnl: float,
    unrealized_pnl: float,
    dividends: float,
    fees: float,
) -> dict[str, float]:
    """Combine gross P&L components and subtract fees.

    ``realized_pnl`` and ``unrealized_pnl`` are expected gross of fees and
    ``fees`` is a positive cost.  Dividends are net of withholding tax.
    """
    fees = abs(float(fees))
    total = float(realized_pnl) + float(unrealized_pnl) + float(dividends) - fees
    return {
        "realized_pnl": float(realized_pnl),
        "unrealized_pnl": float(unrealized_pnl),
        "dividends": float(dividends),
        "fees": fees,
        "total_pnl": total,
    }


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------


def contribution_by_holding(
    weights_pct: Mapping[str, float],
    returns_pct: Mapping[str, float],
) -> list[dict[str, Any]]:
    """Contribution of each holding in percentage points (weight x return)."""
    out: list[dict[str, Any]] = []
    for ticker, weight in weights_pct.items():
        ret = returns_pct.get(ticker)
        contribution = (float(weight) / 100.0 * float(ret)) if ret is not None else 0.0
        out.append(
            {
                "ticker": ticker,
                "weight_pct": float(weight),
                "return_pct": float(ret) if ret is not None else None,
                "contribution_pct": contribution,
            }
        )
    out.sort(key=lambda row: row["contribution_pct"], reverse=True)
    return out


def brinson_attribution(
    portfolio_weights: Mapping[str, float],
    portfolio_returns: Mapping[str, float],
    benchmark_weights: Mapping[str, float],
    benchmark_returns: Mapping[str, float],
) -> dict[str, float]:
    """Brinson allocation / selection / interaction effects (decimal math).

    Weights and returns are decimals (e.g. 0.10 = 10%).  Sectors missing from
    a return map are treated as 0% for that period.  Cash can be included as
    its own sector with a 0% return.
    """
    sectors = (
        set(portfolio_weights)
        | set(benchmark_weights)
        | set(portfolio_returns)
        | set(benchmark_returns)
    )
    benchmark_total = sum(
        float(benchmark_weights.get(s, 0.0)) * float(benchmark_returns.get(s, 0.0))
        for s in sectors
    )
    allocation = 0.0
    selection = 0.0
    interaction = 0.0
    portfolio_total = 0.0
    for sector in sectors:
        wp = float(portfolio_weights.get(sector, 0.0))
        wb = float(benchmark_weights.get(sector, 0.0))
        rp = float(portfolio_returns.get(sector, 0.0))
        rb = float(benchmark_returns.get(sector, 0.0))
        portfolio_total += wp * rp
        allocation += (wp - wb) * (rb - benchmark_total)
        selection += wb * (rp - rb)
        interaction += (wp - wb) * (rp - rb)
    return {
        "allocation": allocation,
        "selection": selection,
        "interaction": interaction,
        "portfolio_return": portfolio_total,
        "benchmark_return": benchmark_total,
        "excess_return": portfolio_total - benchmark_total,
    }


def currency_contribution(
    usd_weight: float,
    usd_local_return: float,
    fx_return: float,
) -> float:
    """Contribution of USD/CAD moves to the CAD portfolio return (decimal).

    For USD exposure of weight ``w`` with local return ``r_local`` and FX return
    ``r_fx`` (CAD per USD), the FX piece of the CAD return is
    ``w * (1 + r_local) * r_fx``.
    """
    return float(usd_weight) * (1.0 + float(usd_local_return)) * float(fx_return)


def cash_drag(
    cash_weight: float,
    benchmark_return: float,
    cash_return: float = 0.0,
) -> float:
    """Relative return contribution of holding cash instead of the benchmark."""
    return float(cash_weight) * (float(cash_return) - float(benchmark_return))


def align_series_on_or_before(
    series: Iterable[tuple[Any, Any]],
    target_dates: Iterable[Any],
) -> dict[date, float]:
    """Forward-fill a dated series onto target dates (last value <= date)."""
    clean = _clean_series(series)
    if not clean:
        return {}
    dates = [d for d, _ in clean]
    values = [v for _, v in clean]
    pointer = -1
    out: dict[date, float] = {}
    for raw in target_dates:
        when = _as_date(raw)
        while pointer + 1 < len(dates) and dates[pointer + 1] <= when:
            pointer += 1
        if pointer >= 0:
            out[when] = values[pointer]
    return out
