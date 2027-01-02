"""
Quantitative risk metrics for portfolio analysis.

Uses historical simulation for VaR/CVaR -- the simplest defensible method
for a CLI tool.  Tradeoff noted in docstrings: historical method assumes
the past distribution repeats; parametric assumes normality which
underestimates tail risk; Monte Carlo is heavier and overkill here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Value at Risk via historical simulation (annualized).

    Returns the loss threshold that *confidence* fraction of daily
    returns did not exceed, expressed as a signed daily return.
    """
    if returns.empty:
        return 0.0
    return float(np.percentile(returns, (1 - confidence) * 100))


def cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Conditional VaR (Expected Shortfall) -- average loss beyond VaR."""
    if returns.empty:
        return 0.0
    var = historical_var(returns, confidence)
    tail = returns[returns <= var]
    return float(tail.mean()) if not tail.empty else var


def sharpe_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    """Annualized Sharpe ratio.  ``rf`` is daily risk-free rate."""
    if returns.empty or returns.std() == 0:
        return 0.0
    excess = returns - rf
    return float(excess.mean() / excess.std() * np.sqrt(252))


def sortino_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    """Annualized Sortino ratio -- penalizes only downside deviation."""
    if returns.empty:
        return 0.0
    excess = returns - rf
    downside = excess[excess < 0]
    if downside.empty or downside.std() == 0:
        return 0.0
    return float(excess.mean() / downside.std() * np.sqrt(252))


def max_drawdown(prices: pd.Series) -> float:
    """Maximum drawdown from a price series.  Returns a negative fraction."""
    if prices.empty or len(prices) < 2:
        return 0.0
    cummax = prices.cummax()
    drawdown = (prices - cummax) / cummax
    return float(drawdown.min())


# ---------------------------------------------------------------------------
# Portfolio-weighted risk analytics (P0.5)
# ---------------------------------------------------------------------------
#
# The functions below turn live holdings weights, price histories and simple
# metadata into the numbers the Risk Limits dashboard and `risk-report` share.
# They are pure pandas/numpy so synthetic tests can pin every calculation.


def _to_return_series(prices) -> pd.Series:
    """Daily simple returns from a price Series, list of (date, price), or frame."""
    if prices is None:
        return pd.Series(dtype=float)
    if isinstance(prices, pd.DataFrame):
        series = prices["Close"] if "Close" in prices.columns else prices.iloc[:, 0]
    elif isinstance(prices, pd.Series):
        series = prices
    else:
        try:
            index = [item[0] for item in prices]
            values = [item[1] for item in prices]
        except Exception:
            return pd.Series(dtype=float)
        series = pd.Series(values, index=pd.to_datetime(index))
    series = pd.to_numeric(series, errors="coerce").dropna()
    if isinstance(series.index, pd.DatetimeIndex):
        series.index = series.index.normalize()
    else:
        try:
            series.index = pd.to_datetime(series.index).normalize()
        except Exception:
            pass
    series = series[series > 0].sort_index()
    # Keep the last quote per calendar day.
    series = series[~series.index.duplicated(keep="last")]
    return series.pct_change().dropna()


def _aligned_return_frame(price_series: dict) -> pd.DataFrame:
    columns = {}
    for ticker, prices in (price_series or {}).items():
        ret = _to_return_series(prices)
        if not ret.empty:
            columns[str(ticker).upper()] = ret
    if not columns:
        return pd.DataFrame()
    return pd.DataFrame(columns).sort_index()


def concentration_metrics(
    holdings: dict[str, float] | list[dict],
    net_worth: float,
    cash_cad: float = 0.0,
) -> dict:
    """Top 1/5/10 weights, HHI and effective number of holdings.

    ``holdings`` may be ``{ticker: value_cad}`` or rows with ``ticker`` and
    ``value_cad``.  Top weights are percentages of net worth (cash included in
    the denominator); HHI is computed over invested positions so cash does not
    flatter concentration.  Effective holdings is ``1 / HHI``.
    """
    values: dict[str, float] = {}
    if isinstance(holdings, dict):
        iterable = holdings.items()
    else:
        iterable = (
            (str(row.get("ticker") or "").upper(), row.get("value_cad", 0.0))
            for row in holdings or []
        )
    for ticker, raw_value in iterable:
        symbol = str(ticker or "").strip().upper()
        if not symbol:
            continue
        try:
            value = float(raw_value or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            values[symbol] = values.get(symbol, 0.0) + value

    invested = sum(values.values())
    net = max(float(net_worth or 0.0), 0.0)
    if net <= 0:
        net = invested + max(float(cash_cad or 0.0), 0.0)
    ranked = sorted(values.items(), key=lambda item: item[1], reverse=True)
    invested_weights = (
        [value / invested for _ticker, value in ranked] if invested > 0 else []
    )
    hhi = float(sum(w * w for w in invested_weights)) if invested_weights else 0.0
    effective_n = (1.0 / hhi) if hhi > 0 else 0.0
    top_pct = [
        (sum(value for _t, value in ranked[:n]) / net * 100.0) if net > 0 else 0.0
        for n in (1, 5, 10)
    ]
    return {
        "net_worth_cad": net,
        "invested_cad": invested,
        "cash_cad": max(float(cash_cad or 0.0), 0.0),
        "cash_weight_pct": (max(float(cash_cad or 0.0), 0.0) / net * 100.0)
        if net > 0
        else 0.0,
        "positions": [
            {
                "ticker": ticker,
                "value_cad": value,
                "weight_pct": (value / net * 100.0) if net > 0 else 0.0,
                "invested_weight_pct": (value / invested * 100.0)
                if invested > 0
                else 0.0,
            }
            for ticker, value in ranked
        ],
        "top1_pct": top_pct[0],
        "top5_pct": top_pct[1],
        "top10_pct": top_pct[2],
        "hhi": hhi,
        "effective_holdings": effective_n,
        "largest_ticker": ranked[0][0] if ranked else None,
        "largest_weight_pct": top_pct[0],
    }


def exposure_breakdown(
    holdings: list[dict],
    dimension: str,
    net_worth: float | None = None,
) -> list[dict]:
    """Aggregate position values by sector, currency, country or asset type.

    Missing metadata is grouped as ``Unknown`` rather than dropped.  Percents
    use net worth when supplied, otherwise invested value.
    """
    groups: dict[str, float] = {}
    total_invested = 0.0
    for row in holdings or []:
        try:
            value = float(row.get("value_cad") or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        if value <= 0:
            continue
        raw = row.get(dimension)
        label = str(raw).strip() if raw not in (None, "") else "Unknown"
        if dimension == "currency":
            label = label.upper()
        groups[label] = groups.get(label, 0.0) + value
        total_invested += value
    denominator = float(net_worth) if net_worth and net_worth > 0 else total_invested
    return [
        {
            "group": label,
            "value_cad": value,
            "pct": (value / denominator * 100.0) if denominator > 0 else 0.0,
        }
        for label, value in sorted(groups.items(), key=lambda item: item[1], reverse=True)
    ]


def correlation_matrix(
    price_series: dict,
    min_obs: int = 30,
) -> dict:
    """Pairwise daily-return correlations with an explicit sufficiency gate.

    Returns ``available=False`` with a human-readable reason when fewer than two
    tickers have at least *min_obs* overlapping returns.  Pairs with too little
    overlap are left as NaN instead of being silently treated as zero.
    """
    frame = _aligned_return_frame(price_series)
    if frame.empty:
        return {
            "available": False,
            "matrix": pd.DataFrame(),
            "observations": 0,
            "reason": "No price history available for correlation.",
            "pairs": [],
        }
    min_obs = max(2, int(min_obs))
    usable = [c for c in frame.columns if int(frame[c].notna().sum()) >= min_obs]
    frame = frame[usable]
    if len(usable) < 2:
        reason = (
            f"Need at least 2 tickers with {min_obs}+ daily returns; "
            f"have {len(usable)}."
        )
        return {
            "available": False,
            "matrix": frame.corr(min_periods=min_obs) if len(usable) else pd.DataFrame(),
            "observations": int(len(frame)),
            "reason": reason,
            "pairs": [],
        }
    corr = frame.corr(min_periods=min_obs)
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            value = corr.iloc[i, j]
            if pd.isna(value):
                continue
            pairs.append(
                {
                    "a": cols[i],
                    "b": cols[j],
                    "correlation": float(value),
                    "observations": int(frame[[cols[i], cols[j]]].dropna().shape[0]),
                }
            )
    usable_pairs = [
        p for p in pairs if corr.loc[p["a"], p["b"]] == corr.loc[p["a"], p["b"]]
    ]
    if not usable_pairs:
        return {
            "available": False,
            "matrix": corr,
            "observations": int(len(frame)),
            "reason": (
                f"No pair has {min_obs}+ overlapping daily returns; "
                f"history has {len(frame)} aligned rows."
            ),
            "pairs": [],
        }
    return {
        "available": True,
        "matrix": corr.round(4),
        "observations": int(len(frame)),
        "reason": "",
        "pairs": sorted(usable_pairs, key=lambda p: abs(p["correlation"]), reverse=True),
    }


def correlation_clusters(
    corr: pd.DataFrame | dict,
    weights_pct: dict[str, float],
    *,
    correlation_threshold: float = 0.7,
    min_cluster_size: int = 2,
) -> list[dict]:
    """Group highly correlated tickers into connected clusters (union-find).

    ``weights_pct`` is each ticker's percentage of net worth.  Only clusters
    with at least *min_cluster_size* names are returned, sorted by combined
    weight descending; these power the hidden-concentration check.
    """
    matrix = corr.get("matrix") if isinstance(corr, dict) else corr
    if not isinstance(matrix, pd.DataFrame) or matrix.empty:
        return []
    cols = [str(c) for c in matrix.columns]
    parent = {c: c for c in cols}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            value = matrix.iloc[i, j]
            if pd.notna(value) and float(value) >= float(correlation_threshold):
                union(cols[i], cols[j])

    members: dict[str, list[str]] = {}
    for col in cols:
        members.setdefault(find(col), []).append(col)

    weights = {str(k).upper(): float(v or 0.0) for k, v in (weights_pct or {}).items()}
    clusters = []
    for group in members.values():
        if len(group) < min_cluster_size:
            continue
        pairs = []
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                value = matrix.loc[group[i], group[j]]
                if pd.notna(value):
                    pairs.append(float(value))
        clusters.append(
            {
                "tickers": sorted(group),
                "combined_weight_pct": sum(weights.get(t.upper(), 0.0) for t in group),
                "avg_correlation": float(np.mean(pairs)) if pairs else 0.0,
            }
        )
    return sorted(clusters, key=lambda c: c["combined_weight_pct"], reverse=True)


def portfolio_beta(
    portfolio_returns,
    benchmark_returns,
    min_obs: int = 30,
) -> dict:
    """OLS beta of portfolio returns against benchmark returns.

    Returns an explicit unavailable result when overlap is below *min_obs* so
    callers never display a beta estimated from a handful of points as fact.
    """
    port = (
        portfolio_returns
        if isinstance(portfolio_returns, pd.Series)
        else _to_return_series(portfolio_returns)
    )
    bench = (
        benchmark_returns
        if isinstance(benchmark_returns, pd.Series)
        else _to_return_series(benchmark_returns)
    )
    if port.empty or bench.empty:
        return {"beta": None, "available": False, "observations": 0, "reason": "No returns."}
    joined = pd.concat([port.rename("p"), bench.rename("b")], axis=1).dropna()
    if len(joined) < max(2, int(min_obs)):
        return {
            "beta": None,
            "available": False,
            "observations": int(len(joined)),
            "reason": f"Need {int(min_obs)}+ overlapping daily returns; have {len(joined)}.",
        }
    var = float(joined["b"].var())
    if var <= 0:
        return {
            "beta": None,
            "available": False,
            "observations": int(len(joined)),
            "reason": "Benchmark returns have zero variance.",
        }
    beta = float(joined["p"].cov(joined["b"]) / var)
    alpha = float(joined["p"].mean() - beta * joined["b"].mean()) * 252
    return {
        "beta": beta,
        "annualized_alpha": alpha,
        "available": True,
        "observations": int(len(joined)),
        "reason": "",
    }


def weighted_portfolio_returns(
    price_series: dict,
    weights: dict[str, float],
) -> dict:
    """Daily portfolio returns using actual position weights.

    Weights are fractions of net worth (cash already zero-return).  Missing
    price histories contribute zero return and are reported as uncovered weight
    so the report can warn instead of silently pretending coverage is complete.
    """
    frame = _aligned_return_frame(price_series)
    norm_weights = {str(k).upper(): float(v or 0.0) for k, v in (weights or {}).items()}
    if frame.empty:
        return {
            "returns": pd.Series(dtype=float),
            "coverage_pct": 0.0,
            "missing": sorted(k for k, w in norm_weights.items() if w > 0),
        }
    available = [c for c in frame.columns if c in norm_weights]
    missing = sorted(k for k, w in norm_weights.items() if w > 0 and k not in frame.columns)
    if not available:
        return {
            "returns": pd.Series(dtype=float),
            "coverage_pct": 0.0,
            "missing": missing,
        }
    covered_weight = sum(norm_weights.get(c, 0.0) for c in available)
    # Fill missing returns for available tickers with zero on days they did not
    # trade, then aggregate with the exact net-worth weight (not renormalized).
    returns = frame[available].fillna(0.0)
    port = returns.mul(
        [norm_weights.get(c, 0.0) for c in returns.columns], axis=1
    ).sum(axis=1)
    return {
        "returns": port.dropna(),
        "coverage_pct": covered_weight * 100.0,
        "missing": missing,
        "available": available,
    }


# Canonical broad-market shocks used for clearly labeled historical proxy
# stress tests.  These are index peak-to-trough approximations, not predictions.
HISTORICAL_SCENARIOS = (
    {
        "key": "gfc_2008",
        "label": "2008 GFC (US -57%, Canada -45%)",
        "type": "historical",
        "shocks": {"United States": -0.57, "Canada": -0.45, "United Kingdom": -0.48},
        "assumptions": (
            "Broad equity peak-to-trough drawdowns applied to each holding's "
            "country with its estimated beta; ignores hedges, FX and dividend "
            "reinvestment. Estimate only."
        ),
    },
    {
        "key": "covid_2020",
        "label": "COVID crash 2020 (US -34%, Canada -37%)",
        "type": "historical",
        "shocks": {"United States": -0.34, "Canada": -0.37, "United Kingdom": -0.34},
        "assumptions": (
            "Feb-Mar 2020 peak-to-trough equity drawdowns applied by country "
            "with beta; assumes no rebalancing or hedges. Estimate only."
        ),
    },
    {
        "key": "rate_shock_2022",
        "label": "2022 rate shock (US -25%, Canada -11%)",
        "type": "historical",
        "shocks": {"United States": -0.25, "Canada": -0.11, "United Kingdom": -0.12},
        "assumptions": (
            "2022 calendar drawdowns applied by country with beta; assumes "
            "constant beta and no active risk reduction. Estimate only."
        ),
    },
)


def stress_tests(
    holdings: list[dict],
    *,
    net_worth: float,
    betas: dict[str, float] | None = None,
    sector_shock: str | None = None,
) -> list[dict]:
    """Estimate portfolio P&L under historical and hypothetical scenarios.

    Every result carries its assumptions and ``"estimate": True``.  Asset
    types ``cash`` / ``bond`` are not hit by equity market scenarios; currency
    and sector scenarios act only on the relevant exposure.
    """
    beta_map = {str(k).upper(): float(v or 1.0) for k, v in (betas or {}).items()}
    if not holdings:
        return []
    rows = []
    for raw in holdings or []:
        ticker = str(raw.get("ticker") or "").upper()
        try:
            value = float(raw.get("value_cad") or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        if value <= 0:
            continue
        currency = str(raw.get("currency") or "USD").upper()
        if currency not in ("USD", "CAD"):
            currency = "CAD" if ticker.endswith((".TO", ".V", ".NE")) else "USD"
        country = str(raw.get("country") or "").strip()
        if not country:
            country = "Canada" if currency == "CAD" else "United States"
        sectors_raw = raw.get("sector") or ""
        sector_label = str(sectors_raw).strip() if sectors_raw else "Unknown"
        profile_raw = raw.get("sector_profile") or {}
        sector_profile: dict[str, float] = {}
        if isinstance(profile_raw, dict):
            for key, weight in profile_raw.items():
                try:
                    parsed = float(weight)
                except (TypeError, ValueError):
                    continue
                if parsed > 0:
                    sector_profile[str(key)] = parsed
        asset_type = str(raw.get("asset_type") or "equity").lower()
        rows.append(
            {
                "ticker": ticker,
                "value_cad": value,
                "currency": currency,
                "country": country,
                "sector": sector_label,
                "sector_profile": sector_profile,
                "asset_type": asset_type,
                "beta": beta_map.get(ticker, 1.0),
            }
        )

    total = float(net_worth or 0.0)
    if total <= 0:
        total = sum(r["value_cad"] for r in rows)
    results: list[dict] = []

    def _add(key, label, scenario_type, assumptions, pnl_by_ticker):
        pnl = sum(pnl_by_ticker.values())
        results.append(
            {
                "key": key,
                "label": label,
                "type": scenario_type,
                "estimate": True,
                "assumptions": assumptions,
                "pnl_cad": pnl,
                "pnl_pct": (pnl / total * 100.0) if total > 0 else 0.0,
                "end_value_cad": total + pnl,
                "by_ticker": pnl_by_ticker,
            }
        )

    for scenario in HISTORICAL_SCENARIOS:
        pnl_map = {}
        for row in rows:
            if row["asset_type"] in ("cash", "bond"):
                pnl_map[row["ticker"]] = pnl_map.get(row["ticker"], 0.0)
                continue
            shock = scenario["shocks"].get(row["country"], scenario["shocks"]["United States"])
            pnl_map[row["ticker"]] = pnl_map.get(row["ticker"], 0.0) + (
                row["value_cad"] * shock * row["beta"]
            )
        _add(
            scenario["key"],
            scenario["label"],
            scenario["type"],
            scenario["assumptions"],
            pnl_map,
        )

    # Hypothetical: broad market -10%.
    pnl_map = {}
    for row in rows:
        if row["asset_type"] not in ("cash", "bond"):
            pnl_map[row["ticker"]] = row["value_cad"] * -0.10 * row["beta"]
        else:
            pnl_map[row["ticker"]] = 0.0
    _add(
        "market_minus_10",
        "Hypothetical: market -10%",
        "hypothetical",
        "Applies -10% x estimated beta to equity/ETF positions; cash and bonds "
        "assumed flat. Estimate only.",
        pnl_map,
    )

    # Hypothetical: rates +100bp.
    pnl_map = {}
    for row in rows:
        pnl_map[row["ticker"]] = (
            row["value_cad"] * -0.05 * row["beta"]
            if row["asset_type"] not in ("cash", "bond")
            else 0.0
        )
    _add(
        "rates_plus_100bp",
        "Hypothetical: rates +100bp",
        "hypothetical",
        "Assumes a ~5% equity valuation hit per +100bp for a beta-1 equity, "
        "scaled by beta; ignores floating-rate cash yield offset. Estimate only.",
        pnl_map,
    )

    # Hypothetical: CAD -5% (CAD weakens vs USD).
    fx_gain = 1.0 / 0.95 - 1.0
    pnl_map = {}
    for row in rows:
        pnl_map[row["ticker"]] = (
            row["value_cad"] * fx_gain if row["currency"] == "USD" else 0.0
        )
    _add(
        "cad_minus_5",
        "Hypothetical: CAD -5% vs USD",
        "hypothetical",
        "CAD weakens 5% vs USD (USD/CAD +5.26%); USD holdings gain on CAD "
        "translation, CAD holdings unchanged. Estimate only.",
        pnl_map,
    )

    # Hypothetical: selected sector -20% (largest sector by exposure default).
    if sector_shock is None:
        weights: dict[str, float] = {}
        for row in rows:
            profile = row["sector_profile"]
            total_profile = sum(profile.values())
            if profile and total_profile > 0:
                for sector, weight in profile.items():
                    weights[sector] = (
                        weights.get(sector, 0.0)
                        + row["value_cad"] * weight / total_profile
                    )
            else:
                weights[row["sector"]] = (
                    weights.get(row["sector"], 0.0) + row["value_cad"]
                )
        sector_shock = max(weights, key=weights.get) if weights else None
    if sector_shock:
        pnl_map = {}
        for row in rows:
            profile = row["sector_profile"]
            total_profile = sum(profile.values())
            if profile and total_profile > 0:
                share = profile.get(sector_shock, 0.0) / total_profile
                pnl_map[row["ticker"]] = row["value_cad"] * -0.20 * share
            else:
                pnl_map[row["ticker"]] = (
                    row["value_cad"] * -0.20
                    if row["sector"] == sector_shock
                    else 0.0
                )
        _add(
            f"sector_minus_20:{sector_shock}",
            f"Hypothetical: {sector_shock} sector -20%",
            "hypothetical",
            f"Applies -20% to every holding in the {sector_shock} sector; "
            "assumes no offsets. Estimate only.",
            pnl_map,
        )
    return results
