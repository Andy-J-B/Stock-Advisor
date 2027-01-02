"""Portfolio risk report and limit checks (P0.5).

Combines actual position weights (CAD, cash included), price-history
correlations, beta, historical-simulation VaR/CVaR, stress estimates and the
configurable limits in :mod:`src.config`.  The pure builder is shared by the
``risk-report`` CLI and the dashboard's Risk Limits tab.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any, Callable, Iterable, Mapping

import pandas as pd

from src import risk as risk_math
from src.config import DEFAULT_RISK_SETTINGS, load_risk_settings
from src.instruments import infer_currency

log = logging.getLogger(__name__)

MIN_OBSERVATIONS = 30
MIN_VAR_OBSERVATIONS = 20

# Approximate sector look-through for common ETFs/funds whose provider
# metadata omits a sector.  Weights are fractions of fund NAV and are
# normalised when applied.  These are static approximations, not live fund
# holdings, so they only power sector exposure/limit estimates.
ETF_SECTOR_PROFILES: dict[str, dict[str, float]] = {
    "KILO-B.TO": {"Gold": 1.0},
    "KILO.B.TO": {"Gold": 1.0},
    "KILO.TO": {"Gold": 1.0},
    # VFV.TO tracks the S&P 500 (broad US large-cap sectors).
    "VFV.TO": {
        "Technology": 0.33,
        "Financial Services": 0.14,
        "Healthcare": 0.11,
        "Consumer Cyclical": 0.10,
        "Communication Services": 0.09,
        "Industrials": 0.08,
        "Consumer Defensive": 0.06,
        "Energy": 0.03,
        "Utilities": 0.025,
        "Real Estate": 0.02,
        "Basic Materials": 0.015,
    },
    # VCE.TO tracks the S&P/TSX Capped Composite (broad Canadian sectors).
    "VCE.TO": {
        "Financial Services": 0.30,
        "Energy": 0.17,
        "Basic Materials": 0.12,
        "Industrials": 0.12,
        "Technology": 0.08,
        "Consumer Cyclical": 0.06,
        "Communication Services": 0.05,
        "Utilities": 0.04,
        "Consumer Defensive": 0.035,
        "Real Estate": 0.025,
    },
}


def _etf_sector_profile(ticker: str) -> dict[str, float] | None:
    symbol = str(ticker or "").strip().upper()
    if not symbol:
        return None
    profile = ETF_SECTOR_PROFILES.get(symbol)
    if profile is None and symbol.endswith(".TO"):
        parts = symbol.split(".")
        if len(parts) > 2 and len(parts[1]) == 1:
            profile = ETF_SECTOR_PROFILES.get(f"{parts[0]}-{parts[1]}.{parts[2]}")
    return dict(profile) if profile else None


def _sector_exposure_breakdown(
    rows: list[dict[str, Any]], net_worth: float
) -> list[dict[str, Any]]:
    groups: dict[str, float] = {}
    for row in rows:
        value = _to_float(row.get("value_cad"))
        if value <= 0:
            continue
        profile = row.get("sector_profile") or {}
        profile_total = sum(
            max(_to_float(weight), 0.0) for weight in profile.values()
        )
        if profile and profile_total > 0:
            for sector, weight in profile.items():
                share = max(_to_float(weight), 0.0) / profile_total
                if share > 0:
                    groups[sector] = groups.get(sector, 0.0) + value * share
            continue
        sector = _sector_group_label(row.get("sector"))
        groups[sector] = groups.get(sector, 0.0) + value
    denominator = float(net_worth) if net_worth and net_worth > 0 else 0.0
    return [
        {
            "group": sector,
            "value_cad": value,
            "pct": (value / denominator * 100.0) if denominator > 0 else 0.0,
        }
        for sector, value in sorted(
            groups.items(), key=lambda item: item[1], reverse=True
        )
    ]


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _price_series_to_series(points: Any) -> pd.Series:
    if points is None:
        return pd.Series(dtype=float)
    if isinstance(points, pd.Series):
        series = pd.to_numeric(points, errors="coerce").dropna()
        try:
            series.index = pd.to_datetime(series.index).normalize()
        except Exception:
            pass
        return series[series > 0].sort_index()
    if isinstance(points, pd.DataFrame):
        if "Close" in points.columns:
            return _price_series_to_series(points["Close"])
        if not points.empty:
            return _price_series_to_series(points.iloc[:, 0])
        return pd.Series(dtype=float)
    try:
        index = [pd.Timestamp(item[0]).normalize() for item in points]
        values = [float(item[1]) for item in points]
    except Exception:
        return pd.Series(dtype=float)
    series = pd.Series(values, index=index).dropna()
    return series[series > 0].sort_index()


def _convert_points_usd_to_cad(
    points: Any,
    fx_points: Iterable[tuple[date, float]] | None,
    usd_cad_fallback: float = 1.35,
) -> list[tuple[date, float]]:
    """Convert USD price points to CAD using the latest FX rate on/before each date."""
    series = _price_series_to_series(points)
    if series.empty:
        return []
    fx: list[tuple[date, float]] = []
    for item in fx_points or []:
        try:
            when = pd.Timestamp(item[0]).date()
            rate = float(item[1])
            if rate > 0:
                fx.append((when, rate))
        except Exception:
            continue
    fx.sort(key=lambda item: item[0])
    out: list[tuple[date, float]] = []
    for idx, value in series.items():
        when = idx.date() if hasattr(idx, "date") else pd.Timestamp(idx).date()
        rate = usd_cad_fallback if usd_cad_fallback > 0 else 1.35
        for fx_date, fx_rate in fx:
            if fx_date <= when:
                rate = fx_rate
            else:
                break
        out.append((when, float(value) * rate))
    return out


def _sector_group_label(value: Any) -> str:
    text = str(value or "").strip()
    return text or "Unknown"


def _asset_type_label(info: Mapping[str, Any]) -> str:
    quote_type = str(info.get("quoteType") or "").upper()
    if quote_type in ("ETF", "MUTUALFUND"):
        return "etf"
    if quote_type in ("CRYPTOCURRENCY", "CURRENCY"):
        return "cash"
    if quote_type in ("BOND",):
        return "bond"
    return "equity"


def _country_from_currency(ticker: str, currency: str) -> str:
    if currency == "CAD" or ticker.endswith((".TO", ".V", ".NE")):
        return "Canada"
    return "United States"


def _alias_candidates(ticker: str) -> list[str]:
    """Deterministic US-equivalent symbols for a Canadian ticker."""
    symbol = str(ticker or "").strip().upper()
    if not symbol:
        return []
    try:
        from src import ticker_map

        candidates = ticker_map.us_candidate_tickers(symbol)
    except Exception:
        candidates = []
    out: list[str] = []
    for candidate in candidates:
        candidate = str(candidate or "").strip().upper()
        if candidate and candidate != symbol and candidate not in out:
            out.append(candidate)
    return out


def _equivalence_key(ticker: str) -> str:
    """Deterministic key shared by USD/CAD listings of the same security."""
    symbol = str(ticker or "").strip().upper()
    if not symbol:
        return ""
    try:
        from src import ticker_map

        return str(ticker_map.equivalent_symbol(symbol) or symbol).upper()
    except Exception:
        return symbol


def resolve_stat_aliases(tickers: Iterable[str]) -> dict[str, str]:
    """Return deterministic US history aliases for Canadian tickers.

    Only static mappings and the ``.NE`` CDR convention are used, so this is
    safe to call from the read-only dashboard without network access.
    """
    aliases: dict[str, str] = {}
    for raw in tickers or []:
        ticker = str(raw or "").strip().upper()
        if not ticker:
            continue
        candidates = _alias_candidates(ticker)
        aliases[ticker] = candidates[0] if candidates else ticker
    return aliases


def _series_return_count(points: Any) -> int:
    if points is None:
        return 0
    try:
        return int(len(risk_math._to_return_series(points)))
    except Exception:
        return 0


def _price_series_candidates(
    ticker: str, aliases: Mapping[str, str] | None = None
) -> list[str]:
    symbol = str(ticker or "").strip().upper()
    if not symbol:
        return []
    out: list[str] = []

    def add(candidate: Any) -> None:
        candidate = str(candidate or "").strip().upper()
        if candidate and candidate not in out:
            out.append(candidate)

    add(symbol)
    if aliases:
        add(aliases.get(symbol) or aliases.get(str(ticker)))
    for candidate in _alias_candidates(symbol):
        add(candidate)
    return out


def _select_price_series(
    ticker: str,
    price_map: Mapping[str, Any],
    aliases: Mapping[str, str] | None = None,
    *,
    min_obs: int = MIN_OBSERVATIONS,
) -> tuple[str, Any] | None:
    """Pick the daily series with the most observations.

    Compares the holding's own listing with its US-equivalent candidates so
    correlation/beta/VaR use the longer history when both sides have data.
    Ties keep the earlier candidate (direct listing first).
    """
    options: list[tuple[str, Any, int]] = []
    for key in _price_series_candidates(ticker, aliases):
        if key in price_map and price_map[key] is not None:
            count = _series_return_count(price_map[key])
            if count > 0:
                options.append((key, price_map[key], count))
    if not options:
        return None
    best = max(options, key=lambda item: item[2])
    return best[0], best[1]


def _merge_missing_info(
    base: Mapping[str, Any] | None, extra: Mapping[str, Any] | None
) -> dict[str, Any]:
    merged = dict(base or {})
    for key, value in (extra or {}).items():
        if key == "currency":
            continue
        if merged.get(key) in (None, "", [], {}):
            if value not in (None, "", [], {}):
                merged[key] = value
    return merged


def build_risk_report(
    holdings: list[dict[str, Any]],
    *,
    cash_cad: float = 0.0,
    cash_currency_cad: Mapping[str, float] | None = None,
    net_worth_cad: float | None = None,
    price_series: Mapping[str, Any] | None = None,
    benchmark_series: Any = None,
    benchmark_label: str = "",
    fx_usd_cad: float = 1.35,
    limits: Mapping[str, Any] | None = None,
    equity_values: Iterable[float] | None = None,
    today: date | None = None,
    min_obs: int = MIN_OBSERVATIONS,
    ticker_aliases: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build the full risk report from facts supplied by the caller.

    All values are CAD.  Price series are mapped ``ticker -> series`` and should
    already be in CAD (the loader converts USD instruments) so beta, VaR and
    correlation are currency-consistent.  Canadian CDRs (``.NE``) automatically
    fall back to their US-equivalent history when the CDR's own series is missing
    or too short.  Missing history degrades into explicit unavailable results
    and warnings rather than zeros.
    """
    today = today or date.today()
    merged_limits = dict(DEFAULT_RISK_SETTINGS)
    if limits:
        merged_limits.update(limits)

    normalized: list[dict[str, Any]] = []
    for raw in holdings or []:
        ticker = str(raw.get("ticker") or "").strip().upper()
        if not ticker:
            continue
        value = _to_float(raw.get("value_cad"))
        if value <= 0:
            continue
        currency = str(raw.get("currency") or infer_currency(ticker) or "USD").upper()
        if currency not in ("CAD", "USD"):
            currency = "CAD" if ticker.endswith((".TO", ".V", ".NE")) else "USD"
        asset_type = str(raw.get("asset_type") or "equity").lower()
        sector = _sector_group_label(raw.get("sector"))
        sector_profile = _etf_sector_profile(ticker)
        if sector_profile:
            sector = "Diversified"
        country = str(
            raw.get("country") or _country_from_currency(ticker, currency)
        ).strip()
        normalized.append(
            {
                "ticker": ticker,
                "value_cad": value,
                "currency": currency,
                "sector": sector,
                "sector_profile": sector_profile,
                "country": country,
                "asset_type": asset_type,
                "beta": raw.get("beta"),
            }
        )
    # Merge duplicate ticker rows (e.g. same symbol in two accounts).
    merged: dict[str, dict[str, Any]] = {}
    for row in normalized:
        existing = merged.get(row["ticker"])
        if existing:
            existing["value_cad"] += row["value_cad"]
        else:
            merged[row["ticker"]] = row
    rows = sorted(merged.values(), key=lambda r: r["value_cad"], reverse=True)

    invested = sum(r["value_cad"] for r in rows)
    net = _to_float(net_worth_cad, invested + max(_to_float(cash_cad), 0.0))
    if net <= 0:
        net = invested + max(_to_float(cash_cad), 0.0)
    cash = max(_to_float(cash_cad), 0.0)

    concentration = risk_math.concentration_metrics(rows, net, cash_cad=cash)
    exposures = {
        "sector": _sector_exposure_breakdown(rows, net),
        "country": risk_math.exposure_breakdown(rows, "country", net),
        "currency": risk_math.exposure_breakdown(rows, "currency", net),
        "asset_type": risk_math.exposure_breakdown(rows, "asset_type", net),
    }
    # Include cash in currency and asset-type exposure so percentages cover the
    # full portfolio (e.g. 50% USD holdings + 50% CAD cash is 50% USD, not 100%).
    if cash > 0:
        by_currency: dict[str, float] = {
            str(item["group"]).upper(): _to_float(item.get("value_cad"))
            for item in exposures["currency"]
        }
        supplied = {
            str(key).upper(): max(_to_float(value), 0.0)
            for key, value in (cash_currency_cad or {}).items()
        }
        supplied = {k: v for k, v in supplied.items() if v > 0}
        allocated = sum(supplied.values())
        if allocated > cash and allocated > 0:
            supplied = {k: v * cash / allocated for k, v in supplied.items()}
            allocated = cash
        if allocated < cash:
            supplied["CAD"] = supplied.get("CAD", 0.0) + (cash - allocated)
        for currency, amount in supplied.items():
            by_currency[currency] = by_currency.get(currency, 0.0) + amount
        exposures["currency"] = [
            {
                "group": currency,
                "value_cad": value,
                "pct": (value / net * 100.0) if net > 0 else 0.0,
            }
            for currency, value in sorted(
                by_currency.items(), key=lambda item: item[1], reverse=True
            )
        ]
        asset_rows = list(exposures["asset_type"])
        asset_rows.append(
            {
                "group": "cash",
                "value_cad": cash,
                "pct": (cash / net * 100.0) if net > 0 else 0.0,
            }
        )
        exposures["asset_type"] = sorted(
            asset_rows, key=lambda item: item["value_cad"], reverse=True
        )

    warnings: list[str] = []
    if any(r["sector"] == "Unknown" and not r.get("sector_profile") for r in rows):
        warnings.append(
            "Some holdings have no sector metadata; sector exposure and the "
            "sector limit treat them as Unknown."
        )
    etf_unknown = [
        r["ticker"]
        for r in rows
        if r["asset_type"] == "etf"
        and r["sector"] == "Unknown"
        and not r.get("sector_profile")
    ]
    if etf_unknown:
        warnings.append(
            "ETF look-through unavailable for "
            + ", ".join(sorted(etf_unknown))
            + "; treated as Unknown sector (no look-through assumed)."
        )

    raw_price_map = {
        str(k).upper(): v for k, v in (price_series or {}).items() if str(k).strip()
    }
    alias_map = {
        str(k).strip().upper(): str(v).strip().upper()
        for k, v in (ticker_aliases or {}).items()
        if str(k).strip() and str(v).strip()
    }
    price_map: dict[str, Any] = {}
    mapped_price_tickers: dict[str, str] = {}
    for row in rows:
        ticker = row["ticker"]
        selected = _select_price_series(ticker, raw_price_map, alias_map, min_obs=min_obs)
        if selected is None:
            continue
        source_ticker, points = selected
        price_map[ticker] = points
        if source_ticker != ticker:
            mapped_price_tickers[ticker] = source_ticker
    weight_pct = {
        r["ticker"]: (r["value_cad"] / net * 100.0) if net > 0 else 0.0 for r in rows
    }

    # Correlation and hidden-concentration clusters operate on economic
    # exposures, not listing lines: USD/CAD equivalents of the same security
    # (V/VISA.NE, BRK-B/BRK.TO, MU/MU.NE) collapse into one combined weight.
    # Proxy series that are not holdings are never correlation columns.
    equivalence_groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        equivalence_groups.setdefault(
            _equivalence_key(row["ticker"]), []
        ).append(row)
    corr_prices: dict[str, Any] = {}
    corr_weights: dict[str, float] = {}
    # Rank correlation columns/clusters by combined economic weight.
    ranked_groups = sorted(
        equivalence_groups.values(),
        key=lambda group: sum(r["value_cad"] for r in group),
        reverse=True,
    )
    for group_rows in ranked_groups:
        with_history = [r for r in group_rows if r["ticker"] in price_map]
        if not with_history:
            continue
        representative = max(with_history, key=lambda r: r["value_cad"])
        label = representative["ticker"]
        # Use the longest available equivalent series for this exposure.
        best_series = max(
            (price_map[r["ticker"]] for r in with_history),
            key=_series_return_count,
        )
        corr_prices[label] = best_series
        corr_weights[label] = sum(weight_pct[r["ticker"]] for r in group_rows)
        if len(group_rows) > 1:
            warnings.append(
                "Equivalent listings treated as one exposure for correlation "
                "and clusters: "
                + ", ".join(sorted(r["ticker"] for r in group_rows))
                + "."
            )
    corr = risk_math.correlation_matrix(corr_prices, min_obs=min_obs)
    if not corr["available"]:
        warnings.append(f"Correlation unavailable: {corr['reason']}")
    clusters = (
        risk_math.correlation_clusters(
            corr["matrix"],
            corr_weights,
            correlation_threshold=_to_float(
                merged_limits.get("cluster_correlation"), 0.70
            ),
        )
        if corr["available"]
        else []
    )

    # Benchmark returns for beta and per-holding beta estimates.
    bench_series = _price_series_to_series(benchmark_series)
    bench_returns = (
        bench_series.pct_change().dropna() if not bench_series.empty else pd.Series(dtype=float)
    )
    by_ticker_beta: dict[str, dict[str, Any]] = {}
    assumed_tickers: list[str] = []
    for row in rows:
        ticker = row["ticker"]
        beta_value = None
        source = "assumed"
        observations = 0
        if not bench_returns.empty and ticker in price_map:
            asset_returns = risk_math._to_return_series(price_map[ticker])
            if not asset_returns.empty:
                joined = pd.concat(
                    [asset_returns.rename("a"), bench_returns.rename("b")], axis=1
                ).dropna()
                observations = int(len(joined))
                if observations >= min_obs:
                    var = float(joined["b"].var())
                    if var > 0:
                        beta_value = float(joined["a"].cov(joined["b"]) / var)
                        source = "history"
        if beta_value is None:
            if row.get("beta") is not None:
                beta_value = _to_float(row["beta"], 1.0)
                source = "provided"
            else:
                beta_value = 1.0
                source = "assumed"
                assumed_tickers.append(ticker)
        by_ticker_beta[ticker] = {
            "beta": beta_value,
            "source": source,
            "observations": observations,
            "price_ticker": mapped_price_tickers.get(ticker, ticker),
        }
    if assumed_tickers:
        warnings.append(
            "Beta assumed 1.0 for "
            + ", ".join(sorted(assumed_tickers))
            + " (insufficient overlapping benchmark history)."
        )
    weighted_beta = (
        sum(
            (row["value_cad"] / net) * by_ticker_beta[row["ticker"]]["beta"]
            for row in rows
        )
        if net > 0 and rows
        else None
    )

    # Actual-weight historical simulation VaR/CVaR.
    positions_returns = {
        r["ticker"]: price_map[r["ticker"]] for r in rows if r["ticker"] in price_map
    }
    weight_fractions = {
        r["ticker"]: (r["value_cad"] / net) if net > 0 else 0.0 for r in rows
    }
    weighted = risk_math.weighted_portfolio_returns(
        positions_returns, weight_fractions
    )
    port_returns = weighted.get("returns", pd.Series(dtype=float))
    regression_beta = risk_math.portfolio_beta(
        port_returns, bench_returns, min_obs=min_obs
    )
    if regression_beta.get("available"):
        beta = {
            "portfolio": regression_beta["beta"],
            "annualized_alpha": regression_beta.get("annualized_alpha"),
            "available": True,
            "estimated": False,
            "source": "history",
            "by_ticker": by_ticker_beta,
            "benchmark": benchmark_label or "benchmark",
            "observations": regression_beta["observations"],
            "reason": "",
        }
    else:
        beta_estimated = bool(by_ticker_beta) and (
            any(item["source"] == "assumed" for item in by_ticker_beta.values())
        )
        beta_available = bool(rows) and (
            not beta_estimated
            or any(item["source"] == "history" for item in by_ticker_beta.values())
        )
        beta = {
            "portfolio": weighted_beta,
            "annualized_alpha": None,
            "available": beta_available,
            "estimated": True,
            "source": "weighted_assumption" if beta_available else "assumed",
            "by_ticker": by_ticker_beta,
            "benchmark": benchmark_label or "benchmark",
            "observations": max(
                (b["observations"] for b in by_ticker_beta.values()), default=0
            ),
            "reason": regression_beta.get("reason")
            or "No overlapping benchmark history; portfolio beta is an assumption.",
        }
    var_block: dict[str, Any] = {
        "available": False,
        "observations": int(len(port_returns)),
        "coverage_pct": _to_float(weighted.get("coverage_pct")),
        "missing": list(weighted.get("missing") or []),
        "var_95_pct": None,
        "cvar_95_pct": None,
        "var_95_cad": None,
        "cvar_95_cad": None,
        "var_99_pct": None,
        "cvar_99_pct": None,
        "var_99_cad": None,
        "cvar_99_cad": None,
        "reason": "",
    }
    if len(port_returns) < MIN_VAR_OBSERVATIONS:
        var_block["reason"] = (
            f"Need {MIN_VAR_OBSERVATIONS}+ aligned daily returns for historical "
            f"VaR/CVaR; have {len(port_returns)}."
        )
        warnings.append(f"VaR/CVaR unavailable: {var_block['reason']}")
    else:
        var95 = risk_math.historical_var(port_returns, 0.95)
        cvar95 = risk_math.cvar(port_returns, 0.95)
        var99 = risk_math.historical_var(port_returns, 0.99)
        cvar99 = risk_math.cvar(port_returns, 0.99)
        var_block.update(
            {
                "available": True,
                "var_95_pct": var95 * 100.0,
                "cvar_95_pct": cvar95 * 100.0,
                "var_95_cad": abs(var95) * net,
                "cvar_95_cad": abs(cvar95) * net,
                "var_99_pct": var99 * 100.0,
                "cvar_99_pct": cvar99 * 100.0,
                "var_99_cad": abs(var99) * net,
                "cvar_99_cad": abs(cvar99) * net,
            }
        )
        if var_block["coverage_pct"] < 99.0:
            message = (
                f"VaR/CVaR uses {var_block['coverage_pct']:.1f}% of net worth in "
                "priced positions; cash and unpriced holdings contribute 0 in "
                "the simulation."
            )
            if var_block["missing"]:
                message += " Missing history: " + ", ".join(var_block["missing"])
            warnings.append(message)

    betas = {t: item["beta"] for t, item in by_ticker_beta.items()}
    stress = risk_math.stress_tests(rows, net_worth=net, betas=betas)

    # Optional net-worth drawdown (raw portfolio curve; cash-flow caveat shown).
    drawdown_block: dict[str, Any] = {
        "max_drawdown_pct": None,
        "current_drawdown_pct": None,
        "observations": 0,
        "basis": "raw net-worth snapshots (cash flows included; not TWR)",
    }
    values = [_to_float(v) for v in (equity_values or [])]
    values = [v for v in values if v > 0]
    if len(values) >= 2:
        dd_frac = risk_math.max_drawdown(pd.Series(values))
        peak = max(values)
        current_dd = (values[-1] / peak - 1.0) if peak > 0 else 0.0
        drawdown_block = {
            "max_drawdown_pct": abs(dd_frac) * 100.0,
            "current_drawdown_pct": abs(min(current_dd, 0.0)) * 100.0,
            "observations": len(values),
        }

    report: dict[str, Any] = {
        "date": today.isoformat(),
        "net_worth_cad": net,
        "invested_cad": invested,
        "cash_cad": cash,
        "fx_usd_cad": _to_float(fx_usd_cad, 1.35),
        "concentration": concentration,
        "exposures": exposures,
        "correlation": {
            "available": corr["available"],
            "reason": corr["reason"],
            "observations": corr["observations"],
            "matrix": corr["matrix"],
            "pairs": corr["pairs"],
            "clusters": clusters,
        },
        "beta": beta,
        "risk": var_block,
        "stress_tests": stress,
        "drawdown": drawdown_block,
        "limits": merged_limits,
        "warnings": warnings,
    }
    report["breaches"] = check_limits(report, merged_limits)
    return report


def check_limits(
    report: Mapping[str, Any],
    limits: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compare a risk report against configured thresholds.

    Each breach carries ``severity`` (critical for hard exposure breaches,
    warning for softer/estimated ones), the current value, threshold and a
    message suitable for CLI/dashboard display.
    """
    cfg = dict(DEFAULT_RISK_SETTINGS)
    cfg.update(report.get("limits") or {})
    if limits:
        cfg.update(limits)
    if _to_float(report.get("net_worth_cad"), 0.0) <= 0:
        return []
    breaches: list[dict[str, Any]] = []

    def add(
        key: str,
        label: str,
        current: float | None,
        threshold: float,
        *,
        severity: str = "critical",
        unit: str = "%",
        above: bool = True,
        detail: str = "",
    ) -> None:
        if current is None:
            return
        breached = current > threshold + 1e-9 if above else current < threshold - 1e-9
        if not breached:
            return
        direction = "above" if above else "below"
        msg = (
            f"{label}: {current:.2f}{unit} {direction} limit "
            f"{threshold:g}{unit}."
        )
        if detail:
            msg += f" {detail}"
        breaches.append(
            {
                "key": key,
                "label": label,
                "current": current,
                "limit": threshold,
                "unit": unit,
                "severity": severity,
                "message": msg,
            }
        )

    concentration = report.get("concentration") or {}
    add(
        "max_position_pct",
        "Largest position",
        concentration.get("top1_pct"),
        _to_float(cfg.get("max_position_pct"), 10.0),
        detail=f"({concentration.get('largest_ticker') or 'n/a'})",
    )
    add(
        "max_top5_pct",
        "Top 5 positions",
        concentration.get("top5_pct"),
        _to_float(cfg.get("max_top5_pct"), 60.0),
    )
    add(
        "min_cash_pct",
        "Cash reserve",
        concentration.get("cash_weight_pct"),
        _to_float(cfg.get("min_cash_pct"), 5.0),
        severity="warning",
        above=False,
    )

    exposures = report.get("exposures") or {}
    sector_limit = _to_float(cfg.get("max_sector_pct"), 25.0)
    for item in exposures.get("sector") or []:
        if item.get("group") == "Unknown":
            continue
        add(
            "max_sector_pct",
            f"Sector {item.get('group')}",
            _to_float(item.get("pct")),
            sector_limit,
        )
    currency_limit = _to_float(cfg.get("max_currency_pct"), 90.0)
    for item in exposures.get("currency") or []:
        add(
            "max_currency_pct",
            f"Currency {item.get('group')}",
            _to_float(item.get("pct")),
            currency_limit,
        )

    corr = report.get("correlation") or {}
    cluster_limit = _to_float(cfg.get("max_cluster_pct"), 35.0)
    for cluster in corr.get("clusters") or []:
        names = "/".join(cluster.get("tickers") or [])
        add(
            "max_cluster_pct",
            f"Correlated cluster ({names})",
            _to_float(cluster.get("combined_weight_pct")),
            cluster_limit,
            detail=f"avg correlation {_to_float(cluster.get('avg_correlation')):.2f}.",
        )

    beta = report.get("beta") or {}
    if beta.get("available") and beta.get("portfolio") is not None:
        add(
            "max_beta",
            "Portfolio beta",
            _to_float(beta.get("portfolio")),
            _to_float(cfg.get("max_beta"), 1.5),
            severity="warning",
            unit="",
        )

    var = report.get("risk") or {}
    if var.get("available") and var.get("var_95_pct") is not None:
        add(
            "var_95_limit_pct",
            "Daily VaR (95%) loss",
            abs(_to_float(var.get("var_95_pct"))),
            _to_float(cfg.get("var_95_limit_pct"), 5.0),
            severity="warning",
        )

    drawdown = report.get("drawdown") or {}
    if drawdown.get("max_drawdown_pct") is not None:
        add(
            "max_drawdown_pct",
            "Max drawdown",
            _to_float(drawdown.get("max_drawdown_pct")),
            _to_float(cfg.get("max_drawdown_pct"), 25.0),
            severity="warning",
        )

    # Stable ordering: critical first, then by key.
    return sorted(
        breaches,
        key=lambda b: (0 if b["severity"] == "critical" else 1, b["key"], b["label"]),
    )


def blend_benchmark_points(
    curves: Mapping[str, list[tuple[date, float]]],
    weights: Mapping[str, float],
) -> list[tuple[date, float]]:
    """Blend benchmark price points (already CAD) into a normalized index."""
    series_map: dict[str, pd.Series] = {}
    for symbol, points in curves.items():
        series = _price_series_to_series(points)
        weight = _to_float(weights.get(symbol), 0.0)
        if not series.empty and weight > 0:
            series_map[symbol] = series
    if not series_map:
        return []
    frame = pd.DataFrame(series_map).sort_index().ffill()
    complete = frame.dropna()
    if complete.empty:
        # Fall back to the longest single series if dates never all overlap.
        longest = max(series_map.values(), key=len)
        base = float(longest.iloc[0])
        return [] if base <= 0 else [(idx.date(), float(v) / base) for idx, v in longest.items()]
    start_date = complete.index[0]
    frame = frame.loc[frame.index >= start_date]
    total_weight = sum(_to_float(weights.get(s), 0.0) for s in series_map)
    if total_weight <= 0:
        total_weight = 1.0
    blended = pd.Series(0.0, index=frame.index)
    for symbol, series in series_map.items():
        trimmed = series.loc[frame.index].ffill()
        base = float(trimmed.loc[start_date])
        if base <= 0:
            continue
        weight = _to_float(weights.get(symbol), 0.0) / total_weight
        blended = blended + trimmed / base * weight
    return [(idx.date(), float(v)) for idx, v in blended.dropna().items()]


def load_risk_report_context(
    *,
    snap: Mapping[str, Any] | None = None,
    benchmark: str | None = None,
    period: str = "2y",
    today: date | None = None,
    price_loader: Callable[[str, date, date], list[tuple[date, float]]] | None = None,
    fx_loader: Callable[[date, date], list[tuple[date, float]]] | None = None,
    info_lookup: Callable[[str], Mapping[str, Any]] | None = None,
    limits: Mapping[str, Any] | None = None,
    equity_values: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Gather local portfolio context + price history and build a risk report.

    Every network/ledger lookup is best-effort: missing metadata becomes
    ``Unknown``, missing histories produce explicit warnings, and a failed
    snapshot still yields an empty report rather than crashing.
    """
    from src import performance_report as perf_report

    today = today or date.today()

    if snap is None:
        try:
            from src import portfolio

            snap = portfolio.snapshot()
        except Exception as exc:  # noqa: BLE001
            log.warning("Risk report portfolio snapshot unavailable: %s", exc)
            snap = {"rows": [], "net_worth": 0.0, "cash": 0.0, "fx_usd_cad": 1.35}
    snap = dict(snap or {})

    price_loader = price_loader or perf_report.default_price_loader
    fx_loader = fx_loader or perf_report.default_fx_loader
    info_lookup = info_lookup or (lambda t: _safe_ticker_info(t))

    start = perf_report.resolve_start(period=period, today=today)
    if start is None:
        start = today - timedelta(days=365 * 2)
    if start >= today:
        start = today - timedelta(days=365)

    fx_points: list[tuple[date, float]] = []
    try:
        fx_points = list(fx_loader(start, today))
    except Exception as exc:  # noqa: BLE001
        log.debug("Risk report FX series unavailable: %s", exc)
    fx_fallback = _to_float(snap.get("fx_usd_cad"), 0.0)
    if fx_fallback <= 0:
        fx_fallback = fx_points[-1][1] if fx_points else 1.35

    holdings: list[dict[str, Any]] = []
    grouped: dict[str, dict[str, Any]] = {}
    for row in snap.get("rows") or []:
        ticker = str(row.get("ticker") or "").upper()
        if not ticker:
            continue
        value = _to_float(row.get("value_cad"))
        if value <= 0:
            continue
        currency = str(row.get("currency") or infer_currency(ticker) or "USD").upper()
        entry = grouped.get(ticker)
        if entry is None:
            entry = {"ticker": ticker, "value_cad": 0.0, "currency": currency}
            grouped[ticker] = entry
        entry["value_cad"] += value

    prices: dict[str, list[tuple[date, float]]] = {}
    ticker_aliases: dict[str, str] = {}
    history_start = start - timedelta(days=14)

    def _load_points(symbol: str) -> list[tuple[date, float]]:
        try:
            return list(price_loader(symbol, history_start, today))
        except Exception as exc:  # noqa: BLE001
            log.debug("Risk price history failed for %s: %s", symbol, exc)
            return []

    for ticker, entry in grouped.items():
        try:
            info = dict(info_lookup(ticker) or {})
        except Exception as exc:  # noqa: BLE001
            log.debug("Risk info lookup failed for %s: %s", ticker, exc)
            info = {}

        raw_points = _load_points(ticker)
        best_points = raw_points
        best_source = ticker
        best_count = _series_return_count(best_points)
        tried: list[str] = []
        # Always compare deterministic US equivalents so the longer history
        # wins even when the Canadian listing already has enough observations.
        for alias in _alias_candidates(ticker):
            if alias in tried:
                continue
            tried.append(alias)
            alias_points = _load_points(alias)
            count = _series_return_count(alias_points)
            if count > best_count:
                best_points = alias_points
                best_source = alias
                best_count = count
        if best_count < MIN_OBSERVATIONS:
            # Last-resort resolver for Canadian symbols not covered by the
            # static map / .NE convention.  Failures fall back to the
            # original ticker and preserve the explicit beta warning.
            try:
                from src import ticker_map

                resolved = str(ticker_map.resolve_us_ticker(ticker) or "").strip().upper()
            except Exception as exc:  # noqa: BLE001
                log.debug("Risk ticker resolution failed for %s: %s", ticker, exc)
                resolved = ticker
            if resolved and resolved != ticker and resolved not in tried:
                tried.append(resolved)
                alias_points = _load_points(resolved)
                count = _series_return_count(alias_points)
                if count > best_count:
                    best_points = alias_points
                    best_source = resolved
                    best_count = count
        if best_source != ticker:
            ticker_aliases[ticker] = best_source

        needs_info = (
            not info
            or any(
                info.get(key) in (None, "", [], {})
                for key in ("sector", "quoteType", "country")
            )
            or info.get("beta") in (None, "")
        )
        if needs_info:
            info_aliases: list[str] = []
            for candidate in [best_source, *tried, *_alias_candidates(ticker)]:
                if (
                    candidate
                    and candidate != ticker
                    and candidate not in info_aliases
                ):
                    info_aliases.append(candidate)
            for alias in info_aliases:
                try:
                    alias_info = dict(info_lookup(alias) or {})
                except Exception as exc:  # noqa: BLE001
                    log.debug("Risk info fallback failed for %s: %s", alias, exc)
                    continue
                if not alias_info:
                    continue
                info = _merge_missing_info(info, alias_info)
                still_missing = any(
                    info.get(key) in (None, "", [], {})
                    for key in ("sector", "quoteType", "country")
                ) or info.get("beta") in (None, "")
                if not still_missing:
                    break

        entry["sector"] = str(info.get("sector") or info.get("industry") or "").strip()
        entry["country"] = str(info.get("country") or "").strip() or _country_from_currency(
            ticker, entry["currency"]
        )
        entry["asset_type"] = _asset_type_label(info)
        beta_value = info.get("beta")
        entry["beta"] = _to_float(beta_value) if beta_value not in (None, "") else None

        source_currency = (
            entry["currency"]
            if best_source == ticker
            else (infer_currency(best_source) or "USD")
        )
        if source_currency == "USD":
            best_points = _convert_points_usd_to_cad(
                best_points, fx_points, fx_fallback
            )
        if best_points:
            prices[best_source] = best_points
        holdings.append(entry)

    exposure = perf_report.currency_exposure_from_snap(
        snap, fx=fx_fallback
    ) or {"CAD": 1.0}
    choice = perf_report.choose_benchmarks(benchmark, exposure)
    benchmark_label = choice["label"]
    bench_weights = dict(choice["weights"])
    curves: dict[str, list[tuple[date, float]]] = {}
    for symbol in bench_weights:
        raw_points: list[tuple[date, float]] = []
        try:
            raw_points = list(price_loader(symbol, start - timedelta(days=14), today))
        except Exception as exc:  # noqa: BLE001
            log.debug("Risk benchmark history failed for %s: %s", symbol, exc)
        if raw_points and (infer_currency(symbol) == "USD" or symbol.upper() == "SPY"):
            raw_points = _convert_points_usd_to_cad(raw_points, fx_points, fx_fallback)
        if raw_points:
            curves[symbol] = raw_points
    benchmark_points = blend_benchmark_points(curves, bench_weights) if curves else []
    if not benchmark_points and benchmark_label:
        benchmark_label = ""

    cash_currency_cad: dict[str, float] = {}
    cash_cad = max(_to_float(snap.get("cash")), 0.0)
    snap_net = _to_float(snap.get("net_worth"))
    if cash_cad > 0 and snap_net > 0:
        usd_holdings = sum(
            entry["value_cad"]
            for entry in holdings
            if entry["currency"] == "USD"
        )
        usd_total = _to_float(exposure.get("USD")) * snap_net
        usd_cash = min(max(usd_total - usd_holdings, 0.0), cash_cad)
        cash_currency_cad = {"USD": usd_cash, "CAD": cash_cad - usd_cash}

    if equity_values is None:
        try:
            curve = perf_report.load_snapshot_curve(start=start, end=today)
            equity_values = [
                float(item["net_worth"]) for item in curve if item.get("net_worth") is not None
            ]
        except Exception as exc:  # noqa: BLE001
            log.debug("Risk drawdown curve unavailable: %s", exc)
            equity_values = []

    return build_risk_report(
        holdings,
        cash_cad=cash_cad,
        cash_currency_cad=cash_currency_cad,
        net_worth_cad=_to_float(snap.get("net_worth")) or None,
        price_series=prices,
        benchmark_series=benchmark_points,
        benchmark_label=benchmark_label,
        fx_usd_cad=fx_fallback,
        limits=limits,
        equity_values=equity_values,
        today=today,
        ticker_aliases=ticker_aliases,
    )


def _safe_ticker_info(ticker: str) -> Mapping[str, Any]:
    try:
        from src import data_client

        return data_client.get_ticker_info(ticker) or {}
    except Exception as exc:  # noqa: BLE001
        log.debug("Ticker info unavailable for %s: %s", ticker, exc)
        return {}


def report_with_local_limits(**kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper used by the CLI to load configured limits first."""
    kwargs.setdefault("limits", load_risk_settings())
    return load_risk_report_context(**kwargs)
