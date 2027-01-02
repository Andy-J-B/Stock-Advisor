"""Compare the real portfolio, paper strategies and a benchmark over one window.

The dashboard's Performance tab uses this module to answer: is the technical
``PAPER`` account or the daily trade-plan follower (``TRADE_PLAN``) doing
better than the real portfolio, and would adopting either improve results?
Everything is aligned to the same start/end window so returns are directly
comparable.  The pure computation is unit-tested with synthetic snapshots; the
loader is best-effort and works against the shared Supabase tables.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from typing import Any, Iterable, Mapping

from src.services import performance as perf

log = logging.getLogger(__name__)

DEFAULT_BENCHMARK = "VFV.TO"

STRATEGY_LABELS = {
    "PAPER": "Paper (technical)",
    "TRADE_PLAN": "Trade plan",
    "PREDICTIONS": "Predictions",
}


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number


def _int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _clean_curve(points: Iterable[tuple[Any, Any]]) -> list[tuple[date, float]]:
    by_date: dict[date, float] = {}
    for raw_date, raw_value in points or []:
        when = _as_date(raw_date)
        if when is None:
            continue
        value = _float(raw_value, float("nan"))
        if value != value:  # NaN
            continue
        by_date[when] = value
    return sorted(by_date.items(), key=lambda item: item[0])


def _state_mapping(raw: Any) -> Mapping[str, Any]:
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, Mapping) else {}
    return {}


def strategy_label(account: str) -> str:
    key = str(account or "").strip().upper()
    if key in STRATEGY_LABELS:
        return STRATEGY_LABELS[key]
    if key.startswith("PAPER_"):
        return "Paper: " + key[len("PAPER_") :].title()
    return f"Paper ({key})" if key else "Paper"


def _paper_account_flows(
    account: Mapping[str, Any],
    snapshots: list[Mapping[str, Any]],
) -> list[tuple[date, float]]:
    """External paper cash flows in CAD from the serialized ledger state."""
    name = str(account.get("account") or "").strip().upper()
    state = _state_mapping(account.get("state"))
    currency = str(
        account.get("currency") or "CAD"
    ).strip().upper() or "CAD"
    fx_points = sorted(
        (
            when,
            _int(row.get("fx_rate_e8"), 100_000_000) / 100_000_000.0,
        )
        for row in snapshots
        if (when := _as_date(row.get("snapshot_date"))) is not None
        and _int(row.get("fx_rate_e8"), 100_000_000) > 0
    )

    def fx_at(when: date) -> float:
        if not fx_points:
            return 1.0
        rate = fx_points[0][1]
        for point_date, value in fx_points:
            if point_date <= when:
                rate = value
            else:
                break
        return rate if rate > 0 else 1.0

    flows: list[tuple[date, float]] = []
    if not name:
        return flows
    for item in state.get("transactions") or []:
        if not isinstance(item, Mapping):
            continue
        if str(item.get("type") or "").strip().lower() not in (
            "deposit",
            "withdrawal",
        ):
            continue
        when = _as_date(item.get("trade_date"))
        if when is None:
            continue
        amount = _int(item.get("cash_delta_cents"), 0) / 100.0
        if currency == "USD":
            amount *= fx_at(when)
        if amount:
            flows.append((when, amount))
    return flows


def _account_curves(
    paper_accounts: Iterable[Mapping[str, Any]],
    paper_snapshots: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, list[tuple[date, float]]], dict[str, list[tuple[date, float]]], list[str]]:
    """Group paper snapshot rows by active paper account and extract flows."""
    account_rows = {
        str(row.get("account") or "").strip().upper(): row
        for row in paper_accounts or []
        if str(row.get("account") or "").strip()
    }
    active = {
        name
        for name, row in account_rows.items()
        if str(row.get("kind") or "paper").strip().lower() == "paper"
    }
    snapshots_by_account: dict[str, list[Mapping[str, Any]]] = {}
    for row in paper_snapshots or []:
        name = str(row.get("account") or "").strip().upper()
        if not name:
            continue
        if account_rows and name not in active:
            continue
        snapshots_by_account.setdefault(name, []).append(dict(row))

    curves: dict[str, list[tuple[date, float]]] = {}
    flows: dict[str, list[tuple[date, float]]] = {}
    for name, rows in snapshots_by_account.items():
        points = [
            (when, _int(row.get("net_worth_cents"), 0) / 100.0)
            for row in rows
            if (when := _as_date(row.get("snapshot_date"))) is not None
        ]
        curves[name] = _clean_curve(points)
        account = account_rows.get(name) or {"account": name}
        flows[name] = _paper_account_flows(account, rows)
    return curves, flows, sorted(curves)


# ---------------------------------------------------------------------------
# Comparison math
# ---------------------------------------------------------------------------


def _trim_curve(
    curve: list[tuple[date, float]],
    start: date,
    end: date,
) -> list[tuple[date, float]]:
    if not curve:
        return []
    base: tuple[date, float] | None = None
    for when, value in curve:
        if when <= start:
            base = (when, value)
        else:
            break
    if base is None:
        for when, value in curve:
            if when >= start:
                base = (when, value)
                break
    if base is None:
        return []
    out = [(start, base[1])]
    for when, value in curve:
        if start < when <= end:
            out.append((when, value))
    return out


def _metrics_for_curve(
    curve: list[tuple[date, float]],
    flows: Iterable[tuple[Any, Any]],
    start: date,
    end: date,
) -> dict[str, Any] | None:
    if len(curve) < 2:
        return None
    trimmed_flows = [
        (when, amount)
        for raw_date, raw_amount in flows or []
        if (when := _as_date(raw_date)) is not None
        and start < when <= end
        and (amount := _float(raw_amount)) != 0
    ]
    twr_points = perf.twr_series(curve, trimmed_flows)
    if len(twr_points) < 2:
        return None
    twr_total = twr_points[-1][1] - 1.0
    xirr_value = perf.xirr(perf.xirr_flows_from_valuation(curve, trimmed_flows))
    max_dd = perf.max_drawdown([value for _, value in twr_points])
    net_flows = sum(amount for _, amount in trimmed_flows)
    start_value = curve[0][1]
    end_value = curve[-1][1]
    return {
        "total_return": float(twr_total),
        "xirr": xirr_value,
        "max_drawdown": float(max_dd),
        "net_pnl_cad": float(end_value - start_value - net_flows),
        "start_value_cad": float(start_value),
        "end_value_cad": float(end_value),
        "data_points": len(curve),
        "days": max(0, (curve[-1][0] - curve[0][0]).days),
        "twr_points": twr_points,
    }


def _merge_dates(series_points: list[list[tuple[date, float]]]) -> list[date]:
    dates: set[date] = set()
    for points in series_points:
        for when, _value in points:
            dates.add(when)
    return sorted(dates)


def _forward_fill(
    points: list[tuple[date, float]],
    dates: list[date],
) -> list[float | None]:
    if not points:
        return [None for _ in dates]
    out: list[float | None] = []
    idx = 0
    current: float | None = None
    for when in dates:
        while idx < len(points) and points[idx][0] <= when:
            current = points[idx][1]
            idx += 1
        out.append(current)
    return out


def build_strategy_comparison(
    *,
    real_curve: Iterable[tuple[Any, Any]] = (),
    real_flows: Iterable[tuple[Any, Any]] = (),
    paper_accounts: Iterable[Mapping[str, Any]] = (),
    paper_snapshots: Iterable[Mapping[str, Any]] = (),
    benchmark_curve: Iterable[tuple[Any, Any]] = (),
    benchmark_symbol: str = DEFAULT_BENCHMARK,
    start: Any = None,
    end: Any = None,
) -> dict[str, Any]:
    """Compare real, paper strategies and a benchmark over a common window.

    The common window starts at the latest first snapshot across the included
    strategies and ends at the earliest last snapshot, so every row covers the
    exact same calendar period.  Returns plain dicts/lists safe for JSON and
    Streamlit rendering.
    """
    real_points = _clean_curve(real_curve)
    paper_curves, paper_flows, paper_names = _account_curves(
        paper_accounts, paper_snapshots
    )
    bench_points = _clean_curve(benchmark_curve)
    warnings: list[str] = []

    raw_series: dict[str, dict[str, Any]] = {}
    if len(real_points) >= 2:
        raw_series["REAL"] = {
            "key": "REAL",
            "label": "Real portfolio",
            "kind": "real",
            "account": None,
            "curve": real_points,
            "flows": list(real_flows or []),
        }
    elif real_points:
        warnings.append("Real portfolio has fewer than two daily snapshots.")
    else:
        warnings.append("No real portfolio snapshots found.")

    for name in paper_names:
        curve = paper_curves.get(name) or []
        if len(curve) < 2:
            warnings.append(
                f"{strategy_label(name)} has fewer than two daily snapshots; "
                "run `paper run` / `paper compare` on at least two days."
            )
            continue
        raw_series[name] = {
            "key": name,
            "label": strategy_label(name),
            "kind": "paper",
            "account": name,
            "curve": curve,
            "flows": paper_flows.get(name) or [],
        }

    if not raw_series:
        return {
            "available": False,
            "warnings": warnings,
            "start": None,
            "end": None,
            "days": 0,
            "benchmark_symbol": str(benchmark_symbol or DEFAULT_BENCHMARK).upper(),
            "benchmark": None,
            "strategies": [],
            "chart": {"dates": [], "series": []},
            "leader_key": None,
            "leader_label": None,
            "paper_accounts": paper_names,
        }

    firsts = [item["curve"][0][0] for item in raw_series.values()]
    lasts = [item["curve"][-1][0] for item in raw_series.values()]
    window_start = max(firsts)
    window_end = min(lasts)
    requested_start = _as_date(start)
    requested_end = _as_date(end)
    if requested_start is not None and requested_start > window_start:
        window_start = requested_start
    if requested_end is not None and requested_end < window_end:
        window_end = requested_end
    if window_end <= window_start:
        warnings.append(
            "Strategies do not share two or more common snapshot dates yet."
        )
        return _empty_result(
            warnings,
            window_start,
            window_end,
            benchmark_symbol,
            paper_names,
        )

    # Tighten the end date until every strategy actually has an observation
    # on the common end date, so cumulative returns cover one exact window.
    while True:
        new_end = window_end
        for item in raw_series.values():
            eligible_points = [
                when for when, _value in item["curve"] if when <= window_end
            ]
            if not eligible_points:
                warnings.append(
                    f"{item['label']} has no snapshot at or before the "
                    "common end date."
                )
                return _empty_result(
                    warnings,
                    window_start,
                    window_end,
                    benchmark_symbol,
                    paper_names,
                )
            new_end = min(new_end, eligible_points[-1])
        if new_end == window_end:
            break
        window_end = new_end
        if window_end <= window_start:
            warnings.append(
                "Strategies do not share two or more common snapshot dates yet."
            )
            return _empty_result(
                warnings,
                window_start,
                window_end,
                benchmark_symbol,
                paper_names,
            )

    benchmark_result: dict[str, Any] | None = None
    bench_trimmed = _trim_curve(bench_points, window_start, window_end)
    if len(bench_trimmed) >= 2:
        bench_metrics = _metrics_for_curve(
            bench_trimmed, [], window_start, window_end
        )
        if bench_metrics is not None:
            benchmark_result = {
                "key": "BENCHMARK",
                "label": str(benchmark_symbol or DEFAULT_BENCHMARK).upper(),
                "total_return": bench_metrics["total_return"],
                "max_drawdown": bench_metrics["max_drawdown"],
                "twr_points": bench_metrics["twr_points"],
                "data_points": bench_metrics["data_points"],
            }
    else:
        warnings.append(
            f"No benchmark price history for "
            f"{str(benchmark_symbol or DEFAULT_BENCHMARK).upper()} over the "
            "comparison window."
        )

    strategies: list[dict[str, Any]] = []
    for raw in raw_series.values():
        curve = _trim_curve(raw["curve"], window_start, window_end)
        metrics = _metrics_for_curve(
            curve, raw["flows"], window_start, window_end
        )
        if metrics is None:
            warnings.append(
                f"{raw['label']} has insufficient snapshots in the common window."
            )
            continue
        strategies.append(
            {
                "key": raw["key"],
                "label": raw["label"],
                "kind": raw["kind"],
                "account": raw["account"],
                "total_return": metrics["total_return"],
                "xirr": metrics["xirr"],
                "max_drawdown": metrics["max_drawdown"],
                "net_pnl_cad": metrics["net_pnl_cad"],
                "start_value_cad": metrics["start_value_cad"],
                "end_value_cad": metrics["end_value_cad"],
                "data_points": metrics["data_points"],
                "days": metrics["days"],
                "twr_points": metrics["twr_points"],
            }
        )

    if not strategies:
        return _empty_result(
            warnings,
            window_start,
            window_end,
            benchmark_symbol,
            paper_names,
        )

    return _finalize_result(
        strategies,
        benchmark_result,
        bench_points,
        window_start,
        window_end,
        benchmark_symbol,
        warnings,
        paper_names,
    )


def _empty_result(
    warnings: list[str],
    window_start: date,
    window_end: date,
    benchmark_symbol: str,
    paper_names: list[str],
) -> dict[str, Any]:
    return {
        "available": False,
        "warnings": warnings,
        "start": window_start.isoformat() if window_start else None,
        "end": window_end.isoformat() if window_end else None,
        "days": max(0, (window_end - window_start).days)
        if window_start and window_end
        else 0,
        "benchmark_symbol": str(benchmark_symbol or DEFAULT_BENCHMARK).upper(),
        "benchmark": None,
        "strategies": [],
        "chart": {"dates": [], "series": []},
        "leader_key": None,
        "leader_label": None,
        "paper_accounts": paper_names,
    }


def _finalize_result(
    strategies: list[dict[str, Any]],
    benchmark_result: dict[str, Any] | None,
    bench_points: list[tuple[date, float]],
    window_start: date,
    window_end: date,
    benchmark_symbol: str,
    warnings: list[str],
    paper_names: list[str],
) -> dict[str, Any]:
    bench_total = (
        benchmark_result.get("total_return") if benchmark_result else None
    )
    real_row = next((row for row in strategies if row["key"] == "REAL"), None)
    real_total = real_row.get("total_return") if real_row else None
    for row in strategies:
        row["excess_return"] = (
            row["total_return"] - bench_total if bench_total is not None else None
        )
        row["vs_real"] = (
            row["total_return"] - real_total
            if real_total is not None and row["key"] != "REAL"
            else (0.0 if row["key"] == "REAL" and real_total is not None else None)
        )

    chart_series: list[dict[str, Any]] = []
    all_points: list[list[tuple[date, float]]] = []
    for row in strategies:
        points = list(row["twr_points"])
        all_points.append(points)
        chart_series.append(
            {
                "key": row["key"],
                "label": row["label"],
            }
        )
    bench_trimmed: list[tuple[date, float]] = []
    if benchmark_result is not None:
        bench_trimmed = list(benchmark_result["twr_points"])
        all_points.append(bench_trimmed)
        chart_series.append(
            {
                "key": "BENCHMARK",
                "label": f"Benchmark ({benchmark_result['label']})",
            }
        )
    dates = _merge_dates(all_points)
    for row in strategies:
        row["chart_values"] = [
            (value - 1.0) * 100.0 if value is not None else None
            for value in _forward_fill(row["twr_points"], dates)
        ]
    if benchmark_result is not None:
        benchmark_result["chart_values"] = [
            (value - 1.0) * 100.0 if value is not None else None
            for value in _forward_fill(bench_trimmed, dates)
        ]
    for item in chart_series:
        if item["key"] == "BENCHMARK":
            item["values"] = (
                benchmark_result["chart_values"] if benchmark_result else []
            )
        else:
            match = next(
                row for row in strategies if row["key"] == item["key"]
            )
            item["values"] = match["chart_values"]

    eligible = [row for row in strategies if row["total_return"] is not None]
    leader = (
        max(eligible, key=lambda row: float(row["total_return"]))
        if eligible
        else None
    )

    public_strategies = []
    for row in strategies:
        public_strategies.append(
            {
                key: value
                for key, value in row.items()
                if key not in ("twr_points", "chart_values")
            }
        )
    public_benchmark = None
    if benchmark_result is not None:
        public_benchmark = {
            key: value
            for key, value in benchmark_result.items()
            if key != "twr_points"
        }
    return {
        "available": True,
        "warnings": warnings,
        "start": window_start.isoformat(),
        "end": window_end.isoformat(),
        "days": max(0, (window_end - window_start).days),
        "benchmark_symbol": str(benchmark_symbol or DEFAULT_BENCHMARK).upper(),
        "benchmark": public_benchmark,
        "strategies": public_strategies,
        "chart": {
            "dates": [when.isoformat() for when in dates],
            "series": chart_series,
        },
        "leader_key": leader["key"] if leader else None,
        "leader_label": leader["label"] if leader else None,
        "paper_accounts": paper_names,
    }


# ---------------------------------------------------------------------------
# Supabase / dashboard loader
# ---------------------------------------------------------------------------


def load_strategy_comparison(
    engine: Any,
    *,
    benchmark: str | None = None,
    start: Any = None,
    end: Any = None,
) -> dict[str, Any]:
    """Load shared real/paper state from Postgres and build the comparison.

    Every query is best-effort: a missing optional table (for example before
    ``sql/supabase_brief.sql`` has been re-applied for the paper tables) adds a
    warning instead of breaking the Performance tab.
    """
    import pandas as pd
    from sqlalchemy import text

    from src.instruments import infer_currency

    warnings: list[str] = []
    try:
        real_df = pd.read_sql(
            text(
                "SELECT run_date, net_worth_cad, fx_usd_cad "
                "FROM portfolio_snapshots ORDER BY run_date"
            ),
            engine,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not load real snapshots for comparison: %s", exc)
        real_df = pd.DataFrame()

    real_curve: list[tuple[Any, Any]] = []
    fx_points: list[tuple[date, float]] = []
    for row in real_df.itertuples():
        when = _as_date(row.run_date)
        if when is None:
            continue
        real_curve.append((when, _float(row.net_worth_cad)))
        fx = _float(getattr(row, "fx_usd_cad", 0.0))
        if fx > 0:
            fx_points.append((when, fx))

    def real_fx_at(when: date) -> float:
        if not fx_points:
            return 1.0
        rate = fx_points[0][1]
        for point_date, value in fx_points:
            if point_date <= when:
                rate = value
            else:
                break
        return rate or 1.0

    real_flows: list[tuple[date, float]] = []
    try:
        flows_df = pd.read_sql(
            text(
                "SELECT trade_date, account, type, cash_delta "
                "FROM ledger_transactions "
                "WHERE type IN ('deposit', 'withdrawal') "
                "ORDER BY trade_date, ledger_id"
            ),
            engine,
        )
        for row in flows_df.itertuples():
            when = _as_date(row.trade_date)
            if when is None:
                continue
            amount = _float(row.cash_delta)
            if str(row.account or "").strip().upper() == "USD":
                amount *= real_fx_at(when)
            if amount:
                real_flows.append((when, amount))
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not load real external flows: %s", exc)

    paper_accounts: list[dict[str, Any]] = []
    accounts_loaded = False
    try:
        accounts_df = pd.read_sql(
            text(
                "SELECT account, kind, currency, state "
                "FROM paper_accounts WHERE kind = 'paper' ORDER BY account"
            ),
            engine,
        )
        paper_accounts = [dict(row) for row in accounts_df.to_dict("records")]
        accounts_loaded = True
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not load shared paper accounts: %s", exc)
        warnings.append("paper_accounts table unavailable (run sql/supabase_brief.sql).")

    paper_snapshots: list[dict[str, Any]] = []
    try:
        snaps_df = pd.read_sql(
            text(
                "SELECT account, snapshot_date, net_worth_cents, fx_rate_e8 "
                "FROM paper_snapshots ORDER BY account, snapshot_date"
            ),
            engine,
        )
        paper_snapshots = [dict(row) for row in snaps_df.to_dict("records")]
        if accounts_loaded:
            active = {
                str(row.get("account") or "").strip().upper()
                for row in paper_accounts
            }
            paper_snapshots = [
                row
                for row in paper_snapshots
                if str(row.get("account") or "").strip().upper() in active
            ]
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not load shared paper snapshots: %s", exc)
        warnings.append("paper_snapshots table unavailable (run sql/supabase_brief.sql).")

    configured_bench = ""
    try:
        settings_df = pd.read_sql(
            text(
                "SELECT value FROM paper_settings WHERE key = 'paper_benchmark'"
            ),
            engine,
        )
        if not settings_df.empty:
            configured_bench = str(settings_df.iloc[0]["value"] or "").strip()
    except Exception:  # noqa: BLE001 - optional table
        configured_bench = ""

    bench_symbol = (
        str(benchmark or configured_bench or DEFAULT_BENCHMARK).strip().upper()
    )
    benchmark_curve: list[tuple[date, float]] = []
    try:
        fetch_tickers = [bench_symbol]
        if infer_currency(bench_symbol) == "USD":
            fetch_tickers.append("CAD=X")
        placeholders = ", ".join(f":t{i}" for i in range(len(fetch_tickers)))
        params = {f"t{i}": ticker for i, ticker in enumerate(fetch_tickers)}
        bars_df = pd.read_sql(
            text(
                "SELECT ticker, date, close FROM price_bars_daily "
                f"WHERE ticker IN ({placeholders}) ORDER BY ticker, date"
            ),
            engine,
            params=params,
        )
        series_by_ticker: dict[str, list[tuple[date, float]]] = {}
        for row in bars_df.itertuples():
            when = _as_date(row.date)
            close = _float(row.close)
            if when is None or close <= 0:
                continue
            series_by_ticker.setdefault(str(row.ticker).upper(), []).append(
                (when, close)
            )
        raw_bench = series_by_ticker.get(bench_symbol, [])
        if raw_bench:
            if infer_currency(bench_symbol) == "USD":
                fx_series = series_by_ticker.get("CAD=X") or fx_points
                raw_bench, _adjusted = perf.convert_prices_to_cad(
                    raw_bench, fx_series, "USD"
                )
            benchmark_curve = raw_bench
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not load benchmark prices for comparison: %s", exc)

    result = build_strategy_comparison(
        real_curve=real_curve,
        real_flows=real_flows,
        paper_accounts=paper_accounts,
        paper_snapshots=paper_snapshots,
        benchmark_curve=benchmark_curve,
        benchmark_symbol=bench_symbol,
        start=start,
        end=end,
    )
    if warnings:
        result["warnings"] = [*warnings, *(result.get("warnings") or [])]
    return result


def load_local_strategy_comparison(
    *,
    accounts: Iterable[str] | None = None,
    benchmark: str | None = None,
    start: Any = None,
    end: Any = None,
    price_loader: Any = None,
    fx_loader: Any = None,
) -> dict[str, Any]:
    """Build the same comparison from the local SQLite ledger.

    This is the CLI/CI counterpart to :func:`load_strategy_comparison` (which
    reads the shared Supabase tables for the dashboard).  Call
    ``paper_sync.pull_paper_state()`` first so CI sees snapshots pushed by the
    prediction workflow; this loader itself only reads local tables.
    """
    from src import market_calendar
    from src.database import (
        Account,
        PortfolioSnapshot,
        Setting,
        Transaction,
        init_db,
    )
    from src.instruments import infer_currency

    init_db()
    warnings: list[str] = []
    requested_start = _as_date(start)
    requested_end = _as_date(end)

    configured_bench = ""
    try:
        row = Setting.get_or_none(Setting.key == "paper_benchmark")
        if row is not None:
            configured_bench = str(row.value or "").strip()
    except Exception:  # noqa: BLE001 - optional override
        configured_bench = ""
    bench_symbol = (
        str(benchmark or configured_bench or DEFAULT_BENCHMARK).strip().upper()
    )

    account_query = Account.select().where(Account.kind == "paper")
    wanted = [
        str(name).strip().upper()
        for name in (accounts or [])
        if str(name).strip()
    ]
    if wanted:
        account_query = account_query.where(Account.name.in_(wanted))
    selected_accounts = list(account_query.order_by(Account.name))
    if wanted:
        found = {acc.name for acc in selected_accounts}
        for name in wanted:
            if name not in found:
                warnings.append(
                    f"Paper account {name} not found or not active; skipping."
                )

    paper_accounts: list[dict[str, Any]] = []
    paper_snapshots: list[dict[str, Any]] = []
    if selected_accounts:
        for acc in selected_accounts:
            txns = (
                Transaction.select()
                .where(
                    (Transaction.account == acc)
                    & (Transaction.type.in_(["deposit", "withdrawal"]))
                )
                .order_by(Transaction.trade_date, Transaction.id)
            )
            paper_accounts.append(
                {
                    "account": acc.name,
                    "kind": acc.kind,
                    "currency": acc.currency or "CAD",
                    "state": {
                        "transactions": [
                            {
                                "type": txn.type,
                                "trade_date": txn.trade_date,
                                "cash_delta_cents": int(txn.cash_delta_cents or 0),
                            }
                            for txn in txns
                        ]
                    },
                }
            )
        snap_rows = (
            PortfolioSnapshot.select()
            .where(
                PortfolioSnapshot.account.in_([acc.id for acc in selected_accounts])
            )
            .order_by(PortfolioSnapshot.snapshot_date, PortfolioSnapshot.id)
        )
        for snap in snap_rows:
            paper_snapshots.append(
                {
                    "account": snap.account.name,
                    "snapshot_date": snap.snapshot_date,
                    "net_worth_cents": int(snap.net_worth_cents or 0),
                    "fx_rate_e8": int(snap.fx_rate_e8 or 100_000_000),
                }
            )

    real_curve: list[tuple[Any, Any]] = []
    real_flows: list[tuple[Any, Any]] = []
    try:
        from src import performance_report as performance

        real_rows = performance.load_snapshot_curve(account_kind="real")
        real_curve = [
            (row["date"], row["net_worth"])
            for row in real_rows
            if row.get("net_worth") is not None
        ]
        flow_rows = performance.load_external_flows(account_kind="real")
        real_flows = [
            (row["date"], row["amount_cad"])
            for row in flow_rows
            if row.get("amount_cad")
        ]
    except Exception as exc:  # noqa: BLE001 - comparison degrades to warnings
        log.warning("Could not load local real portfolio history: %s", exc)
        warnings.append(f"Real portfolio history unavailable: {exc}")

    data_dates: list[date] = [
        _as_date(row.get("snapshot_date"))
        for row in paper_snapshots
    ]  # type: ignore[list-item]
    data_dates = [when for when in data_dates if when is not None]
    data_dates.extend(when for when, _value in real_curve if when is not None)
    if data_dates:
        range_start = min(data_dates)
        range_end = max(data_dates)
    else:
        today = market_calendar.market_today()
        range_start = requested_start or today
        range_end = requested_end or range_start
    if requested_start is not None and requested_start < range_start:
        range_start = requested_start
    if requested_end is not None and requested_end > range_end:
        range_end = requested_end

    benchmark_curve: list[tuple[date, float]] = []
    try:
        from src import performance_report as performance

        load_prices = price_loader or performance.default_price_loader
        raw_bench = list(load_prices(bench_symbol, range_start, range_end) or [])
        if raw_bench and infer_currency(bench_symbol) == "USD":
            load_fx = fx_loader or performance.default_fx_loader
            fx_points = list(load_fx(range_start, range_end) or [])
            raw_bench, _adjusted = perf.convert_prices_to_cad(
                raw_bench, fx_points, "USD"
            )
        benchmark_curve = raw_bench
    except Exception as exc:  # noqa: BLE001 - benchmark is optional
        log.warning("Could not load local benchmark prices: %s", exc)
        warnings.append(f"Benchmark price history unavailable: {exc}")

    result = build_strategy_comparison(
        real_curve=real_curve,
        real_flows=real_flows,
        paper_accounts=paper_accounts,
        paper_snapshots=paper_snapshots,
        benchmark_curve=benchmark_curve,
        benchmark_symbol=bench_symbol,
        start=requested_start,
        end=requested_end,
    )
    if warnings:
        # Keep the "missing benchmark" warning from the builder in front of
        # loader-specific warnings, mirroring load_strategy_comparison.
        result["warnings"] = [*(result.get("warnings") or []), *warnings]
    return result
