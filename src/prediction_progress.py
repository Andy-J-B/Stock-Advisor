"""Dashboard-facing analytics for prediction progress.

The track record has two distinct states that must never be mixed:

- **matured / complete** rows have an entry bar, an exit bar and realized metrics;
- **pending / in-progress** rows have no exit bar yet and therefore no return.

This module turns ``track_record.Outcome`` rows into horizon-level progress
counts, matured hit-rate/coverage diagnostics, a pending queue, and cohort
counts over time. It deliberately reuses ``track_record.summarize`` and
``probability_metrics`` so the dashboard and CLI cannot disagree.
"""

from __future__ import annotations

import statistics
from typing import Any, Sequence

from src.track_record import (
    DEFAULT_HORIZONS,
    Outcome,
    probability_metrics,
    summarize,
)

# Directional rows needed before a hit rate is treated as more than anecdotal.
MIN_DIRECTIONAL_OBSERVATIONS = 30


def _stats_for(rows: Sequence[Outcome]) -> dict[str, Any]:
    if not rows:
        return {}
    grouped = summarize(rows, group_by="all")
    return grouped[0] if grouped else {}


def _aggregate_row(label: str, rows: Sequence[Outcome]) -> dict[str, Any]:
    """Aggregate total/complete/pending counts and matured metrics for a group."""
    rows = list(rows)
    complete = [o for o in rows if o.is_complete]
    pending = [o for o in rows if not o.is_complete]

    stats = _stats_for(complete)
    prob = probability_metrics(complete)
    pending_pcts: list[float] = []
    remaining: list[int] = []
    awaiting_entry = 0
    for outcome in pending:
        horizon = max(int(outcome.horizon_days), 1)
        elapsed = max(int(outcome.bars_elapsed or 0), 0)
        pending_pcts.append(min(elapsed / horizon, 1.0) * 100.0)
        remaining.append(max(horizon - elapsed, 0))
        if outcome.entry_date is None or outcome.entry_price is None:
            awaiting_entry += 1

    total = len(rows)
    directional = int(stats.get("directional_observations") or 0)
    return {
        "group": label,
        "total": total,
        "complete": len(complete),
        "pending": len(pending),
        "completion_pct": (len(complete) / total * 100.0) if total else None,
        "awaiting_entry": awaiting_entry,
        "pending_avg_progress_pct": (
            statistics.mean(pending_pcts) if pending_pcts else None
        ),
        "next_bars_remaining": min(remaining) if remaining else None,
        "directional_complete": directional,
        "hit_rate": stats.get("hit_rate") if stats else None,
        "directional_coverage_pct": (
            stats.get("directional_coverage_pct") if stats else None
        ),
        "mean_return_pct": stats.get("mean_return_pct") if stats else None,
        "median_return_pct": stats.get("median_return_pct") if stats else None,
        "mean_excess_pct": stats.get("mean_excess_pct") if stats else None,
        "median_excess_pct": stats.get("median_excess_pct") if stats else None,
        "mean_strategy_excess_pct": (
            stats.get("mean_strategy_excess_pct") if stats else None
        ),
        "mean_mae_pct": stats.get("mean_mae_pct") if stats else None,
        "ic": stats.get("ic") if stats else None,
        "daily_ic": stats.get("daily_ic") if stats else None,
        "decile_spread_pct": (
            stats.get("decile_spread_pct") if stats else None
        ),
        "brier": prob["brier"],
        "probability_observations": prob["observations"],
        "sample_warning": (
            bool(stats.get("sample_warning")) if stats else True
        ),
        "enough_directional_samples": directional >= MIN_DIRECTIONAL_OBSERVATIONS,
    }


def _horizon_row(outcomes: Sequence[Outcome], horizon: int) -> dict[str, Any]:
    h = int(horizon)
    row = _aggregate_row(
        f"{h}d", [o for o in outcomes if int(o.horizon_days) == h]
    )
    row["horizon"] = h
    row["label"] = f"{h}d"
    return row


def progress_breakdown(
    outcomes: Sequence[Outcome],
    dimension: str = "predictor",
) -> list[dict[str, Any]]:
    """Progress and matured diagnostics grouped by predictor/tier/horizon.

    Pending rows are counted in ``total`` and ``pending`` but never contribute
    to hit rate, coverage, excess or calibration metrics. A group with no
    matured rows keeps ``hit_rate=None`` rather than reporting a fake zero.
    """
    if dimension not in ("horizon", "predictor", "tier", "predictor_horizon"):
        raise ValueError(
            "dimension must be horizon, predictor, tier or predictor_horizon"
        )

    def key_of(outcome: Outcome) -> str:
        if dimension == "horizon":
            return f"{int(outcome.horizon_days)}d"
        if dimension == "predictor":
            return str(outcome.predictor)
        if dimension == "tier":
            return str(outcome.tier)
        return f"{outcome.predictor} {int(outcome.horizon_days)}d"

    groups: dict[str, list[Outcome]] = {}
    for outcome in outcomes:
        groups.setdefault(key_of(outcome), []).append(outcome)
    rows: list[dict[str, Any]] = []
    for key in sorted(groups):
        row = _aggregate_row(key, groups[key])
        if dimension == "horizon":
            row["horizon"] = int(groups[key][0].horizon_days)
            row["label"] = key
        rows.append(row)
    return rows


def progress_summary(
    outcomes: Sequence[Outcome],
    horizons: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Return overall and per-horizon prediction progress plus matured metrics."""
    rows = list(outcomes)
    wanted = [int(h) for h in (horizons if horizons is not None else DEFAULT_HORIZONS)]
    # Keep the requested order, but never drop an observed horizon silently.
    for observed in sorted({int(o.horizon_days) for o in rows}):
        if observed not in wanted:
            wanted.append(observed)

    overall = _aggregate_row("all", rows)
    return {
        "overall": overall,
        "horizons": [_horizon_row(rows, h) for h in wanted],
        "cohorts": cohort_progress(rows),
    }


def cohort_progress(outcomes: Sequence[Outcome]) -> list[dict[str, Any]]:
    """Counts by signal date, for a progress-over-time chart."""
    by_day: dict[str, dict[str, int]] = {}
    for outcome in outcomes:
        key = outcome.run_date.isoformat()
        bucket = by_day.setdefault(key, {"total": 0, "complete": 0, "pending": 0})
        bucket["total"] += 1
        if outcome.is_complete:
            bucket["complete"] += 1
        else:
            bucket["pending"] += 1
    rows: list[dict[str, Any]] = []
    for run_date in sorted(by_day):
        bucket = by_day[run_date]
        rows.append(
            {
                "run_date": run_date,
                "total": bucket["total"],
                "complete": bucket["complete"],
                "pending": bucket["pending"],
                "completion_pct": (
                    bucket["complete"] / bucket["total"] * 100.0
                    if bucket["total"]
                    else None
                ),
            }
        )
    return rows


def pending_queue(outcomes: Sequence[Outcome]) -> list[dict[str, Any]]:
    """Flatten pending rows into a display-ready in-progress queue."""
    rows: list[dict[str, Any]] = []
    for outcome in outcomes:
        if outcome.is_complete:
            continue
        horizon = max(int(outcome.horizon_days), 1)
        elapsed = max(int(outcome.bars_elapsed or 0), 0)
        rows.append(
            {
                "run_date": outcome.run_date.isoformat(),
                "ticker": outcome.ticker,
                "horizon_days": horizon,
                "horizon": f"{horizon}d",
                "predictor": outcome.predictor,
                "tier": outcome.tier,
                "direction": outcome.direction,
                "probability_up": outcome.probability_up,
                "entry_date": (
                    outcome.entry_date.isoformat() if outcome.entry_date else None
                ),
                "entry_price": outcome.entry_price,
                "bars_elapsed": elapsed,
                "bars_remaining": max(horizon - elapsed, 0),
                "progress_pct": min(elapsed / horizon, 1.0) * 100.0,
                "progress": f"{elapsed}/{horizon}",
                "awaiting_entry": (
                    outcome.entry_date is None or outcome.entry_price is None
                ),
                "model_id": outcome.model_id,
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            row["run_date"],
            row["ticker"],
            row["horizon_days"],
            row["predictor"],
        ),
        reverse=True,
    )
