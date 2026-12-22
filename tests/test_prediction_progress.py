"""Tests for the dashboard prediction-progress analytics."""

from datetime import date

import pytest

from src.prediction_progress import (
    cohort_progress,
    pending_queue,
    progress_breakdown,
    progress_summary,
)
from src.track_record import Outcome


def _outcome(
    *,
    ticker: str = "AAA",
    horizon: int = 7,
    run_date: date = date(2026, 1, 2),
    status: str = "complete",
    return_pct: float | None = 2.0,
    excess: float | None = 1.0,
    hit: bool | None = True,
    direction: int = 1,
    bars_elapsed: int = 7,
    entry_date: date | None = date(2026, 1, 5),
    entry_price: float | None = 100.0,
    probability_up: float | None = 0.8,
) -> Outcome:
    complete = status == "complete"
    return Outcome(
        run_date=run_date,
        ticker=ticker,
        horizon_days=horizon,
        entry_date=entry_date,
        exit_date=date(2026, 1, 14) if complete else None,
        entry_price=entry_price,
        exit_price=102.0 if complete else None,
        return_pct=return_pct if complete else None,
        benchmark_return_pct=1.0 if complete else None,
        excess_return_pct=excess if complete else None,
        max_adverse_excursion_pct=-0.5 if complete else None,
        hit=hit if complete else None,
        benchmark="SPY",
        status=status,
        bars_elapsed=bars_elapsed,
        predictor="quant_alg.tree_fixed_horizon",
        score=(probability_up - 0.5) * 200.0 if probability_up is not None else None,
        probability_up=probability_up,
        tier="research",
        model_id="fixed_horizon_aaa_7d__live",
        direction=direction,
    )


def test_progress_summary_separates_pending_from_matured_by_horizon():
    outcomes = [
        _outcome(horizon=1, hit=True, excess=1.0, return_pct=2.0),
        _outcome(horizon=7, hit=True, excess=1.0, return_pct=2.0),
        _outcome(horizon=7, hit=False, excess=-0.5, return_pct=0.5),
        _outcome(
            horizon=7,
            ticker="BBB",
            status="pending",
            bars_elapsed=3,
        ),
        _outcome(
            horizon=30,
            ticker="CCC",
            status="pending",
            bars_elapsed=0,
            entry_date=None,
            entry_price=None,
        ),
    ]

    summary = progress_summary(outcomes, horizons=[1, 7, 30])

    assert summary["overall"]["total"] == 5
    assert summary["overall"]["complete"] == 3
    assert summary["overall"]["pending"] == 2
    assert summary["overall"]["completion_pct"] == pytest.approx(60.0)
    assert summary["overall"]["awaiting_entry"] == 1
    assert summary["overall"]["hit_rate"] == pytest.approx(200 / 3)
    assert summary["overall"]["directional_coverage_pct"] == pytest.approx(100.0)
    assert summary["overall"]["mean_strategy_excess_pct"] == pytest.approx(0.5)

    by_h = {row["horizon"]: row for row in summary["horizons"]}
    assert by_h[1]["complete"] == 1 and by_h[1]["pending"] == 0
    assert by_h[7]["complete"] == 2 and by_h[7]["pending"] == 1
    assert by_h[7]["completion_pct"] == pytest.approx(200 / 3)
    assert by_h[7]["hit_rate"] == pytest.approx(50.0)
    assert by_h[7]["pending_avg_progress_pct"] == pytest.approx(3 / 7 * 100)
    assert by_h[7]["next_bars_remaining"] == 4
    assert by_h[30]["pending"] == 1
    assert by_h[30]["awaiting_entry"] == 1
    assert by_h[30]["hit_rate"] is None
    assert by_h[30]["completion_pct"] == pytest.approx(0.0)


def test_progress_summary_excludes_neutral_no_calls_from_hit_rate():
    outcomes = [
        _outcome(horizon=1, direction=1, hit=True),
        _outcome(horizon=1, ticker="BBB", direction=0, hit=None),
        _outcome(horizon=1, ticker="CCC", direction=-1, hit=False),
    ]

    summary = progress_summary(outcomes, horizons=[1])
    row = summary["horizons"][0]

    assert row["complete"] == 3
    assert row["directional_complete"] == 2
    assert row["hit_rate"] == pytest.approx(50.0)
    assert row["directional_coverage_pct"] == pytest.approx(200 / 3)


def test_empty_summary_still_lists_requested_horizons():
    summary = progress_summary([], horizons=[1, 7, 30])

    assert summary["overall"]["total"] == 0
    assert summary["overall"]["completion_pct"] is None
    assert [row["horizon"] for row in summary["horizons"]] == [1, 7, 30]
    assert all(row["total"] == 0 for row in summary["horizons"])
    assert all(row["completion_pct"] is None for row in summary["horizons"])


def test_cohort_progress_counts_by_run_date():
    outcomes = [
        _outcome(run_date=date(2026, 1, 2), status="complete"),
        _outcome(run_date=date(2026, 1, 2), ticker="BBB", status="pending"),
        _outcome(run_date=date(2026, 1, 3), ticker="CCC", status="pending"),
    ]

    cohorts = cohort_progress(outcomes)

    assert [row["run_date"] for row in cohorts] == ["2026-01-02", "2026-01-03"]
    assert cohorts[0] == {
        "run_date": "2026-01-02",
        "total": 2,
        "complete": 1,
        "pending": 1,
        "completion_pct": pytest.approx(50.0),
    }
    assert cohorts[1]["pending"] == 1


def test_pending_queue_reports_progress_remaining_and_awaiting_entry():
    outcomes = [
        _outcome(horizon=7, status="pending", bars_elapsed=3),
        _outcome(
            horizon=30,
            ticker="BBB",
            status="pending",
            bars_elapsed=0,
            entry_date=None,
            entry_price=None,
        ),
        _outcome(horizon=1, status="complete"),
    ]

    queue = pending_queue(outcomes)

    assert len(queue) == 2
    by_ticker = {row["ticker"]: row for row in queue}
    assert by_ticker["AAA"]["progress"] == "3/7"
    assert by_ticker["AAA"]["bars_remaining"] == 4
    assert by_ticker["AAA"]["progress_pct"] == pytest.approx(3 / 7 * 100)
    assert by_ticker["AAA"]["awaiting_entry"] is False
    assert by_ticker["BBB"]["awaiting_entry"] is True
    assert by_ticker["BBB"]["bars_remaining"] == 30


def test_progress_breakdown_groups_predictor_and_tier_with_pending_counts():
    outcomes = [
        _outcome(horizon=7, hit=True, excess=2.0, return_pct=3.0, probability_up=0.8),
        _outcome(
            horizon=7,
            ticker="BBB",
            hit=False,
            excess=-1.0,
            return_pct=-1.0,
            probability_up=0.2,
        ),
        _outcome(
            horizon=7,
            ticker="CCC",
            status="pending",
            bars_elapsed=4,
            probability_up=0.6,
        ),
    ]

    by_predictor = progress_breakdown(outcomes, dimension="predictor")
    row = by_predictor[0]
    assert row["group"] == "quant_alg.tree_fixed_horizon"
    assert row["total"] == 3
    assert row["complete"] == 2
    assert row["pending"] == 1
    assert row["hit_rate"] == pytest.approx(50.0)
    assert row["directional_coverage_pct"] == pytest.approx(100.0)
    assert row["mean_strategy_excess_pct"] == pytest.approx(0.5)
    assert row["mean_excess_pct"] == pytest.approx(0.5)
    assert row["brier"] == pytest.approx(
        ((0.8 - 1.0) ** 2 + (0.2 - 0.0) ** 2) / 2
    )
    assert row["probability_observations"] == 2
    assert row["pending_avg_progress_pct"] == pytest.approx(4 / 7 * 100)
    assert row["next_bars_remaining"] == 3
    assert row["enough_directional_samples"] is False

    by_tier = progress_breakdown(outcomes, dimension="tier")
    assert [r["group"] for r in by_tier] == ["research"]
    assert by_tier[0]["total"] == 3 and by_tier[0]["pending"] == 1


def test_progress_breakdown_never_reports_a_fake_hit_rate_for_pending_only():
    outcomes = [
        _outcome(horizon=30, status="pending", bars_elapsed=5),
    ]

    [row] = progress_breakdown(outcomes, dimension="predictor")

    assert row["total"] == 1
    assert row["complete"] == 0
    assert row["hit_rate"] is None
    assert row["directional_coverage_pct"] is None
    assert row["mean_excess_pct"] is None
    assert row["brier"] is None
    assert row["sample_warning"] is True


def test_progress_breakdown_supports_horizon_and_rejects_unknown_dimension():
    outcomes = [_outcome(horizon=1), _outcome(horizon=7, ticker="BBB")]

    rows = progress_breakdown(outcomes, dimension="horizon")

    assert [(r["group"], r["horizon"], r["label"]) for r in rows] == [
        ("1d", 1, "1d"),
        ("7d", 7, "7d"),
    ]
    with pytest.raises(ValueError, match="dimension"):
        progress_breakdown(outcomes, dimension="nope")
