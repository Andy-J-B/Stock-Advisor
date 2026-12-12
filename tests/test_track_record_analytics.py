"""Tests for the dashboard-facing track-record analytics helpers."""

from datetime import date

import pytest

from src.track_record import (
    calibration_bins,
    outcomes_from_records,
    probability_metrics,
    summarize,
)


def _record(**overrides):
    base = {
        "run_date": "2026-01-02",
        "ticker": "AAA",
        "action": None,
        "composite": 10.0,
        "horizon_days": 7,
        "entry_date": "2026-01-05",
        "exit_date": "2026-01-14",
        "entry_price": 100.0,
        "exit_price": 105.0,
        "return_pct": 5.0,
        "benchmark_return_pct": 1.0,
        "excess_return_pct": 4.0,
        "max_adverse_excursion_pct": -1.0,
        "hit": True,
        "benchmark": "SPY",
        "status": "complete",
        "bars_elapsed": 7,
        "predictor": "quant_alg.tree_fixed_horizon",
        "score": 60.0,
        "probability_up": 0.8,
        "tier": "research",
        "model_id": "fixed_horizon_aaa_7d__live",
        "snapshot_id": "phase-b-live-deadbeef",
        "direction": 1,
    }
    base.update(overrides)
    return base


def test_outcomes_from_records_maps_the_m005_shape():
    [outcome] = outcomes_from_records([_record()])

    assert outcome.run_date == date(2026, 1, 2)
    assert outcome.predictor == "quant_alg.tree_fixed_horizon"
    assert outcome.probability_up == pytest.approx(0.8)
    assert outcome.score == pytest.approx(60.0)
    assert outcome.hit is True
    assert outcome.direction == 1
    assert outcome.is_complete


def test_outcomes_from_records_tolerates_the_legacy_shape():
    legacy = {
        "run_date": "2026-01-02",
        "ticker": "BBB",
        "composite": -40.0,
        "horizon_days": 1,
        "return_pct": -1.0,
        "excess_return_pct": -0.5,
        "hit": None,
        "status": None,
    }
    [outcome] = outcomes_from_records([legacy])

    assert outcome.predictor == "composite"
    assert outcome.tier == "composite"
    assert outcome.probability_up is None
    assert outcome.status == "complete"
    assert outcome.hit is None
    assert outcome.benchmark == "SPY"


def test_outcomes_from_records_skips_rows_without_a_date_or_ticker():
    assert outcomes_from_records([{"ticker": "AAA"}, {"run_date": "2026-01-02"}]) == []


def test_probability_metrics_scores_a_confident_win_and_loss():
    outcomes = outcomes_from_records(
        [
            _record(probability_up=0.9, return_pct=2.0),
            _record(probability_up=0.9, return_pct=-2.0),
        ]
    )

    metrics = probability_metrics(outcomes)

    assert metrics["observations"] == 2
    assert metrics["brier"] == pytest.approx(((0.9 - 1) ** 2 + (0.9 - 0) ** 2) / 2)
    assert metrics["mean_probability"] == pytest.approx(0.9)
    assert metrics["observed_up_rate"] == pytest.approx(50.0)


def test_probability_metrics_is_empty_without_probabilities():
    metrics = probability_metrics(outcomes_from_records([_record(probability_up=None)]))
    assert metrics["observations"] == 0
    assert metrics["brier"] is None


def test_calibration_bins_compare_predicted_and_realised_rates():
    outcomes = outcomes_from_records(
        [
            _record(probability_up=0.05, return_pct=-1.0),
            _record(probability_up=0.15, return_pct=-2.0),
            _record(probability_up=0.85, return_pct=3.0),
            _record(probability_up=0.95, return_pct=4.0),
            _record(probability_up=0.95, return_pct=-1.0),
        ]
    )

    bins = calibration_bins(outcomes, n_bins=5)

    assert [b["bucket"] for b in bins] == ["0%-20%", "80%-100%"]
    low, high = bins
    assert low["n"] == 2
    assert low["observed_up_rate"] == pytest.approx(0.0)
    assert high["n"] == 3
    assert high["observed_up_rate"] == pytest.approx(200 / 3)
    assert high["mean_predicted"] == pytest.approx((0.85 + 0.95 + 0.95) / 3)


def test_calibration_bins_rejects_a_bad_bin_count():
    with pytest.raises(ValueError, match="n_bins"):
        calibration_bins([], n_bins=0)


def test_summarize_can_group_the_imported_predictor_dimension():
    outcomes = outcomes_from_records(
        [
            _record(predictor="quant_alg.tree_fixed_horizon", return_pct=2.0,
                    excess_return_pct=1.0, hit=True),
            _record(predictor="quant_alg.tree_fixed_horizon", return_pct=-1.0,
                    excess_return_pct=-2.0, hit=False),
            _record(predictor="composite", return_pct=1.0,
                    excess_return_pct=0.5, hit=True),
        ]
    )

    rows = {row["group"]: row for row in summarize(outcomes, group_by="predictor_horizon")}

    model = rows["quant_alg.tree_fixed_horizon 7d"]
    assert model["observations"] == 2
    assert model["hit_rate"] == pytest.approx(50.0)
    assert model["mean_excess_pct"] == pytest.approx(-0.5)
    assert model["directional_coverage_pct"] == pytest.approx(100.0)
