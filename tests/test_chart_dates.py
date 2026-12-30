"""Tests for timezone-safe dashboard chart date axes."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from src.chart_dates import (
    date_category_axis,
    iso_date,
    ordered_unique_dates,
    to_iso_dates,
)


def test_iso_date_handles_date_datetime_timestamp_and_string():
    assert iso_date(date(2026, 12, 29)) == "2026-12-29"
    assert iso_date(datetime(2026, 12, 29, 23, 59)) == "2026-12-29"
    assert iso_date(pd.Timestamp("2026-12-29")) == "2026-12-29"
    assert iso_date("2026-12-29T00:00:00") == "2026-12-29"
    assert iso_date("2026-12-29") == "2026-12-29"


def test_iso_date_rejects_invalid_values():
    with pytest.raises(ValueError):
        iso_date("")
    with pytest.raises(ValueError):
        iso_date("not-a-date")


def test_to_iso_dates_preserves_order_and_length():
    values = [date(2026, 12, 24), pd.Timestamp("2026-12-29"), "2026-12-29"]
    assert to_iso_dates(values) == ["2026-12-24", "2026-12-29", "2026-12-29"]
    assert ordered_unique_dates(values) == ["2026-12-24", "2026-12-29"]


def test_date_category_axis_omits_missing_dates():
    axis = date_category_axis(
        [date(2026, 12, 24), date(2026, 12, 29)], max_ticks=8
    )
    assert axis["type"] == "category"
    assert axis["categoryarray"] == ["2026-12-24", "2026-12-29"]
    assert axis["tickvals"] == ["2026-12-24", "2026-12-29"]
    assert axis["ticktext"] == ["Dec 24", "Dec 29"]
    assert "2026-12-28" not in axis["categoryarray"]
    assert "2026-12-28" not in axis["tickvals"]


def test_date_category_axis_labels_only_actual_dates_and_includes_last():
    dates = pd.date_range("2026-09-23", "2026-12-29", freq="D")
    # Only real snapshot dates, with a gap over Dec 24 -> Dec 29.
    real_dates = [
        item.date()
        for item in dates
        if item.date() != date(2026, 12, 28) and item.date() != date(2026, 12, 25)
    ]
    axis = date_category_axis(real_dates, max_ticks=6, title="Snapshot date")
    assert axis["title"] == "Snapshot date"
    assert len(axis["tickvals"]) <= 6
    assert axis["tickvals"][0] == "2026-09-23"
    assert axis["tickvals"][-1] == "2026-12-29"
    assert set(axis["tickvals"]).issubset(set(axis["categoryarray"]))
    assert "2026-12-28" not in axis["categoryarray"]
    assert "2026-12-28" not in axis["tickvals"]


def test_date_category_axis_handles_empty_and_cross_year():
    empty = date_category_axis([])
    assert empty == {
        "type": "category",
        "categoryorder": "array",
        "categoryarray": [],
    }
    cross_year = date_category_axis(
        [date(2025, 12, 31), date(2026, 1, 2)], max_ticks=8
    )
    assert cross_year["ticktext"] == ["Dec 31, 2025", "Jan 2, 2026"]
