"""Timezone-safe category date axes for dashboard Plotly charts.

Plotly's date axis parses ISO strings into browser-local timestamps and
interpolates tick labels between observations.  A snapshot stored as
``2026-12-29`` can therefore render as ``Dec 28`` in a negative UTC offset,
and a purged snapshot can still show up as an intermediate axis tick (for
example ``Dec 28`` in the gap between ``Dec 24`` and ``Dec 29``).

These helpers treat snapshot dates as opaque category labels: only dates that
actually exist in the query result are plotted, hovered, and ticked.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Iterable


def iso_date(value: Any) -> str:
    """Return an ISO ``YYYY-MM-DD`` string without timezone conversion."""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value or "").strip()
    if not text:
        raise ValueError("date value is empty")
    try:
        return date.fromisoformat(text[:10]).isoformat()
    except ValueError as exc:
        raise ValueError(f"invalid date value: {value!r}") from exc


def to_iso_dates(values: Iterable[Any]) -> list[str]:
    """Convert a sequence of dates to ISO strings, preserving order/length."""
    return [iso_date(value) for value in values]


def ordered_unique_dates(values: Iterable[Any]) -> list[str]:
    """Return unique ISO dates in first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = iso_date(value)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _tick_labels(dates: list[str], max_ticks: int) -> tuple[list[str], list[str]]:
    if not dates:
        return [], []
    limit = max(1, min(int(max_ticks), len(dates)))
    if limit == 1:
        indices = [0]
    elif len(dates) <= limit:
        indices = list(range(len(dates)))
    else:
        # Evenly spaced indices that always include the first and last dates.
        indices = [
            round(i * (len(dates) - 1) / (limit - 1)) for i in range(limit)
        ]
        indices = list(dict.fromkeys(indices))
    parsed = [date.fromisoformat(item) for item in dates]
    years = {item.year for item in parsed}
    if len(years) == 1:
        labels = [f"{item.strftime('%b')} {item.day}" for item in parsed]
    else:
        labels = [
            f"{item.strftime('%b')} {item.day}, {item.year}" for item in parsed
        ]
    return (
        [dates[i] for i in indices],
        [labels[i] for i in indices],
    )


def date_category_axis(
    values: Iterable[Any],
    *,
    max_ticks: int = 8,
    title: str | None = None,
) -> dict[str, Any]:
    """Build Plotly ``update_xaxes`` kwargs for snapshot dates as categories.

    ``categoryarray`` contains every actual date in the supplied sequence, so
    dates with missing or purged snapshots do not exist on the axis at all.
    ``tickvals`` selects an evenly spaced subset of those real dates for clean
    labels while still showing the first and last snapshot.
    """
    dates = ordered_unique_dates(values)
    axis: dict[str, Any] = {
        "type": "category",
        "categoryorder": "array",
        "categoryarray": dates,
    }
    if title:
        axis["title"] = title
    if not dates:
        return axis
    tickvals, ticktext = _tick_labels(dates, max_ticks)
    axis.update(
        {
            "tickmode": "array",
            "tickvals": tickvals,
            "ticktext": ticktext,
        }
    )
    return axis
