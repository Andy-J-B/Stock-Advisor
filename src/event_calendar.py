"""Earnings, dividend, split and macro event calendar (P1.4).

The calendar combines two best-effort sources:

* per-ticker corporate events (earnings, ex-dividend, dividend pay date,
  splits) from :func:`src.data_client.get_corporate_events`, which uses
  Yahoo Finance through ``yfinance`` and caches results for 6 hours; and
* a curated US macro release schedule (FOMC decisions, CPI, advance GDP and
  the Employment Situation / jobs report), sourced from the Federal Reserve,
  BLS and BEA published 2027 calendars.

Because the macro schedule is date-bounded, requests beyond
``macro_coverage_end`` emit a warning rather than silently implying there are
no later events.  Corporate event dates are supplied by Yahoo Finance and are
often estimates — confirm before trading.

All calculations are pure so CLI, brief, newsletter and tests share the exact
same countdown phrasing ("earnings in 2 days", "ex-dividend tomorrow",
"FOMC in 3 days").
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable, Iterable, Mapping

KIND_EARNINGS = "earnings"
KIND_EX_DIVIDEND = "ex_dividend"
KIND_DIVIDEND_PAY = "dividend_pay"
KIND_SPLIT = "split"
KIND_MACRO = "macro"

EVENT_LABELS = {
    KIND_EARNINGS: "Earnings",
    KIND_EX_DIVIDEND: "Ex-dividend",
    KIND_DIVIDEND_PAY: "Dividend pay",
    KIND_SPLIT: "Split",
    KIND_MACRO: "Macro",
}

# ---------------------------------------------------------------------------
# Curated macro schedule (US, Eastern Time dates)
# ---------------------------------------------------------------------------

_FOMC_DECISION_DATES = (
    # 2026 FOMC decisions (past relative to the current default as-of date,
    # kept for completeness when running the calendar for historical windows).
    date(2026, 1, 28),
    date(2026, 3, 18),
    date(2026, 4, 29),
    date(2026, 6, 17),
    date(2026, 7, 29),
    date(2026, 9, 16),
    date(2026, 10, 28),
    date(2026, 12, 9),
    # 2027 decisions (Federal Reserve revised tentative schedule, Nov 2026).
    date(2027, 1, 27),
    date(2027, 3, 17),
    date(2027, 4, 28),
    date(2027, 6, 9),
    date(2027, 7, 28),
    date(2027, 9, 15),
    date(2027, 11, 17),
    # Next scheduled decision after the 2027 calendar.
    date(2028, 1, 26),
)

_CPI_RELEASE_DATES = (
    # December 2026 reference month onward (BLS CPI release schedule).
    date(2027, 1, 13),
    date(2027, 2, 11),
    date(2027, 3, 10),
    date(2027, 4, 13),
    date(2027, 5, 12),
    date(2027, 6, 10),
    date(2027, 7, 14),
    date(2027, 8, 11),
    date(2027, 9, 14),
    date(2027, 10, 14),
    date(2027, 11, 10),
    date(2027, 12, 10),
)

_JOBS_REPORT_DATES = (
    # BLS Employment Situation releases for 2027 reference months.
    date(2027, 1, 8),
    date(2027, 2, 5),
    date(2027, 3, 5),
    date(2027, 4, 2),
    date(2027, 5, 7),
    date(2027, 6, 4),
    date(2027, 7, 2),
    date(2027, 8, 6),
    date(2027, 9, 3),
    date(2027, 10, 8),
    date(2027, 11, 5),
    date(2027, 12, 3),
)

_GDP_ADVANCE_DATES = (
    # BEA advance GDP estimates for 2027 releases.
    date(2027, 1, 28),
    date(2027, 4, 29),
    date(2027, 7, 29),
    date(2027, 10, 28),
)


def _build_macro_schedule() -> tuple[CalendarEvent, ...]:
    events: list[CalendarEvent] = []
    for day in _FOMC_DECISION_DATES:
        events.append(
            CalendarEvent(
                date=day,
                kind=KIND_MACRO,
                title="FOMC",
                detail="FOMC rate decision (second meeting day)",
                source="Federal Reserve",
            )
        )
    for day in _CPI_RELEASE_DATES:
        events.append(
            CalendarEvent(
                date=day,
                kind=KIND_MACRO,
                title="CPI",
                detail="Consumer Price Index release",
                source="BLS",
            )
        )
    for day in _JOBS_REPORT_DATES:
        events.append(
            CalendarEvent(
                date=day,
                kind=KIND_MACRO,
                title="Jobs report",
                detail="Employment Situation release",
                source="BLS",
            )
        )
    for day in _GDP_ADVANCE_DATES:
        events.append(
            CalendarEvent(
                date=day,
                kind=KIND_MACRO,
                title="GDP",
                detail="GDP advance estimate",
                source="BEA",
            )
        )
    events.sort(key=lambda e: (e.date, e.title))
    return tuple(events)


# ---------------------------------------------------------------------------
# Event model and pure helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalendarEvent:
    """One dated calendar item (corporate or macro)."""

    date: date
    kind: str
    title: str
    ticker: str | None = None
    detail: str = ""
    source: str = ""
    split_factor: float | None = None

    @property
    def label(self) -> str:
        return EVENT_LABELS.get(self.kind, self.kind.replace("_", " ").title())

    def days_away(self, today: date | None = None) -> int:
        today = today or date.today()
        return (self.date - today).days

    def flag_text(self, today: date | None = None) -> str:
        """Human countdown phrase, e.g. ``earnings in 2 days``."""
        return countdown_phrase(self.kind, self.days_away(today), self.title)

    def to_dict(self, today: date | None = None) -> dict[str, Any]:
        today = today or date.today()
        days = self.days_away(today)
        return {
            "date": self.date.isoformat(),
            "days_away": days,
            "kind": self.kind,
            "label": self.label,
            "title": self.title,
            "ticker": self.ticker,
            "detail": self.detail,
            "source": self.source,
            "split_factor": self.split_factor,
            "flag": countdown_phrase(self.kind, days, self.title),
        }


def countdown_phrase(kind: str, days: int, title: str = "") -> str:
    """Return the canonical countdown phrase for an event."""
    if kind == KIND_MACRO:
        subject = title or "Macro event"
    elif kind == KIND_EARNINGS:
        subject = "earnings"
    elif kind == KIND_EX_DIVIDEND:
        subject = "ex-dividend"
    elif kind == KIND_DIVIDEND_PAY:
        subject = "dividend pay date"
    elif kind == KIND_SPLIT:
        subject = "split"
    else:
        subject = kind.replace("_", " ") or "event"
    if days == 0:
        return f"{subject} today"
    if days == 1:
        return f"{subject} tomorrow"
    return f"{subject} in {days} days"


MACRO_EVENTS = _build_macro_schedule()
MACRO_COVERAGE_END = max(e.date for e in MACRO_EVENTS)


def macro_events(
    start: date, end: date, schedule: Iterable[CalendarEvent] | None = None
) -> list[CalendarEvent]:
    """Return macro events in the inclusive ``[start, end]`` window."""
    events = MACRO_EVENTS if schedule is None else schedule
    return sorted(
        (e for e in events if start <= e.date <= end),
        key=lambda e: (e.date, e.title),
    )


def _coerce_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, date) and not hasattr(value, "hour"):
        return value
    import datetime as _datetime

    if isinstance(value, _datetime.datetime):
        return value.date()
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _event_from_corporate(
    ticker: str, data: Mapping[str, Any], today: date
) -> list[CalendarEvent]:
    events: list[CalendarEvent] = []
    source = str(data.get("source") or "yfinance")

    def _add(kind: str, key: str, title: str, detail: str, factor=None) -> None:
        day = _coerce_date(data.get(key))
        if day is None or day < today:
            return
        events.append(
            CalendarEvent(
                date=day,
                kind=kind,
                title=title,
                ticker=ticker,
                detail=detail,
                source=source,
                split_factor=factor,
            )
        )

    _add(
        KIND_EARNINGS,
        "earnings_date",
        "Earnings",
        "Scheduled earnings release (estimated by Yahoo Finance)",
    )
    _add(
        KIND_EX_DIVIDEND,
        "ex_dividend_date",
        "Ex-dividend",
        "Ex-dividend date",
    )
    _add(
        KIND_DIVIDEND_PAY,
        "dividend_pay_date",
        "Dividend pay",
        "Dividend pay date",
    )
    factor = data.get("split_factor")
    try:
        factor = float(factor) if factor is not None and float(factor) > 0 else None
    except (TypeError, ValueError):
        factor = None
    split_detail = (
        f"Stock split ({factor:g}:1)" if factor is not None else "Stock split"
    )
    _add(KIND_SPLIT, "split_date", "Split", split_detail, factor=factor)
    return events


def build_calendar(
    tickers: Iterable[str] | None,
    *,
    days: int = 14,
    today: date | None = None,
    include_macro: bool = True,
    corporate_loader: Callable[[str], Mapping[str, Any] | None] | None = None,
    macro_schedule: Iterable[CalendarEvent] | None = None,
) -> dict[str, Any]:
    """Build a calendar report for ``tickers`` over the next ``days`` days.

    Every ticker lookup is isolated: a network/parser failure appends a
    warning and the rest of the calendar still renders.  Dates are inclusive
    of both ``today`` and ``today + days``.
    """
    today = today or date.today()
    try:
        days_int = int(days)
    except (TypeError, ValueError):
        raise ValueError("days must be an integer.") from None
    if days_int < 0:
        raise ValueError("days must be zero or positive.")

    end = today + timedelta(days=days_int)
    if corporate_loader is None:
        from src import data_client

        corporate_loader = data_client.get_corporate_events

    seen: set[str] = set()
    clean_tickers: list[str] = []
    for raw in tickers or []:
        symbol = str(raw or "").strip().upper()
        if symbol and symbol not in seen:
            seen.add(symbol)
            clean_tickers.append(symbol)

    events: list[CalendarEvent] = []
    warnings: list[str] = []
    for symbol in clean_tickers:
        try:
            data = corporate_loader(symbol) or {}
        except Exception as exc:  # noqa: BLE001 - one bad provider call is isolated
            warnings.append(f"Corporate events unavailable for {symbol}: {exc}")
            continue
        for event in _event_from_corporate(symbol, data, today):
            if today <= event.date <= end:
                events.append(event)

    if include_macro:
        schedule = tuple(MACRO_EVENTS if macro_schedule is None else macro_schedule)
        events.extend(macro_events(today, end, schedule))
        coverage_end = max((e.date for e in schedule), default=MACRO_COVERAGE_END)
        if end > coverage_end:
            warnings.append(
                f"Macro schedule coverage ends {coverage_end.isoformat()}; "
                "later releases are not listed."
            )

    events.sort(
        key=lambda e: (
            e.date,
            e.kind != KIND_MACRO,
            e.ticker or "",
            e.kind,
            e.title,
        )
    )
    payload_events = [e.to_dict(today) for e in events]
    counts: dict[str, int] = {}
    for event in payload_events:
        counts[event["kind"]] = counts.get(event["kind"], 0) + 1
    return {
        "as_of": today.isoformat(),
        "start": today.isoformat(),
        "end": end.isoformat(),
        "days": days_int,
        "events": payload_events,
        "warnings": warnings,
        "counts": counts,
        "macro_coverage_end": MACRO_COVERAGE_END.isoformat(),
    }


def default_tickers() -> list[str]:
    """Return holdings ∪ watchlist from the local ledger (best-effort)."""
    tickers: set[str] = set()
    try:
        from src import portfolio

        for acc_data in portfolio.load().get("accounts", {}).values():
            tickers.update(acc_data.get("holdings", {}).keys())
    except Exception:
        pass
    try:
        from src.database import get_watchlist, init_db

        init_db()
        tickers.update(get_watchlist() or [])
    except Exception:
        pass
    return sorted({str(t).strip().upper() for t in tickers if str(t).strip()})


def flag_lines(events: Iterable[Mapping[str, Any]]) -> list[str]:
    """Return one concise line per event for brief/webhook/newsletter output."""
    lines: list[str] = []
    for event in events or []:
        flag = str(event.get("flag") or "").strip()
        day = str(event.get("date") or "").strip()
        if not flag:
            continue
        prefix = f"{event.get('ticker')}: " if event.get("ticker") else ""
        suffix = f" ({day})" if day else ""
        lines.append(f"{prefix}{flag}{suffix}")
    return lines


def brief_flags(
    events: Iterable[Mapping[str, Any]], limit: int | None = None
) -> list[str]:
    """Compact flag lines used by `brief` and the email newsletter."""
    lines = flag_lines(events)
    if limit is not None:
        return lines[: max(0, int(limit))]
    return lines
