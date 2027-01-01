"""Trading-day guard for scheduled nightly jobs.

The portfolio holds both US and Canadian securities, so the nightly brief is
only meaningful when both the NYSE (``XNYS``) and TSX (``XTSE``) are open.  A
brief on a holiday re-scores the previous session's stale prices and writes a
duplicate snapshot, predictions and pending outcomes under a date that has no
market bar.

``exchange_calendars`` supplies the exchange holiday rules (including Good
Friday, Juneteenth, Victoria Day, Boxing Day and weekend observance).  Dates
default to the NYSE/TSX Eastern clock (:func:`market_today`), not the runner's
UTC date, so CI runs after 00:00 UTC still evaluate the current trading day
and write data under the correct ``run_date``.  The module is also runnable
for CI guards:

    python -m src.market_calendar --github-output
    python -m src.market_calendar --date 2026-12-25 --github-output --force
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

EXCHANGE_US = "XNYS"
EXCHANGE_CA = "XTSE"
EXCHANGES = {"US": EXCHANGE_US, "Canada": EXCHANGE_CA}

# NYSE and TSX both trade on the Eastern clock.  GitHub Actions runners use
# UTC, so ``date.today()`` there rolls over to tomorrow at 19:00/20:00 Eastern
# while the market is still on today's session.  All default "today" values
# for nightly jobs and persistence must use the market clock instead.
MARKET_TIMEZONE_NAME = "America/New_York"
MARKET_TIMEZONE = ZoneInfo(MARKET_TIMEZONE_NAME)


def market_today(now: datetime | None = None) -> date:
    """Return the calendar date on the NYSE/TSX market clock (US Eastern).

    ``now`` defaults to the current UTC instant; naive datetimes are treated
    as UTC.  Passing an aware datetime is useful for tests and callers that
    need a deterministic market date.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(MARKET_TIMEZONE).date()


class MarketCalendarError(RuntimeError):
    """Raised when the exchange calendar cannot be loaded."""


@dataclass(frozen=True)
class MarketDayStatus:
    day: date
    us_open: bool
    ca_open: bool

    @property
    def trading_day(self) -> bool:
        """True only when both markets are open (a usable run date)."""
        return self.us_open and self.ca_open

    @property
    def reason(self) -> str:
        if self.day.weekday() >= 5:
            return "weekend"
        if self.us_open and self.ca_open:
            return "NYSE and TSX open"
        if not self.us_open and not self.ca_open:
            return "NYSE and TSX closed"
        if not self.us_open:
            return "NYSE closed"
        return "TSX closed"


@lru_cache(maxsize=32)
def _calendar(name: str, year: int):
    """Load one exchange calendar covering *year* plus a margin."""
    try:
        import pandas as pd
        import exchange_calendars as xcals
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        raise MarketCalendarError(
            "exchange-calendars is required for the trading-day guard; "
            "install requirements.txt"
        ) from exc
    try:
        return (
            xcals.get_calendar(
                name,
                start=f"{year - 1}-01-01",
                end=f"{year + 1}-12-31",
            ),
            pd,
        )
    except Exception as exc:  # noqa: BLE001
        raise MarketCalendarError(
            f"Could not load {name} calendar for {year}: {exc}"
        ) from exc


def _is_session(exchange: str, day: date) -> bool:
    cal, pd = _calendar(exchange, day.year)
    try:
        return bool(cal.is_session(pd.Timestamp(day)))
    except Exception as exc:  # noqa: BLE001
        raise MarketCalendarError(
            f"Could not check {exchange} session for {day.isoformat()}: {exc}"
        ) from exc


def market_day_status(day: date | None = None) -> MarketDayStatus:
    """Return whether NYSE and TSX are open on *day* (default: market today)."""
    day = day or market_today()
    if day.weekday() >= 5:
        return MarketDayStatus(day=day, us_open=False, ca_open=False)
    return MarketDayStatus(
        day=day,
        us_open=_is_session(EXCHANGE_US, day),
        ca_open=_is_session(EXCHANGE_CA, day),
    )


def is_trading_day(day: date | None = None) -> bool:
    """True when both NYSE and TSX trade on *day*."""
    return market_day_status(day).trading_day


def _write_github_output(pairs: dict[str, str], path: str | None = None) -> None:
    target = path or os.getenv("GITHUB_OUTPUT", "")
    if not target:
        return
    with open(target, "a", encoding="utf-8") as fh:
        for key, value in pairs.items():
            fh.write(f"{key}={value}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date",
        help=(
            "ISO date to check (default: today on the NYSE/TSX clock, "
            f"{MARKET_TIMEZONE_NAME})."
        ),
    )
    parser.add_argument(
        "--github-output",
        action="store_true",
        help="Write should_run=true|false to $GITHUB_OUTPUT.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Report should_run=true even when a market is closed.",
    )
    args = parser.parse_args(argv)

    try:
        day = date.fromisoformat(args.date) if args.date else market_today()
    except ValueError:
        print(f"Invalid --date {args.date!r}; use YYYY-MM-DD.", file=sys.stderr)
        return 2

    try:
        status = market_day_status(day)
    except MarketCalendarError as exc:
        print(f"Trading-day guard error: {exc}", file=sys.stderr)
        return 2

    force = args.force or os.getenv("FORCE_RUN", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    should_run = status.trading_day or force
    if status.trading_day:
        print(f"{day.isoformat()}: open — {status.reason}.")
    elif force:
        print(f"{day.isoformat()}: closed ({status.reason}) — FORCED run.")
    else:
        print(f"{day.isoformat()}: closed — {status.reason}; skipping nightly run.")

    if args.github_output:
        _write_github_output(
            {
                "should_run": "true" if should_run else "false",
                "reason": status.reason,
                "is_trading_day": "true" if status.trading_day else "false",
            }
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
