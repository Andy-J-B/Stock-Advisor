"""Deterministic trade plans and position sizing.

Turns a conviction / holding into an executable plan:

* entry zone (pullback to EMA20/EMA50 or the 20-day swing low),
* stop (2x ATR or the swing low, whichever is tighter),
* targets (2R / 3R, extended by 20-day resistance or the analyst target),
* position size from the risk budget, max position, max sector and cash
  reserve limits in :mod:`src.config`,
* event warning (earnings) and a tax-lot note (HIFO lot, estimated gain).

All of the decision logic lives in :func:`build_trade_plan`, which is pure and
unit-tested with synthetic price history.  The ``plan_*`` helpers at the bottom
gather live/ledger/portfolio context and isolate per-ticker failures so one
missing price can never break a portfolio scan.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Iterable, Mapping

import pandas as pd

from src import indicators, market_calendar
from src.config import DEFAULT_RISK_SETTINGS, load_risk_settings
from src.instruments import infer_currency

log = logging.getLogger(__name__)

MIN_HISTORY_BARS = 20
ATR_STOP_MULTIPLE = 2.0
TARGET_1_R = 2.0
TARGET_2_R = 3.0
DEFAULT_ATR_PCT = 0.02  # fallback when history is too short: 2% daily range
DEFAULT_STOP_PCT = 0.08  # fallback stop distance when ATR is unavailable

# Action labels shown by the CLI / newsletter.
BUY = "Buy"
ADD = "Add"
HOLD = "Hold"
TRIM = "Trim"
WATCH = "Watch"
AVOID = "Avoid"


@dataclass
class TradePlan:
    ticker: str
    action: str
    price: float
    currency: str
    fx_to_cad: float
    entry_low: float
    entry_high: float
    stop: float
    stop_basis: str
    target_1: float
    target_2: float
    target_basis: str
    risk_per_share: float
    rr: float
    suggested_shares: int
    suggested_value_cad: float
    risk_cad: float
    risk_budget_cad: float
    current_shares: float
    current_value_cad: float
    current_weight_pct: float
    net_worth_cad: float
    sector: str
    sector_exposure_pct: float
    atr: float | None = None
    ema20: float | None = None
    ema50: float | None = None
    swing_low: float | None = None
    resistance: float | None = None
    rsi: float | None = None
    conviction: float | None = None
    earnings_date: str | None = None
    earnings_in_days: int | None = None
    reason: str = ""
    invalidation: str = ""
    tax_note: str = ""
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    accepted: bool = True
    data_warning: str = ""
    blocked_by_earnings: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict payload for ``--json`` output."""
        return {
            "ticker": self.ticker,
            "action": self.action,
            "price": self.price,
            "currency": self.currency,
            "entry_low": self.entry_low,
            "entry_high": self.entry_high,
            "stop": self.stop,
            "stop_basis": self.stop_basis,
            "target_1": self.target_1,
            "target_2": self.target_2,
            "target_basis": self.target_basis,
            "risk_per_share": self.risk_per_share,
            "rr": self.rr,
            "suggested_shares": self.suggested_shares,
            "suggested_value_cad": self.suggested_value_cad,
            "risk_cad": self.risk_cad,
            "risk_budget_cad": self.risk_budget_cad,
            "current_shares": self.current_shares,
            "current_value_cad": self.current_value_cad,
            "current_weight_pct": self.current_weight_pct,
            "sector": self.sector,
            "sector_exposure_pct": self.sector_exposure_pct,
            "atr": self.atr,
            "ema20": self.ema20,
            "ema50": self.ema50,
            "swing_low": self.swing_low,
            "resistance": self.resistance,
            "rsi": self.rsi,
            "conviction": self.conviction,
            "earnings_date": self.earnings_date,
            "earnings_in_days": self.earnings_in_days,
            "reason": self.reason,
            "invalidation": self.invalidation,
            "tax_note": self.tax_note,
            "warnings": list(self.warnings),
            "notes": list(self.notes),
            "accepted": self.accepted,
            "data_warning": self.data_warning,
            "blocked_by_earnings": self.blocked_by_earnings,
        }


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _positive(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _last_valid(series: pd.Series | None) -> float | None:
    if series is None:
        return None
    try:
        cleaned = pd.to_numeric(series, errors="coerce").dropna()
    except Exception:
        return None
    if cleaned.empty:
        return None
    return _positive(cleaned.iloc[-1])


def _floor_shares(value_cad: float, price_cad: float) -> int:
    if price_cad <= 0 or value_cad <= 0:
        return 0
    return int(math.floor(value_cad / price_cad + 1e-9))


def _parse_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, date) and not hasattr(value, "hour"):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _lot_date(lot: Mapping[str, Any]) -> date | None:
    return _parse_date(lot.get("acquired_date") or lot.get("date"))


def tax_lot_note(
    lots: Iterable[Mapping[str, Any]] | None,
    price: float,
    currency: str = "",
    today: date | None = None,
) -> str:
    """Describe the tax lots and the HIFO lot to sell if trimming.

    ``lots`` are simple mappings with ``acquired_date``, ``remaining_quantity``
    and ``cost_per_share`` (quote currency).  HIFO = highest cost first, which
    minimises realized gain.  The note is educational, not tax advice.
    """
    today = today or market_calendar.market_today()
    open_lots = []
    for lot in lots or []:
        qty = _positive(lot.get("remaining_quantity") or lot.get("quantity"))
        cost = _positive(lot.get("cost_per_share"))
        if qty is None or cost is None:
            continue
        open_lots.append((lot, qty, cost))
    if not open_lots:
        return "No open lots on record."

    hifo_lot, qty, cost = max(open_lots, key=lambda item: item[2])
    acquired = _lot_date(hifo_lot)
    gain = price - cost
    gain_pct = (gain / cost * 100) if cost else 0.0
    holding_days = (today - acquired).days if acquired else None
    term = ""
    if holding_days is not None:
        term = "long-term" if holding_days > 365 else "short-term"
    label = f"{currency} " if currency else ""
    bits = [
        f"Open lots: {len(open_lots)} ({sum(q for _, q, _ in open_lots):g} shares).",
        (
            f"Sell HIFO lot first ({acquired.isoformat() if acquired else 'date n/a'}, "
            f"{qty:g} sh @ {label}{cost:,.2f}): "
            f"est. {'gain' if gain >= 0 else 'loss'} {label}{abs(gain):,.2f}/sh "
            f"({gain_pct:+.1f}%)"
            + (f", {term}" if term else "")
            + "."
        ),
    ]
    if gain < 0:
        bits.append("Loss could be tax-loss harvested (check superficial-loss rules).")
    return " ".join(bits)


def _extract_levels(
    history: pd.DataFrame | None, price: float
) -> dict[str, Any]:
    """Compute ATR/EMA/swing levels; falls back gracefully when data is short."""
    out: dict[str, Any] = {
        "atr": None,
        "ema20": None,
        "ema50": None,
        "swing_low": None,
        "resistance": None,
        "rsi": None,
        "data_warning": "",
        "historical_low": None,
    }
    if history is None or getattr(history, "empty", True):
        out["data_warning"] = "No price history; using fallback stop distance."
        return out
    if len(history) < MIN_HISTORY_BARS:
        out["data_warning"] = (
            f"Only {len(history)} bars of history; indicators are approximate."
        )
    if "Close" not in history.columns:
        out["data_warning"] = "Price history missing Close; using fallback levels."
        return out

    frame = history.copy()
    if "High" not in frame.columns:
        frame["High"] = frame["Close"]
    if "Low" not in frame.columns:
        frame["Low"] = frame["Close"]

    try:
        compute_frame = frame[
            [c for c in ("Open", "High", "Low", "Close", "Volume") if c in frame.columns]
        ].copy()
        if "Volume" not in compute_frame.columns:
            compute_frame["Volume"] = 0.0
        compute_frame = indicators.compute_indicators(compute_frame)
    except Exception as exc:  # pragma: no cover - defensive
        log.debug("Indicator computation failed: %s", exc)
        compute_frame = frame

    atr = _last_valid(compute_frame.get("ATRr_14"))
    ema20 = _last_valid(compute_frame.get("EMA_20"))
    ema50 = _last_valid(compute_frame.get("EMA_50"))
    rsi = _last_valid(compute_frame.get("RSI_14"))

    window = frame.tail(MIN_HISTORY_BARS)
    lows = pd.to_numeric(window.get("Low"), errors="coerce").dropna()
    highs = pd.to_numeric(window.get("High"), errors="coerce").dropna()
    swing_low = _positive(lows.min()) if not lows.empty else None
    historical_low = _positive(lows.min()) if not lows.empty else None
    resistance = _positive(highs.max()) if not highs.empty else None
    if resistance is not None and resistance <= price * 1.001:
        resistance = None

    out.update(
        {
            "atr": atr,
            "ema20": ema20,
            "ema50": ema50,
            "swing_low": swing_low,
            "resistance": resistance,
            "rsi": rsi,
            "historical_low": historical_low,
        }
    )
    return out


def _entry_zone(
    price: float,
    ema20: float | None,
    ema50: float | None,
    swing_low: float | None,
) -> tuple[float, float, str]:
    """Pullback entry zone around the nearest support below the current price."""
    candidates = [
        (name, level)
        for name, level in (
            ("EMA20", ema20),
            ("EMA50", ema50),
            ("20-day low", swing_low),
        )
        if level is not None and 0 < level <= price * 1.001
    ]
    if candidates:
        basis, support = max(candidates, key=lambda item: item[1])
        low = min(support, price)
        high = min(price, low * 1.02)
        if high <= low:
            high = min(price, low * 1.005)
        return low, max(low, high), f"pullback to {basis} ({support:,.2f})"
    low = price * 0.98
    return low, price, "near current price (no nearby support found)"


def _stop_level(
    entry_ref: float, atr: float, swing_low: float | None
) -> tuple[float, str]:
    """Tighter of 2x ATR below entry and the swing low (closer to entry)."""
    atr_stop = entry_ref - ATR_STOP_MULTIPLE * atr
    candidates: list[tuple[float, str]] = []
    if atr_stop > 0:
        candidates.append((atr_stop, "2x ATR"))
    if swing_low is not None and swing_low < entry_ref:
        candidates.append((swing_low * 0.995, "20-day swing low"))
    if not candidates:
        return max(0.01, entry_ref * (1 - DEFAULT_STOP_PCT)), f"{DEFAULT_STOP_PCT:.0%} fallback"
    stop, basis = max(candidates, key=lambda item: item[0])
    if stop >= entry_ref:
        stop = entry_ref * (1 - DEFAULT_STOP_PCT)
        basis = f"{DEFAULT_STOP_PCT:.0%} fallback"
    return max(0.01, stop), basis


def _targets(
    entry_ref: float,
    risk: float,
    resistance: float | None,
    analyst_target: float | None,
) -> tuple[float, float, str]:
    t1 = entry_ref + TARGET_1_R * risk
    t2 = entry_ref + TARGET_2_R * risk
    basis = "2R / 3R"
    if resistance is not None and t1 < resistance <= entry_ref + TARGET_2_R * risk:
        t1 = resistance
        basis = "20-day resistance / 3R"
    if analyst_target is not None and analyst_target > t1:
        t2 = max(t2, analyst_target)
        basis = "resistance / analyst target" if resistance else "analyst target"
    if t2 <= t1:
        t2 = t1 + risk
    return t1, t2, basis


def _classify_action(
    *,
    held: bool,
    conviction: float | None,
    recommendation: str | None,
    current_weight_pct: float,
    max_position_pct: float,
) -> str:
    rec = (recommendation or "").lower()
    bearish = (
        (conviction is not None and conviction <= -25)
        or any(word in rec for word in ("reduce", "trim", "sell", "avoid"))
    )
    bullish = (
        (conviction is not None and conviction >= 25)
        or any(word in rec for word in ("add", "accumulate", "buy"))
    )
    overweight = current_weight_pct > max_position_pct + 1e-9
    if held:
        if bearish or overweight:
            return TRIM
        if bullish:
            return ADD
        return HOLD
    if bearish:
        return AVOID
    if conviction is not None and conviction < 0:
        return WATCH
    return BUY


# ---------------------------------------------------------------------------
# Pure planning core
# ---------------------------------------------------------------------------


def build_trade_plan(
    ticker: str,
    *,
    price: float | None = None,
    history: pd.DataFrame | None = None,
    currency: str | None = None,
    fx_to_cad: float = 1.0,
    net_worth_cad: float = 0.0,
    cash_cad: float = 0.0,
    current_shares: float = 0.0,
    current_value_cad: float | None = None,
    sector: str = "",
    sector_exposure_cad: float = 0.0,
    conviction: float | None = None,
    recommendation: str | None = None,
    analyst_target: float | None = None,
    earnings_date: date | str | None = None,
    lots: Iterable[Mapping[str, Any]] | None = None,
    risk: Mapping[str, Any] | None = None,
    today: date | None = None,
    ignore_earnings_block: bool = False,
) -> TradePlan:
    """Build a deterministic plan for one ticker from facts supplied by caller."""
    today = today or market_calendar.market_today()
    symbol = (ticker or "").strip().upper()
    if not symbol:
        raise ValueError("Ticker is required.")
    quote_currency = (currency or infer_currency(symbol) or "USD").upper()
    fx = _positive(fx_to_cad) or 1.0

    last_close = None
    if history is not None and not getattr(history, "empty", True):
        if "Close" in history.columns:
            closes = pd.to_numeric(history["Close"], errors="coerce").dropna()
            if not closes.empty:
                last_close = _positive(closes.iloc[-1])
    px = _positive(price) or last_close
    if px is None:
        raise ValueError(f"No price data for {symbol}.")

    limits = dict(DEFAULT_RISK_SETTINGS)
    if risk:
        limits.update({k: v for k, v in risk.items() if v is not None})
    risk_per_trade_pct = float(limits["risk_per_trade_pct"])
    max_position_pct = float(limits["max_position_pct"])
    max_sector_pct = float(limits["max_sector_pct"])
    min_cash_pct = float(limits["min_cash_pct"])
    min_rr = float(limits.get("min_rr", 2.0))
    earnings_warn_days = int(limits.get("earnings_warn_days", 7))
    earnings_block_days = float(limits.get("earnings_block_days", 0.0) or 0.0)
    earnings_dt = _parse_date(earnings_date)
    earnings_in_days: int | None = None
    if earnings_dt is not None:
        delta = (earnings_dt - today).days
        if delta >= 0:
            earnings_in_days = delta

    levels = _extract_levels(history, px)
    atr = levels["atr"] or px * DEFAULT_ATR_PCT
    data_warning = levels["data_warning"]
    if levels["atr"] is None and history is not None and not getattr(history, "empty", True):
        data_warning = (
            data_warning + " " if data_warning else ""
        ) + f"ATR unavailable; using {DEFAULT_ATR_PCT:.0%} of price."

    entry_low, entry_high, entry_basis = _entry_zone(
        px, levels["ema20"], levels["ema50"], levels["swing_low"]
    )
    entry_ref = entry_high
    stop, stop_basis = _stop_level(entry_ref, atr, levels["swing_low"])
    risk_per_share = max(0.0, entry_ref - stop)
    if risk_per_share <= 0:
        stop = max(0.01, entry_ref * (1 - DEFAULT_STOP_PCT))
        risk_per_share = entry_ref - stop
        stop_basis = f"{DEFAULT_STOP_PCT:.0%} fallback"

    target_1, target_2, target_basis = _targets(
        entry_ref, risk_per_share, levels["resistance"], analyst_target
    )
    rr = (target_1 - entry_ref) / risk_per_share if risk_per_share > 0 else 0.0
    accepted = rr >= min_rr - 1e-9
    warnings: list[str] = []
    notes: list[str] = []
    if not accepted:
        warnings.append(f"R:R {rr:.2f} is below the {min_rr:g}:1 minimum.")

    shares_held = max(0.0, float(current_shares or 0.0))
    held = shares_held > 0
    if current_value_cad is None:
        current_value_cad = shares_held * px * fx
    current_value_cad = max(0.0, float(current_value_cad or 0.0))
    nw = max(0.0, float(net_worth_cad or 0.0))
    current_weight_pct = (current_value_cad / nw * 100) if nw > 0 else 0.0
    sector_exposure_pct = (
        max(0.0, float(sector_exposure_cad or 0.0)) / nw * 100 if nw > 0 else 0.0
    )

    action = _classify_action(
        held=held,
        conviction=conviction,
        recommendation=recommendation,
        current_weight_pct=current_weight_pct,
        max_position_pct=max_position_pct,
    )

    blocked_by_earnings = False
    if (
        action in (BUY, ADD)
        and not ignore_earnings_block
        and earnings_block_days > 0
        and earnings_in_days is not None
        and earnings_in_days <= earnings_block_days
    ):
        blocked_by_earnings = True
        action = HOLD if held else WATCH
        warnings.append(
            f"Earnings blackout: new buys blocked within {earnings_block_days:g}d "
            f"of earnings (earnings in {earnings_in_days}d, "
            f"{earnings_dt.isoformat()}); override with --ignore-earnings."
        )

    price_cad = entry_ref * fx
    risk_budget_cad = nw * risk_per_trade_pct / 100 if nw > 0 else 0.0
    max_position_cad = nw * max_position_pct / 100 if nw > 0 else 0.0
    risk_per_share_cad = risk_per_share * fx
    suggested_shares = 0
    risk_cad = 0.0

    if nw <= 0:
        warnings.append("Portfolio net worth unavailable; cannot size the trade.")
    elif action in (BUY, ADD) and accepted:
        risk_shares = _floor_shares(risk_budget_cad, risk_per_share_cad)
        room_cad = max(0.0, max_position_cad - current_value_cad)
        position_shares = _floor_shares(room_cad, price_cad)
        if sector:
            sector_room = max(0.0, nw * max_sector_pct / 100 - sector_exposure_cad)
            sector_shares = _floor_shares(sector_room, price_cad)
        else:
            sector_shares = None
            notes.append("Sector unknown; sector limit was not applied.")
        reserve_cad = nw * min_cash_pct / 100
        deployable_cash = max(0.0, float(cash_cad or 0.0) - reserve_cad)
        cash_shares = _floor_shares(deployable_cash, price_cad)

        caps = {
            "risk budget": risk_shares,
            "max position": position_shares,
            "available cash": cash_shares,
        }
        if sector_shares is not None:
            caps["sector limit"] = sector_shares
        binding = min(caps, key=lambda name: caps[name])
        suggested_shares = max(0, min(caps.values()))
        if suggested_shares == 0:
            warnings.append(
                f"No shares fit within the {binding} "
                f"(risk budget ${risk_budget_cad:,.0f} CAD, 1 share = ${price_cad:,.2f} CAD)."
            )
        elif caps[binding] == suggested_shares:
            notes.append(f"Size capped by {binding}.")
        risk_cad = suggested_shares * risk_per_share_cad
    elif action == TRIM:
        trim_shares = 0
        if current_weight_pct > max_position_pct + 1e-9 and nw > 0:
            excess_value = max(0.0, current_value_cad - max_position_cad)
            trim_shares = _floor_shares(excess_value, px * fx)
            if trim_shares == 0 and excess_value > 0:
                warnings.append("Position is slightly over the max weight; fractional trim needed.")
        rec = (recommendation or "").lower()
        bearish = (conviction is not None and conviction <= -25) or any(
            w in rec for w in ("reduce", "trim", "sell", "avoid")
        )
        if bearish:
            trim_shares = max(trim_shares, int(math.floor(shares_held * 0.25 + 1e-9)))
        trim_shares = int(min(trim_shares, math.floor(shares_held + 1e-9)))
        suggested_shares = trim_shares
        risk_cad = suggested_shares * risk_per_share_cad
        if trim_shares == 0:
            notes.append("No trim required at current weight and conviction.")
    else:
        risk_cad = 0.0
        if action == HOLD:
            notes.append("No trade; manage the existing position with the stop/target.")
        elif action == AVOID:
            notes.append("Negative signal: avoid new exposure.")
        elif action == WATCH:
            notes.append("Mixed signal: wait for confirmation before buying.")

    suggested_value_cad = suggested_shares * px * fx

    # Earnings event warning (suppressed when the blackout rule already
    # explained why new buys are blocked).
    if earnings_dt is not None and earnings_in_days is not None:
        if earnings_in_days <= earnings_warn_days and not blocked_by_earnings:
            warnings.append(
                f"Earnings in {earnings_in_days}d ({earnings_dt.isoformat()}) - "
                "event risk; consider waiting or halving the size."
            )

    if held and current_weight_pct > max_position_pct + 1e-9:
        warnings.append(
            f"Position is {current_weight_pct:.1f}% of net worth "
            f"(limit {max_position_pct:g}%)."
        )
    if held and sector and sector_exposure_pct > max_sector_pct + 1e-9:
        warnings.append(
            f"Sector exposure is {sector_exposure_pct:.1f}% "
            f"(limit {max_sector_pct:g}%)."
        )

    reason = (
        f"{action}: entry {entry_low:,.2f}-{entry_high:,.2f} ({entry_basis}); "
        f"stop {stop:,.2f} ({stop_basis}); T1 {target_1:,.2f} / T2 {target_2:,.2f} "
        f"({target_basis}); risk/share {risk_per_share:,.2f}, R:R {rr:.2f}:1."
    )
    invalidation = (
        f"Close below {stop:,.2f} invalidates the setup; reassess the thesis."
    )
    tax_note = tax_lot_note(lots, px, quote_currency, today=today)

    return TradePlan(
        ticker=symbol,
        action=action,
        price=px,
        currency=quote_currency,
        fx_to_cad=fx,
        entry_low=entry_low,
        entry_high=entry_high,
        stop=stop,
        stop_basis=stop_basis,
        target_1=target_1,
        target_2=target_2,
        target_basis=target_basis,
        risk_per_share=risk_per_share,
        rr=rr,
        suggested_shares=suggested_shares,
        suggested_value_cad=suggested_value_cad,
        risk_cad=risk_cad,
        risk_budget_cad=risk_budget_cad,
        current_shares=shares_held,
        current_value_cad=current_value_cad,
        current_weight_pct=current_weight_pct,
        net_worth_cad=nw,
        sector=sector,
        sector_exposure_pct=sector_exposure_pct,
        atr=levels["atr"],
        ema20=levels["ema20"],
        ema50=levels["ema50"],
        swing_low=levels["swing_low"],
        resistance=levels["resistance"],
        rsi=levels["rsi"],
        conviction=conviction,
        earnings_date=earnings_dt.isoformat() if earnings_dt else None,
        earnings_in_days=earnings_in_days,
        reason=reason,
        invalidation=invalidation,
        tax_note=tax_note,
        warnings=warnings,
        notes=notes,
        accepted=accepted,
        data_warning=data_warning,
        blocked_by_earnings=blocked_by_earnings,
    )


# ---------------------------------------------------------------------------
# Context gathering (portfolio / ledger / market data)
# ---------------------------------------------------------------------------


@dataclass
class PlanContext:
    net_worth_cad: float = 0.0
    cash_cad: float = 0.0
    fx_usd_cad: float = 1.35
    holdings: dict[str, dict[str, float]] = field(default_factory=dict)
    sectors: dict[str, str] = field(default_factory=dict)
    sector_exposure_cad: dict[str, float] = field(default_factory=dict)
    risk: dict[str, Any] = field(default_factory=dict)
    snapshot: dict[str, Any] | None = None
    account: str | None = None

    def exposure_for(self, sector: str) -> float:
        if not sector:
            return 0.0
        key = sector.strip().lower()
        return self.sector_exposure_cad.get(key, 0.0)


def _sector_lookup_default(ticker: str) -> str:
    try:
        from src import data_client

        info = data_client.get_ticker_info(ticker) or {}
        return str(info.get("sector") or info.get("industry") or "")
    except Exception as exc:  # network / API failure must not break a plan
        log.debug("Sector lookup failed for %s: %s", ticker, exc)
        return ""


def build_context(
    snap: Mapping[str, Any] | None = None,
    *,
    account: str | None = None,
    sector_lookup: Callable[[str], str] | Mapping[str, str] | None = None,
    risk: Mapping[str, Any] | None = None,
) -> PlanContext:
    """Build portfolio context (net worth, cash, holdings, sector exposure).

    ``account`` scopes sizing and holdings to a single ledger account.  A
    paper account (``Account.kind == 'paper'``) uses the shadow portfolio
    snapshot while every other account and the default use the real
    portfolio of record.
    """
    scoped_account = (account or "").strip().upper() or None
    if snap is None:
        from src.database import Account, init_db
        from src.paper import is_paper_account, real_accounts

        init_db()
        if scoped_account is not None:
            row = Account.get_or_none(Account.name == scoped_account)
            if row is None:
                raise ValueError(f"Account '{scoped_account}' not found.")
            from src import portfolio

            snap = portfolio.snapshot(
                account_kind="paper" if is_paper_account(row) else "real",
                account=row.name,
            )
        elif not real_accounts():
            # Empty real portfolio: avoid a network snapshot just to learn
            # that there is nothing to size against.
            snap = {
                "net_worth": 0.0,
                "cash": 0.0,
                "fx_usd_cad": 1.35,
                "rows": [],
            }
        else:
            from src import portfolio

            snap = portfolio.snapshot()
    fx = _positive(snap.get("fx_usd_cad")) or 1.35
    net_worth = float(snap.get("net_worth") or 0.0)
    cash = float(snap.get("cash") or 0.0)

    holdings: dict[str, dict[str, float]] = {}
    for row in snap.get("rows") or []:
        ticker = str(row.get("ticker") or "").upper()
        if not ticker:
            continue
        item = holdings.setdefault(
            ticker,
            {"shares": 0.0, "value_cad": 0.0, "cost_cad": 0.0},
        )
        item["shares"] += float(row.get("shares") or 0.0)
        item["value_cad"] += float(row.get("value_cad") or 0.0)
        item["cost_cad"] += float(row.get("value_cad") or 0.0) - float(
            row.get("return_cad") or 0.0
        )

    if sector_lookup is None:
        lookup_fn = _sector_lookup_default
        explicit = False
    elif callable(sector_lookup):
        lookup_fn = sector_lookup
        explicit = False
    else:
        mapping = {str(k).upper(): str(v) for k, v in sector_lookup.items()}
        lookup_fn = lambda t: mapping.get(str(t).upper(), "")  # noqa: E731
        explicit = True

    sectors: dict[str, str] = {}
    exposure: dict[str, float] = {}
    for ticker, item in holdings.items():
        sector = lookup_fn(ticker) or ""
        sectors[ticker] = sector
        if sector:
            key = sector.strip().lower()
            exposure[key] = exposure.get(key, 0.0) + item["value_cad"]
        elif not explicit:
            log.debug("No sector for holding %s", ticker)

    return PlanContext(
        net_worth_cad=net_worth,
        cash_cad=cash,
        fx_usd_cad=fx,
        holdings=holdings,
        sectors=sectors,
        sector_exposure_cad=exposure,
        risk=dict(risk or load_risk_settings()),
        snapshot=dict(snap),
        account=scoped_account,
    )


def _default_lots(
    ticker: str, account: str | None = None
) -> list[dict[str, Any]]:
    try:
        from src.database import init_db
        from src.ledger import Ledger
        from src.money import from_cents, from_micros
        from src.paper import is_paper_kind

        init_db()
        lots = Ledger().get_lots(
            account=account, symbol=ticker, open_only=True
        )
        if account is None:
            # Real planning must never see paper lots (tax note, lot labels).
            lots = [lot for lot in lots if not is_paper_kind(lot.account.kind)]
        return [
            {
                "acquired_date": lot.acquired_date,
                "remaining_quantity": float(from_micros(lot.remaining_quantity_micros)),
                "cost_per_share": float(from_cents(lot.cost_per_share_cents)),
                "cost_currency": lot.cost_currency,
            }
            for lot in lots
        ]
    except Exception as exc:
        log.debug("Lot lookup failed for %s: %s", ticker, exc)
        return []


def _default_analyst_target(ticker: str) -> float | None:
    try:
        from src import screener

        data = screener._analyst(ticker)
        if data:
            return _positive(data.get("target"))
    except Exception as exc:
        log.debug("Analyst target lookup failed for %s: %s", ticker, exc)
    try:
        from src import data_client

        info = data_client.get_ticker_info(ticker) or {}
        return _positive(info.get("targetMeanPrice"))
    except Exception:
        return None


def _default_price_and_history(ticker: str) -> tuple[float, pd.DataFrame]:
    from src import data_client

    history = pd.DataFrame()
    try:
        history = data_client.get_price_history(ticker, period="6mo")
    except Exception as exc:
        log.debug("Price history lookup failed for %s: %s", ticker, exc)
    price = 0.0
    try:
        price, _prev = data_client.get_current_price(ticker)
    except Exception as exc:
        log.debug("Live price lookup failed for %s: %s", ticker, exc)
    return float(price or 0.0), history


def plan_ticker(
    ticker: str,
    *,
    context: PlanContext | None = None,
    account: str | None = None,
    price: float | None = None,
    history: pd.DataFrame | None = None,
    conviction: float | None = None,
    recommendation: str | None = None,
    analyst_target: float | None = None,
    earnings_date: date | str | None = None,
    lots: Iterable[Mapping[str, Any]] | None = None,
    sector: str | None = None,
    fetch_earnings: bool = True,
    fetch_target: bool = True,
    fetch_lots: bool = True,
    today: date | None = None,
    ignore_earnings_block: bool = False,
) -> TradePlan:
    """Gather context for *ticker* and return a :class:`TradePlan`."""
    ctx = context or build_context(account=account)
    symbol = (ticker or "").strip().upper()
    if not symbol:
        raise ValueError("Ticker is required.")
    lots_account = (account or ctx.account or "").strip().upper() or None

    if history is None or price is None:
        live_price, live_history = _default_price_and_history(symbol)
        if history is None:
            history = live_history
        if price is None:
            price = live_price

    if sector is None:
        sector = ctx.sectors.get(symbol)
        if sector is None:
            sector = _sector_lookup_default(symbol)
    if analyst_target is None and fetch_target:
        analyst_target = _default_analyst_target(symbol)
    if earnings_date is None and fetch_earnings:
        try:
            from src import data_client

            earnings_date = data_client.get_next_earnings_date(symbol)
        except Exception as exc:
            log.debug("Earnings lookup failed for %s: %s", symbol, exc)
            earnings_date = None
    if lots is None and fetch_lots:
        lots = (
            _default_lots(symbol, account=lots_account)
            if lots_account
            else _default_lots(symbol)
        )

    holding = ctx.holdings.get(symbol) or {"shares": 0.0, "value_cad": 0.0}
    currency = infer_currency(symbol)
    fx = ctx.fx_usd_cad if currency == "USD" else 1.0

    return build_trade_plan(
        symbol,
        price=price,
        history=history,
        currency=currency,
        fx_to_cad=fx,
        net_worth_cad=ctx.net_worth_cad,
        cash_cad=ctx.cash_cad,
        current_shares=holding.get("shares", 0.0),
        current_value_cad=holding.get("value_cad", 0.0),
        sector=sector or "",
        sector_exposure_cad=ctx.exposure_for(sector or ""),
        conviction=conviction,
        recommendation=recommendation,
        analyst_target=analyst_target,
        earnings_date=earnings_date,
        lots=lots,
        risk=ctx.risk,
        today=today,
        ignore_earnings_block=ignore_earnings_block,
    )


def plan_tickers(
    tickers: Iterable[str],
    *,
    context: PlanContext | None = None,
    **kwargs: Any,
) -> list[TradePlan]:
    """Plan each ticker, skipping ones with missing data (logged, not fatal)."""
    ctx = context or build_context()
    plans: list[TradePlan] = []
    seen: set[str] = set()
    for raw in tickers:
        symbol = (raw or "").strip().upper()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        try:
            plans.append(plan_ticker(symbol, context=ctx, **kwargs))
        except Exception as exc:
            log.warning("Could not build a plan for %s: %s", symbol, exc)
    return plans


def plans_for_brief(
    run: Any,
    *,
    limit: int = 5,
    context: PlanContext | None = None,
) -> list[TradePlan]:
    """Pick the most actionable scores from a BriefRun and build compact plans.

    Selection: holdings that are overexposed or have negative conviction, then
    the highest-conviction names.  Pass *context* when the portfolio snapshot
    came from somewhere other than the local ledger (e.g. the CI persist path
    rebuilding it from Supabase).  Every network/ledger failure is isolated so
    the brief still renders when plans are unavailable.
    """
    scores = list(getattr(run, "scores", []) or [])
    if not scores:
        return []
    by_ticker = {str(s.ticker).upper(): s for s in scores}
    selected: list[str] = []

    def _add(ticker: str) -> None:
        symbol = str(ticker or "").upper()
        if symbol and symbol in by_ticker and symbol not in selected:
            selected.append(symbol)

    try:
        ctx = context or build_context()
    except Exception as exc:
        log.warning("Portfolio context unavailable for trade plans: %s", exc)
        return []
    if not ctx.holdings and ctx.net_worth_cad <= 0 and ctx.cash_cad <= 0:
        # No portfolio of record (e.g. a fresh CI runner): skip plans rather
        # than fetching a network price/history for every ticker.
        return []

    max_position_pct = float(
        (ctx.risk or {}).get(
            "max_position_pct", DEFAULT_RISK_SETTINGS["max_position_pct"]
        )
    )

    def _is_held(score: Any) -> bool:
        symbol = str(score.ticker).upper()
        return bool(getattr(score, "portfolio_weight", 0) or symbol in ctx.holdings)

    def _is_overexposed(score: Any) -> bool:
        if getattr(score, "overexposed", False):
            return True
        holding = ctx.holdings.get(str(score.ticker).upper())
        if not holding or ctx.net_worth_cad <= 0:
            return False
        weight_pct = float(holding.get("value_cad") or 0.0) / ctx.net_worth_cad * 100
        return weight_pct > max_position_pct + 1e-9

    held = [s for s in scores if _is_held(s)]
    for s in held:
        if _is_overexposed(s) or s.composite <= -25:
            _add(s.ticker)
    for s in scores:
        if s.composite >= 25 or not held:
            _add(s.ticker)
    for s in scores:
        _add(s.ticker)
        if len(selected) >= limit:
            break
    selected = selected[: max(1, int(limit))]

    plans: list[TradePlan] = []
    for symbol in selected:
        score = by_ticker[symbol]
        try:
            plans.append(
                plan_ticker(
                    symbol,
                    context=ctx,
                    price=score.price or None,
                    conviction=score.composite,
                    recommendation=score.recommendation,
                    fetch_lots=False,
                    today=getattr(run, "run_date", None),
                )
            )
        except Exception as exc:
            log.debug("Brief plan skipped for %s: %s", symbol, exc)
    return plans


def plan_tickers_from_watchlist(context: PlanContext | None = None) -> list[TradePlan]:
    from src.database import get_watchlist

    return plan_tickers(get_watchlist(), context=context)


def plan_tickers_from_portfolio(context: PlanContext | None = None) -> list[TradePlan]:
    ctx = context or build_context()
    return plan_tickers(list(ctx.holdings.keys()), context=ctx)
