"""Watchlist entry zones and "what would make me buy this" (P1.5).

The watchlist stops being a bookmark list: for every name we build the same
deterministic trade plan used by ``plan`` (entry zone, stop, targets, sizing),
attach the latest conviction score and phrase the exact buy condition::

    Buy when price pulls back into 95.00–97.00 (2.0% below 99.00)
    and conviction reaches +25 (now -5.0); stop 92.00; targets 102.00/107.00.

Zones are pure once the :class:`~src.planning.TradePlan` and conviction score
are known, so the CLI, newsletter, dashboard and tests share one source of
truth.  Supabase ``watchlist_zones`` is a derived current-state mirror; the
local ledger is never modified.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import quote

import httpx

from src import planning
from src.money import utc_now_iso

log = logging.getLogger(__name__)

CONVICTION_BUY_THRESHOLD = 25.0
_REMOTE_ZONE_TABLE = "watchlist_zones"


# ---------------------------------------------------------------------------
# Pure model
# ---------------------------------------------------------------------------


def zone_status(
    price: float | None,
    entry_low: float | None,
    entry_high: float | None,
) -> tuple[str, float | None]:
    """Return ``(status, distance_pct)`` for price against the buy zone."""
    if price is None or entry_low is None or entry_high is None:
        return "unavailable", None
    low, high = sorted((float(entry_low), float(entry_high)))
    if low <= 0 or high <= 0 or price <= 0:
        return "unavailable", None
    if price > high:
        return "above", round((price - high) / high * 100.0, 2)
    if price < low:
        return "below", round((low - price) / low * 100.0, 2)
    return "in_zone", 0.0


def conviction_label(conviction: float | None) -> str:
    """Human bucket mirroring the brief's +/-25 action thresholds."""
    if conviction is None:
        return "unknown"
    if conviction >= CONVICTION_BUY_THRESHOLD:
        return "buy"
    if conviction <= -CONVICTION_BUY_THRESHOLD:
        return "avoid"
    return "watch"


def what_would_make_me_buy(
    *,
    price: float | None,
    entry_low: float | None,
    entry_high: float | None,
    stop: float | None,
    target_1: float | None,
    target_2: float | None,
    conviction: float | None,
    rr: float | None,
    accepted: bool,
    status: str | None = None,
) -> str:
    """Phrase the exact conditions that turn this watchlist name into a buy."""
    if (
        price is None
        or entry_low is None
        or entry_high is None
        or price <= 0
        or entry_low <= 0
        or entry_high <= 0
    ):
        return "No plan yet — price history or quote unavailable."
    low, high = sorted((float(entry_low), float(entry_high)))
    status = status or zone_status(price, low, high)[0]
    distance = zone_status(price, low, high)[1] or 0.0
    if status == "above":
        price_gate = (
            f"price pulls back into {low:,.2f}–{high:,.2f} "
            f"({distance:.1f}% below {price:,.2f})"
        )
    elif status == "below":
        price_gate = (
            f"price reclaims {high:,.2f} "
            f"(now {price:,.2f}, {distance:.1f}% below the zone)"
        )
    elif status == "in_zone":
        price_gate = (
            f"price holds the {low:,.2f}–{high:,.2f} entry zone "
            f"(now {price:,.2f})"
        )
    else:
        price_gate = f"price enters {low:,.2f}–{high:,.2f}"

    if conviction is None:
        conviction_gate = "conviction score is available (run `brief`)"
    elif conviction >= CONVICTION_BUY_THRESHOLD:
        conviction_gate = (
            f"conviction stays at +25 or better (now {conviction:+.1f})"
        )
    else:
        conviction_gate = f"conviction reaches +25 (now {conviction:+.1f})"

    strong_avoid = (
        conviction is not None and conviction <= -CONVICTION_BUY_THRESHOLD
    )
    if not accepted:
        lead = "Not yet a buy — " if strong_avoid else "Stand aside — "
    elif strong_avoid:
        lead = "Not yet a buy — "
    elif (
        status == "in_zone"
        and conviction is not None
        and conviction >= CONVICTION_BUY_THRESHOLD
    ):
        lead = "Buy candidate — "
    else:
        lead = "Buy if "

    risk_bits: list[str] = []
    if stop is not None:
        risk_bits.append(f"stop {stop:,.2f}")
    if target_1 is not None or target_2 is not None:
        targets = " / ".join(
            f"{value:,.2f}"
            for value in (target_1, target_2)
            if value is not None
        )
        risk_bits.append(f"targets {targets}")
    risk_text = ("; " + ", ".join(risk_bits)) if risk_bits else ""
    rr_note = ""
    if not accepted and rr is not None:
        rr_note = f" R:R {rr:.2f}:1 is below the plan minimum."
    return f"{lead}{price_gate} and {conviction_gate}{risk_text}.{rr_note}"


@dataclass
class WatchlistZone:
    ticker: str
    price: float | None
    currency: str
    action: str
    conviction: float | None
    entry_low: float | None
    entry_high: float | None
    stop: float | None
    target_1: float | None
    target_2: float | None
    rr: float | None
    suggested_shares: int = 0
    suggested_value_cad: float = 0.0
    zone_status: str = "unavailable"
    distance_pct: float | None = None
    buy_trigger: str = ""
    accepted: bool = False
    earnings_date: str | None = None
    earnings_in_days: int | None = None
    warnings: list[str] = field(default_factory=list)
    data_warning: str = ""

    @property
    def conviction_label(self) -> str:
        return conviction_label(self.conviction)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "price": self.price,
            "currency": self.currency,
            "action": self.action,
            "conviction": self.conviction,
            "conviction_label": self.conviction_label,
            "entry_low": self.entry_low,
            "entry_high": self.entry_high,
            "stop": self.stop,
            "target_1": self.target_1,
            "target_2": self.target_2,
            "rr": self.rr,
            "suggested_shares": int(self.suggested_shares or 0),
            "suggested_value_cad": float(self.suggested_value_cad or 0.0),
            "zone_status": self.zone_status,
            "distance_pct": self.distance_pct,
            "buy_trigger": self.buy_trigger,
            "accepted": bool(self.accepted),
            "earnings_date": self.earnings_date,
            "earnings_in_days": self.earnings_in_days,
            "warnings": list(self.warnings),
            "data_warning": self.data_warning,
        }


def _level(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number <= 0:
        return None
    return number


def build_zone(
    ticker: str,
    plan: Any = None,
    *,
    conviction: float | None = None,
    error: str | None = None,
) -> WatchlistZone:
    """Build one zone from a TradePlan (or a plain mapping) and conviction."""
    symbol = str(ticker or "").strip().upper()
    if plan is None:
        warning = error or "trade plan unavailable"
        return WatchlistZone(
            ticker=symbol,
            price=None,
            currency="",
            action="No data",
            conviction=conviction,
            entry_low=None,
            entry_high=None,
            stop=None,
            target_1=None,
            target_2=None,
            rr=None,
            zone_status="unavailable",
            buy_trigger=what_would_make_me_buy(
                price=None,
                entry_low=None,
                entry_high=None,
                stop=None,
                target_1=None,
                target_2=None,
                conviction=conviction,
                rr=None,
                accepted=False,
            ),
            data_warning=warning,
            warnings=[warning],
        )

    def _get(key: str, default: Any = None) -> Any:
        if isinstance(plan, Mapping):
            return plan.get(key, default)
        return getattr(plan, key, default)

    price = _level(_get("price"))
    entry_low = _level(_get("entry_low"))
    entry_high = _level(_get("entry_high"))
    stop = _level(_get("stop"))
    target_1 = _level(_get("target_1"))
    target_2 = _level(_get("target_2"))
    rr_raw = _get("rr")
    try:
        rr = float(rr_raw) if rr_raw is not None else None
    except (TypeError, ValueError):
        rr = None
    status, distance = zone_status(price, entry_low, entry_high)
    accepted = bool(_get("accepted", True))
    if conviction is None:
        try:
            conviction = float(_get("conviction"))
        except (TypeError, ValueError):
            conviction = None
    elif not isinstance(conviction, (int, float)):
        conviction = None
    warnings = [str(item) for item in (_get("warnings") or [])]
    if error:
        warnings.append(str(error))
    trigger = what_would_make_me_buy(
        price=price,
        entry_low=entry_low,
        entry_high=entry_high,
        stop=stop,
        target_1=target_1,
        target_2=target_2,
        conviction=conviction,
        rr=rr,
        accepted=accepted,
        status=status,
    )
    return WatchlistZone(
        ticker=symbol or str(_get("ticker") or "").strip().upper(),
        price=price,
        currency=str(_get("currency") or ""),
        action=str(_get("action") or ""),
        conviction=conviction,
        entry_low=entry_low,
        entry_high=entry_high,
        stop=stop,
        target_1=target_1,
        target_2=target_2,
        rr=rr,
        suggested_shares=int(_get("suggested_shares") or 0),
        suggested_value_cad=float(_get("suggested_value_cad") or 0.0),
        zone_status=status,
        distance_pct=distance,
        buy_trigger=trigger,
        accepted=accepted,
        earnings_date=_get("earnings_date") or None,
        earnings_in_days=_get("earnings_in_days"),
        warnings=warnings,
        data_warning=str(_get("data_warning") or ""),
    )


# ---------------------------------------------------------------------------
# Conviction lookup (local recommendations, Supabase history fallback)
# ---------------------------------------------------------------------------


def _remote_config() -> tuple[str, str]:
    rest_url = os.getenv("DATABASE_REST_URL", "").strip().rstrip("/")
    api_key = os.getenv(
        "SUPABASE_PUBLISHABLE_KEY", os.getenv("SUPABASE_ANON_KEY", "")
    ).strip()
    return rest_url, api_key


def latest_conviction_scores(
    tickers: Iterable[str] | None = None,
) -> dict[str, float]:
    """Latest stored composite score per ticker (local first, remote fallback)."""
    from src.database import Recommendation, init_db

    init_db()
    symbols = [
        str(t or "").strip().upper()
        for t in (tickers or [])
        if str(t or "").strip()
    ]
    symbols = list(dict.fromkeys(symbols))
    scores: dict[str, float] = {}
    for symbol in symbols:
        row = (
            Recommendation.select()
            .where(Recommendation.ticker == symbol)
            .order_by(Recommendation.run_date.desc(), Recommendation.id.desc())
            .first()
        )
        if row is not None:
            try:
                scores[symbol] = float(row.score)
            except (TypeError, ValueError):
                pass

    missing = [s for s in symbols if s not in scores]
    rest_url, api_key = _remote_config()
    if not missing or not rest_url or not api_key:
        return scores
    try:
        headers = {"apikey": api_key, "Content-Type": "application/json"}
        with httpx.Client(timeout=15) as client:
            runs_resp = client.get(
                f"{rest_url}/brief_runs?select=id,run_date"
                "&order=run_date.desc&limit=5",
                headers=headers,
            )
            runs_resp.raise_for_status()
            runs = runs_resp.json() or []
            run_dates = {
                int(row["id"]): str(row.get("run_date") or "")
                for row in runs
                if row.get("id") is not None
            }
            if not run_dates:
                return scores
            ids = ",".join(str(rid) for rid in run_dates)
            joined = ",".join(quote(sym, safe="") for sym in missing)
            scores_resp = client.get(
                f"{rest_url}/ticker_scores?select=run_id,ticker,composite"
                f"&run_id=in.({ids})&ticker=in.({joined})",
                headers=headers,
            )
            scores_resp.raise_for_status()
            rows = scores_resp.json() or []
    except Exception as exc:  # noqa: BLE001 - history fallback is best-effort
        log.debug("Could not fetch remote conviction scores: %s", exc)
        return scores

    best: dict[str, tuple[str, float]] = {}
    for row in rows:
        symbol = str(row.get("ticker") or "").strip().upper()
        if symbol not in missing:
            continue
        try:
            run_id = int(row.get("run_id"))
            value = float(row.get("composite"))
        except (TypeError, ValueError):
            continue
        run_date = run_dates.get(run_id, "")
        previous = best.get(symbol)
        if previous is None or run_date > previous[0]:
            best[symbol] = (run_date, value)
    for symbol, (_, value) in best.items():
        scores[symbol] = value
    return scores


# ---------------------------------------------------------------------------
# Zone builder
# ---------------------------------------------------------------------------


def _watchlist_symbols() -> list[str]:
    from src.database import get_watchlist, init_db

    init_db()
    symbols = list(get_watchlist() or [])
    if not symbols:
        try:
            from src import brief

            symbols = list(brief.fetch_brief_watchlist() or [])
        except Exception as exc:  # noqa: BLE001 - remote mirror optional
            log.debug("Remote watchlist fallback unavailable: %s", exc)
    return [str(s).strip().upper() for s in symbols if str(s).strip()]


def build_watchlist_zones(
    tickers: Iterable[str] | None = None,
    *,
    context: Any = None,
    convictions: Mapping[str, Any] | None = None,
    plan_fn: Callable[..., Any] | None = None,
    context_fn: Callable[[], Any] | None = None,
    limit: int | None = None,
) -> list[WatchlistZone]:
    """Build entry zones for the watchlist (or *tickers*) without mutating it."""
    symbols = (
        [
            str(t or "").strip().upper()
            for t in tickers
            if str(t or "").strip()
        ]
        if tickers is not None
        else _watchlist_symbols()
    )
    symbols = list(dict.fromkeys(symbols))
    if limit is not None and limit > 0:
        symbols = symbols[: int(limit)]
    if not symbols:
        return []

    if convictions is None:
        try:
            conviction_map = latest_conviction_scores(symbols)
        except Exception as exc:  # noqa: BLE001 - score lookup is optional
            log.debug("Conviction lookup unavailable: %s", exc)
            conviction_map = {}
    else:
        conviction_map = {
            str(key or "").strip().upper(): value
            for key, value in convictions.items()
        }

    ctx = context
    if ctx is None:
        try:
            ctx = (context_fn or planning.build_context)()
        except Exception as exc:  # noqa: BLE001 - planner can still use defaults
            log.debug("Portfolio context unavailable for zones: %s", exc)
            ctx = planning.PlanContext()

    plan_callable = plan_fn or planning.plan_ticker
    zones: list[WatchlistZone] = []
    for symbol in symbols:
        conviction = None
        raw_conviction = conviction_map.get(symbol)
        if isinstance(raw_conviction, (int, float)):
            conviction = float(raw_conviction)
        elif raw_conviction not in (None, ""):
            try:
                conviction = float(raw_conviction)
            except (TypeError, ValueError):
                conviction = None
        try:
            plan = plan_callable(
                symbol,
                context=ctx,
                conviction=conviction,
                fetch_lots=False,
            )
            zones.append(
                build_zone(symbol, plan, conviction=conviction)
            )
        except Exception as exc:  # noqa: BLE001 - isolate per-ticker failures
            log.warning("Watchlist zone skipped for %s: %s", symbol, exc)
            zones.append(
                build_zone(
                    symbol,
                    None,
                    conviction=conviction,
                    error=f"trade plan unavailable: {exc}",
                )
            )
    return zones


# ---------------------------------------------------------------------------
# Supabase current-state mirror
# ---------------------------------------------------------------------------


def _zone_payload(zone: WatchlistZone) -> dict[str, Any]:
    return {
        "ticker": zone.ticker,
        "updated_at": utc_now_iso(),
        "price": zone.price,
        "currency": zone.currency or None,
        "action": zone.action or None,
        "conviction": zone.conviction,
        "entry_low": zone.entry_low,
        "entry_high": zone.entry_high,
        "stop": zone.stop,
        "target_1": zone.target_1,
        "target_2": zone.target_2,
        "rr": zone.rr,
        "suggested_shares": int(zone.suggested_shares or 0),
        "suggested_value_cad": float(zone.suggested_value_cad or 0.0),
        "zone_status": zone.zone_status,
        "distance_pct": zone.distance_pct,
        "buy_trigger": zone.buy_trigger,
        "accepted": bool(zone.accepted),
        "earnings_date": zone.earnings_date or None,
        "earnings_in_days": zone.earnings_in_days,
        "warnings": list(zone.warnings or []),
        "data_warning": zone.data_warning or None,
    }


def persist_zones_to_supabase(zones: Iterable[WatchlistZone] | None) -> bool:
    """Upsert current watchlist zones to Supabase and prune departed tickers."""
    rest_url, api_key = _remote_config()
    if not rest_url or not api_key:
        log.warning("Supabase REST not configured — skipping watchlist zones.")
        return False
    payloads = [
        _zone_payload(zone)
        for zone in (zones or [])
        if getattr(zone, "ticker", None) and getattr(zone, "entry_low", None)
    ]
    tickers = [str(row["ticker"]) for row in payloads]
    if not payloads:
        return False
    try:
        headers = {
            "apikey": api_key,
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates",
        }
        with httpx.Client(timeout=30) as client:
            resp = client.post(
                f"{rest_url}/{_REMOTE_ZONE_TABLE}?on_conflict=ticker",
                json=payloads,
                headers=headers,
            )
            resp.raise_for_status()
            joined = ",".join(sorted(set(tickers)))
            resp = client.delete(
                f"{rest_url}/{_REMOTE_ZONE_TABLE}?ticker=not.in.({joined})",
                headers={"apikey": api_key},
            )
            resp.raise_for_status()
        log.info("Persisted %d watchlist zone(s) to Supabase.", len(payloads))
        return True
    except Exception as exc:  # noqa: BLE001 - mirroring is best-effort
        log.warning("Could not persist watchlist zones to Supabase: %s", exc)
        return False
