"""
Nightly brief: composite conviction scoring for every holding/watchlist ticker.

Orchestrates existing modules (sentiment, indicators, ML, screener, anomaly)
into a single [-100, +100] conviction score per ticker per day.

No new external API calls are introduced beyond what the individual modules
already make.
"""

from __future__ import annotations

import json
import logging
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime


from src import (
    data_client,
    features,
    indicators,
    ml_model,
    anomaly,
    event_calendar,
    market_calendar,
)
from src.sentiment import get_sentiment_engine
from src.config import load_brief_weights
from src.money import from_cents, from_e8, from_micros
from src.database import (
    get_watchlist,
    init_db,
)

log = logging.getLogger(__name__)

# Serializes the CPU-heavy native inference steps (FinBERT/transformers, LightGBM,
# scikit-learn) across the parallel scorer threads. Network fetches still overlap;
# only one native call runs at a time. Prevents thread oversubscription crashes
# (OpenMP + torch + sklearn interleaving under ThreadPoolExecutor segfaults).
_native_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class TickerScore:
    ticker: str
    composite: float
    sentiment: float = 0.0
    technical: float = 0.0
    ml_pred: float = 0.0
    analyst: float = 0.0
    anomaly_flag: bool = False
    reasoning: str = ""
    # Enrichment fields (filled after scoring)
    prev_composite: float | None = None
    score_delta: float | None = None
    anomaly_detail: str = ""
    analyst_breakdown: str = ""
    top_headline: str = ""
    signal_agreement: str = ""
    price: float = 0.0
    day_change_pct: float = 0.0
    portfolio_weight: float = 0.0
    portfolio_value: float = 0.0
    new_entrant: bool = False
    anomaly_new: bool = False
    rank_change: int | None = None
    recommendation: str = ""
    overexposed: bool = False


@dataclass
class BriefRun:
    run_date: date
    generated_at: datetime
    weights_used: dict[str, float]
    scores: list[TickerScore] = field(default_factory=list)
    tickers: list[str] | None = None
    market: dict | None = None
    # Enrichment fields
    prev_run_date: date | None = None
    biggest_movers: list[TickerScore] = field(default_factory=list)
    new_entrants: list[str] = field(default_factory=list)
    exits: list[str] = field(default_factory=list)
    anomaly_flips: list[dict] = field(default_factory=list)
    portfolio_total_value: float = 0.0
    # Upcoming earnings / dividend / macro flags (P1.4).
    events: list[dict] = field(default_factory=list)
    calendar_warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Component scorers – each normalizes to [-100, +100]
# ---------------------------------------------------------------------------


def score_sentiment(ticker: str) -> tuple[float, str, str]:
    """Score sentiment from recent news headlines.

    Returns (score, reasoning, top_headline).
    """
    resolved = data_client.get_ticker_news(ticker, limit=10)
    if not resolved:
        # Try US ticker via ticker_map
        from src.ticker_map import resolve_us_ticker

        us = resolve_us_ticker(ticker)
        if us != ticker:
            resolved = data_client.get_ticker_news(us, limit=10)
    if not resolved:
        return 0.0, "No news found", ""

    titles = [a.get("title", "") for a in resolved if a.get("title")]
    if not titles:
        return 0.0, "No valid headlines", ""

    headline = titles[0].strip()

    engine = get_sentiment_engine()
    with _native_lock:
        scores = engine.score_batch(titles)
    compounds = [s["compound"] for s in scores]
    avg = sum(compounds) / len(compounds) if compounds else 0.0

    # Scale compound [-1, 1] to [-100, 100]
    normalized = round(avg * 100, 1)
    pos = sum(1 for s in scores if s["label"] == "positive")
    neg = sum(1 for s in scores if s["label"] == "negative")
    reason = f"{len(titles)} headlines, {pos} positive, {neg} negative"
    return normalized, reason, headline


def score_technical(ticker: str) -> tuple[float, str]:
    """Score technical indicators. Returns (score, reasoning)."""
    ohlcv = data_client.get_price_history(ticker, period="6mo")
    if ohlcv.empty or ohlcv.shape[0] < 30:
        return 0.0, "Insufficient price history"

    hist = indicators.compute_indicators(ohlcv)
    sigs = indicators.interpret_signals(hist)
    if not sigs:
        return 0.0, "No signals computed"

    score = 0.0
    reasons = []

    for sig in sigs:
        name = sig["name"]
        signal = sig.get("signal", "")

        if name == "RSI (14)":
            try:
                rsi_val = float(sig["value"])
                if rsi_val <= 30:
                    score += 30  # oversold = bullish
                    reasons.append(f"RSI oversold ({rsi_val:.0f})")
                elif rsi_val >= 70:
                    score -= 30  # overbought = bearish
                    reasons.append(f"RSI overbought ({rsi_val:.0f})")
                else:
                    # Neutral zone: slight positive if <50
                    score += (50 - rsi_val) * 0.3
            except ValueError:
                pass

        if name == "EMA Cross":
            if signal == "Uptrend":
                score += 25
                reasons.append("EMA uptrend")
            elif signal == "Downtrend":
                score -= 25
                reasons.append("EMA downtrend")

        if name == "MACD" and signal:
            if "Bullish" in signal:
                score += 25
                reasons.append(signal)
            elif "Bearish" in signal:
                score -= 25
                reasons.append(signal)

    # Clamp to [-100, 100]
    score = max(-100, min(100, score))
    return round(score, 1), "; ".join(reasons) if reasons else "Neutral"


def score_ml(ticker: str) -> tuple[float, str]:
    """Score ML prediction probability. Returns (score, reasoning)."""
    horizon = 5
    payload = ml_model.load_model(ticker, horizon)
    if payload is None or ml_model.is_stale(ticker, horizon):
        # Train a fresh model
        ohlcv = data_client.get_price_history(ticker, period="2y")
        if ohlcv.empty or ohlcv.shape[0] < 60:
            return 0.0, "Insufficient data for ML"

        feat = features.build_features(ohlcv)
        target = features.build_target(ohlcv["Close"], horizon=horizon)
        feat_clean = feat.dropna(axis=1, how="all")

        mask = target.notna() & feat_clean.notna().all(axis=1)
        X_train = feat_clean.loc[mask]
        y_train = target.loc[mask]

        if len(X_train) < 30:
            return 0.0, "Not enough labeled data"

        try:
            with _native_lock:
                result = ml_model.train(X_train, y_train)
                ml_model.save_model(
                    result["model"],
                    ticker,
                    horizon,
                    metadata={
                        "cv_accuracy": result["cv_accuracy"],
                    },
                )
            model = result["model"]
        except Exception as exc:
            log.warning("ML training failed for %s: %s", ticker, exc)
            return 0.0, f"Training failed: {exc}"
    else:
        model = payload["model"]

    ohlcv = data_client.get_price_history(ticker, period="2y")
    if ohlcv.empty:
        return 0.0, "No price data for prediction"

    feat = features.build_features(ohlcv)
    feat_clean = feat.dropna(axis=1, how="all")
    latest = feat_clean.iloc[[-1]]
    if latest.empty:
        return 0.0, "No valid feature row"

    try:
        with _native_lock:
            pred = ml_model.predict(model, latest.iloc[0])
    except Exception:
        return 0.0, "Prediction failed"

    prob_up = pred["probability_up"]
    # Map P(up) [0, 1] to [-100, +100]
    normalized = round((prob_up - 0.5) * 200, 1)
    reason = f"P(up)={prob_up:.1%}, label={pred['label']}"
    return normalized, reason


def score_analyst(ticker: str) -> tuple[float, str, str]:
    """Score analyst consensus.

    Returns (score, reasoning, breakdown_summary e.g. "15 bull, 0 hold, 0 bear").
    """
    from src.screener import _analyst, rating_label

    data = _analyst(ticker)
    if data is None:
        return 0.0, "No analyst coverage", ""

    data["total"] = (
        data["strong_buy"] + data["buy"] + data["hold"] + data["sell"] + data["strong_sell"]
    )
    total = max(data["total"], 1)
    bull = data["strong_buy"] + data["buy"]
    bear = data["sell"] + data["strong_sell"]
    hold = data["hold"]
    breakdown = f"{bull} bull, {hold} hold, {bear} bear, {total} total"

    # Score: strong_buy=+2, buy=+1, hold=0, sell=-1, strong_sell=-2
    raw = (2 * data["strong_buy"] + data["buy"] - data["sell"] - 2 * data["strong_sell"]) / total
    # Normalize raw [-2, 2] to [-100, 100]
    normalized = round(raw * 50, 1)

    label, _ = rating_label(data)
    reason = f"{label} ({breakdown})"
    return normalized, reason, breakdown


def detect_anomaly(ticker: str) -> tuple[bool, str]:
    """Return (is_flagged, detail_text) for anomalous activity.

    The detail text comes from ``anomaly.summarize_anomalies`` so users can
    see *why* a ticker was flagged, not just that it was.
    """
    ohlcv = data_client.get_price_history(ticker, period="6mo")
    if ohlcv.empty or ohlcv.shape[0] < 30:
        return False, ""

    feat = features.build_features(ohlcv)
    with _native_lock:
        flagged = anomaly.detect_anomalies(feat)
    if flagged.empty:
        return False, ""
    return True, (anomaly.summarize_anomalies(flagged, ticker) or "")


# ---------------------------------------------------------------------------
# Composite score
# ---------------------------------------------------------------------------


def compute_composite(
    ticker: str,
    weights: dict[str, float],
) -> TickerScore:
    """Compute the conviction score for a single ticker."""
    log.info("Scoring %s ...", ticker)

    sentiment_score, sentiment_reason, headline = score_sentiment(ticker)
    technical_score, technical_reason = score_technical(ticker)
    ml_score, ml_reason = score_ml(ticker)
    analyst_score, analyst_reason, analyst_breakdown = score_analyst(ticker)
    anomaly_flag, anomaly_detail = detect_anomaly(ticker)

    composite = (
        weights.get("sentiment", 0.25) * sentiment_score
        + weights.get("technical", 0.20) * technical_score
        + weights.get("ml_pred", 0.30) * ml_score
        + weights.get("analyst", 0.25) * analyst_score
    )

    # Anomaly penalty
    if anomaly_flag:
        composite -= 25

    composite = round(max(-100, min(100, composite)), 1)

    reasoning_parts = [
        f"Sentiment: {sentiment_reason}",
        f"Technical: {technical_reason}",
        f"ML: {ml_reason}",
        f"Analyst: {analyst_reason}",
    ]
    if anomaly_flag:
        reasoning_parts.append("ANOMALY PENALTY: -25")

    return TickerScore(
        ticker=ticker,
        composite=composite,
        sentiment=sentiment_score,
        technical=technical_score,
        ml_pred=ml_score,
        analyst=analyst_score,
        anomaly_flag=anomaly_flag,
        reasoning=" | ".join(reasoning_parts),
        anomaly_detail=anomaly_detail,
        analyst_breakdown=analyst_breakdown,
        top_headline=headline,
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _get_all_tickers() -> list[str]:
    """Return holdings ∪ watchlist, deduplicated."""
    from src import portfolio

    init_db()
    tickers: set[str] = set()

    for acc_data in portfolio.load()["accounts"].values():
        tickers.update(acc_data.get("holdings", {}).keys())

    for t in get_watchlist():
        tickers.add(t)

    return sorted(tickers)


def run_brief(
    tickers: list[str] | None = None,
    workers: int = 5,
    fetch_market: bool = False,
    calendar_days: int = 7,
    fetch_calendar: bool | None = None,
    run_date: date | None = None,
) -> BriefRun:
    """Score every ticker and return a BriefRun.

    Parameters
    ----------
    tickers : override ticker list (default = holdings ∪ watchlist).
    workers : thread pool size for parallel scoring.
    fetch_market : also snapshot index moves + top market news into run.market.
    run_date : override the run date (default: today on the NYSE/TSX clock).
    """
    run_day = run_date or market_calendar.market_today()
    if tickers is None:
        tickers = _get_all_tickers()
        if not tickers:
            remote = fetch_brief_universe()
            if remote:
                log.info(
                    "Local universe empty; scoring %d tickers synced to Supabase.",
                    len(remote),
                )
                tickers = remote
    if not tickers:
        log.warning("No tickers to score.")
        return BriefRun(
            run_date=run_day,
            generated_at=datetime.now(),
            weights_used={},
        )

    weights = load_brief_weights()
    log.info("Scoring %d tickers with weights: %s", len(tickers), weights)

    scores: list[TickerScore] = []
    with ThreadPoolExecutor(max_workers=min(workers, len(tickers))) as pool:
        futures = {pool.submit(compute_composite, t, weights): t for t in tickers}
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                scores.append(future.result())
            except Exception as exc:
                log.error("Failed to score %s: %s", ticker, exc)
                scores.append(
                    TickerScore(
                        ticker=ticker,
                        composite=0.0,
                        reasoning=f"Error: {exc}",
                    )
                )

    scores.sort(key=lambda s: s.composite, reverse=True)

    market = None
    if fetch_market:
        market = fetch_market_overview()

    run = BriefRun(
        run_date=run_day,
        generated_at=datetime.now(),
        weights_used=weights,
        scores=scores,
        tickers=tickers,
        market=market,
    )
    _enrich_run(run)
    if fetch_calendar is None:
        fetch_calendar = fetch_market
    if fetch_calendar:
        try:
            calendar_report = event_calendar.build_calendar(
                tickers, days=calendar_days
            )
            run.events = list(calendar_report.get("events") or [])
            run.calendar_warnings = list(calendar_report.get("warnings") or [])
        except Exception as exc:  # noqa: BLE001 - calendar is best-effort
            log.warning("Calendar events unavailable: %s", exc)
    try:
        persist_price_bars(list(tickers) + list(TRACK_RECORD_BENCHMARKS), period="2y")
    except Exception:
        pass
    try:
        compute_and_store_recommendations(run)
    except Exception:
        pass
    return run


# ---------------------------------------------------------------------------
# Brief enrichment: history deltas, portfolio context, per-ticker details
# ---------------------------------------------------------------------------


def _signal_agreement(s: TickerScore) -> str:
    """Label how much the four component scores agree with each other.

    Low dispersion across components = high confidence; wide spread = the
    signals are pulling in different directions.
    """
    parts = [s.sentiment, s.technical, s.ml_pred, s.analyst]
    active = [p for p in parts if p != 0.0]
    if len(active) < 2:
        return "Low coverage" if not active else "Agreeing"
    spread = statistics.pstdev(active)
    if spread < 15:
        return "High agreement"
    if spread < 35:
        return "Moderate"
    return "Conflicted"


def _get_holdings_map() -> dict[str, dict]:
    """Return {ticker: {"shares": float, "account": str}} for current holdings."""
    from src import portfolio

    holdings: dict[str, dict] = {}
    for acc_name, acc_data in portfolio.load()["accounts"].items():
        for ticker, h in acc_data.get("holdings", {}).items():
            holdings[ticker] = {"shares": h["shares"], "account": acc_name}
    return holdings


def _fetch_prev_run_scores(
    today: date | None = None,
) -> tuple[date | None, dict[str, dict]]:
    """Best-effort fetch of the previous persisted brief run's scores.

    Returns (prev_run_date, {ticker: {"composite": float, "anomaly_flag": bool}}).
    Uses the same PostgREST pattern as ``fetch_brief_universe`` so scoring
    still works when Supabase is not configured or unreachable.
    """
    import httpx

    rest_url, api_key = _supabase_rest_config()
    if not rest_url or not api_key:
        return None, {}

    headers = {"apikey": api_key, "Accept": "application/json"}
    today = (today or market_calendar.market_today()).isoformat()
    try:
        with httpx.Client(timeout=15) as client:
            # Latest persisted run strictly before today.
            resp = client.get(
                f"{rest_url}/{_SUPABASE_TABLE_RUNS}"
                f"?select=id,run_date&run_date=lt.{today}"
                "&order=run_date.desc&limit=1",
                headers=headers,
            )
            resp.raise_for_status()
            rows = resp.json()
            if not rows:
                return None, {}
            prev_date = rows[0].get("run_date")
            prev_id = rows[0].get("id")

            resp = client.get(
                f"{rest_url}/{_SUPABASE_TABLE_SCORES}"
                f"?select=ticker,composite,anomaly_flag&run_id=eq.{prev_id}",
                headers=headers,
            )
            resp.raise_for_status()
            prev: dict[str, dict] = {}
            for r in resp.json():
                ticker = r.get("ticker")
                if ticker:
                    prev[ticker] = {
                        "composite": float(r.get("composite") or 0.0),
                        "anomaly_flag": bool(r.get("anomaly_flag")),
                    }
        if prev_date:
            try:
                prev_dt = date.fromisoformat(str(prev_date))
            except ValueError:
                prev_dt = None
            return prev_dt, prev
    except Exception as exc:
        log.warning("Could not fetch previous brief run: %s", exc)
    return None, {}


def _recommendation(s: TickerScore) -> tuple[str, bool]:
    """Rule-based action hint based on conviction + position size.

    Returns (recommendation_text, overexposed_flag). Pure heuristics — useful
    as a nudge, not financial advice.
    """
    weight = s.portfolio_weight or 0.0
    overexposed = weight >= 20.0
    if s.composite >= 25:
        if overexposed:
            return "Hold — strong conviction but already a large position", True
        return "Add / accumulate", False
    if s.composite <= -25:
        if s.portfolio_weight and s.portfolio_weight > 0:
            return "Reduce / consider trimming", overexposed
        return "Avoid — no position", False
    if overexposed:
        return "Watch — large position, neutral conviction", True
    return "Hold / watch", False


def _score_action(s: TickerScore) -> str:
    """Canonical action for a score, matching the stored recommendation."""
    if s.composite >= 25 and not s.overexposed:
        return "add"
    if s.composite >= 25 and s.overexposed:
        return "hold"
    if s.composite <= -25 and s.portfolio_weight and s.portfolio_weight > 0:
        return "trim"
    if s.composite <= -25:
        return "sell"
    return "hold"


def _enrich_run(run: BriefRun) -> None:
    """Fill in deltas, movers, portfolio context, and per-ticker details.

    Runs after scoring; every step is best-effort and never raises.
    """
    # --- Live prices for all scored tickers ---------------------------------
    scored_tickers = [s.ticker for s in run.scores]
    prices: dict[str, tuple[float, float]] = {}
    if scored_tickers:
        try:
            prices = data_client.get_current_prices_batch(scored_tickers)
        except Exception as exc:
            log.warning("Could not fetch live prices: %s", exc)

    for s in run.scores:
        price, prev_close = prices.get(s.ticker, (0.0, 0.0))
        s.price = round(float(price), 2)
        if price and prev_close:
            s.day_change_pct = round((price - prev_close) / prev_close * 100, 2)
        s.signal_agreement = _signal_agreement(s)

    # --- Portfolio weight / value for holdings ------------------------------
    holdings = _get_holdings_map()
    if holdings:
        try:
            usd_to_cad = data_client.get_usd_to_cad()
        except Exception:
            usd_to_cad = 1.0
        total_value = 0.0
        for t, info in holdings.items():
            price, _ = prices.get(t, (0.0, 0.0))
            multiplier = usd_to_cad if info["account"] == "USD" else 1.0
            info["value"] = info["shares"] * price * multiplier
            total_value += info["value"]
        run.portfolio_total_value = round(total_value, 2)
        if total_value > 0:
            for s in run.scores:
                info = holdings.get(s.ticker)
                if info:
                    s.portfolio_value = round(info["value"], 2)
                    s.portfolio_weight = round(info["value"] / total_value * 100, 2)

    # --- Actionability hints --------------------------------------------------
    for s in run.scores:
        s.recommendation, s.overexposed = _recommendation(s)

    # --- History deltas via the previous persisted run -----------------------
    prev_date, prev = _fetch_prev_run_scores(run.run_date)
    if prev_date is not None and prev:
        run.prev_run_date = prev_date
        prev_ranks = {
            t: i
            for i, t in enumerate(sorted(prev, key=lambda t: prev[t]["composite"], reverse=True))
        }
        current_ranks = {s.ticker: i for i, s in enumerate(run.scores)}
        for rank, s in enumerate(run.scores):
            old = prev.get(s.ticker)
            if old is None:
                s.new_entrant = True
                run.new_entrants.append(s.ticker)
            else:
                s.prev_composite = old["composite"]
                s.score_delta = round(s.composite - old["composite"], 1)
                if old["composite"] is not None:
                    prev_rank = prev_ranks.get(s.ticker)
                    curr_rank = current_ranks[s.ticker]
                    if prev_rank is not None:
                        s.rank_change = prev_rank - curr_rank
                if not old["anomaly_flag"] and s.anomaly_flag:
                    s.anomaly_new = True
                    run.anomaly_flips.append({"ticker": s.ticker, "new": True})

        # Detected in the previous run but absent from ours.
        scored_set = {s.ticker for s in run.scores}
        run.exits = sorted(t for t in prev if t not in scored_set)

        movers = [s for s in run.scores if s.score_delta is not None]
        movers.sort(key=lambda s: abs(s.score_delta or 0.0), reverse=True)
        run.biggest_movers = movers[:5]


# ---------------------------------------------------------------------------
# Market overview (index moves + top market news)
# ---------------------------------------------------------------------------

_INDEX_SYMBOLS = {
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC",
    "TSX 60": "^GSPTSE",
}


def fetch_market_overview() -> dict:
    """Snapshot major index closes and top market news.

    Best-effort: returns {"indices": {..}, "news": [..]} and never raises.
    Used by the nightly brief so the webhook and dashboard can show one line
    of non-stock-dependent context alongside the conviction scores.
    """
    indices: dict = {}
    for name, symbol in _INDEX_SYMBOLS.items():
        try:
            hist = data_client.get_price_history(symbol, period="1mo")
            closes = hist["Close"].dropna()
            if len(closes) >= 2:
                prev, last = closes.iloc[-2], closes.iloc[-1]
                chg_pct = round((last - prev) / prev * 100, 2) if prev else 0.0
                indices[name] = {"close": round(float(last), 2), "chg_pct": chg_pct}
        except Exception as exc:
            log.debug("Could not fetch %s index: %s", name, exc)

    try:
        news = data_client.get_macro_news()
    except Exception as exc:
        log.debug("Could not fetch macro news: %s", exc)
        news = []

    return {"indices": indices, "news": news}


def _event_summary_lines(run: BriefRun) -> list[str]:
    """Compact upcoming event flags for webhook/CLI output."""
    events = getattr(run, "events", None) or []
    if not events:
        return []
    flags = event_calendar.brief_flags(events, limit=8)
    if not flags:
        return []
    return ["**Upcoming Events:**", *[f"  • {line}" for line in flags]]


def _market_summary_lines(run: BriefRun) -> list[str]:
    """One or two text lines summarizing run.market for webhook/CLI output."""
    if not run.market:
        return []
    idx = run.market.get("indices") or {}
    news = run.market.get("news") or []
    lines = [f"**Markets — {run.run_date.isoformat()}**"]
    parts = []
    for name in ("S&P 500", "NASDAQ", "TSX 60"):
        d = idx.get(name)
        if d:
            sign = "+" if d["chg_pct"] >= 0 else ""
            parts.append(f"{name} {sign}{d['chg_pct']:.2f}%")
    if parts:
        lines.append("  " + " · ".join(parts))
    if news:
        headline = (news[0].get("title") or "").strip()
        if headline:
            lines.append(f"  📰 {headline}")
    return lines


# ---------------------------------------------------------------------------
# Persistence to Supabase / Postgres
# ---------------------------------------------------------------------------

_SUPABASE_TABLE_RUNS = "brief_runs"
_SUPABASE_TABLE_SCORES = "ticker_scores"
_SUPABASE_TABLE_WATCHLIST = "watchlist"
_SUPABASE_TABLE_MARKET = "market_overview"
_SUPABASE_TABLE_PORTFOLIO = "portfolio_snapshots"
_SUPABASE_TABLE_PORTFOLIO_ITEMS = "portfolio_snapshot_items"
_SUPABASE_TABLE_TRADE_PLANS = "trade_plans"
_SUPABASE_TABLE_HOLDINGS = "portfolio_holdings"
_SUPABASE_TABLE_ACCOUNTS = "portfolio_accounts"
_SUPABASE_TABLE_TXN = "ledger_transactions"
_SUPABASE_TABLE_LOTS = "ledger_lots"
_SUPABASE_TABLE_DISPOSALS = "ledger_disposals"
_SUPABASE_TABLE_DIVIDENDS = "ledger_dividends"


def _supabase_rest_config() -> tuple[str, str]:
    """Return (rest_url, api_key) used for Supabase REST calls, or ('', '')."""
    import os

    rest_url = os.getenv("DATABASE_REST_URL", "")
    api_key = os.getenv("SUPABASE_PUBLISHABLE_KEY", os.getenv("SUPABASE_ANON_KEY", ""))
    return rest_url, api_key


def fetch_brief_universe() -> list[str]:
    """Return the ticker universe saved by the most recent persisted run.

    Each `brief --persist` uploads the holdings ∪ watchlist it scored, so a
    fresh CI runner with an empty local database can score the same stocks.
    The live Supabase watchlist is merged in so trackers added after the last
    persist are not missed. Returns [] when Supabase REST is not configured.
    """
    import httpx

    rest_url, api_key = _supabase_rest_config()
    if not rest_url or not api_key:
        return []

    headers = {
        "apikey": api_key,
        "Accept": "application/json",
    }
    tickers: list[str] = []
    try:
        with httpx.Client(timeout=15) as client:
            resp = client.get(
                f"{rest_url}/{_SUPABASE_TABLE_RUNS}?select=id,tickers&order=run_date.desc&limit=1",
                headers=headers,
            )
            resp.raise_for_status()
            rows = resp.json()
        if rows:
            tickers = rows[0].get("tickers") or []
            if not tickers and rows[0].get("id") is not None:
                # Legacy rows (pre-tickers column): fall back to the tickers
                # that were actually scored for the most recent run.
                try:
                    with httpx.Client(timeout=15) as client:
                        resp = client.get(
                            f"{rest_url}/{_SUPABASE_TABLE_SCORES}"
                            f"?select=ticker&run_id=eq.{rows[0]['id']}",
                            headers=headers,
                        )
                        resp.raise_for_status()
                        tickers = [r.get("ticker") for r in resp.json() if r.get("ticker")]
                except Exception as exc:
                    log.warning("Could not fetch scores fallback universe: %s", exc)
    except Exception as exc:
        log.warning("Could not fetch brief universe from Supabase: %s", exc)

    # Merge the live remote watchlist so newly-added trackers are not missed.
    live = fetch_brief_watchlist()
    tickers = sorted(set(tickers) | set(live))
    return [t for t in tickers if isinstance(t, str)]


def fetch_trade_plans(run_date: date | str | None = None) -> list[dict]:
    """Return the persisted daily trade plans for *run_date* from Supabase.

    The nightly brief upserts the day's compact trade plans into ``trade_plans``
    keyed by run_date; this read path feeds the trade-plan paper tracker (and
    works on ephemeral CI runners with an empty local ledger).  Best-effort:
    never raises, logs and returns [] when unconfigured or unavailable.
    """
    if run_date is None:
        day = market_calendar.market_today()
    elif isinstance(run_date, datetime):
        day = run_date.date()
    elif isinstance(run_date, date):
        day = run_date
    else:
        try:
            day = date.fromisoformat(str(run_date).strip()[:10])
        except ValueError:
            log.warning("Invalid trade-plan run date: %r", run_date)
            return []
    day_iso = day.isoformat()

    import httpx

    rest_url, api_key = _supabase_rest_config()
    if not rest_url or not api_key:
        log.warning("Supabase REST not configured — cannot fetch trade plans.")
        return []
    try:
        with httpx.Client(timeout=15) as client:
            resp = client.get(
                f"{rest_url}/{_SUPABASE_TABLE_TRADE_PLANS}"
                f"?select=*&run_date=eq.{day_iso}"
                "&order=rank.asc,ticker.asc",
                headers={"apikey": api_key, "Accept": "application/json"},
            )
            resp.raise_for_status()
            rows = resp.json() or []
        if not isinstance(rows, list):
            return []
        return [row for row in rows if isinstance(row, dict)]
    except Exception as exc:
        log.warning("Could not fetch trade plans for %s from Supabase: %s", day_iso, exc)
        return []


def fetch_brief_watchlist() -> list[str]:
    """Return the watchlist currently mirrored in Supabase, or [].

    Best-effort: never raises, logs and returns [] on any failure.
    """
    import httpx

    rest_url, api_key = _supabase_rest_config()
    if not rest_url or not api_key:
        return []

    try:
        with httpx.Client(timeout=15) as client:
            resp = client.get(
                f"{rest_url}/{_SUPABASE_TABLE_WATCHLIST}?select=ticker",
                headers={"apikey": api_key, "Accept": "application/json"},
            )
            resp.raise_for_status()
        return sorted({r["ticker"] for r in resp.json() if r.get("ticker")})
    except Exception as exc:
        log.warning("Could not fetch Supabase watchlist: %s", exc)
        return []


def sync_watchlist_to_supabase(tickers: list[str] | None = None) -> bool:
    """Mirror the local watchlist into Supabase.

    Upserts every supplied ticker and deletes remote rows that no longer exist
    locally (skipped when the local list is empty, so a fresh CI runner cannot
    wipe the shared watchlist). Returns True on success, False on any failure.
    """
    import httpx

    rest_url, api_key = _supabase_rest_config()
    if not rest_url or not api_key:
        log.warning("Supabase REST not configured — skipping watchlist sync.")
        return False

    if tickers is None:
        tickers = get_watchlist()
    tickers = sorted({t.upper().strip() for t in tickers if t and t.strip()})

    headers = {
        "apikey": api_key,
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates",
    }
    try:
        with httpx.Client(timeout=15) as client:
            # Upsert local tickers.
            if tickers:
                resp = client.post(
                    f"{rest_url}/{_SUPABASE_TABLE_WATCHLIST}?on_conflict=ticker",
                    json=[{"ticker": t} for t in tickers],
                    headers=headers,
                )
                resp.raise_for_status()

            # Delete stale remote entries (only when we have a positive list,
            # so an empty local DB in CI cannot wipe the shared watchlist).
            if tickers:
                resp = client.get(
                    f"{rest_url}/{_SUPABASE_TABLE_WATCHLIST}?select=ticker",
                    headers={"apikey": api_key, "Accept": "application/json"},
                )
                resp.raise_for_status()
                remote = {r["ticker"] for r in resp.json() if r.get("ticker")}
                for stale in sorted(remote - set(tickers)):
                    resp = client.delete(
                        f"{rest_url}/{_SUPABASE_TABLE_WATCHLIST}?ticker=eq.{stale}",
                        headers={"apikey": api_key},
                    )
                    resp.raise_for_status()
        log.info("Synced %d watchlist tickers to Supabase.", len(tickers))
        return True
    except Exception as exc:
        log.error("Failed to sync watchlist to Supabase: %s", exc)
        return False


def persist_to_supabase(run: BriefRun, plans: list | None = None) -> bool:
    """Write a BriefRun to Supabase Postgres via REST API.

    *plans* are the TradePlan objects (or dicts) to persist for the dashboard's
    Trade Plans tab.  When omitted they are rebuilt from the persisted snapshot
    context, which also covers CI runs with an empty local ledger.

    Returns True on success. Falls back gracefully if DATABASE_URL is missing.
    """
    import os
    import httpx

    db_url = os.getenv("DATABASE_URL", "")
    if not db_url:
        log.warning("DATABASE_URL not set — skipping Supabase persist.")
        return False

    # Use Supabase REST API (PostgREST) to insert rows with upsert semantics.
    # Requires DATABASE_REST_URL (e.g. https://<ref>.supabase.co/rest/v1)
    # and a project API key.  Prefer the new publishable key
    # (sb_publishable_...), falling back to the legacy anon key.
    rest_url, api_key = _supabase_rest_config()
    if not rest_url:
        log.warning("DATABASE_REST_URL not set — cannot persist via REST.")
        return False
    if not api_key:
        log.warning("Supabase API key not set — cannot persist via REST.")
        return False

    # NOTE: send the key on the `apikey` header ONLY.  New-style publishable
    # keys (sb_publishable_...) are not JWTs and are rejected if also passed
    # on the `Authorization: Bearer` header.
    headers = {
        "apikey": api_key,
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates",
    }

    run_payload = {
        "run_date": run.run_date.isoformat(),
        "generated_at": run.generated_at.isoformat(),
        "weights_used": run.weights_used,
        "tickers": run.tickers or [],
    }

    try:
        with httpx.Client(timeout=30) as client:
            # Upsert run, return the row so we get the run_id for the scores.
            resp = client.post(
                f"{rest_url}/{_SUPABASE_TABLE_RUNS}?on_conflict=run_date",
                json=run_payload,
                headers={
                    **headers,
                    "Prefer": "resolution=merge-duplicates,return=representation",
                },
            )
            resp.raise_for_status()
            rows = resp.json()
            run_id = rows[0]["id"] if rows else None
            if run_id is None:
                log.error("Could not determine run_id from Supabase response.")
                return False

            score_payloads = [
                {
                    "run_id": run_id,
                    "ticker": s.ticker,
                    "composite": s.composite,
                    "sentiment": s.sentiment,
                    "technical": s.technical,
                    "ml_pred": s.ml_pred,
                    "analyst": s.analyst,
                    "anomaly_flag": s.anomaly_flag,
                    "reasoning": s.reasoning,
                    "price": s.price or None,
                    "day_change_pct": s.day_change_pct or None,
                    "top_headline": s.top_headline or None,
                    "analyst_breakdown": s.analyst_breakdown or None,
                    "signal_agreement": s.signal_agreement or None,
                    "anomaly_detail": s.anomaly_detail or None,
                    "portfolio_weight": s.portfolio_weight or None,
                    "recommendation": s.recommendation or None,
                }
                for s in run.scores
            ]

            # Upsert scores in batches of 50
            for i in range(0, len(score_payloads), 50):
                batch = score_payloads[i : i + 50]
                resp = client.post(
                    f"{rest_url}/{_SUPABASE_TABLE_SCORES}?on_conflict=run_id,ticker",
                    json=batch,
                    headers=headers,
                )
                resp.raise_for_status()

            # Mirror the day's recommendations too.  The track record writes
            # outcome_1d/7d/30d back onto these rows; without them the JSON
            # outcome fields would have nothing to attach to.
            recommendation_payloads = [
                {
                    "run_id": run_id,
                    "ticker": s.ticker,
                    "action": _score_action(s),
                    "score": s.composite,
                    "rationale": {
                        "reasoning": s.reasoning,
                        "components": {
                            "sentiment": s.sentiment,
                            "technical": s.technical,
                            "ml": s.ml_pred,
                            "analyst": s.analyst,
                        },
                    },
                    "constraints": {
                        "overexposed": s.overexposed,
                        "portfolio_weight": s.portfolio_weight,
                    },
                }
                for s in run.scores
            ]
            try:
                for i in range(0, len(recommendation_payloads), 50):
                    batch = recommendation_payloads[i : i + 50]
                    resp = client.post(
                        f"{rest_url}/recommendations?on_conflict=run_id,ticker",
                        json=batch,
                        headers=headers,
                    )
                    resp.raise_for_status()
            except Exception as exc:
                log.warning("Could not mirror recommendations: %s", exc)

            # Upsert the market overview (indices + top news) for this date.
            if run.market:
                market_payload = {
                    "run_date": run.run_date.isoformat(),
                    "indices": run.market.get("indices") or {},
                    "news": run.market.get("news") or [],
                    "generated_at": run.generated_at.isoformat(),
                }
                resp = client.post(
                    f"{rest_url}/{_SUPABASE_TABLE_MARKET}?on_conflict=run_date",
                    json=market_payload,
                    headers=headers,
                )
                resp.raise_for_status()

            # Persist the live portfolio snapshot as normalized rows so CI /
            # newsletter jobs can render portfolio status without a local DB.
            # Best-effort: failures here never fail the brief persist itself.
            # The snapshot is upserted on run_date (same-day re-runs overwrite
            # via on_conflict=run_date). When neither the local DB nor the
            # remote portfolio_holdings/accounts (or snapshot history) have an
            # allocation, we skip the snapshot and warn — a $0 row would hide
            # the real allocation and break the newsletter/email (see 2026-09-25
            # zero snapshot). Seed once from your machine after adding holdings:
            #   python main.py brief --persist
            snap_for_plans = None
            try:
                snap = _load_portfolio_snapshot(client, rest_url, headers)
                if snap is None:
                    log.warning(
                        "No portfolio holdings found locally or in Supabase "
                        "(portfolio_holdings/accounts + snapshot history empty) — "
                        "snapshot not created. Add holdings locally (add-stock / "
                        "update-cash) then run `python main.py brief --persist` "
                        "once from your machine to seed Supabase."
                    )
                else:
                    _persist_portfolio_snapshot(client, rest_url, headers, run_id, run, snap)
                    snap_for_plans = snap
            except Exception as exc:
                log.warning("Could not persist portfolio snapshot: %s", exc)

            # Persist the day's compact trade plans (entry/stop/targets/size)
            # so the dashboard can show P0.2 by run_date.  Best-effort: a plan
            # or table failure must never fail the brief persist itself.
            if snap_for_plans is not None:
                try:
                    plan_list = (
                        list(plans)
                        if plans is not None
                        else _build_plans_for_snapshot(run, snap_for_plans)
                    )
                    _persist_trade_plans(
                        client, rest_url, headers, run, run_id, plan_list
                    )
                except Exception as exc:
                    log.warning("Could not persist trade plans: %s", exc)

            # Mirror daily price bars so outcome evaluation and the dashboard
            # share one stored history (previously price_bars_daily was never
            # written by the Python app).
            try:
                persist_price_bars_to_supabase(run.tickers or [s.ticker for s in run.scores])
            except Exception as exc:
                log.warning("Could not mirror price bars to Supabase: %s", exc)

        log.info(
            "Persisted brief run (id=%s) for %s with %d tickers.",
            run_id,
            run.run_date,
            len(run.scores),
        )
        return True

    except Exception as exc:
        log.error("Failed to persist brief run: %s", exc)
        return False


def _persist_portfolio_snapshot(client, rest_url, headers, run_id, run, snap: dict) -> None:
    """Write the portfolio snapshot (aggregate + items) and current holdings."""
    _upsert_portfolio_snapshot_row(client, rest_url, headers, run_id, run, snap)
    _upsert_portfolio_holdings(client, rest_url, headers, snap)
    _upsert_ledger(client, rest_url, headers, snap)


def _build_plans_for_snapshot(run: BriefRun, snap: dict) -> list:
    """Build the day's brief trade plans against a persisted snapshot context."""
    try:
        from src import planning

        ctx = planning.build_context(snap)
        return planning.plans_for_brief(run, limit=5, context=ctx)
    except Exception as exc:
        log.warning("Could not build trade plans for persist: %s", exc)
        return []


def _trade_plan_payload(plan, run: BriefRun, run_id: int, rank: int) -> dict:
    """Serialize one TradePlan (or mapping) for the Supabase trade_plans row."""
    data = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)

    def _num(key: str):
        value = data.get(key)
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _int(key: str):
        value = data.get(key)
        if value is None or value == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _json_list(key: str) -> list:
        value = data.get(key)
        if value is None:
            return []
        if isinstance(value, list):
            return [str(v) for v in value]
        if isinstance(value, str):
            return [value] if value.strip() else []
        return [str(value)]

    return {
        "run_id": run_id,
        "run_date": run.run_date.isoformat(),
        "rank": rank,
        "ticker": str(data.get("ticker") or "").upper(),
        "action": data.get("action"),
        "price": _num("price"),
        "currency": data.get("currency"),
        "entry_low": _num("entry_low"),
        "entry_high": _num("entry_high"),
        "stop": _num("stop"),
        "stop_basis": data.get("stop_basis"),
        "target_1": _num("target_1"),
        "target_2": _num("target_2"),
        "target_basis": data.get("target_basis"),
        "risk_per_share": _num("risk_per_share"),
        "rr": _num("rr"),
        "suggested_shares": _int("suggested_shares") or 0,
        "suggested_value_cad": _num("suggested_value_cad") or 0.0,
        "risk_cad": _num("risk_cad") or 0.0,
        "risk_budget_cad": _num("risk_budget_cad") or 0.0,
        "current_shares": _num("current_shares") or 0.0,
        "current_value_cad": _num("current_value_cad") or 0.0,
        "current_weight_pct": _num("current_weight_pct") or 0.0,
        "sector": data.get("sector") or None,
        "sector_exposure_pct": _num("sector_exposure_pct") or 0.0,
        "conviction": _num("conviction"),
        "earnings_date": data.get("earnings_date") or None,
        "earnings_in_days": _int("earnings_in_days"),
        "reason": data.get("reason") or None,
        "invalidation": data.get("invalidation") or None,
        "tax_note": data.get("tax_note") or None,
        "warnings": _json_list("warnings"),
        "notes": _json_list("notes"),
        "accepted": bool(data.get("accepted", True)),
        "data_warning": data.get("data_warning") or None,
        "generated_at": run.generated_at.isoformat(),
    }


def _persist_trade_plans(
    client,
    rest_url: str,
    headers: dict,
    run: BriefRun,
    run_id: int,
    plans: list,
) -> None:
    """Upsert the day's trade plans and prune tickers no longer planned."""
    payloads = []
    for rank, plan in enumerate(plans or [], 1):
        payload = _trade_plan_payload(plan, run, run_id, rank)
        if payload["ticker"]:
            payloads.append(payload)
    if not payloads:
        # A same-day rerun that yields no plans must not leave yesterday's
        # stale plan set behind for this run.
        resp = client.delete(
            f"{rest_url}/{_SUPABASE_TABLE_TRADE_PLANS}?run_id=eq.{run_id}",
            headers=headers,
        )
        resp.raise_for_status()
        log.info("No trade plans to persist for %s.", run.run_date)
        return
    upsert_headers = {**headers, "Prefer": "resolution=merge-duplicates"}
    for i in range(0, len(payloads), 50):
        batch = payloads[i : i + 50]
        resp = client.post(
            f"{rest_url}/{_SUPABASE_TABLE_TRADE_PLANS}?on_conflict=run_id,ticker",
            json=batch,
            headers=upsert_headers,
        )
        resp.raise_for_status()
    kept = ",".join(p["ticker"] for p in payloads)
    resp = client.delete(
        f"{rest_url}/{_SUPABASE_TABLE_TRADE_PLANS}"
        f"?run_id=eq.{run_id}&ticker=not.in.({kept})",
        headers=headers,
    )
    resp.raise_for_status()


def _load_portfolio_snapshot(client, rest_url, headers) -> dict | None:
    """Snapshot to persist: live local one when holdings exist, else rebuild
    from the remote portfolio tables + live prices (the CI path).

    Falls back to the most recent non-empty portfolio_snapshot_items when
    portfolio_holdings/accounts are empty (e.g. after an accidental wipe or
    fresh CI runner before the first local --persist seed). This ensures the
    nightly brief always knows the allocation and never persists a $0 snapshot.
    """
    try:
        from src import portfolio

        snap = portfolio.snapshot()
    except Exception:
        snap = None
    if snap and (snap["rows"] or snap["cash"] or snap["invested"]):
        return snap
    try:
        remote = _remote_derived_snapshot(client, rest_url, headers)
        if remote is not None:
            return remote
    except Exception as exc:
        log.warning("Could not rebuild portfolio snapshot from Supabase: %s", exc)
    # Last resort: rebuild from the most recent portfolio_snapshot that had
    # holdings (covers the case where portfolio_holdings was wiped but
    # snapshot history still has allocation).
    try:
        fallback = _snapshot_from_last_remote_snapshot(client, rest_url, headers)
        if fallback is not None:
            log.info(
                "Rebuilt portfolio snapshot from last history (%d holdings).", len(fallback["rows"])
            )
            return fallback
    except Exception as exc:
        log.warning("Could not fallback to last snapshot: %s", exc)
    return None


def _remote_baseline_from_history(client, rest_url, headers) -> tuple[float, float] | None:
    """Recover (cash_cad, initial_cad) from the last trustworthy snapshot row.

    ``portfolio_accounts`` can be empty in Supabase while ``portfolio_holdings``
    is populated (e.g. an older sync, or a runner whose local DB had positions
    but the accounts mirror never landed). Without initial_cash the all-time
    return degrades to ``net_worth - 0``, which reported the whole portfolio as
    an all-time gain (see 2026-09-25/28/29 snapshots: all_time_cad == net_worth).
    The newest snapshot row with both cash and a real all-time figure is used
    to back out the baseline: ``initial = net_worth - all_time_cad``.

    Returns None when no usable history exists.
    """
    try:
        resp = client.get(
            f"{rest_url}/{_SUPABASE_TABLE_PORTFOLIO}"
            "?select=run_date,net_worth_cad,cash_cad,all_time_cad"
            "&order=run_date.desc&limit=20",
            headers=headers,
        )
        resp.raise_for_status()
    except Exception:
        return None
    for row in resp.json() or []:
        cash = float(row.get("cash_cad") or 0.0)
        net = float(row.get("net_worth_cad") or 0.0)
        all_time = float(row.get("all_time_cad") or 0.0)
        # A row with no cash or all_time == net_worth means the baseline was
        # missing when it was written; such rows cannot seed a baseline.
        if cash <= 0 or not net or all_time == 0.0 or all_time >= net:
            continue
        return cash, net - all_time
    return None


def _all_time(net_worth: float, initial: float) -> tuple[float, float]:
    """(all_time_cad, all_time_pct) — never reports net worth as a gain."""
    if initial <= 0:
        return 0.0, 0.0
    return net_worth - initial, (net_worth - initial) / initial * 100


def _remote_derived_snapshot(client, rest_url, headers) -> dict | None:
    """Rebuild the current portfolio snapshot from the remote tables.

    Used by CI (no local DB): pulls ``portfolio_accounts`` (cash + initial
    balances) and ``portfolio_holdings`` (shares + cost basis) synced by a
    local ``--persist``, fetches live prices, and computes the same dict shape
    as ``portfolio.snapshot()``. Returns None when nothing is mirrored yet.

    When the accounts mirror is missing, the cash/initial baseline is recovered
    from snapshot history so cash and all-time return stay accurate.
    """
    from src import data_client

    resp = client.get(
        f"{rest_url}/{_SUPABASE_TABLE_ACCOUNTS}?select=account,cash,initial_cash",
        headers=headers,
    )
    resp.raise_for_status()
    accounts = resp.json()
    resp = client.get(
        f"{rest_url}/{_SUPABASE_TABLE_HOLDINGS}?select=account,ticker,shares,avg_price",
        headers=headers,
    )
    resp.raise_for_status()
    holdings = resp.json()
    if not accounts and not holdings:
        return None

    # A mirror wiped by an older CI run can still have account rows, but with
    # cash and initial_cash both zeroed, while every holding was pruned. That
    # is not a genuine cash-only portfolio: returning a cash-only snapshot
    # would persist ``invested == 0`` forever. Signal "unknown" so the caller
    # can rebuild the holdings from the last snapshot that still had them.
    if (
        not holdings
        and accounts
        and all(
            float(a.get("cash") or 0.0) <= 0 and float(a.get("initial_cash") or 0.0) <= 0
            for a in accounts
        )
    ):
        log.warning(
            "portfolio_accounts/holdings mirror is empty and zeroed — "
            "falling back to snapshot history for holdings."
        )
        return None

    fx = data_client.get_usd_to_cad()
    prices = data_client.get_current_prices_batch([h["ticker"] for h in holdings])

    grand = {"value": 0.0, "cost": 0.0, "cash": 0.0, "initial": 0.0, "day_chg": 0.0}
    rows: list[dict] = []
    for h in holdings:
        acc = h["account"]
        multiplier = fx if acc == "USD" else 1.0
        live, prev = prices.get(h["ticker"], (0.0, 0.0))
        cost = float(h["shares"]) * float(h["avg_price"])
        value = float(h["shares"]) * live if live else cost
        day_chg = (live - prev) * float(h["shares"]) if prev else 0.0
        ret = value - cost
        rows.append(
            {
                "ticker": h["ticker"],
                "account": acc,
                "shares": float(h["shares"]),
                "avg_price": float(h["avg_price"]),
                "price": live,
                "day_pct": ((live - prev) / prev * 100) if (prev and live) else 0.0,
                "day_chg_cad": day_chg * multiplier,
                "value_cad": value * multiplier,
                "return_pct": (ret / cost * 100) if cost else 0.0,
                "return_cad": ret * multiplier,
            }
        )
        grand["value"] += value * multiplier
        grand["cost"] += cost * multiplier
        grand["day_chg"] += day_chg * multiplier

    for a in accounts:
        multiplier = fx if a["account"] == "USD" else 1.0
        grand["cash"] += float(a["cash"]) * multiplier
        grand["initial"] += float(a["initial_cash"]) * multiplier

    # Holdings mirrored but accounts not: recover cash/initial from history.
    if grand["initial"] <= 0:
        baseline = _remote_baseline_from_history(client, rest_url, headers)
        if baseline:
            cash, initial = baseline
            log.warning(
                "portfolio_accounts has no initial_cash — recovered baseline "
                "cash=%.2f initial=%.2f from snapshot history.",
                cash,
                initial,
            )
            grand["cash"] = cash
            grand["initial"] = initial

    net_worth = grand["value"] + grand["cash"]
    if not (rows or grand["cash"]):
        return None
    all_time_cad, all_time_pct = _all_time(net_worth, grand["initial"])
    return {
        "rows": sorted(rows, key=lambda r: r["value_cad"], reverse=True),
        "net_worth": net_worth,
        "invested": grand["value"],
        "cash": grand["cash"],
        "cost": grand["cost"],
        "day_chg": grand["day_chg"],
        "day_pct": (grand["day_chg"] / (grand["value"] - grand["day_chg"]) * 100)
        if (grand["value"] - grand["day_chg"]) > 0
        else 0.0,
        "return_pct": (grand["value"] - grand["cost"]) / grand["cost"] * 100
        if grand["cost"]
        else 0.0,
        "return_cad": grand["value"] - grand["cost"],
        "all_time_pct": all_time_pct,
        "all_time_cad": all_time_cad,
        "fx_usd_cad": fx,
    }


def _snapshot_from_last_remote_snapshot(client, rest_url, headers) -> dict | None:
    """Rebuild a snapshot from the most recent non-empty portfolio_snapshot.

    Queries portfolio_snapshots ordered by run_date desc and inspects their
    snapshot_items until one with holdings is found, then re-prices those
    holdings with live prices. Used when portfolio_holdings/accounts are empty
    but history exists (e.g. after a wipe). Returns None if no history.
    """
    from src import data_client

    # Find the latest snapshot that had holdings (or cash) — skip pure $0 rows
    # like the 2026-09-25 zero snapshot created before this fallback existed.
    try:
        resp = client.get(
            f"{rest_url}/{_SUPABASE_TABLE_PORTFOLIO}"
            "?select=id,run_date,net_worth_cad,invested_cad,cash_cad,cost_cad,"
            "day_change_cad,day_pct,return_pct,return_cad,all_time_pct,"
            "all_time_cad,fx_usd_cad&order=run_date.desc&limit=10",
            headers={"apikey": headers.get("apikey", ""), "Accept": "application/json"},
        )
        resp.raise_for_status()
        candidates = resp.json() or []
    except Exception:
        return None

    for row in candidates:
        if not row.get("id"):
            continue
        # Skip empty $0 snapshots
        if not row.get("invested_cad") and not row.get("cash_cad"):
            # Check if its items are also empty before skipping; an empty
            # invested but non-empty items would still be valid.
            try:
                r2 = client.get(
                    f"{rest_url}/{_SUPABASE_TABLE_PORTFOLIO_ITEMS}"
                    f"?select=ticker&snapshot_id=eq.{row['id']}&limit=1",
                    headers={"apikey": headers.get("apikey", ""), "Accept": "application/json"},
                )
                r2.raise_for_status()
                if not r2.json():
                    continue
            except Exception:
                continue
        # Fetch full holdings for this candidate snapshot
        try:
            r = client.get(
                f"{rest_url}/{_SUPABASE_TABLE_PORTFOLIO_ITEMS}"
                f"?select=ticker,account,shares,avg_price&snapshot_id=eq.{row['id']}",
                headers={"apikey": headers.get("apikey", ""), "Accept": "application/json"},
            )
            r.raise_for_status()
            items = r.json() or []
        except Exception:
            continue
        if not items:
            continue
        # Re-price holdings with live prices, reusing the same math as
        # _remote_derived_snapshot but sourcing shares/avg_price from history.
        holdings = [
            {
                "account": it.get("account", "CAD"),
                "ticker": it["ticker"],
                "shares": float(it["shares"]),
                "avg_price": float(it.get("avg_price") or 0),
            }
            for it in items
            if it.get("ticker")
        ]
        if not holdings:
            continue
        try:
            fx = data_client.get_usd_to_cad()
            prices = data_client.get_current_prices_batch([h["ticker"] for h in holdings])
        except Exception:
            return None
        grand = {
            "value": 0.0,
            "cost": 0.0,
            "cash": float(row.get("cash_cad") or 0.0),
            "initial": 0.0,
            "day_chg": 0.0,
        }
        # initial_cash fallback: if snapshot row has it, use it; else 0
        # For history we don't have initial_cash separately, so all_time will be
        # recomputed from cash+value - initial, which may be 0 -> 0% (acceptable).
        # Try to fetch portfolio_accounts for initial if available.
        try:
            ar = client.get(
                f"{rest_url}/{_SUPABASE_TABLE_ACCOUNTS}?select=account,initial_cash",
                headers={"apikey": headers.get("apikey", ""), "Accept": "application/json"},
            )
            ar.raise_for_status()
            for a in ar.json() or []:
                mult = fx if a.get("account") == "USD" else 1.0
                grand["initial"] += float(a.get("initial_cash") or 0) * mult
        except Exception:
            pass
        rows: list[dict] = []
        for h in holdings:
            mult = fx if h["account"] == "USD" else 1.0
            live, prev = prices.get(h["ticker"], (0.0, 0.0))
            cost = h["shares"] * h["avg_price"]
            value = h["shares"] * live if live else cost
            day_chg = (live - prev) * h["shares"] if prev else 0.0
            ret = value - cost
            rows.append(
                {
                    "ticker": h["ticker"],
                    "account": h["account"],
                    "shares": h["shares"],
                    "avg_price": h["avg_price"],
                    "price": live,
                    "day_pct": ((live - prev) / prev * 100) if (prev and live) else 0.0,
                    "day_chg_cad": day_chg * mult,
                    "value_cad": value * mult,
                    "return_pct": (ret / cost * 100) if cost else 0.0,
                    "return_cad": ret * mult,
                }
            )
            grand["value"] += value * mult
            grand["cost"] += cost * mult
            grand["day_chg"] += day_chg * mult
        grand["cash"] = float(row.get("cash_cad") or grand["cash"])
        if grand["cash"] <= 0:
            baseline = _remote_baseline_from_history(client, rest_url, headers)
            if baseline:
                grand["cash"] = baseline[0]
        net_worth = grand["value"] + grand["cash"]
        if grand["initial"] <= 0:
            grand["initial"] = float(row.get("net_worth_cad") or 0) - float(
                row.get("all_time_cad") or 0
            )
        all_time_cad, all_time_pct = _all_time(net_worth, grand["initial"])
        return {
            "rows": sorted(rows, key=lambda r: r["value_cad"], reverse=True),
            "net_worth": net_worth,
            "invested": grand["value"],
            "cash": grand["cash"],
            "cost": grand["cost"],
            "day_chg": grand["day_chg"],
            "day_pct": (grand["day_chg"] / (grand["value"] - grand["day_chg"]) * 100)
            if (grand["value"] - grand["day_chg"]) > 0
            else 0.0,
            "return_pct": (grand["value"] - grand["cost"]) / grand["cost"] * 100
            if grand["cost"]
            else 0.0,
            "return_cad": grand["value"] - grand["cost"],
            "all_time_pct": all_time_pct,
            "all_time_cad": all_time_cad,
            "fx_usd_cad": fx,
        }
    return None


def _upsert_portfolio_snapshot_row(client, rest_url, headers, run_id, run, snap: dict) -> None:
    """Upsert the aggregate snapshot row (one per run_date), then its items.

    Same-day re-runs overwrite the existing row instead of creating a second
    entry; items are upserted and stale tickers pruned to match the new set.
    """
    payload = {
        "run_id": run_id,
        "run_date": run.run_date.isoformat(),
        "net_worth_cad": snap["net_worth"],
        "invested_cad": snap["invested"],
        "cash_cad": snap["cash"],
        "cost_cad": snap["cost"],
        "day_change_cad": snap["day_chg"],
        "day_pct": snap["day_pct"],
        "return_pct": snap["return_pct"],
        "return_cad": snap["return_cad"],
        "all_time_pct": snap["all_time_pct"],
        "all_time_cad": snap["all_time_cad"],
        "fx_usd_cad": snap["fx_usd_cad"],
        "generated_at": run.generated_at.isoformat(),
    }
    # One row per run_date: re-running the same day (local or CI) updates the
    # row in place (same id) rather than inserting a duplicate.
    resp = client.post(
        f"{rest_url}/{_SUPABASE_TABLE_PORTFOLIO}?on_conflict=run_date",
        json=payload,
        headers={
            **headers,
            "Prefer": "resolution=merge-duplicates,return=representation",
        },
    )
    resp.raise_for_status()
    rows = resp.json()
    snap_id = rows[0]["id"] if rows else None
    if snap_id is None:
        raise RuntimeError("Could not determine snapshot id from Supabase response.")

    items = [
        {
            "snapshot_id": snap_id,
            "ticker": r["ticker"],
            "account": r["account"],
            "shares": r["shares"],
            "avg_price": r["avg_price"],
            "price": r["price"] or None,
            "day_change_pct": r["day_pct"] or None,
            "day_change_cad": r["day_chg_cad"],
            "value_cad": r["value_cad"],
            "return_pct": r["return_pct"],
            "return_cad": r["return_cad"],
        }
        for r in snap["rows"]
    ]
    for i in range(0, len(items), 50):
        batch = items[i : i + 50]
        if not batch:
            continue
        resp = client.post(
            f"{rest_url}/{_SUPABASE_TABLE_PORTFOLIO_ITEMS}?on_conflict=snapshot_id,account,ticker",
            json=batch,
            headers=headers,
        )
        resp.raise_for_status()

    # Prune items from this snapshot that are no longer held, so a same-day
    # overwrite never leaves stale positions behind. Note: the in-list must be
    # comma-joined, unquoted and free of whitespace — PostgREST parses quoted
    # or space-padded in()/not.in() values incorrectly (each element would
    # silently fail to match and get deleted).
    kept = ",".join(r["ticker"] for r in snap["rows"])
    if kept:
        resp = client.delete(
            f"{rest_url}/{_SUPABASE_TABLE_PORTFOLIO_ITEMS}"
            f"?snapshot_id=eq.{snap_id}&ticker=not.in.({kept})",
            headers=headers,
        )
        resp.raise_for_status()


def _upsert_portfolio_holdings(client, rest_url, headers, snap: dict) -> None:
    """Mirror current accounts + positions (portfolio of record) and prune stale.

    Skips sync entirely when the local DB has no real accounts (e.g. a fresh
    CI runner) so the nightly brief cannot wipe the remote portfolio mirror
    that was populated from a previous local ``--persist``.

    ``portfolio.load()`` fabricates placeholder ``USD``/``CAD`` accounts when
    the local DB is empty. Those placeholders are not a portfolio of record:
    mirroring them zeroed the remote cash/initial baseline and the pruning
    pass deleted every mirrored holding, so the next CI run rebuilt a
    cash-only (``invested == 0``) snapshot. Check the real ``account`` table
    instead of trusting ``load()``'s defaults.
    """
    from src import portfolio
    from src.paper import real_accounts

    init_db()

    if not real_accounts():
        # Fresh CI runner: never write placeholder zero accounts and never
        # prune the remote holdings. If a snapshot was rebuilt from history,
        # re-seed holdings only (no deletes, no account writes) so the mirror
        # can recover.
        if snap.get("rows"):
            log.info(
                "No local accounts but snapshot has %d holdings — seeding remote holdings from snapshot.",
                len(snap["rows"]),
            )
            holdings_payload = [
                {
                    "account": r["account"],
                    "ticker": r["ticker"],
                    "shares": r["shares"],
                    "avg_price": r["avg_price"],
                    "currency": r.get("currency"),
                    "cost_basis_cad": float(r.get("value_cad") or 0.0)
                    - float(r.get("return_cad") or 0.0),
                }
                for r in snap["rows"]
            ]
            for i in range(0, len(holdings_payload), 50):
                batch = holdings_payload[i : i + 50]
                resp = client.post(
                    f"{rest_url}/{_SUPABASE_TABLE_HOLDINGS}?on_conflict=account,ticker",
                    json=batch,
                    headers=headers,
                )
                resp.raise_for_status()
        else:
            log.info(
                "No local accounts/holdings to sync — skipping portfolio holdings mirror (CI)."
            )
        return

    fx = float(snap.get("fx_usd_cad") or 1.0)
    local = [
        {
            "account": acc_name,
            "ticker": ticker,
            "shares": h["shares"],
            "avg_price": h["avg_price"],
            "currency": h.get("currency"),
            "cost_basis_cad": h.get("cost_basis", 0.0)
            * (fx if acc_data.get("currency") == "USD" else 1.0),
        }
        for acc_name, acc_data in portfolio.load()["accounts"].items()
        for ticker, h in acc_data.get("holdings", {}).items()
    ]
    accounts = [
        {
            "account": acc_name,
            "cash": acc_data.get("cash", 0.0),
            "initial_cash": acc_data.get("initial_cash", 0.0),
        }
        for acc_name, acc_data in portfolio.load()["accounts"].items()
    ]

    for i in range(0, len(local), 50):
        batch = local[i : i + 50]
        resp = client.post(
            f"{rest_url}/{_SUPABASE_TABLE_HOLDINGS}?on_conflict=account,ticker",
            json=batch,
            headers=headers,
        )
        resp.raise_for_status()

    for i in range(0, len(accounts), 50):
        batch = accounts[i : i + 50]
        resp = client.post(
            f"{rest_url}/{_SUPABASE_TABLE_ACCOUNTS}?on_conflict=account",
            json=batch,
            headers=headers,
        )
        resp.raise_for_status()

    # Remove positions that no longer exist locally (sold / removed).
    resp = client.get(f"{rest_url}/{_SUPABASE_TABLE_HOLDINGS}?select=account", headers=headers)
    resp.raise_for_status()
    remote_accounts = {r.get("account") for r in resp.json()}
    local_accounts = {r["account"] for r in local}
    for acc in sorted(remote_accounts | local_accounts):
        kept = [r["ticker"] for r in local if r["account"] == acc]
        query = f"{rest_url}/{_SUPABASE_TABLE_HOLDINGS}?account=eq.{acc}"
        if kept:
            query += f"&ticker=not.in.({','.join(kept)})"
        resp = client.delete(query, headers=headers)
        resp.raise_for_status()

    # Remove accounts that no longer exist locally.
    resp = client.get(f"{rest_url}/{_SUPABASE_TABLE_ACCOUNTS}?select=account", headers=headers)
    resp.raise_for_status()
    remote_acc_names = {r.get("account") for r in resp.json()}
    local_acc_names = {a["account"] for a in accounts}
    for acc_ in sorted(remote_acc_names - local_acc_names):
        resp = client.delete(
            f"{rest_url}/{_SUPABASE_TABLE_ACCOUNTS}?account=eq.{acc_}",
            headers=headers,
        )
        resp.raise_for_status()


def _upsert_ledger(client, rest_url, headers, snap: dict) -> None:
    """Mirror the append-only ledger (txn, lots, disposals, dividends).

    Rows use deterministic ``ledger_id`` values so repeated brief runs upsert
    instead of duplicating history.  Skipped entirely when the local DB has no
    accounts (fresh CI runner), so it can never wipe the remote mirror.
    """
    from src.ledger import Ledger
    from src.paper import is_paper_kind, real_accounts

    init_db()
    accounts = real_accounts()
    if not accounts:
        log.info("No local accounts — skipping ledger mirror (CI).")
        return

    ledger = Ledger()
    fx = float(snap.get("fx_usd_cad") or 1.0)

    def _num(value):
        return float(value) if value is not None else None

    def _account_fx(account) -> float:
        return fx if account.currency.upper() == "USD" else 1.0

    def _push(table: str, payloads: list[dict]) -> None:
        for start in range(0, len(payloads), 50):
            batch = payloads[start : start + 50]
            resp = client.post(
                f"{rest_url}/{table}?on_conflict=ledger_id",
                json=batch,
                headers=headers,
            )
            resp.raise_for_status()

    txn_payloads = [
        {
            "ledger_id": f"{txn.account.name}:txn:{txn.id}",
            "account": txn.account.name,
            "external_id": txn.external_id,
            "trade_date": txn.trade_date,
            "type": txn.type,
            "ticker": txn.instrument.symbol if txn.instrument else None,
            "quantity": _num(from_micros(txn.quantity_micros)),
            "price": _num(from_cents(txn.price_cents)),
            "fee": _num(from_cents(txn.fee_cents)),
            "gross": _num(from_cents(txn.gross_cents)),
            "currency": txn.currency,
            "fx_rate": _num(from_e8(txn.fx_rate_e8)),
            "cash_delta": _num(from_cents(txn.cash_delta_cents)),
            "transfer_group_id": txn.transfer_group_id,
            "note": txn.note,
            "created_at": txn.created_at,
        }
        for txn in ledger.get_transactions()
        if not is_paper_kind(txn.account.kind)
    ]
    _push(_SUPABASE_TABLE_TXN, txn_payloads)

    lot_payloads = []
    for lot in ledger.get_lots(open_only=False):
        if is_paper_kind(lot.account.kind):
            continue
        lot_fx = _account_fx(lot.account)
        lot_payloads.append(
            {
                "ledger_id": f"{lot.account.name}:lot:{lot.id}",
                "account": lot.account.name,
                "ticker": lot.instrument.symbol,
                "acquired_date": lot.acquired_date,
                "original_quantity": _num(from_micros(lot.original_quantity_micros)),
                "remaining_quantity": _num(from_micros(lot.remaining_quantity_micros)),
                "cost_per_share": _num(from_cents(lot.cost_per_share_cents)),
                "cost_currency": lot.cost_currency,
                "original_cost_basis": _num(from_cents(lot.original_cost_basis_cents)),
                "remaining_cost_basis": _num(
                    from_cents(lot.remaining_cost_basis_account_cents)
                ),
                "remaining_cost_basis_cad": _num(
                    float(from_cents(lot.remaining_cost_basis_account_cents)) * lot_fx
                ),
                "fx_rate": _num(from_e8(lot.fx_rate_e8)),
                "source": lot.source,
                "is_estimated": bool(lot.is_estimated),
                "closed_at": lot.closed_at,
            }
        )
    _push(_SUPABASE_TABLE_LOTS, lot_payloads)

    disposal_payloads = [
        {
            "ledger_id": f"{d.account.name}:disposal:{d.id}",
            "account": d.account.name,
            "ticker": d.instrument.symbol,
            "lot_ledger_id": f"{d.account.name}:lot:{d.lot_id}",
            "sell_ledger_id": f"{d.account.name}:txn:{d.sell_txn_id}",
            "quantity": _num(from_micros(d.quantity_micros)),
            "proceeds": _num(from_cents(d.proceeds_cents)),
            "cost_basis": _num(from_cents(d.cost_basis_cents)),
            "realized_pnl": _num(from_cents(d.realized_pnl_cents)),
            "proceeds_instrument": _num(from_cents(d.proceeds_instrument_cents)),
            "cost_basis_instrument": _num(from_cents(d.cost_basis_instrument_cents)),
            "realized_pnl_instrument": _num(
                from_cents(d.realized_pnl_instrument_cents)
            ),
            "currency": d.currency,
            "fx_rate": _num(from_e8(d.fx_rate_e8)),
            "realized_at": d.realized_at,
        }
        for d in ledger.get_realized_pnl()
        if not is_paper_kind(d.account.kind)
    ]
    _push(_SUPABASE_TABLE_DISPOSALS, disposal_payloads)

    dividend_payloads = [
        {
            "ledger_id": f"{d.account.name}:dividend:{d.id}",
            "account": d.account.name,
            "ticker": d.instrument.symbol,
            "pay_date": d.pay_date,
            "ex_date": d.ex_date,
            "shares": _num(from_micros(d.shares_micros)),
            "amount_per_share": _num(from_cents(d.amount_per_share_cents)),
            "gross": _num(from_cents(d.gross_cents)),
            "withholding": _num(from_cents(d.withholding_cents)),
            "net": _num(from_cents(d.net_cents)),
            "currency": d.currency,
            "fx_rate": _num(from_e8(d.fx_rate_e8)),
        }
        for d in ledger.get_dividends()
        if not is_paper_kind(d.account.kind)
    ]
    _push(_SUPABASE_TABLE_DIVIDENDS, dividend_payloads)


def fetch_remote_portfolio_snapshot() -> dict | None:
    """Latest portfolio snapshot from Supabase, or None when unavailable.

    Used by the newsletter when the local database has no holdings (e.g. CI),
    so the email can still include portfolio status from the last ``--persist``.
    Reconstructs the same dict shape as ``portfolio.snapshot()`` from the
    normalized aggregate + ``portfolio_snapshot_items`` rows.
    Skips empty $0 snapshots (e.g. 2026-09-25) and snapshots written while the
    ``portfolio_accounts`` mirror was missing (cash_cad == 0 and
    all_time_cad == net_worth_cad, i.e. the whole net worth reported as an
    all-time gain) so the email always shows real cash and P/L.
    """
    import httpx

    rest_url, api_key = _supabase_rest_config()
    if not rest_url or not api_key:
        return None

    try:
        headers = {"apikey": api_key, "Accept": "application/json"}
        with httpx.Client(timeout=15) as client:
            resp = client.get(
                f"{rest_url}/{_SUPABASE_TABLE_PORTFOLIO}"
                "?select=id,net_worth_cad,invested_cad,cash_cad,cost_cad,"
                "day_change_cad,day_pct,return_pct,return_cad,all_time_pct,"
                "all_time_cad,fx_usd_cad&order=run_date.desc&limit=10",
                headers=headers,
            )
            resp.raise_for_status()
            candidates = resp.json() or []
        if not candidates:
            return None

        def _has_items(cand) -> bool:
            try:
                with httpx.Client(timeout=15) as c2:
                    r = c2.get(
                        f"{rest_url}/{_SUPABASE_TABLE_PORTFOLIO_ITEMS}"
                        f"?select=ticker&snapshot_id=eq.{cand['id']}&limit=1",
                        headers=headers,
                    )
                    r.raise_for_status()
                    return bool(r.json())
            except Exception:
                return False

        def _baseline_missing(cand) -> bool:
            """Written without the accounts mirror: no cash and all-time == net worth."""
            net = float(cand.get("net_worth_cad") or 0.0)
            return (
                net > 0
                and float(cand.get("cash_cad") or 0.0) <= 0
                and float(cand.get("all_time_cad") or 0.0) == net
            )

        non_empty = [
            c for c in candidates if c.get("invested_cad") or c.get("cash_cad") or _has_items(c)
        ]
        if not non_empty:
            return None
        # Prefer a row written with a real cash/initial baseline; only fall back
        # to baseline-less rows if none of the recent ones qualifies.
        trusted = [c for c in non_empty if not _baseline_missing(c)]
        row = (trusted or non_empty)[0]
        if _baseline_missing(row):
            log.warning(
                "Latest portfolio snapshot (%s) has no cash baseline — showing "
                "it anyway. Re-run `python main.py brief --persist` locally to "
                "sync portfolio_accounts.",
                row.get("run_date") or row.get("id"),
            )

        # Items are fetched via a second request by snapshot id: embedding the
        # child table (SELECT *,items(*)) needs PostgREST's schema-cache to
        # know the FK relationship, which vanishes on managed Supabase until a
        # cache refresh. Two plain queries are cache-independent.
        with httpx.Client(timeout=15) as client:
            resp = client.get(
                f"{rest_url}/{_SUPABASE_TABLE_PORTFOLIO_ITEMS}"
                f"?select=ticker,account,shares,avg_price,price,day_change_pct,"
                f"day_change_cad,value_cad,return_pct,return_cad"
                f"&snapshot_id=eq.{row['id']}&order=value_cad.desc",
                headers=headers,
            )
            resp.raise_for_status()
            items = resp.json()
        items = [it for it in items if it.get("ticker")]
        return {
            "rows": [
                {
                    "ticker": it["ticker"],
                    "account": it.get("account", "CAD"),
                    "shares": it["shares"],
                    "avg_price": it.get("avg_price"),
                    "price": it.get("price"),
                    "day_pct": it.get("day_change_pct") or 0.0,
                    "day_chg_cad": it.get("day_change_cad") or 0.0,
                    "value_cad": it.get("value_cad") or 0.0,
                    "return_pct": it.get("return_pct") or 0.0,
                    "return_cad": it.get("return_cad") or 0.0,
                }
                for it in items
            ],
            "net_worth": row["net_worth_cad"],
            "invested": row["invested_cad"],
            "cash": row["cash_cad"],
            "cost": row["cost_cad"],
            "day_chg": row["day_change_cad"],
            "day_pct": row["day_pct"],
            "return_pct": row["return_pct"],
            "return_cad": row["return_cad"],
            "all_time_pct": row["all_time_pct"],
            "all_time_cad": row["all_time_cad"],
            "fx_usd_cad": row["fx_usd_cad"],
        }
    except Exception as exc:
        log.warning("Could not fetch portfolio snapshot: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Webhook notification
# ---------------------------------------------------------------------------


def notify_webhook(run: BriefRun, webhook_url: str | None = None) -> bool:
    """Post a short summary to a Discord/Slack/Telegram webhook."""
    import os
    import httpx

    url = webhook_url or os.getenv("NOTIFY_WEBHOOK_URL", "")
    if not url:
        return False

    top3 = run.scores[:3]
    bottom3 = run.scores[-3:]

    lines = [
        f"**Daily Brief — {run.run_date.isoformat()}**",
        f"Scored {len(run.scores)} tickers.\n",
    ]
    market_lines = _market_summary_lines(run)
    if market_lines:
        lines += market_lines + ["\n"]
    event_lines = _event_summary_lines(run)
    if event_lines:
        lines += event_lines + ["\n"]
    if top3:
        lines.append("**Top Conviction:**")
        for s in top3:
            emoji = "🟢" if s.composite >= 0 else "🔴"
            base = f"{emoji} {s.ticker}: {s.composite:+.1f}"
            if s.score_delta is not None:
                base += f" (Δ {s.score_delta:+.1f})"
            lines.append("  " + base)
    if bottom3:
        lines.append("\n**Lowest Conviction:**")
        for s in bottom3:
            emoji = "🟢" if s.composite >= 0 else "🔴"
            base = f"{emoji} {s.ticker}: {s.composite:+.1f}"
            if s.score_delta is not None:
                base += f" (Δ {s.score_delta:+.1f})"
            lines.append("  " + base)
    if run.biggest_movers:
        lines.append("\n**Biggest Movers:**")
        for s in run.biggest_movers:
            lines.append(
                f"  • {s.ticker}: {s.composite:+.1f} ({s.score_delta:+.1f} vs {run.prev_run_date})"
            )
    if run.anomaly_flips:
        flips = ", ".join(f["ticker"] for f in run.anomaly_flips)
        lines.append(f"\n⚠️ Newly flagged anomalies: {flips}")
    if run.new_entrants:
        lines.append(f"🆕 New tickers: {', '.join(run.new_entrants)}")
    if run.exits:
        lines.append(f"➖ Dropped: {', '.join(run.exits)}")

    payload = {"content": "\n".join(lines)} if "discord" in url else {"text": "\n".join(lines)}

    try:
        with httpx.Client(timeout=10) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
        return True
    except Exception as exc:
        log.error("Webhook notification failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Price bar persistence
# ---------------------------------------------------------------------------


def persist_price_bars(tickers: list[str], period: str = "1y") -> int:
    """Persist OHLCV price bars to SQLite for tracked tickers."""
    try:
        from src.services.portfolio_service import PortfolioService

        svc = PortfolioService()
        return svc.ensure_price_bars(tickers, period=period)
    except Exception as exc:
        log.warning("Could not persist price bars: %s", exc)
        return 0


# Benchmarks kept current even when they are not part of the user's
# holdings/watchlist.  SPY is the track-record US benchmark; VFV.TO is the
# default US benchmark for the performance report/dashboard (CAD-listed S&P
# 500, chosen over SPY for Canadian investors); XIU.TO is the CA benchmark.
# Keeping their bars stored means outcome evaluation and the dashboard never
# have to hit a live provider.
TRACK_RECORD_BENCHMARKS = ("SPY", "VFV.TO", "XIU.TO")


def persist_price_bars_to_supabase(
    tickers: list[str] | None = None,
    period: str = "2y",
) -> int:
    """Mirror local ``price_bar`` rows into Supabase ``price_bars_daily``.

    The dashboard already reads ``price_bars_daily`` but nothing wrote to it.
    This closes that gap so outcome evaluation, charts and the dashboard all
    share one stored price history.  Best-effort: returns 0 when Supabase REST
    is not configured or the upload fails.
    """
    import httpx

    rest_url, api_key = _supabase_rest_config()
    if not rest_url or not api_key:
        return 0

    base_wanted = {
        t.upper()
        for t in list(tickers or []) + list(TRACK_RECORD_BENCHMARKS)
        if t and t.strip()
    }
    if not base_wanted:
        return 0
    proxy_wanted: set[str] = set()
    try:
        from src import ticker_map

        for ticker in base_wanted:
            candidates = ticker_map.us_candidate_tickers(ticker)
            if candidates:
                proxy_wanted.add(candidates[0].upper())
    except Exception:
        proxy_wanted = set()
    proxy_wanted -= base_wanted
    wanted = sorted(base_wanted | proxy_wanted)

    # Make sure benchmark bars (and US proxies for CDR holdings) are present
    # locally before mirroring.
    persist_price_bars(list(TRACK_RECORD_BENCHMARKS), period=period)
    if proxy_wanted:
        persist_price_bars(sorted(proxy_wanted), period=period)

    from src.database import Instrument, PriceBar, init_db

    init_db()
    instruments = {
        i.id: i.symbol for i in Instrument.select().where(Instrument.symbol.in_(wanted))
    }
    if not instruments:
        return 0

    rows: list[dict] = []
    query = PriceBar.select().where(PriceBar.instrument.in_(list(instruments)))
    for bar in query:
        symbol = instruments.get(bar.instrument_id)
        if not symbol:
            continue
        rows.append(
            {
                "ticker": symbol,
                "date": str(bar.date)[:10],
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "adj_close": bar.adj_close,
                "volume": int(bar.volume) if bar.volume is not None else None,
                "source": bar.source or "yfinance",
            }
        )
    if not rows:
        return 0

    headers = {
        "apikey": api_key,
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates",
    }
    written = 0
    try:
        with httpx.Client(timeout=60) as client:
            for i in range(0, len(rows), 500):
                batch = rows[i : i + 500]
                resp = client.post(
                    f"{rest_url}/price_bars_daily?on_conflict=ticker,date",
                    json=batch,
                    headers=headers,
                )
                resp.raise_for_status()
                written += len(batch)
        log.info("Persisted %d price bars to Supabase.", written)
    except Exception as exc:
        log.warning("Could not persist price bars to Supabase: %s", exc)
    return written


def compute_and_store_recommendations(run: BriefRun) -> None:
    """Store recommendations from brief into DB."""
    try:
        from src.database import init_db, Recommendation

        init_db()
        for s in run.scores:
            action = _score_action(s)
            rationale = {
                "reasoning": s.reasoning,
                "components": {
                    "sentiment": s.sentiment,
                    "technical": s.technical,
                    "ml": s.ml_pred,
                    "analyst": s.analyst,
                },
            }
            constraints = {"overexposed": s.overexposed, "portfolio_weight": s.portfolio_weight}
            Recommendation.get_or_create(
                ticker=s.ticker,
                run_date=run.run_date,
                defaults={
                    "action": action,
                    "score": s.composite,
                    "rationale": json.dumps(rationale),
                    "constraints": json.dumps(constraints),
                },
            )
    except Exception as exc:
        log.warning("Could not store recommendations: %s", exc)
