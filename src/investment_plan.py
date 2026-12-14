"""AI investment plan for the nightly brief / daily newsletter.

Builds a prompt from live facts already assembled by the brief and newsletter:

* the current portfolio (``portfolio.snapshot()`` — same data as
  ``python main.py view-portfolio``),
* today's macro headlines (``BriefRun.market["news"]``),
* the top market-cap leaders with their distance from the all-time high
  (``python main.py stock-status --us 30`` equivalent), and
* the total combined cash available to deploy.

The prompt is sent to Gemini 2.5 Flash.  When no ``GEMINI_API_KEY`` is
configured (or the call fails) a deterministic, rules-based plan is returned
instead so the newsletter always renders and the app stays usable offline.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from src.config import load_investment_plan_profile

if TYPE_CHECKING:  # pragma: no cover - typing only
    from src.brief import BriefRun

log = logging.getLogger(__name__)

# Local fallbacks are capped so the newsletter section stays readable.
MAX_LEADER_ROWS = 35
MAX_HEADLINES = 10


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _money(value: float | int | None) -> str:
    return f"${float(value or 0):,.2f}"


def _signed_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):+.{digits}f}%"


def _weight(part: float, whole: float) -> float:
    return (part / whole * 100) if whole else 0.0


def _as_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Bucket classification
# ---------------------------------------------------------------------------


def classify_ticker(ticker: str, profile: dict | None = None) -> str:
    """Return ``core`` | ``gold`` | ``growth`` | ``defensive`` | ``other``."""
    profile = profile or load_investment_plan_profile()
    symbol = (ticker or "").upper()
    for bucket, key in (
        ("gold", "gold_tickers"),
        ("core", "core_tickers"),
        ("growth", "growth_tickers"),
        ("defensive", "defensive_tickers"),
    ):
        if symbol in {str(t).upper() for t in profile.get(key) or []}:
            return bucket
    return "other"


def bucket_totals(snap: dict, profile: dict | None = None) -> dict[str, float]:
    """Value of each bucket (CAD) across the current holdings."""
    profile = profile or load_investment_plan_profile()
    totals = {"core": 0.0, "gold": 0.0, "growth": 0.0, "defensive": 0.0, "other": 0.0}
    for row in snap.get("rows") or []:
        totals[classify_ticker(row.get("ticker", ""), profile)] += _as_float(
            row.get("value_cad")
        )
    return totals


def _targets(profile: dict) -> dict[str, float]:
    """Normalised target weights (fractions) for the bucket names we track."""
    raw = profile.get("targets") or {}
    names = ("core", "gold", "growth", "defensive")
    values = {name: max(0.0, _as_float(raw.get(name), 0.0)) for name in names}
    total = sum(values.values())
    if total <= 0:
        values = {"core": 30.0, "gold": 10.0, "growth": 55.0, "defensive": 5.0}
        total = 100.0
    return {name: value / total for name, value in values.items()}


# ---------------------------------------------------------------------------
# Stock-status normalisation
# ---------------------------------------------------------------------------


def _status_rows(stock_status: dict | None) -> list[dict]:
    """Flatten a persisted snapshot (``{"rows": [...]}``) into plain rows.

    Also accepts raw ``market_leaders.get_market_leaders`` output
    (``{"US": [...], "Canada": [...]}``) so the live and persisted paths share
    the same prompt builder.
    """
    if not stock_status:
        return []
    if isinstance(stock_status.get("rows"), list):
        return [r for r in stock_status["rows"] if r.get("symbol")]

    rows: list[dict] = []
    for group, group_rows in stock_status.items():
        if not isinstance(group_rows, list):
            continue
        for row in group_rows:
            if not isinstance(row, dict) or not row.get("symbol"):
                continue
            item = dict(row)
            item.setdefault("group_name", group)
            analysts = row.get("analysts") or {}
            if "consensus" not in item:
                from src.market_leaders import consensus_label

                breakdown = dict(analysts)
                if "total" not in breakdown:
                    breakdown["total"] = sum(
                        _as_float(breakdown.get(k))
                        for k in ("strong_buy", "buy", "hold", "sell", "strong_sell")
                    )
                item["consensus"] = consensus_label(breakdown)[0]
            if "from_ath_pct" not in item and row.get("ath"):
                price = _as_float(row.get("price"))
                ath = _as_float(row.get("ath"))
                item["from_ath_pct"] = ((price / ath) - 1) * 100 if ath > 0 else None
            rows.append(item)
    return rows


def fetch_live_status(us_n: int = 30, ca_n: int = 5) -> dict | None:
    """Best-effort equivalent of ``stock-status --us N --ca N``.

    Returns ``None`` when the network/import fails so callers can fall back to
    a persisted snapshot or build a plan without leader data.
    """
    try:
        from src import market_leaders

        groups = market_leaders.get_market_leaders(us_n=us_n, ca_n=ca_n)
        if not groups:
            return None
        return groups
    except Exception as exc:  # pragma: no cover - network dependent
        log.warning("Could not fetch live stock-status for investment plan: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def build_prompt(
    run: "BriefRun",
    snap: dict,
    stock_status: dict | None = None,
    profile: dict | None = None,
) -> str:
    """Build the Gemini prompt from live portfolio, market and leader facts."""
    profile = profile or load_investment_plan_profile()
    targets = _targets(profile)
    rows = snap.get("rows") or []
    cash = _as_float(snap.get("cash"))
    invested = _as_float(snap.get("invested"))
    net_worth = _as_float(snap.get("net_worth")) or (invested + cash)
    fx = _as_float(snap.get("fx_usd_cad"), 1.0) or 1.0
    fully_invested = invested + cash
    buckets = bucket_totals(snap, profile)
    leaders = _status_rows(stock_status)[:MAX_LEADER_ROWS]
    market = (run.market or {}) if run else {}
    headlines = (market.get("news") or [])[:MAX_HEADLINES]
    indices = market.get("indices") or {}
    tradables = profile.get("tradable_buckets") or ["core", "gold", "growth", "defensive"]

    lines: list[str] = []
    add = lines.append

    add(
        "You are a disciplined portfolio strategist writing the actionable "
        "\"Investment Plan\" section of a nightly investor newsletter for one "
        "retail investor."
    )
    add("")
    add("HARD RULES")
    add("- Use only the facts below. Never invent prices, holdings, tickers or news.")
    add("- All dollar amounts are CAD unless explicitly marked USD.")
    add("- Be action-oriented: give exact dollar amounts, tranche sizes and conditional triggers.")
    add("- Total planned purchases must never exceed the cash available.")
    add(
        f"- Keep any single stock at or below "
        f"{_as_float(profile.get('max_single_name_pct'), 12.0):.0f}% of the fully invested portfolio."
    )
    add("- This is educational information, not personalised financial advice.")
    add("")
    add(f"DATE: {run.run_date.isoformat() if run else 'today'}")
    add(
        f"TOTAL COMBINED CASH AVAILABLE TO DEPLOY: {_money(cash)} CAD "
        f"(about {_money(cash / fx)} USD at 1 USD = {fx:.4f} CAD)"
    )
    add(
        f"CURRENT PORTFOLIO (CAD): net worth {_money(net_worth)}, "
        f"invested {_money(invested)}, cash {_money(cash)}. "
        f"Today {_signed_pct(snap.get('day_pct'), 2)}, "
        f"all-time {_signed_pct(snap.get('all_time_pct'), 2)}."
    )
    add("")

    add("CURRENT HOLDINGS (live prices, CAD)")
    if rows:
        add("Ticker | Account | Shares | Price | Day | Value CAD | Return | Weight of holdings")
        for row in rows:
            add(
                f"{row.get('ticker', '')} | {row.get('account', '')} | "
                f"{_as_float(row.get('shares')):g} | {_money(row.get('price'))} | "
                f"{_signed_pct(row.get('day_pct'), 2)} | "
                f"{_money(row.get('value_cad'))} | "
                f"{_signed_pct(row.get('return_pct'), 1)} | "
                f"{_weight(_as_float(row.get('value_cad')), invested):.1f}%"
            )
    else:
        add("No equity positions; the portfolio is all cash.")
    add("")

    add("CURRENT BUCKET WEIGHTS (of the fully invested portfolio, holdings + cash)")
    for name in ("core", "gold", "growth", "defensive", "other"):
        add(
            f"- {name}: {_weight(buckets.get(name, 0.0), fully_invested):.1f}% "
            f"({_money(buckets.get(name, 0.0))})"
        )
    add(f"- uninvested cash: {_weight(cash, fully_invested):.1f}% ({_money(cash)})")
    add("")

    add("TARGET LONG-TERM ALLOCATION (of the fully invested portfolio, holdings + cash)")
    add(f"- core broad-market index ETFs: {targets['core'] * 100:.0f}%")
    add(f"- gold: {targets['gold'] * 100:.0f}%")
    add(f"- growth / technology: {targets['growth'] * 100:.0f}%")
    add(f"- defensive / value: {targets['defensive'] * 100:.0f}%")
    add(
        f"- combined safe assets (core + gold): "
        f"{(targets['core'] + targets['gold']) * 100:.0f}%"
    )
    add(
        f"- combined growth + defensive: "
        f"{(targets['growth'] + targets['defensive']) * 100:.0f}%"
    )
    add(
        "Reference names — core: "
        + ", ".join(profile.get("core_tickers") or [])
        + "; gold: "
        + ", ".join(profile.get("gold_tickers") or [])
        + "; growth: "
        + ", ".join(profile.get("growth_tickers") or [])
        + "; defensive: "
        + ", ".join(profile.get("defensive_tickers") or [])
    )
    if profile.get("notes"):
        add(f"Investor preference: {profile['notes']}")
    add("")

    add("TODAY'S MARKET")
    if indices:
        for name, data in indices.items():
            add(f"- {name}: {_money(data.get('close'))} ({_signed_pct(data.get('chg_pct'), 2)})")
    else:
        add("- Index data unavailable today.")
    if headlines:
        add("Today's headlines:")
        for i, article in enumerate(headlines, 1):
            title = (article.get("title") or "").strip()
            publisher = (article.get("publisher") or article.get("source") or "").strip()
            add(f"{i}. {title}" + (f" — {publisher}" if publisher else ""))
    else:
        add("- No macro headlines available.")
    add("")

    add("TOP MARKET-CAP LEADERS (price, day move, distance from all-time high, analyst view)")
    if leaders:
        add("Ticker | Company | Price | Day | From ATH | Consensus | Analyst upside")
        for row in leaders:
            add(
                f"{row.get('symbol', '')} | {row.get('company', '')} | "
                f"{_money(row.get('price'))} | {_signed_pct(row.get('day_pct'), 2)} | "
                f"{_signed_pct(row.get('from_ath_pct'), 1)} | "
                f"{row.get('consensus') or 'n/a'} | {_signed_pct(row.get('upside_pct'), 1)}"
            )
    else:
        add("- Market-leader data unavailable; use the index snapshot above.")
    add("")

    scores = list(getattr(run, "scores", []) or [])
    if scores:
        add("CONVICTION SCORES (holdings and watchlist, -100 to +100)")
        for score in scores[:15]:
            held = "held" if getattr(score, "portfolio_weight", 0) else "watchlist"
            add(
                f"- {score.ticker} ({held}): {_as_float(score.composite):+.1f} "
                f"| {getattr(score, 'recommendation', '') or 'n/a'}"
            )
        add("")

    add("WRITE THE PLAN")
    add(
        "Respond in Markdown only, with these five sections and no preamble. "
        "Use dollar amounts and percentages everywhere. "
        "Never recommend buying more than the cash available. "
        "Keep the whole answer under about 700 words."
    )
    add("")
    add("## Market Read")
    add("2-3 sentences on what today's indices, headlines and distance-from-ATH data imply.")
    add("")
    add("## Deployment Plan")
    add(
        f"Say whether to deploy the {_money(cash)} CAD daily or in weekly/dip tranches, "
        "and whether to buy near the open, mid-morning or at the close, with reasoning. "
        "Give a conditional ladder using this exact sentence form: "
        "\"When you see ___, slowly start buying $X of Y because it indicates ___.\" "
        "Reference concrete triggers such as index drawdown, distance from ATH or a "
        "price level. Include a table: Tranche | Trigger | Amount CAD | Tickers."
    )
    add("")
    add("## What To Buy")
    add(
        "A table: Ticker | Bucket | Amount CAD | Why. Cover only these buckets: "
        + ", ".join(tradables)
        + ". The total must not exceed the available cash."
    )
    add("")
    add("## Portfolio Split")
    add(
        "Target % per bucket and key names. Explain whether to trim/sell anything to "
        "rebalance (with $ amounts), or to hold and redirect new cash instead, and why. "
        "State explicitly what position size is appropriate and what would make you "
        "change the split."
    )
    add("")
    add("## Risk Rules")
    add(
        "Stop conditions, what would invalidate the plan, and when to keep cash instead "
        "of buying. Finish with one sentence noting this is educational, not financial advice."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Deterministic fallback
# ---------------------------------------------------------------------------


def _pick_ticker(
    bucket: str,
    held: list[dict],
    leaders: list[dict],
    profile: dict,
) -> str:
    """Choose the most sensible ticker to top up in *bucket*."""
    held_names = [
        str(r.get("ticker", "")).upper()
        for r in held
        if classify_ticker(str(r.get("ticker", "")), profile) == bucket
    ]
    if held_names:
        # Balance the bucket: top up the smallest existing position first.
        smallest = min(
            (r for r in held if str(r.get("ticker", "")).upper() in held_names),
            key=lambda r: _as_float(r.get("value_cad")),
        )
        return str(smallest.get("ticker", "")).upper()

    # Prefer a leader with a bullish analyst view that is below its ATH.
    candidates = [
        row
        for row in leaders
        if classify_ticker(str(row.get("symbol", "")), profile) == bucket
    ]
    candidates.sort(
        key=lambda r: (
            "strong" in str(r.get("consensus") or "").lower(),
            "buy" in str(r.get("consensus") or "").lower(),
            -abs(_as_float(r.get("from_ath_pct"), 0.0)),
            _as_float(r.get("upside_pct"), 0.0),
        ),
        reverse=True,
    )
    if candidates:
        return str(candidates[0].get("symbol", "")).upper()

    names = profile.get(f"{bucket}_tickers") or []
    return str(names[0]).upper() if names else ""


def _local_plan(
    run: "BriefRun",
    snap: dict,
    stock_status: dict | None,
    profile: dict,
) -> str:
    """Rules-based plan used when Gemini is unavailable.

    The shape mirrors the AI prompt so the newsletter section is identical
    whether or not an API key is configured.
    """
    targets = _targets(profile)
    rows = snap.get("rows") or []
    cash = _as_float(snap.get("cash"))
    invested = _as_float(snap.get("invested"))
    net_worth = _as_float(snap.get("net_worth")) or (invested + cash)
    fully_invested = invested + cash
    buckets = bucket_totals(snap, profile)
    leaders = _status_rows(stock_status)
    market = (run.market or {}) if run else {}
    headlines = (market.get("news") or [])[:5]
    indices = market.get("indices") or {}
    tranches = max(1, int(_as_float(profile.get("tranches"), 5)))
    tranche_cash = cash / tranches if cash > 0 else 0.0

    from_ath = [
        _as_float(r.get("from_ath_pct"))
        for r in leaders
        if r.get("from_ath_pct") is not None
    ]
    avg_from_ath = sum(from_ath) / len(from_ath) if from_ath else None
    strong = sum(
        1 for r in leaders if "strong" in str(r.get("consensus") or "").lower()
    )

    # Allocate the first tranche by target deficit.
    target_values = {name: pct * fully_invested for name, pct in targets.items()}
    deficits = {
        name: max(0.0, target_values[name] - buckets.get(name, 0.0))
        for name in targets
    }
    total_deficit = sum(deficits.values()) or sum(target_values.values()) or 1.0
    plan_parts: list[str] = []
    for name in ("core", "gold", "growth", "defensive"):
        amount = tranche_cash * (deficits.get(name, 0.0) / total_deficit)
        if amount < 1:
            continue
        ticker = _pick_ticker(name, rows, leaders, profile)
        if ticker:
            plan_parts.append((ticker, name, amount))

    index_line = ", ".join(
        f"{name} {_signed_pct(data.get('chg_pct'), 2)}"
        for name, data in indices.items()
    ) or "index data unavailable"
    headline_line = "; ".join(
        (a.get("title") or "").strip() for a in headlines if a.get("title")
    ) or "no macro headlines available"
    ath_line = (
        f"the top market-cap leaders sit {avg_from_ath:+.1f}% from their all-time highs on average"
        if avg_from_ath is not None
        else "all-time-high data is unavailable"
    )

    lines: list[str] = []
    add = lines.append
    add("## Market Read")
    add(
        f"Indices: {index_line}. Headlines: {headline_line}. "
        f"Valuation context: {ath_line}, with {strong} strong-buy consensus name(s). "
        f"Your portfolio is worth {_money(net_worth)} CAD with {_money(cash)} CAD in cash."
    )
    add("")
    add("## Deployment Plan")
    if cash > 0 and not plan_parts:
        add(
            f"No tracked bucket is underweight enough to justify deploying the "
            f"{_money(cash)} CAD today. Keep it in reserve and buy when a drawdown "
            "pushes a target bucket below its weight, or when a new deposit changes "
            "the allocation."
        )
    elif cash > 0:
        add(
            f"Deploy the {_money(cash)} CAD in **{tranches} weekly tranches of about "
            f"{_money(tranche_cash)}** rather than all at once. Buying in tranches keeps "
            "you from committing the full amount at a local top while still putting cash "
            "to work if the recovery continues."
        )
        add("")
        add(
            "Within each tranche, buy 30-60 minutes after the open (roughly 10:00-10:30 ET) "
            "using limit orders. That avoids the opening auction spread and the last-15-minute "
            "volatility; end-of-day buying only makes sense when you are deliberately "
            "following a close-based signal."
        )
        add("")
        if avg_from_ath is not None:
            add(
                f"When you see the leaders' average distance from ATH widen to about "
                f"-20% or worse, speed up by combining the next two tranches into one "
                f"~{_money(tranche_cash * 2)} buy of "
                f"{plan_parts[0][0] if plan_parts else 'your core ETF'} because it indicates "
                "a broader bear-market drawdown and better expected forward returns. "
                "The total stays capped at the cash available."
            )
            add(
                f"When you see that distance narrow back above about -8%, slow down to "
                f"about {_money(tranche_cash * 0.5)} per week and stretch the plan over "
                "more weeks because it indicates the easy discount has already been recovered."
            )
        else:
            add(
                f"When you see the S&P 500 fall another 5% from here, speed up by combining "
                f"the next two tranches into one ~{_money(tranche_cash * 2)} buy of your "
                "core ETF because it indicates a deeper bear-market discount. The total "
                "stays capped at the cash available."
            )
        add("")
        add("| Tranche | Trigger | Amount CAD | Tickers |")
        add("|---|---|---|---|")
        for i in range(1, tranches + 1):
            if i == 1:
                trigger = "Now (first tranche)"
            elif i == 2:
                trigger = "One week later or a -3% index dip"
            else:
                trigger = "Weekly, or add on a -5% index dip"
            tickers = ", ".join(t for t, _b, _a in plan_parts) or "core ETF"
            add(f"| {i} | {trigger} | {_money(tranche_cash)} | {tickers} |")
    else:
        add(
            "No cash is available to deploy. Keep the current allocation and revisit the "
            "plan after the next deposit."
        )
    add("")
    add("## What To Buy")
    if plan_parts and cash > 0:
        add("| Ticker | Bucket | Amount CAD | Why |")
        add("|---|---|---|---|")
        for ticker, bucket, amount in plan_parts:
            add(
                f"| {ticker} | {bucket} | {_money(amount)} | "
                f"Largest underweight versus the {targets[bucket] * 100:.0f}% "
                f"{bucket} target; adds diversification rather than chasing one name. |"
            )
        add("")
        add(
            f"Tranche total: {_money(sum(a for _t, _b, a in plan_parts))} CAD. "
            f"The full {tranches}-tranche plan deploys at most {_money(cash)} CAD."
        )
    elif cash > 0:
        add(
            "No tracked bucket is underweight right now. Hold the cash rather than "
            "forcing a purchase, and redeploy it when a drawdown or new deposit creates "
            "a gap to the target weights."
        )
    else:
        add("Nothing to buy while cash is fully allocated or unavailable.")
    add("")
    add("## Portfolio Split")
    for name in ("core", "gold", "growth", "defensive"):
        current = _weight(buckets.get(name, 0.0), fully_invested)
        add(
            f"- **{name}: {current:.1f}% now vs {targets[name] * 100:.0f}% target.** "
            + (
                "Underweight — direct new cash here first."
                if current < targets[name] * 100 - 2
                else "Overweight — hold and let new cash rebalance it."
                if current > targets[name] * 100 + 2
                else "In line with target."
            )
        )
    add(
        f"CASH: {_weight(cash, fully_invested):.1f}% of the fully invested portfolio. "
        "The gap to target is expected to shrink as the tranches are deployed."
    )
    add("")
    add(
        "Prefer rebalancing with new cash instead of selling winners, which defers taxes "
        "and avoids interrupting compounding. Only trim a position if it exceeds the "
        f"{_as_float(profile.get('max_single_name_pct'), 12.0):.0f}% single-name cap, and "
        "redeploy the proceeds into the most underweight bucket."
    )
    add("")
    add("## Risk Rules")
    add(
        "- Keep one or two tranches in reserve until the drawdown stabilises; do not go all-in on a single day.\n"
        "- Pause buying if a holding reports a fundamental break (guidance cut, accounting issue) rather than a market-wide dip.\n"
        "- If the index falls more than 20% from its high, slow the pace and widen the tranche spacing instead of accelerating blindly.\n"
        "- Keep enough cash for near-term needs; this plan assumes the cash is long-term risk capital.\n"
        "- Educational information only — not personalised financial advice."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Gemini / orchestration
# ---------------------------------------------------------------------------


def _gemini_or_none(prompt: str) -> str | None:
    """Call Gemini via the shared advisor wrapper; ``None`` when unavailable."""
    if not os.getenv("GEMINI_API_KEY"):
        return None
    try:
        from src.advisor import _gemini_generate

        text = _gemini_generate(prompt)
        return text.strip() if text and text.strip() else None
    except Exception as exc:  # pragma: no cover - network dependent
        log.warning("Gemini investment plan failed: %s", exc)
        return None


def generate_plan(
    run: "BriefRun",
    snap: dict,
    stock_status: dict | None = None,
    profile: dict | None = None,
    allow_live_status: bool = True,
) -> str:
    """Return the investment plan Markdown, AI first with a local fallback.

    When *stock_status* is missing and *allow_live_status* is true, the live
    ``stock-status`` equivalent is fetched best-effort.  The live fetch is
    skipped when no Gemini key is configured so offline previews stay fast.
    """
    profile = profile or load_investment_plan_profile()
    if stock_status is None and allow_live_status and os.getenv("GEMINI_API_KEY"):
        stock_status = fetch_live_status(
            us_n=int(_as_float(profile.get("us_n"), 30)),
            ca_n=int(_as_float(profile.get("ca_n"), 5)),
        )

    prompt = build_prompt(run, snap, stock_status=stock_status, profile=profile)
    text = _gemini_or_none(prompt)
    if text:
        return text
    return _local_plan(run, snap, stock_status, profile)
