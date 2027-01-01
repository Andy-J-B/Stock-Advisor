# ---------------------------------------------------------------------------
# Email newsletter — daily stock & portfolio update
# ---------------------------------------------------------------------------

"""Professional daily email newsletter for the single Advisor user.

Builds an HTML digest from the nightly brief (scores, market overview,
enrichment hints) plus live portfolio stats and fundamentals, then sends it
over SMTP.  Designed to run right after ``brief --persist`` in CI, or as a
standalone ``python main.py newsletter``.

Sending uses stdlib ``smtplib`` only.  If no SMTP is configured the rendered
HTML is written to ``data/newsletter_<date>.html`` instead, so the layout can
be previewed before credentials are added.
"""

from __future__ import annotations

import html as html_escape
import json
import os
import smtplib
import ssl
from datetime import date, datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr, formatdate

from src import brief, data_client, portfolio, screener, market_leaders, track_record, investment_plan, planning, watchlist_zones, market_calendar
from src import news as news_utils

DEFAULT_RECIPIENT = "080.abae@gmail.com"

# Short-form fundamentals pulled from the yfinance info dict.
_FUND_KEYS: list[tuple[str, str]] = [
    ("Market Cap", "formatted_market_cap"),
    ("P/E (trailing)", "trailingPE"),
    ("P/E (forward)", "forwardPE"),
    ("Price/Book", "priceToBook"),
    ("Div Yield", "dividendYield"),
    ("52wk High", "fiftyTwoWeekHigh"),
    ("52wk Low", "fiftyTwoWeekLow"),
    ("Target Price", "targetMeanPrice"),
]


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def recipients() -> list[str]:
    raw = _env("EMAIL_TO", DEFAULT_RECIPIENT)
    return [addr.strip() for addr in raw.split(",") if addr.strip()]


def smtp_config() -> dict:
    return {
        "host": _env("SMTP_HOST"),
        "port": int(_env("SMTP_PORT", "587") or "587"),
        "user": _env("SMTP_USER"),
        "password": _env("SMTP_PASSWORD"),
        "from_addr": _env("EMAIL_FROM") or _env("SMTP_USER"),
        "from_name": _env("EMAIL_FROM_NAME", "Stock Advisor"),
    }


def is_smtp_configured() -> bool:
    cfg = smtp_config()
    return bool(cfg["host"] and cfg["user"] and cfg["password"])


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------


def _fundamentals(tickers: list[str]) -> dict[str, dict]:
    """Best-effort fundamentals keyed by ticker; missing values are 'N/A'.

    Dicts are keyed by the internal field names in ``_FUND_KEYS`` so
    ``_fund_table_flat`` can render them via ``(label, key)``.
    """
    out: dict[str, dict] = {}
    for t in dict.fromkeys(tickers):
        info = data_client.get_ticker_info(t)
        cap = info.get("marketCap")
        div = info.get("dividendYield")
        out[t] = {
            "formatted_market_cap": (
                f"{cap / 1e9:.2f}B" if isinstance(cap, (int, float)) and cap else "N/A"
            ),
            "trailingPE": _fmt_num(info.get("trailingPE")),
            "forwardPE": _fmt_num(info.get("forwardPE")),
            "priceToBook": _fmt_num(info.get("priceToBook")),
            # yfinance reports garbage dividend yields for CDR/ETF tickers
            # (e.g. 71%) — clamp to a plausible bound.
            "dividendYield": (
                f"{div * 100:.2f}%" if isinstance(div, (int, float)) and 0 < div <= 0.25 else "N/A"
            ),
            "fiftyTwoWeekHigh": _fmt_price(info.get("fiftyTwoWeekHigh")),
            "fiftyTwoWeekLow": _fmt_price(info.get("fiftyTwoWeekLow")),
            "targetMeanPrice": _fmt_price(info.get("targetMeanPrice")),
        }
    return out


def _fmt_num(v) -> str:
    if isinstance(v, (int, float)) and v not in (None, 0, 0.0):
        return f"{float(v):.2f}"
    return "N/A"


def _fmt_price(v) -> str:
    if isinstance(v, (int, float)) and v:
        return f"${float(v):,.2f}"
    return "N/A"


def portfolio_snapshot() -> dict:
    """Portfolio summary (CAD), falling back to the remote Supabase snapshot
    when the local database has no holdings (e.g. inside CI)."""
    snap = portfolio.snapshot()
    if not snap["rows"] and not snap["cash"] and not snap["invested"]:
        remote = brief.fetch_remote_portfolio_snapshot()
        if remote:
            snap = remote
    return snap


def _classify(run: brief.BriefRun) -> dict:
    """Bucket each score by conviction for the email sections."""
    buys, watch, alerts, invested = [], [], [], []
    holdings = {s.ticker for s in run.scores if s.portfolio_weight and s.portfolio_weight > 0}
    for s in run.scores:
        entry = {
            "ticker": s.ticker,
            "composite": s.composite,
            "components": (s.sentiment, s.technical, s.ml_pred, s.analyst),
            "headline": s.top_headline,
            "analyst_breakdown": s.analyst_breakdown,
            "signal": s.signal_agreement,
            "anomaly": s.anomaly_flag,
            "anomaly_detail": s.anomaly_detail,
            "recommendation": s.recommendation,
            "price": s.price,
            "day_pct": s.day_change_pct,
            "weight": s.portfolio_weight or 0.0,
            "delta": s.score_delta,
            "rank_change": s.rank_change,
        }
        if entry["composite"] >= 25:
            buys.append(entry)
        elif entry["composite"] <= -25:
            alerts.append(entry)
        else:
            watch.append(entry)
        if entry["ticker"] in holdings:
            invested.append(entry)
    return {"buys": buys, "watch": watch, "alerts": alerts, "invested": invested}


# ---------------------------------------------------------------------------
# Rendering (email-safe inline CSS)
# ---------------------------------------------------------------------------

_STYLE = """
    body { margin: 0; padding: 0; width: 100%;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
      Helvetica, Arial, sans-serif; -webkit-text-size-adjust: none; }
    table, tr, td { mso-table-lspace: 0pt; mso-table-rspace: 0pt;
      border-collapse: collapse; }
    .bd { background: #F3F4F6; }
    .card { background: #FFFFFF; }
    .di { color: #0A0B0D !important; }
    .ds { color: #5B616E !important; }
    .dm { color: #9AA0A6 !important; }
    .pos { color: #0A7A3D !important; }
    .neg { color: #C3312B !important; }
    .thead td { background: #F7F8FA; font-size: 11px; font-weight: 700;
      text-transform: uppercase; letter-spacing: .6px; color: #5B616E;
      border-top: 1px solid #E6E8EB; border-bottom: 1px solid #E6E8EB; }
    a { color: #0052FF; }
    .pill { display: inline-block; padding: 3px 10px; border-radius: 999px;
      font-size: 11px; font-weight: 700; white-space: nowrap; }
    .pill.buy { background: #E7F5EC; color: #0A7A3D; }
    .pill.watch { background: #FFF4DA; color: #9C6B00; }
    .pill.alert { background: #FCEBEA; color: #C3312B; }
    .pill.muted { background: #F1F2F4; color: #5B616E; }
    .news li { margin-bottom: 8px; font-size: 13px; }
    .num { text-align: right; }
    .plan h1, .plan h2, .plan h3 { color: #0A0B0D; margin: 18px 0 6px;
      font-size: 15px; line-height: 21px; font-weight: 700; }
    .plan h1:first-child, .plan h2:first-child { margin-top: 0; }
    .plan p { font-size: 13px; line-height: 20px; margin: 8px 0;
      color: #0A0B0D; }
    .plan ul, .plan ol { margin: 8px 0 8px 18px; padding: 0; }
    .plan li { font-size: 13px; line-height: 20px; margin: 4px 0;
      color: #0A0B0D; }
    .plan strong { font-weight: 700; }
    .plan table { width: 100%; margin: 10px 0 14px; }
    .plan th { background: #F7F8FA; border-top: 1px solid #E6E8EB;
      border-bottom: 1px solid #E6E8EB; padding: 8px 10px; font-size: 11px;
      font-weight: 700; text-transform: uppercase; letter-spacing: .5px;
      color: #5B616E; text-align: left; }
    .plan td { padding: 8px 10px; font-size: 12px; line-height: 18px;
      color: #0A0B0D; border-bottom: 1px solid #F1F2F4; vertical-align: top; }
    .plan code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      background: #F1F2F4; border-radius: 4px; padding: 1px 4px; font-size: 12px; }
    @media screen and (max-width: 640px) {
      .card { width: 100% !important; }
      .bd { padding: 12px 8px !important; }
      .sec-hide { display: none !important; }
    }
    @media (prefers-color-scheme: dark) {
      .bd { background: #121318 !important; }
      .card { background: #202124 !important; border-color: #3C4043 !important; }
      .di { color: #FFFFFF !important; }
      .ds { color: #B3B9C4 !important; }
      .dm { color: #7C828E !important; }
      .sec { border-color: #3C4043 !important; }
      .kpidv { border-left-color: #3C4043 !important; }
      .thead td { background: #2A2D33 !important; color: #B3B9C4 !important;
        border-color: #3C4043 !important; }
      .tbl td { border-bottom-color: #3C4043 !important; }
      .plan h1, .plan h2, .plan h3, .plan p, .plan li, .plan td {
        color: #FFFFFF !important; }
      .plan th { background: #2A2D33 !important; color: #B3B9C4 !important;
        border-color: #3C4043 !important; }
      .plan td { border-bottom-color: #3C4043 !important; }
      .plan code { background: #2A2D33 !important; color: #FFFFFF !important; }
    }
"""


def _chg(v: float, pct: bool = False, digits: int = 2, prefix: str = "") -> str:
    cls = "pos" if v >= 0 else "neg"
    body = f"{'+' if v >= 0 else '−'}{abs(v):.{digits}f}"
    if pct:
        body += "%"
    return f'<span class="{cls}">{prefix}{body}</span>'


def _money(v: float, suffix: str = "") -> str:
    return f"${v:,.2f}{suffix}"


def _plain(v) -> str:
    if v is None or (isinstance(v, float) and v == 0.0):
        return "—"
    return str(v)


def _ticker_cell(t: str) -> str:
    return f"<b>{html_escape.escape(t)}</b>"


def _rec_pill(rec) -> str:
    """Color-coded recommendation pill: buy / watch / alert / neutral."""
    r = (rec or "").lower()
    if any(k in r for k in ("add", "buy", "accumulate")):
        kind = "buy"
    elif any(k in r for k in ("avoid", "reduce", "trim", "sell")):
        kind = "alert"
    elif any(k in r for k in ("hold", "watch", "over")):
        kind = "watch"
    else:
        kind = "muted"
    return f'<span class="pill {kind}">{html_escape.escape(str(rec or "—"))}</span>'


def _thead(cells, right: set | None = None) -> str:
    """Gray uppercase table-header row."""
    right = right or set()
    out = ["<tr>"]
    for i, c in enumerate(cells):
        style = "padding:9px 12px;"
        if i in right:
            style += "text-align:right;"
        out.append(f'<td class="thead" style="{style}">{c}</td>')
    out.append("</tr>")
    return "".join(out)


def _trow(cells_html, last: bool = False, right: set | None = None) -> str:
    right = right or set()
    out = ["<tr>"]
    for i, c in enumerate(cells_html):
        style = "padding:10px 12px;font-size:13px;"
        if i in right:
            style += "text-align:right;"
        if not last:
            style += "border-bottom:1px solid #F1F2F4;"
        out.append(f'<td class="tbl" style="{style}">{c}</td>')
    out.append("</tr>")
    return "".join(out)


def _exec_summary(run: brief.BriefRun, mkt: dict, snap: dict) -> str:
    """AI executive summary when Gemini is available, else a rules-based one."""
    top = max(run.scores, key=lambda s: s.composite) if run.scores else None
    worst = min(run.scores, key=lambda s: s.composite) if run.scores else None
    idx = [f"{name} {d['chg_pct']:+.2f}%" for name, d in mkt.get("indices", {}).items()]
    prompt = (
        "You are a concise financial editor. Write a 3-4 sentence executive "
        "summary for a daily investor newsletter. Use these facts only and do "
        "not add new claims:\n"
        + f"- Indices: {', '.join(idx) or 'n/a'}\n"
        + f"- Portfolio net worth (CAD): ${snap['net_worth']:,.2f}, "
        f"today {snap['day_chg']:+,.2f} ({snap['day_pct']:+.2f}%)\n"
        + (
            f"- Top conviction: {top.ticker} at {top.composite:+.1f}; "
            f"lowest: {worst.ticker} at {worst.composite:+.1f}\n"
            if top
            else "- No tickers scored yet\n"
        )
        + f"- {sum(bool(s.anomaly_flag) for s in run.scores)} anomaly flags today\n"
        + "Style: professional, non-advice, 3 sentences."
    )
    text = _gemini_or_none(prompt)

    if not text:
        parts = [f"Markets are {idx[0] if idx else 'mixed'} today."]
        if top and worst and top.ticker != worst.ticker:
            parts.append(
                f"{top.ticker} leads the scorecard at {top.composite:+.1f} "
                f"while {worst.ticker} trails at {worst.composite:+.1f}."
            )
        parts.append(
            f"Your portfolio is worth ${snap['net_worth']:,.2f} CAD "
            f"({snap['day_chg']:+,.2f} today), and "
            f"{sum(bool(s.anomaly_flag) for s in run.scores)} names were "
            f"flagged for unusual activity."
        )
        text = " ".join(parts)
    return text


def _gemini_or_none(prompt: str) -> str | None:
    try:
        from src.advisor import _gemini_generate

        return _gemini_generate(prompt)
    except Exception:
        return None


def _markdown_to_html(text: str) -> str:
    """Render Gemini's Markdown safely for email (no raw HTML passthrough)."""
    text = (text or "").strip()
    # Gemini occasionally wraps the whole answer in a ```markdown fence.
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        from markdown_it import MarkdownIt

        md = MarkdownIt(
            "commonmark", {"html": False, "linkify": True, "typographer": False}
        ).enable(["table", "strikethrough"])
        return md.render(text)
    except Exception:
        # Very defensive fallback: escaped preformatted text still reads fine.
        return (
            '<div style="white-space:pre-wrap;font-size:13px;line-height:20px;">'
            f"{html_escape.escape(text)}</div>"
        )


def _investment_plan_section(plan_markdown: str) -> str:
    """Render the AI/rules-based investment plan at the top of the email."""
    if not (plan_markdown or "").strip():
        return ""
    body = _markdown_to_html(plan_markdown)
    return (
        '<tr><td class="sec" style="padding:24px 34px 26px;'
        'border-top:1px solid #EEF0F3;">'
        '<div class="sec-t" style="font-size:11px;font-weight:700;'
        'letter-spacing:1.5px;text-transform:uppercase;color:#0052FF;">'
        "Investment Plan — AI Allocation &amp; Buy Ladder</div>"
        '<div class="ds" style="font-size:12px;line-height:18px;margin-top:6px;">'
        "Built from today's portfolio, total combined cash, market headlines and "
        "the distance of the largest names from their all-time highs.</div>"
        f'<div class="plan" style="margin-top:14px;">{body}</div>'
        '<div class="ds" style="font-size:11px;line-height:17px;margin-top:14px;'
        'color:#9AA0A6;">Educational information only — not personalised '
        "financial advice. Verify prices and your own risk tolerance before "
        "trading.</div>"
        "</td></tr>"
    )


def _trade_plan_section(plans: list) -> str:
    """Render deterministic entry/stop/target/size plans compactly."""
    usable = [p for p in (plans or []) if getattr(p, "ticker", None)]
    if not usable:
        return ""
    rows = [
        '<tr><td class="sec" style="padding:24px 34px 26px;'
        'border-top:1px solid #EEF0F3;">'
        '<div class="sec-t" style="font-size:11px;font-weight:700;'
        'letter-spacing:1.5px;text-transform:uppercase;color:#0052FF;">'
        "Action Plan — Entry, Stop &amp; Position Size</div>"
        '<div class="ds" style="font-size:12px;line-height:18px;margin-top:6px;'
        'color:#5B616E;">Rule-based levels from ATR/EMA/support and your risk '
        "limits. Suggested sizes are capped by risk budget, max weight, sector "
        "limit and cash reserve.</div>"
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="100%" class="tbl" style="margin-top:12px;">',
        _thead(
            ["Ticker", "Action", "Entry zone", "Stop", "Targets", "Shares", "Size (CAD)", "R:R"],
            right={2, 3, 4, 5, 6, 7},
        ),
    ]
    for p in usable[:5]:
        cur = p.currency or ""
        action_cls = (
            "pos" if p.action in (planning.BUY, planning.ADD)
            else "neg" if p.action in (planning.TRIM, planning.AVOID)
            else "muted"
        )
        shares_label = (
            f"{p.suggested_shares}"
            if p.suggested_shares
            else "—"
        )
        rows.append(
            _trow(
                [
                    f"{_ticker_cell(p.ticker)} "
                    f'<span class="dm" style="color:#9AA0A6;font-size:11px;">'
                    f"{html_escape.escape(cur)}</span>",
                    f'<span class="pill {action_cls}">'
                    f"{html_escape.escape(p.action)}</span>",
                    f"{p.entry_low:,.2f}–{p.entry_high:,.2f}",
                    f"{p.stop:,.2f}",
                    f"{p.target_1:,.2f} / {p.target_2:,.2f}",
                    shares_label,
                    _money(p.suggested_value_cad) if p.suggested_shares else "—",
                    f"{p.rr:.2f}:1",
                ],
                right={2, 3, 4, 5, 6, 7},
            )
        )
    rows.append("</table>")
    flagged = []
    for p in usable[:5]:
        for w in p.warnings:
            flagged.append(f"<b>{html_escape.escape(p.ticker)}</b>: {html_escape.escape(w)}")
    if flagged:
        rows.append(
            '<div class="ds" style="font-size:12px;line-height:18px;margin-top:10px;'
            'color:#B26A00;">' + "<br>".join(dict.fromkeys(flagged)) + "</div>"
        )
    rows.append(
        '<div class="ds" style="font-size:11px;line-height:17px;margin-top:12px;'
        'color:#9AA0A6;">Invalidation is a close below the stop; these plans are '
        "deterministic rules, not personalised financial advice.</div>"
        "</td></tr>"
    )
    return "".join(rows)


def _watchlist_zones_section(zones: list) -> str:
    """Render watchlist entry zones and the exact buy trigger for each name."""
    rows_data: list[dict] = []
    for zone in zones or []:
        if hasattr(zone, "to_dict"):
            rows_data.append(zone.to_dict())
        elif isinstance(zone, dict):
            rows_data.append(zone)
    rows_data = [row for row in rows_data if row.get("ticker")]
    if not rows_data:
        return ""

    def _fmt(value) -> str:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return "—"
        return f"{number:,.2f}"

    out = [
        '<tr><td class="sec" style="padding:24px 34px 26px;'
        'border-top:1px solid #EEF0F3;">'
        '<div class="sec-t" style="font-size:11px;font-weight:700;'
        'letter-spacing:1.5px;text-transform:uppercase;color:#0052FF;">'
        "Watchlist — Entry Zones &amp; Buy Triggers</div>"
        '<div class="ds" style="font-size:12px;line-height:18px;margin-top:6px;'
        'color:#5B616E;">What would make me buy this: the pullback zone, '
        "conviction gate, stop and targets for each watchlist name. No chasing."
        "</div>"
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="100%" class="tbl" style="margin-top:12px;">'
        f"{_thead(['Ticker', 'Price', 'Buy zone', 'Stop / Targets', 'Conviction', 'What would make me buy'], right={1, 2, 3, 4})}",
    ]
    for row in rows_data[:10]:
        conviction = row.get("conviction")
        try:
            conv_text = (
                f"{float(conviction):+.1f} ({row.get('conviction_label') or ''})"
                if conviction is not None
                else "n/a"
            )
        except (TypeError, ValueError):
            conv_text = "n/a"
        buy_zone = "—"
        if row.get("entry_low") is not None and row.get("entry_high") is not None:
            buy_zone = f"{_fmt(row.get('entry_low'))}–{_fmt(row.get('entry_high'))}"
        risk_bits = []
        if row.get("stop") is not None:
            risk_bits.append(f"stop {_fmt(row.get('stop'))}")
        if row.get("target_1") is not None or row.get("target_2") is not None:
            targets = " / ".join(
                _fmt(value)
                for value in (row.get("target_1"), row.get("target_2"))
                if value is not None
            )
            risk_bits.append(f"T {targets}")
        risk_text = "<br>".join(risk_bits) if risk_bits else "—"
        price = row.get("price")
        price_cell = (
            f"{_fmt(price)} <span class=\"dm\" style=\"color:#9AA0A6;"
            f"font-size:11px;\">{html_escape.escape(str(row.get('currency') or ''))}</span>"
            if price is not None
            else "—"
        )
        out.append(
            _trow(
                [
                    _ticker_cell(str(row.get("ticker") or "")),
                    price_cell,
                    buy_zone,
                    risk_text,
                    html_escape.escape(conv_text),
                    f'<span class="ds" style="font-size:12px;color:#5B616E;">'
                    f"{html_escape.escape(str(row.get('buy_trigger') or ''))}</span>",
                ],
                right={1, 2, 3, 4},
            )
        )
    out.append("</table>")
    if len(rows_data) > 10:
        out.append(
            '<div class="ds" style="font-size:11px;margin-top:8px;color:#9AA0A6;">'
            f"+{len(rows_data) - 10} more watchlist name(s) — run "
            "`watchlist zones`.</div>"
        )
    out.append(
        '<div class="ds" style="font-size:11px;line-height:17px;margin-top:10px;'
        'color:#9AA0A6;">Entry zones come from deterministic trade plans; '
        "conviction is the latest stored brief score. Set alerts with "
        "`alerts add --type entry_zone --ticker X` and `conviction_flip`."
        "</div></td></tr>"
    )
    return "".join(out)


def _event_section(events: list[dict]) -> str:
    """Render upcoming earnings / ex-dividend / macro flags."""
    rows = [
        '<tr><td class="sec" style="padding:24px 34px 26px;'
        'border-top:1px solid #EEF0F3;">'
        '<div class="sec-t" style="font-size:11px;font-weight:700;'
        'letter-spacing:1.5px;text-transform:uppercase;color:#5B616E;">'
        "Upcoming Events</div>"
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="100%" class="tbl" style="margin-top:12px;">'
        f"{_thead(['Date', 'When', 'Scope', 'Detail'], right={1})}",
    ]
    for event in events[:20]:
        ticker = event.get("ticker") or "Macro"
        scope = (
            _ticker_cell(str(ticker))
            if event.get("ticker")
            else f'<span class="pill muted">{html_escape.escape(str(ticker))}</span>'
        )
        rows.append(
            _trow(
                [
                    html_escape.escape(str(event.get("date") or "")),
                    html_escape.escape(str(event.get("flag") or "")),
                    scope,
                    f'<span class="dm" style="color:#5B616E;">'
                    f"{html_escape.escape(str(event.get('detail') or ''))}</span>",
                ],
                right={1},
            )
        )
    rows.append("</table>")
    if len(events) > 20:
        rows.append(
            f'<div class="ds" style="font-size:11px;margin-top:8px;color:#9AA0A6;">'
            f"+{len(events) - 20} more event(s) — run calendar --days N.</div>"
        )
    rows.append(
        '<div class="ds" style="font-size:11px;line-height:17px;margin-top:10px;'
        'color:#9AA0A6;">Corporate dates are estimates from Yahoo Finance; macro '
        "dates follow the Federal Reserve, BLS and BEA published calendars. "
        "Verify before trading.</div></td></tr>"
    )
    return "".join(rows)


def render_email(
    run: brief.BriefRun,
    snap: dict,
    funds: dict,
    company_news: dict | None = None,
    top_buys: dict | None = None,
    stock_status: dict | None = None,
    track_record_summary: dict | None = None,
    investment_plan_markdown: str | None = None,
    trade_plans: list | None = None,
    watchlist_zones: list | None = None,
    performance_summary: dict | None = None,
) -> str:
    """Build the full HTML newsletter body (table layout, email-client safe)."""
    mkt = run.market or {}
    buckets = _classify(run)
    holdings_tickers = [r["ticker"] for r in snap["rows"]]
    buys_tickers = [b["ticker"] for b in buckets["buys"]]
    news_map = company_news or {}

    d = run.run_date.isoformat()
    h = [
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="100%" class="bd" bgcolor="#F3F4F6" '
        'style="background:#F3F4F6;padding:24px 16px;"><tr><td align="center">',
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="620" class="card" bgcolor="#FFFFFF" '
        'style="width:620px;max-width:100%;background:#FFFFFF;'
        'border:1px solid #E6E8EB;border-radius:24px;overflow:hidden;">',
    ]

    # ---- Header ----
    h.append(
        '<tr><td style="background:#0A0B0D;padding:28px 34px 22px;">'
        '<div style="color:#FFFFFF;font-size:12px;font-weight:700;'
        'letter-spacing:2.5px;text-transform:uppercase;">Stock Advisor</div>'
        '<div style="color:#FFFFFF;font-size:26px;font-weight:700;'
        'margin-top:4px;letter-spacing:-0.5px;">Daily Brief</div>'
        '<div style="color:#A8B0BC;font-size:13px;margin-top:6px;">'
        f"{d} · Your personalized market &amp; portfolio report</div></td></tr>"
    )
    h.append(
        '<tr><td bgcolor="#00B388" style="height:6px;line-height:6px;'
        'font-size:6px;">&nbsp;</td></tr>'
    )

    # ---- Executive summary ----
    h.append(
        '<tr><td class="sec" style="padding:26px 34px 24px;">'
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="100%"><tr>'
        '<td style="border-left:3px solid #0052FF;padding-left:16px;">'
        '<div class="sec-t" style="font-size:11px;font-weight:700;'
        'letter-spacing:1.5px;text-transform:uppercase;color:#5B616E;">'
        "Executive Summary</div>"
        f'<p class="di" style="margin:10px 0 0;font-size:15px;line-height:23px;">'
        f"{html_escape.escape(_exec_summary(run, mkt, snap))}</p>"
        "</td></tr></table></td></tr>"
    )

    # ---- KPI strip ----
    kpi = []
    for i, (label, value) in enumerate(
        [
            ("Net Worth (CAD)", _money(snap["net_worth"])),
            (
                "Today",
                f"{_chg(snap['day_chg'])} "
                f'<span class="dm" style="color:#9AA0A6;">· '
                f"{_chg(snap['day_pct'], pct=True)}</span>",
            ),
            (
                "All-Time",
                f"{_chg(snap['all_time_cad'])} "
                f'<span class="dm" style="color:#9AA0A6;">· '
                f"{_chg(snap['all_time_pct'], pct=True)}</span>",
            ),
            ("Cash (CAD)", _money(snap["cash"])),
        ]
    ):
        style = "padding:2px 0 2px 18px;border-left:1px solid #EEF0F3;"
        if i == 0:
            style = "padding:2px 0;"
        kpi.append(
            f'<td class="kpidv" style="{style}">'
            f'<div class="ds" style="font-size:11px;font-weight:600;'
            f'text-transform:uppercase;letter-spacing:.3px;">{label}</div>'
            f'<div class="di" style="font-size:18px;font-weight:700;'
            f'margin-top:4px;">{value}</div></td>'
        )
    h.append(
        '<tr><td class="sec" style="padding:20px 34px;border-bottom:1px solid #EEF0F3;">'
        f'<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        f'width="100%"><tr>{"".join(kpi)}</tr></table></td></tr>'
    )

    # ---- Market snapshot ----
    h.append(
        '<tr><td class="sec" style="padding:24px 34px 26px;">'
        '<div class="sec-t" style="font-size:11px;font-weight:700;'
        'letter-spacing:1.5px;text-transform:uppercase;color:#5B616E;">'
        "Market Snapshot</div>"
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="100%" class="tbl" style="margin-top:12px;">'
        f"{_thead(['Index', 'Close', 'Change'], right={1, 2})}"
    )
    for name, dct in mkt.get("indices", {}).items():
        h.append(
            _trow(
                [html_escape.escape(name), _money(dct["close"]), _chg(dct["chg_pct"], pct=True)],
                right={1, 2},
            )
        )
    h.append("</table>")
    news = mkt.get("news", [])
    if news:
        normalized = [
            item
            for item in (
                news_utils.normalize_news_item(a) for a in news if isinstance(a, dict)
            )
            if item is not None
        ]
        headlines = news_utils.dedupe_and_diversify(normalized, limit=6)
    else:
        headlines = []
    if headlines:
        h.append(
            '<div class="ds" style="font-size:11px;font-weight:700;'
            'text-transform:uppercase;letter-spacing:.8px;margin:18px 0 4px;">'
            "Today\u2019s Headlines</div>"
        )
        for a in headlines:
            title = a.get("title", "") or ""
            link = a.get("link", "")
            t = html_escape.escape(title)
            body = (
                f'<a href="{html_escape.escape(link)}" '
                f'style="color:#0052FF;text-decoration:none;">{t}</a>'
                if link
                else t
            )
            meta = [a.get("publisher", "")]
            age = news_utils.format_news_time(a.get("published_at"))
            if age:
                meta.append(age)
            meta_text = " \u00b7 ".join(m for m in meta if m)
            pub = (
                f' <span class="dm" style="color:#9AA0A6;">\u2014 '
                f"{html_escape.escape(meta_text)}</span>"
                if meta_text
                else ""
            )
            summary = a.get("summary", "")
            summary_html = (
                f'<div class="dm" style="color:#5B616E;font-size:12px;'
                f'line-height:17px;margin-top:2px;">'
                f"{html_escape.escape(summary[:200])}</div>"
                if summary
                else ""
            )
            h.append(
                f'<div class="ds" style="padding:5px 0 5px 14px;font-size:13px;'
                f'line-height:19px;border-left:2px solid #E6E8EB;">{body}{pub}'
                f"{summary_html}</div>"
            )
    h.append("</td></tr>")

    # ---- Upcoming earnings / dividend / macro events ----
    events = getattr(run, "events", None) or []
    if events:
        h.append(_event_section(events))

    # ---- Portfolio snapshot ----
    h.append(
        '<tr><td class="sec" style="padding:24px 34px 26px;">'
        '<div class="sec-t" style="font-size:11px;font-weight:700;'
        'letter-spacing:1.5px;text-transform:uppercase;color:#5B616E;">'
        "Portfolio</div>"
    )
    if snap["rows"]:
        h.append(
            '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
            'width="100%" class="tbl" style="margin-top:12px;">'
            f"{
                _thead(
                    ['Ticker', 'Shares', 'Price', 'Day', 'Value (CAD)', 'Return', 'Weight'],
                    right={1, 2, 3, 4, 5, 6},
                )
            }"
        )
        for r in snap["rows"]:
            w = r["value_cad"] / snap["invested"] * 100 if snap["invested"] else 0.0
            h.append(
                _trow(
                    [
                        _ticker_cell(r["ticker"]),
                        f"{r['shares']:g}",
                        _money(r["price"]) if r["price"] else "—",
                        _chg(r["day_pct"], pct=True),
                        f'<b class="di">{_money(r["value_cad"])}</b>',
                        _chg(r["return_pct"], pct=True),
                        f'<span class="dm" style="color:#9AA0A6;">{w:.1f}%</span>',
                    ],
                    right={1, 2, 3, 4, 5, 6},
                )
            )
        h.append("</table>")
    else:
        h.append('<p class="ds" style="margin:6px 0 0;color:#5B616E;">No equity positions.</p>')
    h.append("</td></tr>")

    # ---- AI / rules-based investment plan ----
    if investment_plan_markdown:
        h.append(_investment_plan_section(investment_plan_markdown))

    # ---- Deterministic trade plans (entry/stop/target/size) ----
    if trade_plans:
        h.append(_trade_plan_section(trade_plans))

    # ---- Watchlist entry zones & "what would make me buy this" ----
    if watchlist_zones:
        h.append(_watchlist_zones_section(watchlist_zones))

    # ---- Performance vs benchmark (XIRR / true TWR) ----
    if performance_summary:
        h.append(_performance_section(performance_summary))

    # ---- Top stocks to consider ----
    if buckets["buys"]:
        h.append(
            '<tr><td class="sec" style="padding:24px 34px 26px;">'
            '<div class="sec-t" style="font-size:11px;font-weight:700;'
            'letter-spacing:1.5px;text-transform:uppercase;color:#5B616E;">'
            "Top Stocks To Consider</div>"
        )
        h.append(_fund_table(buckets["buys"], funds, "buy"))
        h.append("</td></tr>")

    # ---- Watch out ----
    if buckets["alerts"]:
        h.append(
            '<tr><td class="sec" style="padding:24px 34px 26px;">'
            '<div class="sec-t" style="font-size:11px;font-weight:700;'
            "letter-spacing:1.5px;text-transform:uppercase;"
            'color:#C3312B;">Watch Out</div>'
            '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
            'width="100%" class="tbl" style="margin-top:12px;">'
            f"{_thead(['Ticker', 'Composite', 'Day', 'Position', 'Reason'], right={1, 2})}"
        )
        for e in buckets["alerts"]:
            pos = "Held" if e["weight"] else "Watch"
            weight = f" · {e['weight']:.0f}% of portfolio" if e["weight"] else ""
            reason = e["recommendation"] or (e["anomaly_detail"] or "").replace("\n", " ")
            h.append(
                _trow(
                    [
                        _ticker_cell(e["ticker"]),
                        _chg(e["composite"]),
                        _chg(e["day_pct"] or 0, pct=True),
                        f"{pos}{html_escape.escape(weight)}",
                        f'<span class="ds" style="font-size:12px;color:#5B616E;">'
                        f"{html_escape.escape(reason)}</span>",
                    ],
                    right={1, 2},
                )
            )
        h.append("</table></td></tr>")

    # ---- Holdings valuation snapshot ----
    if funds:
        held = {t: funds[t] for t in holdings_tickers if t in funds}
        if held:
            h.append(
                '<tr><td class="sec" style="padding:24px 34px 26px;">'
                '<div class="sec-t" style="font-size:11px;font-weight:700;'
                'letter-spacing:1.5px;text-transform:uppercase;color:#5B616E;">'
                "Holdings — Valuation Snapshot</div>"
            )
            h.append(_fund_table_flat(held))
            h.append("</td></tr>")

    # ---- Buy-list valuation snapshot ----
    if funds:
        wanted = {t: funds[t] for t in buys_tickers if t in funds and t not in holdings_tickers}
        if wanted:
            h.append(
                '<tr><td class="sec" style="padding:24px 34px 26px;">'
                '<div class="sec-t" style="font-size:11px;font-weight:700;'
                'letter-spacing:1.5px;text-transform:uppercase;color:#5B616E;">'
                "Top Picks — Valuation Snapshot</div>"
            )
            h.append(_fund_table_flat(wanted))
            h.append("</td></tr>")

    # ---- Per-company news ----
    if news_map:
        h.append(
            '<tr><td class="sec" style="padding:24px 34px 26px;">'
            '<div class="sec-t" style="font-size:11px;font-weight:700;'
            'letter-spacing:1.5px;text-transform:uppercase;color:#5B616E;">'
            "Company News</div>"
        )
        for tk, items in list(news_map.items())[:6]:
            if not items:
                continue
            h.append(
                f'<div class="di" style="font-size:13px;font-weight:700;'
                f'margin:14px 0 4px;">{html_escape.escape(tk)}</div>'
            )
            for a in items[:3]:
                title = a.get("title", "") or ""
                link = a.get("link", "")
                t = html_escape.escape(title)
                body = (
                    f'<a href="{html_escape.escape(link)}" '
                    f'style="color:#0052FF;text-decoration:none;">{t}</a>'
                    if link
                    else t
                )
                h.append(
                    f'<div class="ds" style="padding:2px 0 2px 14px;'
                    f"font-size:13px;line-height:19px;"
                    f'border-left:2px solid #E6E8EB;">{body}</div>'
                )
        h.append("</td></tr>")

    # ---- Top buys (multi-factor screen) ----
    if top_buys and top_buys.get("picks"):
        h.append(_top_buys_section(top_buys))

    # ---- Market leaders / stock status ----
    if stock_status and stock_status.get("rows"):
        h.append(_stock_status_section(stock_status))

    # ---- Track record (rolling hit rate / excess return) ----
    if track_record_summary:
        h.append(_track_record_section(track_record_summary))

    # ---- Footer ----
    ts = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M (%Z)").replace(" ()", "")
    prefs = html_escape.escape(_env("EMAIL_TO", DEFAULT_RECIPIENT))
    h.append(
        f'<tr><td bgcolor="#F7F8FA" '
        f'style="background:#F7F8FA;border-top:1px solid #E6E8EB;'
        f"padding:22px 34px 26px;border-bottom-left-radius:23px;"
        f'border-bottom-right-radius:23px;">'
        f'<div class="ds" style="font-size:12px;line-height:19px;">'
        f"Generated {ts}. Scores reflect a weighted composite of sentiment, "
        f"technicals, machine learning and analyst consensus, minus an anomaly "
        f"penalty where flagged.</div>"
        f'<div class="ds" style="font-size:12px;line-height:19px;margin-top:10px;">'
        f"This email is for informational purposes only and is not financial "
        f"advice. Past performance does not guarantee future results.</div>"
        f'<div class="ds" style="font-size:12px;margin-top:14px;">'
        f'Sent by <b class="di">Stock Advisor</b> · '
        f'<a href="mailto:{prefs}" style="color:#0052FF;text-decoration:none;">'
        f"Preferences</a></div></td></tr>"
    )

    h.append("</table></td></tr></table>")

    body = "\n".join(h)
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<style>{_STYLE}</style></head>"
        '<body class="bd" '
        'style="margin:0;padding:0;width:100%;background:#F3F4F6;">'
        f"{body}</body></html>"
    )


def _fund_table(entries: list, funds: dict, chip: str) -> str:
    rows = [
        '<table role="presentation" cellspacing="0" cellpadding="0" '
        'border="0" width="100%" class="tbl" style="margin-top:12px;">',
        _thead(["Ticker", "Score", "Recommendation", "Why"], right={1}),
    ]
    for e in entries[:5]:
        why = _why_line(e)
        rows.append(
            _trow(
                [
                    f"{_ticker_cell(e['ticker'])} "
                    f'<span class="dm" style="color:#9AA0A6;font-size:11px;">'
                    f"{html_escape.escape(e.get('signal') or '')}</span>",
                    _chg(e["composite"]),
                    _rec_pill(e.get("recommendation")),
                    f'<span class="ds" style="font-size:12px;line-height:18px;'
                    f'color:#5B616E;">{html_escape.escape(why)}</span>',
                ],
                right={1},
            )
        )
    rows.append("</table>")
    return "".join(rows)


def _why_line(e: dict) -> str:
    parts = []
    comp = e["components"]
    labels = ["Sentiment", "Technical", "ML", "Analyst"]
    for lbl, v in zip(labels, comp):
        if v:
            parts.append(f"{lbl} {v:+.1f}")
    if e.get("anomaly"):
        parts.append("anomaly flagged")
    if e.get("headline"):
        hd = str(e["headline"])[:100]
        parts.append(f"top headline: {hd}")
    return " · ".join(parts) if parts else "—"


# ---------------------------------------------------------------------------
# Top-buys screen section
# ---------------------------------------------------------------------------


def _as_list(value) -> list:
    """Normalise a JSONB list (or JSON string) coming back from PostgREST."""
    if not value:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            return [value]
    return value if isinstance(value, list) else [value]


def _clean_md(text: str) -> str:
    """Strip the light Markdown the AI returns into email-friendly plain text."""
    import re

    text = re.sub(r"^#{1,6}\s*", "", text or "", flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*]\s+", "• ", text, flags=re.MULTILINE)
    text = text.replace("**", "").replace("__", "")
    return text.strip()


def _performance_section(summary: dict) -> str:
    """Render compact money-weighted / time-weighted performance vs benchmark."""
    if not summary:
        return ""
    start = str(summary.get("start") or "")
    end = str(summary.get("end") or "")
    label = str(summary.get("benchmark_label") or "Benchmark")
    twr = summary.get("twr")
    xirr = summary.get("xirr")
    bench = summary.get("benchmark_return")
    excess = summary.get("excess_return")
    mdd = summary.get("max_drawdown")

    def _pct(value) -> str:
        if value is None:
            return "—"
        return _chg(float(value) * 100.0, pct=True)

    out = [
        '<tr><td class="sec" style="padding:24px 34px 26px;'
        'border-top:1px solid #EEF0F3;">'
        '<div class="sec-t" style="font-size:11px;font-weight:700;'
        'letter-spacing:1.5px;text-transform:uppercase;color:#0052FF;">'
        "Performance vs Benchmark</div>"
        f'<div class="ds" style="font-size:13px;margin-top:6px;">'
        f"{html_escape.escape(start)} to {html_escape.escape(end)} · "
        "deposits and withdrawals excluded from TWR"
        f"{' · benchmark in CAD' if summary.get('currency_adjusted') else ''}"
        "</div>"
    ]
    stats = [
        ("TWR (time-weighted)", _pct(twr)),
        ("XIRR (money-weighted)", _pct(xirr)),
        (f"Benchmark {label}", _pct(bench)),
        ("Excess vs benchmark", _pct(excess)),
        ("Max drawdown", _pct(mdd)),
    ]
    out.append(
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="100%" style="margin-top:12px;"><tr>'
    )
    for i, (stat_label, value) in enumerate(stats):
        style = "padding:2px 0 2px 18px;border-left:1px solid #EEF0F3;"
        if i == 0:
            style = "padding:2px 0;"
        out.append(
            f'<td style="{style}">'
            f'<div class="ds" style="font-size:10px;font-weight:600;'
            f'text-transform:uppercase;letter-spacing:.3px;">'
            f"{html_escape.escape(stat_label)}</div>"
            f'<div class="di" style="font-size:16px;font-weight:700;'
            f'margin-top:3px;">{value}</div></td>'
        )
    out.append("</tr></table>")
    out.append(
        '<div class="ds" style="font-size:11px;margin-top:12px;color:#9AA0A6;">'
        "TWR compounds daily returns around external cash flows; XIRR is the "
        "annualized return on the cash you actually invested.</div>"
    )
    out.append("</td></tr>")
    return "".join(out)


def _track_record_section(summary: dict) -> str:
    """Render the rolling hit rate / excess return in a few honest lines."""
    n = int(summary.get("observations") or 0)
    if n == 0:
        return ""
    horizon = int(summary.get("horizon_days") or 30)
    hit = summary.get("hit_rate")
    excess = summary.get("mean_excess_pct")
    ic = summary.get("ic")
    sample_warning = bool(summary.get("sample_warning"))

    out = [
        '<tr><td class="sec" style="padding:24px 34px 26px;'
        'border-top:1px solid #EEF0F3;">'
        '<div class="sec-t" style="font-size:11px;font-weight:700;'
        'letter-spacing:1.5px;text-transform:uppercase;color:#0052FF;">'
        "Track Record — Rolling Signal Quality</div>"
        f'<div class="ds" style="font-size:13px;margin-top:6px;">'
        f"Forward {horizon}-day outcomes vs the benchmark. "
        "Entry is the first close after each signal (no lookahead).</div>"
    ]

    stats = [
        ("Observations", str(n)),
        ("Hit Rate", f"{hit:.1f}%" if hit is not None else "—"),
        (
            "Mean Excess",
            _chg(float(excess), pct=True) if excess is not None else "—",
        ),
        ("IC", f"{ic:+.3f}" if ic is not None else "—"),
    ]
    out.append(
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="100%" style="margin-top:12px;"><tr>'
    )
    for i, (label, value) in enumerate(stats):
        style = "padding:2px 0 2px 18px;border-left:1px solid #EEF0F3;"
        if i == 0:
            style = "padding:2px 0;"
        out.append(
            f'<td style="{style}">'
            f'<div class="ds" style="font-size:10px;font-weight:600;'
            f'text-transform:uppercase;letter-spacing:.3px;">{label}</div>'
            f'<div class="di" style="font-size:16px;font-weight:700;'
            f'margin-top:3px;">{value}</div></td>'
        )
    out.append("</tr></table>")

    caveat = (
        "⚠️ Small sample — fewer than 30 observations. Treat this as "
        "anecdotal until the track record grows."
        if sample_warning
        else "Sample size is meaningful enough to monitor, not to over-fit."
    )
    out.append(
        '<div class="ds" style="font-size:11px;margin-top:12px;color:#9AA0A6;">'
        f"{html_escape.escape(caveat)}</div>"
    )
    out.append("</td></tr>")
    return "".join(out)


def _top_buys_section(screen: dict) -> str:
    """Render the persisted multi-factor buy screen at the bottom of the email."""
    run = screen.get("run") or {}
    picks = screen.get("picks") or []
    if not picks:
        return ""

    scores = [float(p.get("score") or 0.0) for p in picks]
    upsides = [float(p.get("upside") or 0.0) for p in picks]
    avg_score = sum(scores) / len(scores)
    avg_upside = sum(upsides) / len(upsides)
    strong = sum(1 for p in picks if "strong" in str(p.get("verdict") or "").lower())
    run_date = str(run.get("run_date") or "")[:10]
    universe = str(run.get("universe") or "screen").upper()

    out = [
        '<tr><td class="sec" style="padding:24px 34px 26px;'
        'border-top:1px solid #EEF0F3;">'
        '<div class="sec-t" style="font-size:11px;font-weight:700;'
        'letter-spacing:1.5px;text-transform:uppercase;color:#0052FF;">'
        "Top Buys — Multi-Factor Screen</div>"
        f'<div class="ds" style="font-size:13px;margin-top:6px;">'
        f"{html_escape.escape(universe)} · {len(picks)} finalists"
        f"{f' · {html_escape.escape(run_date)}' if run_date else ''} · "
        "ranked on analyst conviction, quality, valuation, growth, momentum "
        "and risk</div>"
    ]

    # Stats strip
    stats = [
        ("Picks", str(len(picks))),
        ("Avg Score", f"{avg_score:.0f}/100"),
        ("Avg Upside", f"{avg_upside * 100:+.0f}%"),
        ("Strong Buy", str(strong)),
    ]
    out.append(
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="100%" style="margin-top:12px;"><tr>'
    )
    for i, (label, value) in enumerate(stats):
        style = "padding:2px 0 2px 18px;border-left:1px solid #EEF0F3;"
        if i == 0:
            style = "padding:2px 0;"
        out.append(
            f'<td style="{style}">'
            f'<div class="ds" style="font-size:10px;font-weight:600;'
            f'text-transform:uppercase;letter-spacing:.3px;">{label}</div>'
            f'<div class="di" style="font-size:16px;font-weight:700;'
            f'margin-top:3px;">{value}</div></td>'
        )
    out.append("</tr></table>")

    # Ranked picks table
    out.append(
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="100%" class="tbl" style="margin-top:14px;">'
        f"{_thead(['#', 'Ticker', 'Price', 'Upside', 'Score', 'Verdict', 'Why'], right={2, 3, 4})}"
    )
    for i, p in enumerate(picks[:10], start=1):
        tags = _as_list(p.get("tags"))
        reasons = _as_list(p.get("score_reasons"))
        risks = _as_list(p.get("risk_flags"))
        why = " · ".join(str(r) for r in reasons[:2]) or "—"
        if risks:
            why += f" · Risk: {', '.join(str(r) for r in risks)}"
        tag_txt = ", ".join(str(t) for t in tags[:3])
        ticker_cell = _ticker_cell(p.get("symbol") or "")
        if tag_txt:
            ticker_cell += (
                f' <span class="dm" style="color:#9AA0A6;font-size:10px;">'
                f"{html_escape.escape(tag_txt)}</span>"
            )
        out.append(
            _trow(
                [
                    f'<span class="dm">{i}</span>',
                    ticker_cell,
                    _money(p["price"]) if p.get("price") else "—",
                    _chg((p.get("upside") or 0) * 100, pct=True, digits=0),
                    f'<b class="di">{float(p.get("score") or 0):.0f}</b>'
                    f'<span class="dm">/100</span>',
                    _rec_pill(p.get("verdict")),
                    f'<span class="ds" style="font-size:11px;line-height:17px;'
                    f'color:#5B616E;">{html_escape.escape(why[:180])}</span>',
                ],
                right={2, 3, 4},
            )
        )
    out.append("</table>")

    narrative = _clean_md(run.get("narrative") or "")
    if narrative:
        out.append(
            '<div class="ds" style="font-size:11px;font-weight:700;'
            'text-transform:uppercase;letter-spacing:.8px;margin:18px 0 4px;">'
            "AI Investment Case &amp; Risks</div>"
            '<div class="ds" style="font-size:12px;line-height:18px;'
            'white-space:pre-wrap;color:#5B616E;">'
            f"{html_escape.escape(narrative)}</div>"
        )

    out.append("</td></tr>")
    return "".join(out)


# ---------------------------------------------------------------------------
# Market leaders / stock status section
# ---------------------------------------------------------------------------


def _cap_str(value) -> str:
    """Compact market cap ($2.5T / $340.1B / $12.0M)."""
    try:
        value = float(value or 0)
    except (TypeError, ValueError):
        return "—"
    if value <= 0:
        return "—"
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if value >= div:
            return f"${value / div:,.1f}{unit}"
    return f"${value:,.0f}"


def _stock_status_section(status: dict) -> str:
    """Render the persisted market-leader snapshot at the bottom of the email."""
    run = status.get("run") or {}
    rows = status.get("rows") or []
    if not rows:
        return ""

    grouped: dict[str, list[dict]] = {}
    for r in rows:
        grouped.setdefault(str(r.get("group_name") or "Market Leaders"), []).append(r)

    from_ath = [
        float(r["from_ath_pct"])
        for r in rows
        if r.get("from_ath_pct") is not None
    ]
    upsides = [
        float(r["upside_pct"]) for r in rows if r.get("upside_pct") is not None
    ]
    avg_from_ath = sum(from_ath) / len(from_ath) if from_ath else None
    avg_upside = sum(upsides) / len(upsides) if upsides else None
    strong = sum(
        1 for r in rows if "strong" in str(r.get("consensus") or "").lower()
    )
    run_date = str(run.get("run_date") or "")[:10]
    universe = str(run.get("universe") or ", ".join(grouped) or "market leaders")

    out = [
        '<tr><td class="sec" style="padding:24px 34px 26px;'
        'border-top:1px solid #EEF0F3;">'
        '<div class="sec-t" style="font-size:11px;font-weight:700;'
        'letter-spacing:1.5px;text-transform:uppercase;color:#0052FF;">'
        "Market Leaders — Stock Status</div>"
        f'<div class="ds" style="font-size:13px;margin-top:6px;">'
        f"{html_escape.escape(universe)} · {len(rows)} names"
        f"{f' · {html_escape.escape(run_date)}' if run_date else ''} · "
        "top market caps, distance from the all-time high and analyst "
        "consensus</div>"
    ]

    # Stats strip
    stats = [
        ("Names", str(len(rows))),
        (
            "Avg From ATH",
            f"{avg_from_ath:+.0f}%" if avg_from_ath is not None else "—",
        ),
        ("Avg Upside", f"{avg_upside:+.0f}%" if avg_upside is not None else "—"),
        ("Strong Buy", str(strong)),
    ]
    out.append(
        '<table role="presentation" cellspacing="0" cellpadding="0" border="0" '
        'width="100%" style="margin-top:12px;"><tr>'
    )
    for i, (label, value) in enumerate(stats):
        style = "padding:2px 0 2px 18px;border-left:1px solid #EEF0F3;"
        if i == 0:
            style = "padding:2px 0;"
        out.append(
            f'<td style="{style}">'
            f'<div class="ds" style="font-size:10px;font-weight:600;'
            f'text-transform:uppercase;letter-spacing:.3px;">{label}</div>'
            f'<div class="di" style="font-size:16px;font-weight:700;'
            f'margin-top:3px;">{value}</div></td>'
        )
    out.append("</tr></table>")

    for group_name, group_rows in grouped.items():
        out.append(
            '<div class="ds" style="font-size:11px;font-weight:700;'
            'text-transform:uppercase;letter-spacing:.8px;margin:18px 0 4px;">'
            f"{html_escape.escape(group_name)}</div>"
            '<table role="presentation" cellspacing="0" cellpadding="0" '
            'border="0" width="100%" class="tbl">'
            f"{_thead(['#', 'Ticker', 'Price', 'Day', 'From ATH', 'Mkt Cap', 'Consensus', 'Upside'], right={2, 3, 4, 5, 7})}"
        )
        for i, r in enumerate(group_rows[:15], start=1):
            fa = r.get("from_ath_pct")
            up = r.get("upside_pct")
            out.append(
                _trow(
                    [
                        f'<span class="dm">{i}</span>',
                        _ticker_cell(r.get("symbol") or ""),
                        _money(r["price"]) if r.get("price") else "—",
                        _chg(float(r.get("day_pct") or 0), pct=True),
                        _chg(float(fa), pct=True, digits=1) if fa is not None else "—",
                        _cap_str(r.get("market_cap")),
                        _rec_pill(r.get("consensus")),
                        _chg(float(up), pct=True, digits=1) if up is not None else "—",
                    ],
                    right={2, 3, 4, 5, 7},
                )
            )
        out.append("</table>")

    out.append(
        '<div class="ds" style="font-size:11px;margin-top:12px;color:#9AA0A6;">'
        "ATH is the highest intraday price on record (split-adjusted, not "
        "dividend-adjusted). Market caps and prices for .TO tickers are in CAD. "
        "Analyst data is best-effort from Yahoo Finance.</div>"
    )
    out.append("</td></tr>")
    return "".join(out)


def _fund_table_flat(funds: dict) -> str:
    names = list(funds)
    rows = [
        '<table role="presentation" cellspacing="0" cellpadding="0" '
        'border="0" width="100%" class="tbl" style="margin-top:12px;">',
        '<tr><td class="thead" style="padding:9px 12px;">Metric</td>',
    ]
    for n in names:
        rows.append(
            f'<td class="thead" style="padding:9px 12px;text-align:right;">'
            f"{html_escape.escape(n)}</td>"
        )
    rows.append("</tr>")
    for label, key in _FUND_KEYS:
        rows.append(
            f'<tr><td class="di" style="padding:8px 12px;font-weight:600;'
            f'font-size:12px;border-bottom:1px solid #F1F2F4;">{label}</td>'
        )
        for n in names:
            v = funds[n].get(key, "N/A")
            cell = "—" if v == "N/A" else html_escape.escape(str(v))
            rows.append(
                f'<td class="num" style="padding:8px 12px;font-size:12px;'
                f'color:#5B616E;border-bottom:1px solid #F1F2F4;">{cell}</td>'
            )
        rows.append("</tr>")
    rows.append("</table>")
    return "".join(rows)


# ---------------------------------------------------------------------------
# Delivery
# ---------------------------------------------------------------------------


def send_email(
    html_body: str, subject: str | None = None, run_date: date | None = None
) -> bool:
    """Send the newsletter via SMTP. Returns True on success."""
    if not is_smtp_configured():
        return False
    cfg = smtp_config()
    d = (run_date or market_calendar.market_today()).isoformat()
    subj = subject or f"Stock Advisor Daily Brief — {d}"

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subj
    msg["From"] = formataddr((cfg["from_name"], cfg["from_addr"]))
    msg["To"] = ", ".join(recipients())
    msg["Date"] = formatdate(localtime=True)
    msg.attach(MIMEText("Please view this newsletter in an HTML-capable client.", "plain"))
    msg.attach(MIMEText(html_body, "html"))

    if cfg["port"] == 465:
        ctx = ssl.create_default_context()
        with smtplib.SMTP_SSL(cfg["host"], cfg["port"], context=ctx) as smtp:
            smtp.login(cfg["user"], cfg["password"])
            smtp.sendmail(cfg["from_addr"], recipients(), msg.as_string())
    else:
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=30) as smtp:
            smtp.ehlo()
            if smtp.has_extn("starttls"):
                smtp.starttls()
                smtp.ehlo()
            smtp.login(cfg["user"], cfg["password"])
            smtp.sendmail(cfg["from_addr"], recipients(), msg.as_string())
    return True


def save_preview(html_body: str, run_date: date | None = None) -> str:
    """Write the rendered HTML to data/ for previewing without SMTP."""
    day = (run_date or market_calendar.market_today()).isoformat()
    path = os.path.join("data", f"newsletter_{day}.html")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html_body)
    return path


def run_newsletter(send: bool = True, preview: bool = False, include_plan: bool = True) -> bool:
    """Orchestrate building + sending the daily newsletter."""
    run = brief.run_brief(fetch_market=True)
    snap = portfolio_snapshot()
    try:
        portfolio.log_daily_snapshot()
    except Exception as exc:  # snapshot logging must never block the email
        print(f"[yellow]Daily portfolio snapshot not logged: {exc}[/yellow]")
    tickers = [r["ticker"] for r in snap["rows"]]
    tickers += [s.ticker for s in run.scores]
    tickers = list(dict.fromkeys(tickers))
    funds = _fundamentals(tickers)
    held = [s.ticker for s in run.scores if s.portfolio_weight and s.portfolio_weight > 0]
    company_news = data_client.get_ticker_news_batch(held, limit=3)
    top_buys = screener.fetch_screen(run_date=run.run_date)
    stock_status = market_leaders.fetch_snapshot(run_date=run.run_date)

    plan_markdown = None
    if include_plan:
        try:
            plan_markdown = investment_plan.generate_plan(
                run, snap, stock_status=stock_status
            )
        except Exception as exc:  # a plan failure must never block the email
            print(f"[yellow]Investment plan unavailable: {exc}[/yellow]")

    track_summary = None
    try:
        outcomes = track_record.fetch_outcomes(
            since=date.today() - timedelta(days=180)
        )
        track_summary = track_record.compact_summary(outcomes, horizon=30)
        if track_summary is None:
            track_summary = track_record.compact_summary(outcomes, horizon=7)
    except Exception as exc:
        print(f"[yellow]Track record unavailable: {exc}[/yellow]")

    trade_plans = []
    try:
        trade_plans = planning.plans_for_brief(run, limit=5)
    except Exception as exc:  # a plan failure must never block the email
        print(f"[yellow]Trade plans unavailable: {exc}[/yellow]")

    zone_rows = []
    try:
        zone_rows = watchlist_zones.build_watchlist_zones(limit=10)
    except Exception as exc:  # a zone failure must never block the email
        print(f"[yellow]Watchlist zones unavailable: {exc}[/yellow]")

    performance_summary = None
    try:
        from src.database import PortfolioSnapshot
        from src.performance_report import build_performance_report

        snapshot_count = (
            PortfolioSnapshot.select()
            .where(PortfolioSnapshot.account.is_null(True))
            .count()
        )
        if snapshot_count >= 2:
            perf_report = build_performance_report(snap=snap)
            benchmark = perf_report.get("benchmark") or {}
            performance_summary = {
                "start": perf_report.get("start"),
                "end": perf_report.get("end"),
                "twr": perf_report.get("twr"),
                "xirr": perf_report.get("xirr"),
                "max_drawdown": perf_report.get("max_drawdown"),
                "benchmark_label": benchmark.get("label"),
                "benchmark_return": benchmark.get("total_return"),
                "excess_return": benchmark.get("excess_return"),
                "currency_adjusted": benchmark.get("currency_adjusted"),
            }
    except Exception as exc:
        print(f"[yellow]Performance summary unavailable: {exc}[/yellow]")

    body = render_email(
        run,
        snap,
        funds,
        company_news,
        top_buys=top_buys,
        stock_status=stock_status,
        track_record_summary=track_summary,
        investment_plan_markdown=plan_markdown,
        trade_plans=trade_plans,
        watchlist_zones=zone_rows,
        performance_summary=performance_summary,
    )

    if not send or not is_smtp_configured():
        path = save_preview(body, run_date=run.run_date)
        print(f"[yellow]No SMTP configured — preview saved to {path}[/yellow]")
        return False

    try:
        ok = send_email(body, run_date=run.run_date)
        print(
            f"[green]Newsletter sent to {', '.join(recipients())}.[/green]"
            if ok
            else "[red]Sending failed.[/red]"
        )
        return ok
    except Exception as exc:
        print(f"[red]Newsletter send failed: {exc}[/red]")
        save_preview(body, run_date=run.run_date)
        return False
