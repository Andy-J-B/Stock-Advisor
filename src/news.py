"""Pure helpers for normalizing, deduping and diversifying news items.

The nightly brief stores market news as JSON in ``market_overview.news`` and
the dashboard renders it. Different providers use different shapes (Finnhub
uses ``headline``/``source``/``datetime``; NewsAPI nests ``source.name`` and
uses ``description``/``publishedAt``). Everything is normalized here to one
JSON-friendly shape so callers never have to branch on the provider:

    {
        "title": str,
        "publisher": str,
        "link": str,
        "summary": str,
        "published_at": str,   # ISO-8601 UTC, or "" when unknown
        "image": str,
        "category": str,
        "tickers": list[str],
    }

Older rows in Postgres only have title/publisher/link; every helper treats
missing fields as empty strings so the dashboard and newsletter keep working.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

SUMMARY_MAX_CHARS = 280
MAX_TICKERS = 5
MAX_PER_PUBLISHER = 2

_TAG_RE = re.compile(r"<[^>]+>")
_BLOCK_TAG_RE = re.compile(r"</?(?:p|br|div|li|ul|ol|h[1-6]|tr|td)\b[^>]*>", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_TICKER_RE = re.compile(r"[^A-Z0-9.\-]")


def clean_text(value, limit: int = SUMMARY_MAX_CHARS) -> str:
    """Strip HTML tags/entities, collapse whitespace and cap the length."""
    if not isinstance(value, str):
        return ""
    text = _TAG_RE.sub("", _BLOCK_TAG_RE.sub(" ", value))
    text = _WS_RE.sub(" ", html.unescape(text)).strip()
    if limit and len(text) > limit:
        text = text[: limit - 1].rstrip() + "\u2026"
    return text


def safe_url(value) -> str:
    """Return the URL only when it is an http(s) link, else an empty string."""
    if not isinstance(value, str):
        return ""
    url = value.strip()
    if not url:
        return ""
    try:
        parsed = urlparse(url)
    except ValueError:
        return ""
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return ""
    return url


def _to_iso(value) -> str:
    """Normalize unix seconds, ISO strings or datetimes to UTC ISO-8601."""
    if value in (None, ""):
        return ""
    try:
        if isinstance(value, (int, float)):
            dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
        elif isinstance(value, datetime):
            dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
            dt = dt.astimezone(timezone.utc)
        elif isinstance(value, str):
            raw = value.strip()
            if not raw:
                return ""
            if raw.endswith("Z"):
                raw = raw[:-1] + "+00:00"
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            dt = dt.astimezone(timezone.utc)
        else:
            return ""
    except (ValueError, OSError, OverflowError):
        return ""
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _clean_tickers(value) -> list[str]:
    if isinstance(value, str):
        parts = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        parts = list(value)
    else:
        return []
    tickers: list[str] = []
    for part in parts:
        if not isinstance(part, str):
            continue
        ticker = _TICKER_RE.sub("", part.strip().upper())
        if ticker and ticker not in tickers:
            tickers.append(ticker)
        if len(tickers) >= MAX_TICKERS:
            break
    return tickers


def _publisher(raw: dict) -> str:
    source = raw.get("publisher") or raw.get("source")
    if isinstance(source, dict):
        source = source.get("name") or source.get("displayName")
    return clean_text(source, limit=80) if isinstance(source, str) else ""


def normalize_news_item(raw, default_category: str = "general") -> dict | None:
    """Coerce a provider article (Finnhub, NewsAPI, legacy) into one shape.

    Returns ``None`` when the article has no usable title or link. Rule-based
    placeholder entries (publisher ``System`` with no link) are preserved.
    """
    if not isinstance(raw, dict):
        return None
    title = clean_text(raw.get("title") or raw.get("headline"), limit=200)
    link = safe_url(raw.get("link") or raw.get("url"))
    if not title and not link:
        return None
    summary = clean_text(raw.get("summary") or raw.get("description") or "")
    category = clean_text(raw.get("category"), limit=40) or default_category
    return {
        "title": title,
        "publisher": _publisher(raw),
        "link": link,
        "summary": summary,
        "published_at": _to_iso(raw.get("published_at") or raw.get("publishedAt") or raw.get("datetime") or raw.get("time_published")),
        "image": safe_url(raw.get("image") or raw.get("urlToImage")),
        "category": category.lower(),
        "tickers": _clean_tickers(raw.get("tickers") or raw.get("related")),
    }


def _dedupe_key(item: dict) -> str:
    title = re.sub(r"[^a-z0-9]+", " ", (item.get("title") or "").lower()).strip()
    if title:
        return "t:" + title
    return "u:" + (item.get("link") or "").lower()


def dedupe_and_diversify(
    items: list[dict],
    limit: int = 10,
    max_per_publisher: int = MAX_PER_PUBLISHER,
) -> list[dict]:
    """Drop duplicate/empty articles and spread the list across publishers.

    First pass keeps at most ``max_per_publisher`` items per publisher (in the
    original order). If that yields fewer than ``limit`` items, a second pass
    fills the remainder from the overflow so the cap never shrinks the list.
    """
    if limit <= 0:
        return []
    seen_keys: set[str] = set()
    seen_links: set[str] = set()
    unique: list[dict] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        title = (item.get("title") or "").strip()
        link = (item.get("link") or "").strip()
        if not title and not link:
            continue
        key = _dedupe_key(item)
        link_key = link.lower().rstrip("/")
        if key in seen_keys or (link_key and link_key in seen_links):
            continue
        seen_keys.add(key)
        if link_key:
            seen_links.add(link_key)
        unique.append(item)

    chosen: list[dict] = []
    overflow: list[dict] = []
    counts: dict[str, int] = {}
    for item in unique:
        publisher = (item.get("publisher") or "").strip().lower() or "_unknown"
        if counts.get(publisher, 0) < max(1, max_per_publisher):
            counts[publisher] = counts.get(publisher, 0) + 1
            chosen.append(item)
            if len(chosen) >= limit:
                return chosen
        else:
            overflow.append(item)
    for item in overflow:
        if len(chosen) >= limit:
            break
        chosen.append(item)
    return chosen


def news_item_html(item: dict, now: datetime | None = None) -> str:
    """Render one news item as a compact HTML card (all fields escaped).

    Used by the Streamlit dashboard via ``st.markdown(..., unsafe_allow_html=True)``.
    Returns an empty string for items without a title or link.
    """
    normalized = normalize_news_item(item)
    if normalized is None:
        return ""
    title = html.escape(normalized["title"])
    link = normalized["link"]
    if link:
        headline = (
            f'<a href="{html.escape(link, quote=True)}" target="_blank" '
            'rel="noopener noreferrer" style="color:inherit;text-decoration:none;">'
            f"{title}</a>"
        )
    else:
        headline = title

    meta_parts: list[str] = []
    if normalized["publisher"]:
        meta_parts.append(html.escape(normalized["publisher"]))
    age = format_news_time(normalized["published_at"], now=now)
    if age:
        meta_parts.append(html.escape(age))
    if normalized["category"] and normalized["category"] != "general":
        meta_parts.append(html.escape(normalized["category"].upper()))
    meta_html = ""
    if meta_parts:
        meta_html = (
            '<div style="font-size:12px;opacity:.65;margin-top:3px;">'
            + " &middot; ".join(meta_parts)
            + "</div>"
        )
    tickers_html = ""
    if normalized["tickers"]:
        chips = " ".join(
            '<span style="display:inline-block;font-size:11px;font-weight:600;'
            'padding:1px 6px;margin:5px 4px 0 0;border-radius:4px;'
            'background:rgba(0,82,255,0.12);color:#0052FF;">'
            f"{html.escape(ticker)}</span>"
            for ticker in normalized["tickers"]
        )
        tickers_html = f"<div>{chips}</div>"
    summary_html = ""
    if normalized["summary"]:
        summary_html = (
            '<div style="font-size:13px;line-height:1.4;margin-top:5px;opacity:.85;">'
            f"{html.escape(normalized['summary'])}</div>"
        )
    return (
        '<div style="border-left:3px solid #0052FF;padding:8px 12px;'
        'margin-bottom:10px;border-radius:0 6px 6px 0;background:rgba(127,127,127,0.08);">'
        f'<div style="font-size:14px;font-weight:600;line-height:1.35;">{headline}</div>'
        f"{meta_html}{tickers_html}{summary_html}</div>"
    )


def format_news_time(value, now: datetime | None = None) -> str:
    """Human-friendly age for an ISO timestamp (e.g. ``3h ago``)."""
    if not value:
        return ""
    raw = str(value).strip()
    if not raw:
        return ""
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    delta = (now - parsed).total_seconds()
    if delta < 0:
        return ""
    if delta < 60:
        return "just now"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    if delta < 86400:
        return f"{int(delta // 3600)}h ago"
    if delta < 7 * 86400:
        return f"{int(delta // 86400)}d ago"
    return parsed.strftime("%b %d")
