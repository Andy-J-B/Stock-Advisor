"""Tests for market-news normalization, dedupe and diversity helpers."""

from __future__ import annotations

from datetime import datetime, timezone

from src import news


class TestNormalize:
    def test_finnhub_shape(self):
        raw = {
            "category": "technology",
            "datetime": 1766332800,
            "headline": "Chip stocks rally",
            "image": "https://img.example/a.jpg",
            "related": "NVDA, amd, nvda",
            "source": "Reuters",
            "summary": "Semis led gains <b>today</b>.",
            "url": "https://example.com/chips",
        }
        item = news.normalize_news_item(raw)
        assert item["title"] == "Chip stocks rally"
        assert item["publisher"] == "Reuters"
        assert item["link"] == "https://example.com/chips"
        assert item["summary"] == "Semis led gains today."
        assert item["image"] == "https://img.example/a.jpg"
        assert item["category"] == "technology"
        assert item["tickers"] == ["NVDA", "AMD"]
        assert item["published_at"].endswith("Z")

    def test_newsapi_shape(self):
        raw = {
            "source": {"id": None, "name": "Bloomberg"},
            "title": "Fed holds rates",
            "description": "Policymakers kept rates steady.",
            "url": "https://example.com/fed",
            "urlToImage": "https://img.example/fed.jpg",
            "publishedAt": "2026-12-21T10:30:00Z",
        }
        item = news.normalize_news_item(raw)
        assert item["publisher"] == "Bloomberg"
        assert item["summary"] == "Policymakers kept rates steady."
        assert item["published_at"] == "2026-12-21T10:30:00Z"
        assert item["link"] == "https://example.com/fed"

    def test_legacy_minimal_shape(self):
        item = news.normalize_news_item(
            {"title": "Old headline", "publisher": "System", "link": "http://old"}
        )
        assert item["title"] == "Old headline"
        assert item["summary"] == ""
        assert item["published_at"] == ""
        assert item["tickers"] == []

    def test_drops_empty_and_unsafe_links(self):
        assert news.normalize_news_item({}) is None
        assert news.normalize_news_item("not a dict") is None
        item = news.normalize_news_item(
            {"title": "Bad link", "link": "javascript:alert(1)", "image": "data:x"}
        )
        assert item["link"] == ""
        assert item["image"] == ""

    def test_placeholder_fallback_survives(self):
        item = news.normalize_news_item(
            {"title": "Markets await new data.", "publisher": "System"}
        )
        assert item["title"] == "Markets await new data."
        assert item["link"] == ""

    def test_summary_is_truncated(self):
        long_text = "word " * 200
        item = news.normalize_news_item({"title": "T", "summary": long_text})
        assert len(item["summary"]) <= news.SUMMARY_MAX_CHARS
        assert item["summary"].endswith("\u2026")


class TestDedupeAndDiversify:
    def _item(self, title, publisher="P", link=""):
        return {"title": title, "publisher": publisher, "link": link}

    def test_dedupes_by_title_and_link(self):
        items = [
            self._item("Markets rally", "A", "https://x/1"),
            self._item("markets   rally!", "B", "https://x/1"),
            self._item("Different", "B", "https://x/2"),
        ]
        out = news.dedupe_and_diversify(items, limit=5)
        assert [i["title"] for i in out] == ["Markets rally", "Different"]

    def test_caps_per_publisher_then_backfills(self):
        items = [
            self._item("A1", "Wire"),
            self._item("A2", "Wire"),
            self._item("A3", "Wire"),
            self._item("B1", "Other"),
        ]
        out = news.dedupe_and_diversify(items, limit=3, max_per_publisher=2)
        assert [i["title"] for i in out] == ["A1", "A2", "B1"]

    def test_backfills_overflow_when_needed(self):
        items = [self._item(f"A{n}", "Wire") for n in range(1, 6)]
        out = news.dedupe_and_diversify(items, limit=4, max_per_publisher=2)
        assert [i["title"] for i in out] == ["A1", "A2", "A3", "A4"]

    def test_respects_limit_and_empty_input(self):
        items = [self._item(f"T{n}", f"P{n}") for n in range(10)]
        assert len(news.dedupe_and_diversify(items, limit=3)) == 3
        assert news.dedupe_and_diversify([], limit=3) == []
        assert news.dedupe_and_diversify(items, limit=0) == []


class TestNewsItemHtml:
    def test_renders_rich_card_and_escapes_html(self):
        item = {
            "title": "Stocks & rally on <script>alert(1)</script>",
            "publisher": "R&D <News>",
            "link": "https://example.com/a?x=1&y=2",
            "summary": "Chips <b>surge</b>.",
            "published_at": "2026-12-21T09:00:00Z",
            "category": "technology",
            "tickers": ["NVDA"],
        }
        now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
        out = news.news_item_html(item, now=now)
        assert "https://example.com/a?x=1&amp;y=2" in out
        assert "<script>" not in out
        assert "Stocks &amp; rally" in out
        assert "R&amp;D" in out
        assert "3h ago" in out
        assert "TECHNOLOGY" in out
        assert "NVDA" in out
        assert "Chips surge." in out
        assert 'rel="noopener noreferrer"' in out

    def test_legacy_item_without_link_or_summary(self):
        out = news.news_item_html({"title": "Old headline", "publisher": "System"})
        assert "Old headline" in out
        assert "<a " not in out
        assert "System" in out
        assert news.news_item_html({}) == ""

    def test_drops_javascript_link(self):
        out = news.news_item_html({"title": "Click", "link": "javascript:alert(1)"})
        assert "javascript:" not in out
        assert "<a " not in out


class TestFormatTime:
    def test_relative_ages(self):
        now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
        assert news.format_news_time("2026-12-21T11:59:30Z", now) == "just now"
        assert news.format_news_time("2026-12-21T11:15:00Z", now) == "45m ago"
        assert news.format_news_time("2026-12-21T09:00:00Z", now) == "3h ago"
        assert news.format_news_time("2026-12-19T12:00:00Z", now) == "2d ago"
        assert news.format_news_time("2026-12-01T12:00:00Z", now) == "Dec 01"

    def test_bad_values(self):
        assert news.format_news_time("") == ""
        assert news.format_news_time(None) == ""
        assert news.format_news_time("not-a-date") == ""
        assert news.format_news_time("2026-12-21T13:00:00Z", datetime(2026, 12, 21, 12, tzinfo=timezone.utc)) == ""
