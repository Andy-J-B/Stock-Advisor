"""Tests for the normalized, diversified macro-news fetcher."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src import data_client
from src.database import ALL_MODELS, db, init_db


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    monkeypatch.setattr(data_client, "FINNHUB_KEY", "")
    monkeypatch.setattr(data_client, "NEWSAPI_KEY", "")
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def _resp(payload):
    return SimpleNamespace(json=lambda: payload)


class TestGetMacroNews:
    def test_placeholder_fallback_without_keys(self):
        items = data_client.get_macro_news()
        assert len(items) == 1
        assert items[0]["publisher"] == "System"
        assert set(items[0]) >= {
            "title",
            "publisher",
            "link",
            "summary",
            "published_at",
            "image",
            "category",
            "tickers",
        }

    def test_finnhub_items_are_normalized_and_diversified(self, monkeypatch):
        monkeypatch.setattr(data_client, "FINNHUB_KEY", "key")
        payload = [
            {
                "headline": f"Wire story {i}",
                "source": "Wire",
                "url": f"https://wire.example/{i}",
                "summary": f"Summary {i}",
                "datetime": 1766332800 + i,
                "image": "",
                "related": "SPY",
                "category": "general",
            }
            for i in range(4)
        ] + [
            {
                "headline": "Other outlet story",
                "source": "Other",
                "url": "https://other.example/1",
                "summary": "A different take.",
                "datetime": 1766332900,
                "category": "general",
            }
        ]
        calls = []

        def fake_get(url, *a, **k):
            calls.append(url)
            return _resp(payload)

        monkeypatch.setattr(data_client._http, "get", fake_get)
        items = data_client.get_macro_news(limit=4)
        assert len(calls) == 1
        assert [i["publisher"] for i in items] == ["Wire", "Wire", "Other", "Wire"]
        assert items[0]["summary"] == "Summary 0"
        assert items[0]["tickers"] == ["SPY"]
        assert items[0]["published_at"].endswith("Z")

    def test_dedupes_repeated_titles(self, monkeypatch):
        monkeypatch.setattr(data_client, "FINNHUB_KEY", "key")
        payload = [
            {"headline": "Same story", "source": "A", "url": "https://a/1"},
            {"headline": "Same story!", "source": "B", "url": "https://b/1"},
            {"headline": "Different", "source": "B", "url": "https://b/2"},
        ]
        monkeypatch.setattr(data_client._http, "get", lambda *a, **k: _resp(payload))
        items = data_client.get_macro_news(limit=5)
        assert [i["title"] for i in items] == ["Same story", "Different"]

    def test_newsapi_fallback_is_normalized(self, monkeypatch):
        monkeypatch.setattr(data_client, "NEWSAPI_KEY", "key")
        payload = {
            "articles": [
                {
                    "source": {"name": "Bloomberg"},
                    "title": "Fed holds rates",
                    "description": "Policymakers kept rates steady.",
                    "url": "https://example.com/fed",
                    "urlToImage": "https://img.example/fed.jpg",
                    "publishedAt": "2026-12-21T10:30:00Z",
                }
            ]
        }
        monkeypatch.setattr(data_client._http, "get", lambda *a, **k: _resp(payload))
        items = data_client.get_macro_news()
        assert len(items) == 1
        assert items[0]["publisher"] == "Bloomberg"
        assert items[0]["summary"] == "Policymakers kept rates steady."
        assert items[0]["link"] == "https://example.com/fed"
        assert items[0]["published_at"] == "2026-12-21T10:30:00Z"
        assert items[0]["category"] == "business"

    def test_provider_errors_fall_back_to_placeholder(self, monkeypatch):
        monkeypatch.setattr(data_client, "FINNHUB_KEY", "key")
        monkeypatch.setattr(data_client, "NEWSAPI_KEY", "key")

        def boom(*a, **k):
            raise RuntimeError("network down")

        monkeypatch.setattr(data_client._http, "get", boom)
        items = data_client.get_macro_news()
        assert len(items) == 1
        assert items[0]["publisher"] == "System"

    def test_empty_provider_response_falls_back(self, monkeypatch):
        monkeypatch.setattr(data_client, "FINNHUB_KEY", "key")
        monkeypatch.setattr(data_client._http, "get", lambda *a, **k: _resp([]))
        items = data_client.get_macro_news()
        assert len(items) == 1
        assert items[0]["publisher"] == "System"
