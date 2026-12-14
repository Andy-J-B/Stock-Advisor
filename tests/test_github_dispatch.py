"""Tests for the GitHub repository_dispatch helper (hermetic — no network)."""

import pytest

from src import github_dispatch


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


def test_parse_repo_variants():
    assert github_dispatch.parse_repo("owner/repo") == "owner/repo"
    assert github_dispatch.parse_repo("https://github.com/owner/repo") == "owner/repo"
    assert github_dispatch.parse_repo("https://github.com/owner/repo.git/") == "owner/repo"
    with pytest.raises(ValueError):
        github_dispatch.parse_repo("not-a-repo")


def test_dispatch_success_posts_expected_request(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update(url=url, headers=headers, json=json, timeout=timeout)
        return _FakeResponse(204)

    monkeypatch.setattr(github_dispatch.requests, "post", fake_post)
    ok, message = github_dispatch.dispatch_repository_event(
        "owner/repo", "tok", "nightly-brief", {"source": "test"}
    )

    assert ok is True
    assert "owner/repo" in message
    assert captured["url"] == "https://api.github.com/repos/owner/repo/dispatches"
    assert captured["headers"]["Authorization"] == "Bearer tok"
    assert captured["headers"]["Accept"] == "application/vnd.github+json"
    assert captured["json"] == {
        "event_type": "nightly-brief",
        "client_payload": {"source": "test"},
    }
    assert captured["timeout"] == github_dispatch.DEFAULT_TIMEOUT


def test_dispatch_requires_token(monkeypatch):
    def boom(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("should not call GitHub without a token")

    monkeypatch.setattr(github_dispatch.requests, "post", boom)
    ok, message = github_dispatch.dispatch_repository_event("owner/repo", "")
    assert ok is False
    assert "GITHUB_DISPATCH_TOKEN" in message


@pytest.mark.parametrize(
    "status,expected",
    [
        (401, "invalid or expired"),
        (403, "lacks permission"),
        (404, "Repository not found"),
        (422, "rejected the event type"),
        (500, "rejected the request"),
    ],
)
def test_dispatch_error_messages(monkeypatch, status, expected):
    monkeypatch.setattr(
        github_dispatch.requests,
        "post",
        lambda *a, **k: _FakeResponse(status, {"message": "nope"}),
    )
    ok, message = github_dispatch.dispatch_repository_event("owner/repo", "tok")
    assert ok is False
    assert expected in message
    assert f"HTTP {status}" in message
    assert "nope" in message


def test_dispatch_network_error(monkeypatch):
    def boom(*args, **kwargs):
        raise github_dispatch.requests.ConnectionError("offline")

    monkeypatch.setattr(github_dispatch.requests, "post", boom)
    ok, message = github_dispatch.dispatch_repository_event("owner/repo", "tok")
    assert ok is False
    assert "Could not reach GitHub" in message


def test_workflow_runs_url():
    assert (
        github_dispatch.workflow_runs_url("owner/repo")
        == "https://github.com/owner/repo/actions/workflows/nightly-brief.yml"
    )
