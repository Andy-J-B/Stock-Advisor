"""Trigger GitHub Actions workflows via the repository_dispatch API.

The Streamlit dashboard uses this to start the nightly brief on demand.  The
GitHub token never leaves the dashboard process; it is sent only in the
Authorization header of the API request.

Required token scopes:
- classic PAT: ``repo`` for a private repository, ``public_repo`` for a public one
- fine-grained PAT: **Contents: Read and write** on the repository
"""

from __future__ import annotations

from dataclasses import dataclass

import requests

GITHUB_API = "https://api.github.com"
DEFAULT_EVENT_TYPE = "nightly-brief"
DEFAULT_TIMEOUT = 20


@dataclass
class DispatchConfig:
    repo: str
    token: str
    event_type: str = DEFAULT_EVENT_TYPE


def parse_repo(value: str) -> str:
    """Normalise ``owner/repo`` (also accepts a full GitHub URL)."""
    repo = (value or "").strip().rstrip("/")
    if repo.startswith(("https://github.com/", "http://github.com/")):
        repo = repo.split("github.com/", 1)[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    parts = repo.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("Repository must be in the form 'owner/repo'.")
    return repo


def workflow_runs_url(repo: str, workflow_file: str = "nightly-brief.yml") -> str:
    """Browser URL for the workflow's Actions runs."""
    return f"https://github.com/{parse_repo(repo)}/actions/workflows/{workflow_file}"


def dispatch_repository_event(
    repo: str,
    token: str,
    event_type: str = DEFAULT_EVENT_TYPE,
    client_payload: dict | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> tuple[bool, str]:
    """POST a repository_dispatch event. Returns ``(ok, message)``.

    The workflow must exist on the repository's **default branch** and declare
    ``on: repository_dispatch: types: [<event_type>]``.
    """
    if not token:
        return False, "Missing GitHub token (GITHUB_DISPATCH_TOKEN)."
    try:
        repo = parse_repo(repo)
    except ValueError as exc:
        return False, str(exc)

    url = f"{GITHUB_API}/repos/{repo}/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "stock-advisor-dashboard",
    }
    payload = {
        "event_type": event_type or DEFAULT_EVENT_TYPE,
        "client_payload": client_payload or {"source": "streamlit-dashboard"},
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        return False, f"Could not reach GitHub: {exc}"

    if response.status_code == 204:
        return True, f"Dispatched '{payload['event_type']}' to {repo}."

    detail = ""
    try:
        body = response.json()
        detail = body.get("message") or ""
    except Exception:
        detail = (response.text or "").strip()[:200]

    if response.status_code == 401:
        hint = "The token is invalid or expired."
    elif response.status_code == 403:
        hint = (
            "The token lacks permission (classic PAT needs 'repo'; fine-grained "
            "needs Contents: Read and write) or the org requires SSO authorisation."
        )
    elif response.status_code == 404:
        hint = "Repository not found, or the token cannot see it."
    elif response.status_code == 422:
        hint = "GitHub rejected the event type or payload."
    else:
        hint = "GitHub rejected the request."

    suffix = f" GitHub said: {detail}" if detail else ""
    return False, f"{hint}{suffix} (HTTP {response.status_code})"
