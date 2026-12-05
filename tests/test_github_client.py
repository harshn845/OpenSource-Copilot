"""Tests for GitHub URL parsing, API response parsing, file-tree handling, and errors."""

import asyncio
import httpx
import pytest

from backend.config import Settings
from backend.github_client import GitHubClient, GitHubClientError, parse_github_issue_url


def _test_settings(max_tree_paths: int = 250) -> Settings:
    return Settings(
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen3.5:4b",
        ollama_timeout_seconds=10.0,
        github_token=None,
        github_api_base_url="https://api.github.com",
        github_timeout_seconds=5.0,
        max_comments=10,
        max_issue_body_chars=4000,
        max_comment_chars=800,
        max_tree_paths=max_tree_paths,
        backend_url="http://127.0.0.1:8000",
    )


def test_parse_valid_github_issue_url() -> None:
    """Valid public GitHub issue URLs are parsed into owner, repo, and issue number."""
    ref = parse_github_issue_url("https://github.com/ollama/ollama-python/issues/686")
    assert ref.owner == "ollama"
    assert ref.repo == "ollama-python"
    assert ref.issue_number == 686
    assert ref.html_url == "https://github.com/ollama/ollama-python/issues/686"


def test_reject_invalid_github_urls() -> None:
    """Malformed or non-GitHub URLs are rejected with a clear error."""
    invalid_urls = [
        "",
        "not-a-url",
        "https://gitlab.com/org/repo/issues/1",
        "https://github.com/ollama/ollama-python",
        "https://github.com/ollama/ollama-python/issues/abc",
        "https://github.com/ollama/ollama-python/issues/0",
    ]
    for url in invalid_urls:
        with pytest.raises(GitHubClientError) as exc_info:
            parse_github_issue_url(url)
        assert exc_info.value.status_code == 400


def test_reject_pull_request_url() -> None:
    """Pull request URLs are explicitly rejected."""
    with pytest.raises(GitHubClientError) as exc_info:
        parse_github_issue_url("https://github.com/ollama/ollama-python/pull/123")
    assert exc_info.value.status_code == 400
    assert "pull request" in exc_info.value.message.lower()


def test_fetch_issue_context_success_and_tree_parsing() -> None:
    """GitHub issue details, comments, and blob file paths are parsed accurately."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/repos/octocat/demo/issues/42":
            return httpx.Response(
                200,
                json={
                    "title": "Crash on empty config",
                    "body": "App crashes when config is empty.",
                    "state": "open",
                    "comments": 1,
                    "labels": [{"name": "bug"}, {"name": "good first issue"}],
                    "html_url": "https://github.com/octocat/demo/issues/42",
                },
            )
        if path == "/repos/octocat/demo":
            return httpx.Response(
                200,
                json={"full_name": "octocat/demo", "default_branch": "main"},
            )
        if path == "/repos/octocat/demo/issues/42/comments":
            return httpx.Response(
                200,
                json=[
                    {
                        "user": {"login": "helper"},
                        "body": "I reproduced this on Python 3.12.",
                        "created_at": "2026-01-01T00:00:00Z",
                    }
                ],
            )
        if path == "/repos/octocat/demo/git/trees/main":
            return httpx.Response(
                200,
                json={
                    "truncated": False,
                    "tree": [
                        {"path": "src", "type": "tree"},
                        {"path": "src/config.py", "type": "blob"},
                        {"path": "tests/test_config.py", "type": "blob"},
                    ],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async def run() -> None:
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = GitHubClient(settings=_test_settings(), http_client=http_client)
            ctx = await client.fetch_issue_context("https://github.com/octocat/demo/issues/42")
            assert ctx.title == "Crash on empty config"
            assert ctx.state == "open"
            assert ctx.labels == ["bug", "good first issue"]
            assert ctx.default_branch == "main"
            assert len(ctx.comments) == 1
            assert ctx.comments[0].author == "helper"
            assert ctx.file_paths == ["src/config.py", "tests/test_config.py"]
            assert ctx.tree_truncated is False

    asyncio.run(run())


def test_fetch_issue_handles_404_and_rate_limit() -> None:
    """GitHub 404 and 403 rate-limit errors raise user-friendly GitHubClientError."""

    def handler_404(_: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"message": "Not Found"})

    def handler_rate_limit(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            headers={"X-RateLimit-Remaining": "0"},
            json={"message": "API rate limit exceeded"},
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_404)) as http_client:
            client = GitHubClient(settings=_test_settings(), http_client=http_client)
            with pytest.raises(GitHubClientError) as exc_404:
                await client.fetch_issue_context("https://github.com/octocat/demo/issues/999")
            assert exc_404.value.status_code == 404

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_rate_limit)) as http_client:
            client = GitHubClient(settings=_test_settings(), http_client=http_client)
            with pytest.raises(GitHubClientError) as exc_rl:
                await client.fetch_issue_context("https://github.com/octocat/demo/issues/1")
            assert exc_rl.value.status_code == 429
            assert "rate limit" in exc_rl.value.message.lower()

    asyncio.run(run())


def test_tree_truncation_and_optional_failure_graceful_degradation() -> None:
    """Large trees are capped and optional comment/tree failures do not crash."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/repos/octocat/big/issues/5":
            return httpx.Response(
                200,
                json={"title": "Big repo issue", "body": "Details", "state": "open", "comments": 2},
            )
        if path == "/repos/octocat/big":
            return httpx.Response(200, json={"full_name": "octocat/big", "default_branch": "main"})
        if path == "/repos/octocat/big/issues/5/comments":
            return httpx.Response(500)
        if path == "/repos/octocat/big/git/trees/main":
            return httpx.Response(
                200,
                json={
                    "truncated": False,
                    "tree": [{"path": f"file_{i}.py", "type": "blob"} for i in range(10)],
                },
            )
        return httpx.Response(404)

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = GitHubClient(settings=_test_settings(max_tree_paths=3), http_client=http_client)
            ctx = await client.fetch_issue_context("https://github.com/octocat/big/issues/5")
            assert len(ctx.file_paths) == 3
            assert ctx.tree_truncated is True
            assert ctx.comments == []
            assert len(ctx.warnings) >= 2

    asyncio.run(run())
