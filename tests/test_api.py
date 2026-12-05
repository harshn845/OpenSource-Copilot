"""Tests for FastAPI endpoints (/health, /api/models, /api/analyze)."""

import json
from fastapi.testclient import TestClient

from backend.github_client import GitHubClientError
from backend.main import app, get_github_client, get_ollama_client
from backend.schemas import GitHubIssueContext


class _MockGitHubClient:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    async def fetch_issue_context(self, issue_url: str) -> GitHubIssueContext:
        if self.should_fail:
            raise GitHubClientError("Issue not found.", status_code=404)
        return GitHubIssueContext(
            owner="ollama",
            repo="ollama-python",
            repo_full_name="ollama/ollama-python",
            issue_number=686,
            title="Example issue",
            body="Something failed when streaming.",
            state="open",
            labels=["bug"],
            html_url=issue_url,
            default_branch="main",
            comments=[],
            file_paths=["ollama/_client.py", "tests/test_client.py"],
        )


class _MockOllamaClient:
    def __init__(self, reachable: bool = True, model_available: bool = True) -> None:
        self.reachable = reachable
        self.model_available = model_available

    async def check_health(self) -> tuple[bool, list[str], bool, str]:
        if not self.reachable:
            return False, [], False, "Ollama is not running."
        if not self.model_available:
            return True, ["llama3:latest"], False, "Model qwen3.5:4b missing."
        return True, ["qwen3.5:4b"], True, "Ollama is ready."

    async def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps(
            {
                "issue_summary": "Streaming fails under certain conditions.",
                "problem_explanation": "The client does not handle a stream edge case.",
                "actual_problem": "Stream stops unexpectedly.",
                "expected_behavior": "Stream completes cleanly.",
                "required_skills": ["Python", "HTTPX"],
                "difficulty": "Intermediate",
                "difficulty_reason": "Requires understanding async streaming.",
                "files_to_investigate": [
                    {
                        "file_path": "ollama/_client.py",
                        "reason": "Contains streaming client logic.",
                        "what_to_check": "Check stream chunk parsing.",
                    }
                ],
                "suggested_tests": [
                    {
                        "test_name": "test_streaming_edge_case",
                        "test_description": "Simulate chunked stream response.",
                        "expected_result": "All chunks are yielded.",
                    }
                ],
                "debugging_checklist": [
                    "Reproduce the streaming issue locally.",
                    "Inspect ollama/_client.py.",
                ],
                "assumptions": ["Only file paths were inspected."],
                "confidence": "Medium",
            }
        )


def test_health_endpoint_ok_and_degraded() -> None:
    """GET /health reports ok when Ollama + model are ready, degraded otherwise."""
    app.dependency_overrides[get_ollama_client] = lambda: _MockOllamaClient(True, True)
    try:
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["ollama_reachable"] is True
        assert body["model_available"] is True

        app.dependency_overrides[get_ollama_client] = lambda: _MockOllamaClient(False, False)
        resp_down = client.get("/health")
        assert resp_down.status_code == 200
        assert resp_down.json()["status"] == "degraded"
    finally:
        app.dependency_overrides.clear()


def test_models_endpoint() -> None:
    """GET /api/models returns configured model and Ollama status."""
    app.dependency_overrides[get_ollama_client] = lambda: _MockOllamaClient(True, True)
    try:
        client = TestClient(app)
        resp = client.get("/api/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["configured_model"] == "qwen3.5:4b"
        assert data["ollama_reachable"] is True
        assert "qwen3.5:4b" in data["available_models"]
    finally:
        app.dependency_overrides.clear()


def test_analyze_endpoint_success() -> None:
    """POST /api/analyze returns validated GitHub + Ollama analysis."""
    app.dependency_overrides[get_github_client] = lambda: _MockGitHubClient(should_fail=False)
    app.dependency_overrides[get_ollama_client] = lambda: _MockOllamaClient(True, True)
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/analyze",
            json={"issue_url": "https://github.com/ollama/ollama-python/issues/686"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["issue"]["issue_number"] == 686
        assert data["analysis"]["difficulty"] == "Intermediate"
        assert data["analysis"]["files_to_investigate"][0]["file_path"] == "ollama/_client.py"
    finally:
        app.dependency_overrides.clear()


def test_analyze_endpoint_propagates_github_error() -> None:
    """POST /api/analyze returns clean HTTP error when GitHub fetch fails."""
    app.dependency_overrides[get_github_client] = lambda: _MockGitHubClient(should_fail=True)
    app.dependency_overrides[get_ollama_client] = lambda: _MockOllamaClient(True, True)
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/analyze",
            json={"issue_url": "https://github.com/ollama/ollama-python/issues/999999"},
        )
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Issue not found."
    finally:
        app.dependency_overrides.clear()
