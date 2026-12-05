"""Tests for IssueAnalyzer retry logic and repository file-path validation."""

import asyncio
import json
import pytest

from backend.issue_analyzer import IssueAnalyzer, IssueAnalyzerError
from backend.schemas import GitHubIssueContext


class _StubOllamaClient:
    """Deterministic stub for OllamaClient.generate_json."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        return self._responses.pop(0)


def _sample_context() -> GitHubIssueContext:
    return GitHubIssueContext(
        owner="octocat",
        repo="demo",
        repo_full_name="octocat/demo",
        issue_number=10,
        title="Handle missing key",
        body="KeyError raised when key is absent.",
        state="open",
        labels=["bug"],
        html_url="https://github.com/octocat/demo/issues/10",
        default_branch="main",
        comments=[],
        file_paths=["src/parser.py", "tests/test_parser.py"],
    )


def _valid_ai_json(file_paths: list[str]) -> str:
    return json.dumps(
        {
            "issue_summary": "Fixes a KeyError when an optional key is missing.",
            "problem_explanation": "The parser assumes a key always exists.",
            "actual_problem": "KeyError is raised.",
            "expected_behavior": "Default value should be returned.",
            "required_skills": ["Python", "Dictionaries"],
            "difficulty": "Beginner",
            "difficulty_reason": "Single function check.",
            "files_to_investigate": [
                {
                    "file_path": path,
                    "reason": "Relevant file.",
                    "what_to_check": "Check dictionary lookup.",
                }
                for path in file_paths
            ],
            "suggested_tests": [
                {
                    "test_name": "test_missing_key",
                    "test_description": "Call parser without optional key.",
                    "expected_result": "Returns default without error.",
                }
            ],
            "debugging_checklist": ["Reproduce KeyError", "Inspect src/parser.py"],
            "assumptions": ["Source code was not directly read."],
            "confidence": "High",
        }
    )


def test_analyzer_filters_hallucinated_file_paths() -> None:
    """Suggested file paths not present in the GitHub file tree are removed."""
    ollama_stub = _StubOllamaClient(
        [_valid_ai_json(["src/parser.py", "src/does_not_exist.py"])]
    )
    analyzer = IssueAnalyzer(ollama_client=ollama_stub)  # type: ignore[arg-type]

    analysis, warnings = asyncio.run(analyzer.analyze(_sample_context()))
    assert [f.file_path for f in analysis.files_to_investigate] == ["src/parser.py"]
    assert any("Filtered out 1" in w for w in warnings)


def test_analyzer_retries_once_on_invalid_json() -> None:
    """Analyzer performs one controlled retry when the first AI output is invalid JSON."""
    ollama_stub = _StubOllamaClient(
        [
            "not valid json at all",
            _valid_ai_json(["src/parser.py"]),
        ]
    )
    analyzer = IssueAnalyzer(ollama_client=ollama_stub)  # type: ignore[arg-type]

    analysis, _ = asyncio.run(analyzer.analyze(_sample_context()))
    assert ollama_stub.calls == 2
    assert analysis.difficulty == "Beginner"


def test_analyzer_raises_after_second_invalid_response() -> None:
    """Analyzer raises IssueAnalyzerError cleanly if retry also produces invalid output."""
    ollama_stub = _StubOllamaClient(["{bad json", "still bad json"])
    analyzer = IssueAnalyzer(ollama_client=ollama_stub)  # type: ignore[arg-type]

    with pytest.raises(IssueAnalyzerError) as exc_info:
        asyncio.run(analyzer.analyze(_sample_context()))
    assert ollama_stub.calls == 2
    assert exc_info.value.status_code == 502
