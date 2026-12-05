"""Coordinates issue analysis, JSON parsing, one controlled retry, and file-path validation."""

import json
import re

from pydantic import ValidationError

from backend.ollama_client import OllamaClient
from backend.prompts import SYSTEM_PROMPT, build_issue_analysis_prompt, build_retry_prompt
from backend.schemas import FileInvestigationItem, GitHubIssueContext, IssueAnalysis


class IssueAnalyzerError(Exception):
    """Raised when the AI response cannot be parsed or validated even after retry."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _extract_json_object(raw_text: str) -> dict:
    """Parse a JSON object from raw model output, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: locate the outermost JSON object boundaries if extra prose leaked
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("AI output JSON must be an object at the top level.")
    return parsed


def _filter_valid_repo_files(
    analysis: IssueAnalysis,
    valid_file_paths: list[str],
) -> tuple[IssueAnalysis, list[str]]:
    """Ensure suggested file paths actually exist in the retrieved repository tree."""
    warnings: list[str] = []
    if not valid_file_paths:
        if analysis.files_to_investigate:
            warnings.append(
                "Repository file tree was unavailable, so unverified file suggestions were removed."
            )
            analysis = analysis.model_copy(update={"files_to_investigate": []})
        return analysis, warnings

    valid_set = set(valid_file_paths)
    kept_items: list[FileInvestigationItem] = []
    removed_count = 0

    for item in analysis.files_to_investigate:
        candidate = item.file_path.strip().lstrip("./").lstrip("/")
        if item.file_path in valid_set:
            kept_items.append(item)
        elif candidate in valid_set:
            kept_items.append(item.model_copy(update={"file_path": candidate}))
        else:
            removed_count += 1

    if removed_count > 0:
        warnings.append(
            f"Filtered out {removed_count} suggested file path(s) that were not found in the repository tree."
        )
        analysis = analysis.model_copy(update={"files_to_investigate": kept_items})

    return analysis, warnings


class IssueAnalyzer:
    """Analyzes a GitHubIssueContext using Ollama and validates the structured result."""

    def __init__(self, ollama_client: OllamaClient) -> None:
        self.ollama_client = ollama_client

    async def analyze(self, context: GitHubIssueContext) -> tuple[IssueAnalysis, list[str]]:
        """Run AI analysis with one controlled retry on invalid JSON or schema errors."""
        user_prompt = build_issue_analysis_prompt(context)
        raw_output = await self.ollama_client.generate_json(SYSTEM_PROMPT, user_prompt)

        last_error: str | None = None
        for attempt in range(2):
            try:
                payload = _extract_json_object(raw_output)
                analysis = IssueAnalysis.model_validate(payload)
                validated_analysis, filter_warnings = _filter_valid_repo_files(
                    analysis, context.file_paths
                )
                return validated_analysis, filter_warnings
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = str(exc)
                if attempt == 0:
                    retry_prompt = build_retry_prompt(raw_output, last_error)
                    raw_output = await self.ollama_client.generate_json(SYSTEM_PROMPT, retry_prompt)

        raise IssueAnalyzerError(
            "The local AI model returned an invalid response format twice. "
            "Please try analyzing the issue again.",
            status_code=502,
        )
