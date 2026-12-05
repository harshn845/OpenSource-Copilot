"""Tests for Pydantic schemas and analysis validation."""

import pytest
from pydantic import ValidationError

from backend.schemas import IssueAnalysis


def _valid_analysis_payload() -> dict:
    return {
        "issue_summary": "A beginner-friendly summary of the issue.",
        "problem_explanation": "Detailed explanation without jargon.",
        "actual_problem": "The function raises an error on empty input.",
        "expected_behavior": "It should return an empty list.",
        "required_skills": ["Python", "Pytest"],
        "difficulty": "Beginner",
        "difficulty_reason": "Small scope and clear reproduction.",
        "files_to_investigate": [
            {
                "file_path": "src/client.py",
                "reason": "Handles input parsing.",
                "what_to_check": "Check how empty strings are handled.",
            }
        ],
        "suggested_tests": [
            {
                "test_name": "test_empty_input",
                "test_description": "Pass an empty string to parse_input.",
                "expected_result": "Returns an empty list without raising.",
            }
        ],
        "debugging_checklist": [
            "Read the issue and reproduce with an empty string.",
            "Inspect src/client.py.",
        ],
        "assumptions": ["Source code contents were not directly inspected."],
        "confidence": "Medium",
    }


def test_valid_issue_analysis_schema() -> None:
    """A complete, well-formed payload passes IssueAnalysis validation."""
    analysis = IssueAnalysis.model_validate(_valid_analysis_payload())
    assert analysis.difficulty == "Beginner"
    assert len(analysis.files_to_investigate) == 1
    assert analysis.files_to_investigate[0].file_path == "src/client.py"


def test_difficulty_case_normalization() -> None:
    """Difficulty values are normalized to Title Case."""
    payload = _valid_analysis_payload()
    payload["difficulty"] = "intermediate"
    analysis = IssueAnalysis.model_validate(payload)
    assert analysis.difficulty == "Intermediate"


def test_invalid_difficulty_rejected() -> None:
    """Unknown difficulty values fail Pydantic validation."""
    payload = _valid_analysis_payload()
    payload["difficulty"] = "Expert"
    with pytest.raises(ValidationError):
        IssueAnalysis.model_validate(payload)


def test_missing_required_field_rejected() -> None:
    """Missing required fields fail Pydantic validation."""
    payload = _valid_analysis_payload()
    del payload["issue_summary"]
    with pytest.raises(ValidationError):
        IssueAnalysis.model_validate(payload)
