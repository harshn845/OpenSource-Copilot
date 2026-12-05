"""Pydantic schemas for GitHub data, AI analysis output, and FastAPI responses."""

from typing import Literal
from pydantic import BaseModel, Field, field_validator


class AnalyzeIssueRequest(BaseModel):
    """Request payload for analyzing a GitHub issue."""

    issue_url: str = Field(..., min_length=1, description="Public GitHub issue URL")


class GitHubIssueRef(BaseModel):
    """Parsed components of a GitHub issue URL."""

    owner: str
    repo: str
    issue_number: int
    html_url: str


class GitHubComment(BaseModel):
    """Normalized GitHub issue comment."""

    author: str
    body: str
    created_at: str | None = None


class GitHubIssueContext(BaseModel):
    """Fetched GitHub issue details and repository file tree context."""

    owner: str
    repo: str
    repo_full_name: str
    issue_number: int
    title: str
    body: str
    state: str
    labels: list[str] = Field(default_factory=list)
    html_url: str
    default_branch: str | None = None
    comments: list[GitHubComment] = Field(default_factory=list)
    file_paths: list[str] = Field(default_factory=list)
    tree_truncated: bool = False
    warnings: list[str] = Field(default_factory=list)


class FileInvestigationItem(BaseModel):
    """A suggested repository file to inspect."""

    file_path: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    what_to_check: str = Field(..., min_length=1)


class SuggestedTestItem(BaseModel):
    """A suggested test case for the issue."""

    test_name: str = Field(..., min_length=1)
    test_description: str = Field(..., min_length=1)
    expected_result: str = Field(..., min_length=1)


class IssueAnalysis(BaseModel):
    """Structured AI analysis output validated against the required MVP schema."""

    issue_summary: str = Field(..., min_length=1)
    problem_explanation: str = Field(..., min_length=1)
    actual_problem: str = Field(..., min_length=1)
    expected_behavior: str = Field(..., min_length=1)
    required_skills: list[str] = Field(default_factory=list)
    difficulty: Literal["Beginner", "Intermediate", "Advanced"]
    difficulty_reason: str = Field(..., min_length=1)
    files_to_investigate: list[FileInvestigationItem] = Field(default_factory=list)
    suggested_tests: list[SuggestedTestItem] = Field(default_factory=list)
    debugging_checklist: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    confidence: str = Field(..., min_length=1)

    @field_validator("difficulty", mode="before")
    @classmethod
    def normalize_difficulty(cls, value: object) -> str:
        """Normalize case for difficulty values."""
        if isinstance(value, str):
            cleaned = value.strip().lower()
            mapping = {
                "beginner": "Beginner",
                "intermediate": "Intermediate",
                "advanced": "Advanced",
            }
            if cleaned in mapping:
                return mapping[cleaned]
        raise ValueError("difficulty must be one of: Beginner, Intermediate, Advanced")


class AnalyzeIssueResponse(BaseModel):
    """Complete API response returned by POST /api/analyze."""

    issue: GitHubIssueContext
    analysis: IssueAnalysis
    model: str
    warnings: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Health check response returned by GET /health."""

    status: Literal["ok", "degraded"]
    backend: Literal["ok"]
    ollama_reachable: bool
    ollama_url: str
    configured_model: str
    model_available: bool
    message: str


class ModelsResponse(BaseModel):
    """Model status response returned by GET /api/models."""

    configured_model: str
    ollama_reachable: bool
    model_available: bool
    available_models: list[str] = Field(default_factory=list)
    message: str
