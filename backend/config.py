"""Application configuration loaded from environment variables and .env."""

from dataclasses import dataclass
import os
from dotenv import load_dotenv

# Load variables from .env if present (does not override existing environment variables)
load_dotenv()


def _get_int(name: str, default: int) -> int:
    """Safely parse an integer environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    """Safely parse a float environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Centralized configuration for OpenSource Copilot."""

    ollama_base_url: str
    ollama_model: str
    ollama_timeout_seconds: float
    github_token: str | None
    github_api_base_url: str
    github_timeout_seconds: float
    max_comments: int
    max_issue_body_chars: int
    max_comment_chars: int
    max_tree_paths: int
    backend_url: str


def get_settings() -> Settings:
    """Return a Settings instance populated from the current environment."""
    raw_token = os.getenv("GITHUB_TOKEN", "").strip()
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen3.5:4b").strip() or "qwen3.5:4b",
        ollama_timeout_seconds=_get_float("OLLAMA_TIMEOUT_SECONDS", 120.0),
        github_token=raw_token if raw_token else None,
        github_api_base_url=os.getenv("GITHUB_API_BASE_URL", "https://api.github.com").rstrip("/"),
        github_timeout_seconds=_get_float("GITHUB_TIMEOUT_SECONDS", 15.0),
        max_comments=_get_int("MAX_COMMENTS", 15),
        max_issue_body_chars=_get_int("MAX_ISSUE_BODY_CHARS", 4000),
        max_comment_chars=_get_int("MAX_COMMENT_CHARS", 800),
        max_tree_paths=_get_int("MAX_TREE_PATHS", 250),
        backend_url=os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/"),
    )
