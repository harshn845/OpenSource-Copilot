"""FastAPI backend for OpenSource Copilot."""

from fastapi import Depends, FastAPI, HTTPException

from backend.config import Settings, get_settings
from backend.github_client import GitHubClient, GitHubClientError
from backend.issue_analyzer import IssueAnalyzer, IssueAnalyzerError
from backend.ollama_client import OllamaClient, OllamaClientError
from backend.schemas import (
    AnalyzeIssueRequest,
    AnalyzeIssueResponse,
    HealthResponse,
    ModelsResponse,
)

app = FastAPI(
    title="OpenSource Copilot API",
    description="Local AI-powered GitHub issue analyzer using FastAPI and Ollama.",
    version="0.1.0",
)


def get_github_client(settings: Settings = Depends(get_settings)) -> GitHubClient:
    """Dependency provider for GitHubClient."""
    return GitHubClient(settings=settings)


def get_ollama_client(settings: Settings = Depends(get_settings)) -> OllamaClient:
    """Dependency provider for OllamaClient."""
    return OllamaClient(settings=settings)


@app.get("/health", response_model=HealthResponse)
async def health_check(
    settings: Settings = Depends(get_settings),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> HealthResponse:
    """Check whether the backend is running and Ollama is reachable."""
    reachable, _, model_available, message = await ollama_client.check_health()
    overall_status = "ok" if reachable and model_available else "degraded"
    return HealthResponse(
        status=overall_status,
        backend="ok",
        ollama_reachable=reachable,
        ollama_url=settings.ollama_base_url,
        configured_model=settings.ollama_model,
        model_available=model_available,
        message=message,
    )


@app.get("/api/models", response_model=ModelsResponse)
async def list_models(
    settings: Settings = Depends(get_settings),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> ModelsResponse:
    """Return the configured model name and Ollama connection status."""
    reachable, available_models, model_available, message = await ollama_client.check_health()
    return ModelsResponse(
        configured_model=settings.ollama_model,
        ollama_reachable=reachable,
        model_available=model_available,
        available_models=available_models,
        message=message,
    )


@app.post("/api/analyze", response_model=AnalyzeIssueResponse)
async def analyze_issue(
    payload: AnalyzeIssueRequest,
    settings: Settings = Depends(get_settings),
    github_client: GitHubClient = Depends(get_github_client),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> AnalyzeIssueResponse:
    """Fetch a public GitHub issue and analyze it with the local Ollama model."""
    try:
        issue_context = await github_client.fetch_issue_context(payload.issue_url)
    except GitHubClientError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    analyzer = IssueAnalyzer(ollama_client=ollama_client)
    try:
        analysis, analyzer_warnings = await analyzer.analyze(issue_context)
    except OllamaClientError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except IssueAnalyzerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    combined_warnings = list(dict.fromkeys([*issue_context.warnings, *analyzer_warnings]))
    return AnalyzeIssueResponse(
        issue=issue_context,
        analysis=analysis,
        model=settings.ollama_model,
        warnings=combined_warnings,
    )
