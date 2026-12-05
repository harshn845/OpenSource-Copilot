"""Local Ollama HTTP client for health checks and JSON inference."""

import httpx

from backend.config import Settings, get_settings


class OllamaClientError(Exception):
    """User-friendly error raised when Ollama is unreachable, missing a model, or fails."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _is_model_installed(configured_model: str, available_models: list[str]) -> bool:
    """Check whether the configured model name is present in Ollama's installed models."""
    if configured_model in available_models:
        return True
    if ":" not in configured_model and f"{configured_model}:latest" in available_models:
        return True
    return False


class OllamaClient:
    """Async client for talking to the local Ollama REST API."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._external_client = http_client

    async def check_health(self) -> tuple[bool, list[str], bool, str]:
        """Check if Ollama is reachable and whether the configured model is available.

        Returns (ollama_reachable, available_models, model_available, message).
        """
        url = f"{self.settings.ollama_base_url}/api/tags"
        try:
            if self._external_client is not None:
                resp = await self._external_client.get(url)
            else:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(url)
        except httpx.ConnectError:
            return (
                False,
                [],
                False,
                "Ollama is not running or not installed. Start Ollama and ensure it is listening on "
                f"{self.settings.ollama_base_url}.",
            )
        except httpx.TimeoutException:
            return (
                False,
                [],
                False,
                f"Timed out trying to reach Ollama at {self.settings.ollama_base_url}.",
            )
        except httpx.RequestError:
            return (
                False,
                [],
                False,
                f"Could not connect to Ollama at {self.settings.ollama_base_url}.",
            )

        if resp.status_code != 200:
            return (
                False,
                [],
                False,
                f"Ollama returned HTTP {resp.status_code} when checking available models.",
            )

        data = resp.json()
        models = [
            str(item.get("name", "")).strip()
            for item in data.get("models", [])
            if isinstance(item, dict) and item.get("name")
        ]
        model_available = _is_model_installed(self.settings.ollama_model, models)
        if not model_available:
            return (
                True,
                models,
                False,
                f"Ollama is running, but model '{self.settings.ollama_model}' is not installed. "
                f"Run: ollama pull {self.settings.ollama_model}",
            )

        return (
            True,
            models,
            True,
            f"Ollama is running and model '{self.settings.ollama_model}' is ready.",
        )

    async def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        """Send a chat completion request to Ollama requesting JSON output."""
        url = f"{self.settings.ollama_base_url}/api/chat"
        payload = {
            "model": self.settings.ollama_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.2,
            },
        }

        try:
            if self._external_client is not None:
                resp = await self._external_client.post(url, json=payload)
            else:
                async with httpx.AsyncClient(timeout=self.settings.ollama_timeout_seconds) as client:
                    resp = await client.post(url, json=payload)
        except httpx.ConnectError as exc:
            raise OllamaClientError(
                "Could not connect to Ollama. Make sure Ollama is installed and running "
                f"at {self.settings.ollama_base_url}.",
                status_code=503,
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaClientError(
                f"Ollama took longer than {int(self.settings.ollama_timeout_seconds)} seconds to respond. "
                "CPU inference can be slow on large issues; try again or increase OLLAMA_TIMEOUT_SECONDS.",
                status_code=504,
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaClientError(
                f"Network error communicating with Ollama at {self.settings.ollama_base_url}.",
                status_code=503,
            ) from exc

        if resp.status_code == 404:
            raise OllamaClientError(
                f"Model '{self.settings.ollama_model}' was not found in Ollama. "
                f"Download it with: ollama pull {self.settings.ollama_model}",
                status_code=404,
            )

        if resp.status_code != 200:
            raise OllamaClientError(
                f"Ollama returned an error (HTTP {resp.status_code}) during analysis.",
                status_code=502,
            )

        data = resp.json()
        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise OllamaClientError(
                "Ollama returned an empty response. Please try again.",
                status_code=502,
            )
        return content.strip()
