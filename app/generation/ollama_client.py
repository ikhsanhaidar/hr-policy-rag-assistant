"""Client for communicating with the Ollama API."""

from __future__ import annotations

from types import TracebackType
from typing import Any, Self

import httpx

from app.core.config import Settings, get_settings
from app.core.errors import DependencyUnavailableError


class OllamaClientError(DependencyUnavailableError):
    """Raised when communication with Ollama fails."""

    public_message = "Layanan model bahasa sedang tidak tersedia."


class OllamaClient:
    """Synchronous client for the local Ollama API."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = httpx.Client(
            base_url=self.settings.ollama_base_url,
            timeout=self.settings.ollama_timeout_seconds,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP connection."""
        self._client.close()

    def list_models(self) -> list[str]:
        """Return the names of models available in Ollama."""
        payload = self._request("GET", "/api/tags")
        models = payload.get("models", [])

        return [
            model["name"]
            for model in models
            if isinstance(model, dict) and isinstance(model.get("name"), str)
        ]

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """Generate a non-streaming response from the configured model."""
        request_payload: dict[str, Any] = {
            "model": self.settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.settings.ollama_temperature,
                "num_ctx": self.settings.ollama_num_ctx,
            },
        }

        if system_prompt:
            request_payload["system"] = system_prompt

        payload = self._request(
            "POST",
            "/api/generate",
            json_payload=request_payload,
        )

        response_text = payload.get("response")

        if not isinstance(response_text, str):
            raise OllamaClientError("Ollama returned a response without valid text.")

        return response_text.strip()

    def _request(
        self,
        method: str,
        endpoint: str,
        json_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send an HTTP request and return its JSON response."""
        try:
            response = self._client.request(
                method,
                endpoint,
                json=json_payload,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise OllamaClientError(
                f"Failed to communicate with Ollama: {error}"
            ) from error

        try:
            payload = response.json()
        except ValueError as error:
            raise OllamaClientError("Ollama returned invalid JSON.") from error

        if not isinstance(payload, dict):
            raise OllamaClientError("Ollama returned an unexpected response format.")

        return payload
