"""Client for communicating with the Ollama API."""

from __future__ import annotations

import json
from collections.abc import Iterator
from types import TracebackType
from typing import Any, Self

import httpx

from app.core.config import Settings, get_settings
from app.core.errors import DependencyUnavailableError

PROBE_TIMEOUT_SECONDS = 5.0


class OllamaClientError(DependencyUnavailableError):
    """Raised when communication with Ollama fails."""

    public_message = "Layanan model bahasa sedang tidak tersedia."


class OllamaClient:
    """Synchronous client for the local Ollama API."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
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
        """Close the internally managed HTTP connection."""
        if self._owns_client:
            self._client.close()

    def list_models(self) -> list[str]:
        """Return the names of models available in Ollama."""
        payload = self._request("GET", "/api/tags", timeout=PROBE_TIMEOUT_SECONDS)
        models = payload.get("models", [])

        return [
            model["name"]
            for model in models
            if isinstance(model, dict) and isinstance(model.get("name"), str)
        ]

    def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> Iterator[str]:
        """Yield response text fragments as Ollama generates them."""
        request_payload: dict[str, Any] = {
            "model": self.settings.ollama_model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": self.settings.ollama_temperature,
                "num_ctx": self.settings.ollama_num_ctx,
            },
        }

        if system_prompt:
            request_payload["system"] = system_prompt

        try:
            with self._client.stream(
                "POST",
                "/api/generate",
                json=request_payload,
            ) as response:
                response.raise_for_status()

                for line in response.iter_lines():
                    if not line.strip():
                        continue

                    payload = self._parse_stream_line(line)

                    if text := payload.get("response"):
                        yield text

                    if payload.get("done"):
                        return
        except httpx.HTTPError as error:
            raise OllamaClientError(
                f"Failed to communicate with Ollama: {error}"
            ) from error

    @staticmethod
    def _parse_stream_line(line: str) -> dict[str, Any]:
        """Decode one NDJSON line from a streaming response."""
        try:
            payload = json.loads(line)
        except ValueError as error:
            raise OllamaClientError("Ollama returned invalid JSON.") from error

        if not isinstance(payload, dict):
            raise OllamaClientError("Ollama returned an unexpected response format.")

        if "error" in payload:
            raise OllamaClientError(f"Ollama reported an error: {payload['error']}")

        return payload

    def _request(
        self,
        method: str,
        endpoint: str,
        json_payload: dict[str, Any] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> dict[str, Any]:
        """Send an HTTP request and return its JSON response."""
        try:
            response = self._client.request(
                method,
                endpoint,
                json=json_payload,
                timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT,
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
