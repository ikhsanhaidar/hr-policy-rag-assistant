"""Client for generating text embeddings through Ollama."""

from __future__ import annotations

from collections.abc import Sequence
from types import TracebackType
from typing import Any, Self

import httpx

from app.core.config import Settings, get_settings
from app.core.errors import DependencyUnavailableError


class EmbeddingClientError(DependencyUnavailableError):
    """Raised when embedding generation fails."""

    public_message = "Layanan pencarian kebijakan sedang tidak tersedia."


class EmbeddingClient:
    """Generate text embeddings using the Ollama embed endpoint."""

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

    def embed_query(self, text: str) -> list[float]:
        """Generate one query embedding."""
        return self.embed_texts([text])[0]

    def embed_texts(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """Generate embeddings while respecting the batch-size limit."""
        clean_texts = [text.strip() for text in texts if text.strip()]

        if not clean_texts:
            raise ValueError("At least one non-empty text is required.")

        embeddings: list[list[float]] = []

        for start_index in range(
            0,
            len(clean_texts),
            self.settings.embedding_batch_size,
        ):
            batch = clean_texts[
                start_index : start_index + self.settings.embedding_batch_size
            ]
            embeddings.extend(self._embed_batch(batch))

        return embeddings

    def _embed_batch(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate and validate one embedding batch."""
        try:
            response = self._client.post(
                "/api/embed",
                json={
                    "model": self.settings.embedding_model,
                    "input": texts,
                },
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise EmbeddingClientError(
                f"Failed to generate embeddings: {error}"
            ) from error

        try:
            payload: dict[str, Any] = response.json()
        except ValueError as error:
            raise EmbeddingClientError(
                "Ollama returned invalid embedding JSON."
            ) from error

        raw_embeddings = payload.get("embeddings")

        if not isinstance(raw_embeddings, list):
            raise EmbeddingClientError("Ollama response does not contain embeddings.")

        if len(raw_embeddings) != len(texts):
            raise EmbeddingClientError(
                "Embedding count does not match the input count."
            )

        embeddings: list[list[float]] = []

        for raw_embedding in raw_embeddings:
            if not isinstance(raw_embedding, list):
                raise EmbeddingClientError(
                    "Ollama returned an invalid embedding vector."
                )

            if len(raw_embedding) != self.settings.embedding_dimension:
                raise EmbeddingClientError(
                    "Embedding dimension does not match configuration."
                )

            embeddings.append([float(value) for value in raw_embedding])

        return embeddings
