"""Tests for the Ollama embedding client."""

import json

import httpx
import pytest

from app.core.config import Settings
from app.retrieval.embedding_client import (
    EmbeddingClient,
    EmbeddingClientError,
)


def _test_settings() -> Settings:
    """Create lightweight settings for embedding tests."""
    return Settings(
        ollama_base_url="http://ollama.test",
        embedding_model="embeddinggemma:latest",
        embedding_dimension=3,
        embedding_batch_size=2,
    )


def test_embed_texts_uses_batching() -> None:
    """Input texts should be embedded in configured batch sizes."""
    received_batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        texts = payload["input"]
        received_batches.append(texts)

        embeddings = [
            [float(text[-1]), 0.0, 0.0]
            for text in texts
        ]

        return httpx.Response(
            status_code=200,
            json={"embeddings": embeddings},
        )

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://ollama.test",
    )
    client = EmbeddingClient(
        settings=_test_settings(),
        http_client=http_client,
    )

    embeddings = client.embed_texts(
        ["text1", "text2", "text3"]
    )

    assert received_batches == [
        ["text1", "text2"],
        ["text3"],
    ]
    assert embeddings == [
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
    ]

    http_client.close()


def test_embed_query_returns_one_vector() -> None:
    """A query should produce exactly one embedding vector."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={"embeddings": [[0.1, 0.2, 0.3]]},
        )

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://ollama.test",
    )
    client = EmbeddingClient(
        settings=_test_settings(),
        http_client=http_client,
    )

    embedding = client.embed_query("cuti tahunan")

    assert embedding == [0.1, 0.2, 0.3]

    http_client.close()


def test_empty_texts_are_rejected() -> None:
    """An empty embedding request should fail before HTTP execution."""
    http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: pytest.fail(
                f"Unexpected request: {request.url}"
            )
        ),
        base_url="http://ollama.test",
    )
    client = EmbeddingClient(
        settings=_test_settings(),
        http_client=http_client,
    )

    with pytest.raises(
        ValueError,
        match="At least one non-empty text",
    ):
        client.embed_texts(["", "   "])

    http_client.close()


def test_invalid_embedding_dimension_is_rejected() -> None:
    """Vectors with an unexpected dimension should fail validation."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={"embeddings": [[0.1, 0.2]]},
        )

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="http://ollama.test",
    )
    client = EmbeddingClient(
        settings=_test_settings(),
        http_client=http_client,
    )

    with pytest.raises(
        EmbeddingClientError,
        match="dimension",
    ):
        client.embed_query("cuti tahunan")

    http_client.close()