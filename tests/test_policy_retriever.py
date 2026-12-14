"""Tests for semantic HR policy retrieval."""

from unittest.mock import Mock, patch

import pytest

from app.core.config import Settings
from app.retrieval.embedding_client import EmbeddingClient
from app.retrieval.policy_retriever import PolicyRetriever
from app.retrieval.qdrant_store import QdrantVectorStore


def test_retrieve_embeds_query_and_filters_by_default_score() -> None:
    """Retriever should normalize, embed, search, and filter results."""

    embedding_client = Mock(spec=EmbeddingClient)
    vector_store = Mock(spec=QdrantVectorStore)

    relevant_result = Mock(score=0.70)
    low_score_result = Mock(score=0.40)

    embedding_client.embed_query.return_value = [0.1, 0.2, 0.3]
    vector_store.search.return_value = [
        relevant_result,
        low_score_result,
    ]

    retriever = PolicyRetriever(
        embedding_client=embedding_client,
        vector_store=vector_store,
        settings=Settings(ollama_base_url="http://x"),
    )

    results = retriever.retrieve("  hak cuti tahunan  ")

    embedding_client.embed_query.assert_called_once_with("hak cuti tahunan")
    vector_store.search.assert_called_once_with(
        [0.1, 0.2, 0.3],
        limit=3,
    )
    assert results == [relevant_result]


def test_retrieve_can_disable_score_filter() -> None:
    """Passing -1.0 should return results without score filtering."""

    embedding_client = Mock(spec=EmbeddingClient)
    vector_store = Mock(spec=QdrantVectorStore)

    first_result = Mock(score=0.70)
    second_result = Mock(score=0.30)

    embedding_client.embed_query.return_value = [0.1, 0.2]
    vector_store.search.return_value = [
        first_result,
        second_result,
    ]

    retriever = PolicyRetriever(
        embedding_client=embedding_client,
        vector_store=vector_store,
        settings=Settings(ollama_base_url="http://x"),
    )

    results = retriever.retrieve(
        "kebijakan HR",
        top_k=2,
        min_score=-1.0,
    )

    embedding_client.embed_query.assert_called_once_with("kebijakan HR")
    vector_store.search.assert_called_once_with(
        [0.1, 0.2],
        limit=2,
    )
    assert results == [first_result, second_result]


def test_retrieve_uses_settings_threshold() -> None:
    """Retriever should apply the server-side threshold and limit."""

    embedding_client = Mock(spec=EmbeddingClient)
    vector_store = Mock(spec=QdrantVectorStore)

    high_result = Mock(score=0.70)
    low_result = Mock(score=0.60)

    embedding_client.embed_query.return_value = [0.1, 0.2]
    vector_store.search.return_value = [high_result, low_result]

    retriever = PolicyRetriever(
        embedding_client=embedding_client,
        vector_store=vector_store,
        settings=Settings(ollama_base_url="http://x", retrieval_min_score=0.65),
    )

    results = retriever.retrieve("kebijakan HR")

    vector_store.search.assert_called_once_with([0.1, 0.2], limit=3)
    assert results == [high_result]


def test_retrieve_rejects_empty_query() -> None:
    """Retriever should reject blank user queries."""

    embedding_client = Mock(spec=EmbeddingClient)
    vector_store = Mock(spec=QdrantVectorStore)

    retriever = PolicyRetriever(
        embedding_client=embedding_client,
        vector_store=vector_store,
        settings=Settings(ollama_base_url="http://x"),
    )

    with pytest.raises(ValueError, match="must not be empty"):
        retriever.retrieve("   ")

    embedding_client.embed_query.assert_not_called()
    vector_store.search.assert_not_called()


def test_retrieve_validates_search_parameters() -> None:
    """Retriever should reject invalid limits and score thresholds."""

    embedding_client = Mock(spec=EmbeddingClient)
    vector_store = Mock(spec=QdrantVectorStore)

    retriever = PolicyRetriever(
        embedding_client=embedding_client,
        vector_store=vector_store,
        settings=Settings(ollama_base_url="http://x"),
    )

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("cuti", top_k=0)

    with pytest.raises(ValueError, match="min_score"):
        retriever.retrieve("cuti", min_score=1.1)

    embedding_client.embed_query.assert_not_called()
    vector_store.search.assert_not_called()


def test_retriever_passes_settings_to_built_clients() -> None:
    """Clients built by the retriever should share its settings."""

    settings = Settings(ollama_base_url="http://x")

    with patch("app.retrieval.qdrant_store.QdrantClient"):
        retriever = PolicyRetriever(settings=settings)

    assert retriever.embedding_client.settings is settings
    assert retriever.vector_store.settings is settings
    retriever.close()
