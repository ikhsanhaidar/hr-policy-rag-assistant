"""Semantic retrieval service for HR policy chunks."""

from typing import Self

from app.retrieval.embedding_client import EmbeddingClient
from app.retrieval.qdrant_store import QdrantVectorStore
from app.schemas.retrieval import SearchResult

DEFAULT_TOP_K = 3
DEFAULT_MIN_SCORE = 0.50


class PolicyRetriever:
    """Retrieve policy chunks relevant to a user question."""

    def __init__(
        self,
        embedding_client: EmbeddingClient | None = None,
        vector_store: QdrantVectorStore | None = None,
    ) -> None:
        self.embedding_client = embedding_client or EmbeddingClient()
        self.vector_store = vector_store or QdrantVectorStore()

        self._owns_embedding_client = embedding_client is None
        self._owns_vector_store = vector_store is None

    def close(self) -> None:
        """Close clients created internally by the retriever."""

        if self._owns_embedding_client:
            self.embedding_client.close()

        if self._owns_vector_store:
            self.vector_store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float | None = DEFAULT_MIN_SCORE,
    ) -> list[SearchResult]:
        """Retrieve chunks most relevant to the supplied query."""

        normalized_query = query.strip()

        if not normalized_query:
            raise ValueError("Query must not be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if min_score is not None and not -1.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between -1.0 and 1.0.")

        query_vector = self.embedding_client.embed_query(normalized_query)
        results = self.vector_store.search(
            query_vector,
            limit=top_k,
        )

        if min_score is None:
            return results

        return [result for result in results if result.score >= min_score]
