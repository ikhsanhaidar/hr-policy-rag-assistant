"""Semantic retrieval service for HR policy chunks."""

from typing import Self

from app.core.config import Settings, get_settings
from app.retrieval.embedding_client import EmbeddingClient
from app.retrieval.qdrant_store import QdrantVectorStore
from app.schemas.retrieval import SearchResult


class PolicyRetriever:
    """Retrieve policy chunks relevant to a user question."""

    def __init__(
        self,
        embedding_client: EmbeddingClient | None = None,
        vector_store: QdrantVectorStore | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_client = embedding_client or EmbeddingClient(
            settings=self.settings
        )
        self.vector_store = vector_store or QdrantVectorStore(settings=self.settings)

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
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[SearchResult]:
        """Retrieve chunks most relevant to the supplied query."""

        if top_k is None:
            top_k = self.settings.retrieval_top_k

        if min_score is None:
            min_score = self.settings.retrieval_min_score

        normalized_query = query.strip()

        if not normalized_query:
            raise ValueError("Query must not be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if not -1.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between -1.0 and 1.0.")

        query_vector = self.embedding_client.embed_query(normalized_query)
        results = self.vector_store.search(
            query_vector,
            limit=top_k,
        )

        return [result for result in results if result.score >= min_score]
