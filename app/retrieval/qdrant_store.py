"""Qdrant-backed vector storage for HR policy chunks."""

from collections.abc import Sequence
from typing import Self
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from app.core.config import Settings, get_settings
from app.schemas.document import PolicyChunk
from app.schemas.retrieval import SearchResult


class QdrantVectorStore:
    """Store and retrieve embedded HR policy chunks using Qdrant."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._owns_client = client is None
        self._client = client or QdrantClient(
            url=self.settings.qdrant_url,
            timeout=self.settings.ollama_timeout_seconds,
        )

    def close(self) -> None:
        """Close the internally managed Qdrant client."""

        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def ensure_collection(self) -> bool:
        """Create the collection when it does not already exist."""

        collection_name = self.settings.qdrant_collection_name

        if self._client.collection_exists(collection_name):
            return False

        self._client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=self.settings.embedding_dimension,
                distance=models.Distance.COSINE,
            ),
        )
        return True

    def upsert(
        self,
        chunks: Sequence[PolicyChunk],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        """Insert or update policy chunks and their embedding vectors."""

        if len(chunks) != len(vectors):
            raise ValueError("The number of chunks and vectors must match.")

        if not chunks:
            return 0

        self.ensure_collection()

        points: list[models.PointStruct] = []

        for chunk, vector in zip(chunks, vectors, strict=True):
            self._validate_vector(vector)

            point_id = str(uuid5(NAMESPACE_URL, chunk.metadata.chunk_id))

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=list(vector),
                    payload=chunk.model_dump(mode="json"),
                )
            )

        self._client.upsert(
            collection_name=self.settings.qdrant_collection_name,
            points=points,
            wait=True,
        )

        return len(points)

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
    ) -> list[SearchResult]:
        """Return policy chunks most similar to the query vector."""

        if limit < 1:
            raise ValueError("Search limit must be at least 1.")

        self._validate_vector(query_vector)
        self.ensure_collection()

        response = self._client.query_points(
            collection_name=self.settings.qdrant_collection_name,
            query=list(query_vector),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        results: list[SearchResult] = []

        for point in response.points:
            if point.payload is None:
                continue

            results.append(
                SearchResult(
                    chunk=PolicyChunk.model_validate(point.payload),
                    score=point.score,
                )
            )

        return results

    def count(self) -> int:
        """Return the number of stored policy chunks."""

        self.ensure_collection()

        result = self._client.count(
            collection_name=self.settings.qdrant_collection_name,
            exact=True,
        )
        return result.count

    def _validate_vector(self, vector: Sequence[float]) -> None:
        expected_dimension = self.settings.embedding_dimension

        if len(vector) != expected_dimension:
            raise ValueError(
                "Invalid vector dimension: "
                f"expected {expected_dimension}, received {len(vector)}."
            )
