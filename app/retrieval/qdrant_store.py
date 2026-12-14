"""Qdrant-backed vector storage for HR policy chunks."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Self
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.core.config import Settings, get_settings
from app.core.errors import DependencyUnavailableError
from app.schemas.document import DocumentMetadata, PolicyChunk
from app.schemas.retrieval import SearchResult


class VectorStoreError(DependencyUnavailableError):
    """Raised when the vector store cannot be reached or rejects a request."""

    public_message = "Layanan pencarian kebijakan sedang tidak tersedia."


class IndexNotReadyError(VectorStoreError):
    """Raised when the policy collection has not been built yet."""

    public_message = (
        "Indeks kebijakan belum dibangun. Jalankan proses indexing terlebih dahulu."
    )


@contextmanager
def _wrap_qdrant_errors() -> Iterator[None]:
    try:
        yield
    except (UnexpectedResponse, ResponseHandlingException) as error:
        raise VectorStoreError(f"Qdrant request failed: {error}") from error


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
            timeout=self.settings.qdrant_timeout_seconds,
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

        with _wrap_qdrant_errors():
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

        with _wrap_qdrant_errors():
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

        with _wrap_qdrant_errors():
            self._require_collection()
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

        with _wrap_qdrant_errors():
            self._require_collection()
            result = self._client.count(
                collection_name=self.settings.qdrant_collection_name,
                exact=True,
            )
        return result.count

    def list_documents(self) -> list[DocumentMetadata]:
        """Return one metadata record per indexed document, sorted by ID."""

        documents: dict[str, DocumentMetadata] = {}
        offset = None

        with _wrap_qdrant_errors():
            self._require_collection()

            while True:
                points, offset = self._client.scroll(
                    collection_name=self.settings.qdrant_collection_name,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )

                for point in points:
                    if point.payload is None:
                        continue

                    chunk = PolicyChunk.model_validate(point.payload)
                    metadata = DocumentMetadata.model_validate(
                        chunk.metadata.model_dump()
                    )
                    documents.setdefault(metadata.document_id, metadata)

                if offset is None:
                    break

        return [documents[key] for key in sorted(documents)]

    def _require_collection(self) -> None:
        if not self._client.collection_exists(self.settings.qdrant_collection_name):
            raise IndexNotReadyError(
                f"Collection {self.settings.qdrant_collection_name!r} does not exist."
            )

    def _validate_vector(self, vector: Sequence[float]) -> None:
        expected_dimension = self.settings.embedding_dimension

        if len(vector) != expected_dimension:
            raise ValueError(
                "Invalid vector dimension: "
                f"expected {expected_dimension}, received {len(vector)}."
            )
