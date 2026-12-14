"""Tests for the Qdrant vector store."""

from collections.abc import Iterator
from datetime import date
from unittest.mock import Mock, patch

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from app.core.config import Settings
from app.retrieval.qdrant_store import (
    IndexNotReadyError,
    QdrantVectorStore,
    VectorStoreError,
)
from app.schemas.document import ChunkMetadata, PolicyChunk


@pytest.fixture
def vector_store() -> Iterator[QdrantVectorStore]:
    """Provide an isolated in-memory Qdrant store."""

    client = QdrantClient(location=":memory:")
    settings = Settings(
        qdrant_url="http://unused",
        qdrant_collection_name="test_hr_policies",
        embedding_dimension=3,
    )
    store = QdrantVectorStore(settings=settings, client=client)

    yield store

    client.close()


def make_chunk(
    chunk_id: str = "HR-POL-TEST-S01-P01",
    content: str = "Karyawan memperoleh 12 hari cuti tahunan.",
) -> PolicyChunk:
    """Create a policy chunk for testing."""

    return PolicyChunk(
        content=content,
        metadata=ChunkMetadata(
            document_id="HR-POL-TEST",
            title="Kebijakan Pengujian",
            version="1.0",
            effective_date=date(2026, 1, 1),
            owner="Human Resources Department",
            classification="Synthetic Test",
            chunk_id=chunk_id,
            section_title="Cuti Tahunan",
            section_index=1,
            part_index=1,
            source="data/sample/test.md",
        ),
    )


def test_ensure_collection_is_idempotent(
    vector_store: QdrantVectorStore,
) -> None:
    assert vector_store.ensure_collection() is True
    assert vector_store.ensure_collection() is False
    assert vector_store.count() == 0


def test_upsert_and_search_chunks(
    vector_store: QdrantVectorStore,
) -> None:
    chunks = [
        make_chunk(),
        make_chunk(
            chunk_id="HR-POL-TEST-S02-P01",
            content="Izin sakit harus disertai surat dokter.",
        ),
    ]
    vectors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    assert vector_store.upsert(chunks, vectors) == 2
    assert vector_store.count() == 2

    results = vector_store.search([1.0, 0.0, 0.0], limit=1)

    assert len(results) == 1
    assert results[0].chunk.metadata.chunk_id == "HR-POL-TEST-S01-P01"
    assert results[0].score == pytest.approx(1.0)


def test_upsert_rejects_mismatched_input_lengths(
    vector_store: QdrantVectorStore,
) -> None:
    with pytest.raises(ValueError, match="number of chunks and vectors"):
        vector_store.upsert([make_chunk()], [])


def test_vector_dimension_is_validated(
    vector_store: QdrantVectorStore,
) -> None:
    with pytest.raises(ValueError, match="expected 3"):
        vector_store.upsert([make_chunk()], [[1.0, 0.0]])

    with pytest.raises(ValueError, match="expected 3"):
        vector_store.search([1.0, 0.0])


def test_qdrant_store_uses_qdrant_timeout() -> None:
    """The Qdrant client should use its own timeout, not the Ollama one."""

    settings = Settings(ollama_base_url="http://x", qdrant_timeout_seconds=7)

    with patch("app.retrieval.qdrant_store.QdrantClient") as client_class:
        QdrantVectorStore(settings=settings)

    client_class.assert_called_once_with(url=settings.qdrant_url, timeout=7)


def test_search_raises_when_collection_missing(
    vector_store: QdrantVectorStore,
) -> None:
    with pytest.raises(IndexNotReadyError):
        vector_store.search([0.1, 0.2, 0.3])

    assert vector_store._client.collection_exists("test_hr_policies") is False


def test_count_raises_when_collection_missing(
    vector_store: QdrantVectorStore,
) -> None:
    with pytest.raises(IndexNotReadyError):
        vector_store.count()

    assert vector_store._client.collection_exists("test_hr_policies") is False


def test_transport_error_becomes_vector_store_error() -> None:
    client = Mock(spec=QdrantClient)
    client.collection_exists.side_effect = ResponseHandlingException(Exception("down"))
    settings = Settings(
        qdrant_url="http://unused",
        qdrant_collection_name="test_hr_policies",
        embedding_dimension=3,
    )
    store = QdrantVectorStore(settings=settings, client=client)

    with pytest.raises(VectorStoreError):
        store.search([0.1, 0.2, 0.3])


def test_list_documents_deduplicates(vector_store: QdrantVectorStore) -> None:
    other = make_chunk(chunk_id="HR-POL-ZZZ-S01-P01")
    other.metadata.document_id = "HR-POL-ZZZ"
    vector_store.upsert(
        [
            make_chunk(chunk_id="HR-POL-TEST-S01-P01"),
            other,
            make_chunk(chunk_id="HR-POL-TEST-S01-P02"),
        ],
        [[0.1, 0.2, 0.3], [0.3, 0.2, 0.1], [0.2, 0.2, 0.2]],
    )

    documents = vector_store.list_documents()

    assert [document.document_id for document in documents] == [
        "HR-POL-TEST",
        "HR-POL-ZZZ",
    ]


def test_list_documents_raises_when_collection_missing(
    vector_store: QdrantVectorStore,
) -> None:
    with pytest.raises(IndexNotReadyError):
        vector_store.list_documents()

    assert vector_store._client.collection_exists("test_hr_policies") is False
