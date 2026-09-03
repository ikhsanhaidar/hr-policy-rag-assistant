"""Tests for the HR policy indexing pipeline."""

from datetime import date
from unittest.mock import Mock

import pytest

from app.ingestion.heading_chunker import HeadingChunker
from app.ingestion.indexing_pipeline import PolicyIndexingPipeline
from app.ingestion.markdown_loader import MarkdownDocumentLoader
from app.retrieval.embedding_client import EmbeddingClient
from app.retrieval.qdrant_store import QdrantVectorStore
from app.schemas.document import ChunkMetadata, PolicyChunk


def make_chunk() -> PolicyChunk:
    """Create one policy chunk for testing."""

    return PolicyChunk(
        content="Karyawan memperoleh 12 hari kerja cuti tahunan.",
        metadata=ChunkMetadata(
            document_id="HR-POL-TEST",
            title="Kebijakan Cuti",
            version="1.0",
            effective_date=date(2026, 1, 1),
            owner="Human Resources Department",
            classification="Synthetic Test",
            chunk_id="HR-POL-TEST-S01-P01",
            section_title="Cuti Tahunan",
            section_index=1,
            part_index=1,
            source="data/sample/test.md",
        ),
    )


def test_pipeline_indexes_policy_chunks() -> None:
    """Pipeline should embed and store every generated chunk."""

    loader = Mock(spec=MarkdownDocumentLoader)
    chunker = Mock(spec=HeadingChunker)
    embedding_client = Mock(spec=EmbeddingClient)
    vector_store = Mock(spec=QdrantVectorStore)

    chunk = make_chunk()
    vector = [1.0, 0.0, 0.0]

    loader.load_directory.return_value = [object()]
    chunker.split_documents.return_value = [chunk]
    embedding_client.embed_texts.return_value = [vector]
    vector_store.upsert.return_value = 1
    vector_store.count.return_value = 1

    pipeline = PolicyIndexingPipeline(
        loader=loader,
        chunker=chunker,
        embedding_client=embedding_client,
        vector_store=vector_store,
    )

    result = pipeline.run("data/sample")

    assert result.documents_loaded == 1
    assert result.chunks_created == 1
    assert result.points_upserted == 1
    assert result.points_in_collection == 1

    loader.load_directory.assert_called_once_with("data/sample")
    chunker.split_documents.assert_called_once_with(loader.load_directory.return_value)
    embedding_client.embed_texts.assert_called_once_with(
        [
            (
                "Dokumen: Kebijakan Cuti\n"
                "Bagian: Cuti Tahunan\n\n"
                "Karyawan memperoleh 12 hari kerja cuti tahunan."
            )
        ]
    )
    vector_store.upsert.assert_called_once_with([chunk], [vector])
    vector_store.count.assert_called_once_with()


def test_pipeline_rejects_empty_chunks() -> None:
    """Pipeline should stop when chunking produces no content."""

    loader = Mock(spec=MarkdownDocumentLoader)
    chunker = Mock(spec=HeadingChunker)
    embedding_client = Mock(spec=EmbeddingClient)
    vector_store = Mock(spec=QdrantVectorStore)

    loader.load_directory.return_value = [object()]
    chunker.split_documents.return_value = []

    pipeline = PolicyIndexingPipeline(
        loader=loader,
        chunker=chunker,
        embedding_client=embedding_client,
        vector_store=vector_store,
    )

    with pytest.raises(
        ValueError,
        match="No policy chunks were produced for indexing",
    ):
        pipeline.run("data/sample")

    embedding_client.embed_texts.assert_not_called()
    vector_store.upsert.assert_not_called()
    vector_store.count.assert_not_called()
