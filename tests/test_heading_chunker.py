"""Tests for heading-aware policy text chunking."""

from datetime import date
from pathlib import Path

import pytest

from app.ingestion.heading_chunker import HeadingChunker
from app.ingestion.markdown_loader import MarkdownDocumentLoader
from app.schemas.document import DocumentMetadata, PolicyDocument


def test_chunk_all_sample_documents() -> None:
    """All sample document sections should become chunks."""
    documents = MarkdownDocumentLoader().load_directory("data/sample")

    chunks = HeadingChunker().split_documents(documents)

    assert len(chunks) == 39
    assert chunks[0].metadata.chunk_id == "HR-POL-001-S01-P01"
    assert chunks[0].metadata.section_title == "1. Tujuan"


def test_chunk_ids_are_unique() -> None:
    """Every generated chunk should have a unique identifier."""
    documents = MarkdownDocumentLoader().load_directory("data/sample")

    chunks = HeadingChunker().split_documents(documents)
    chunk_ids = [
        chunk.metadata.chunk_id
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_document_metadata_is_preserved() -> None:
    """Document metadata should be copied into each chunk."""
    document = MarkdownDocumentLoader().load(
        "data/sample/kebijakan_cuti_dan_izin.md"
    )

    chunk = HeadingChunker().split_document(document)[0]

    assert chunk.metadata.document_id == "HR-POL-001"
    assert chunk.metadata.title == "Kebijakan Cuti dan Izin Karyawan"
    assert chunk.metadata.source.endswith(
        "kebijakan_cuti_dan_izin.md"
    )


def test_long_section_uses_word_overlap() -> None:
    """Oversized sections should be split using overlapping words."""
    document = PolicyDocument(
        content=(
            "# Dokumen Uji\n\n"
            "## 1. Bagian Panjang\n\n"
            + " ".join(f"kata{index}" for index in range(25))
        ),
        metadata=DocumentMetadata(
            document_id="HR-TEST-001",
            title="Dokumen Uji",
            version="1.0",
            effective_date=date(2026, 1, 1),
            owner="HRD",
            classification="Synthetic Test",
        ),
        source=Path("data/sample/test.md"),
    )

    chunks = HeadingChunker(
        max_words=10,
        overlap_words=2,
    ).split_document(document)

    assert len(chunks) == 3

    first_words = chunks[0].content.split("\n\n", 1)[1].split()
    second_words = chunks[1].content.split("\n\n", 1)[1].split()

    assert first_words[-2:] == second_words[:2]


@pytest.mark.parametrize(
    ("max_words", "overlap_words"),
    [
        (0, 0),
        (10, -1),
        (10, 10),
    ],
)
def test_invalid_chunk_configuration_is_rejected(
    max_words: int,
    overlap_words: int,
) -> None:
    """Invalid chunking parameters should raise an error."""
    with pytest.raises(ValueError):
        HeadingChunker(
            max_words=max_words,
            overlap_words=overlap_words,
        )