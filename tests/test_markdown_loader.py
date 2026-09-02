"""Tests for the Markdown policy document loader."""

from pathlib import Path

import pytest

from app.ingestion.markdown_loader import (
    DocumentLoadError,
    MarkdownDocumentLoader,
)

SAMPLE_DATA_DIRECTORY = Path("data/sample")


def test_load_all_sample_documents() -> None:
    """The loader should load all three synthetic policy documents."""
    loader = MarkdownDocumentLoader()

    documents = loader.load_directory(SAMPLE_DATA_DIRECTORY)

    assert len(documents) == 3
    assert {
        document.metadata.document_id
        for document in documents
    } == {
        "HR-POL-001",
        "HR-POL-002",
        "HR-POL-003",
    }


def test_load_document_metadata() -> None:
    """Metadata should be parsed into the document schema."""
    loader = MarkdownDocumentLoader()

    document = loader.load(
        SAMPLE_DATA_DIRECTORY / "kebijakan_cuti_dan_izin.md"
    )

    assert document.metadata.document_id == "HR-POL-001"
    assert document.metadata.version == "1.0"
    assert document.metadata.effective_date.isoformat() == "2026-01-01"
    assert document.content.startswith(
        "# Kebijakan Cuti dan Izin Karyawan"
    )


def test_reject_document_without_front_matter(
    tmp_path: Path,
) -> None:
    """A Markdown file without front matter should be rejected."""
    invalid_document = tmp_path / "invalid.md"
    invalid_document.write_text(
        "# Dokumen tanpa metadata",
        encoding="utf-8",
    )

    loader = MarkdownDocumentLoader()

    with pytest.raises(
        DocumentLoadError,
        match="Missing YAML front matter",
    ):
        loader.load(invalid_document)


def test_reject_incomplete_metadata(
    tmp_path: Path,
) -> None:
    """Incomplete policy metadata should be rejected."""
    invalid_document = tmp_path / "invalid_metadata.md"
    invalid_document.write_text(
        """---
document_id: HR-POL-999
title: Dokumen Tidak Lengkap
---
# Isi dokumen
""",
        encoding="utf-8",
    )

    loader = MarkdownDocumentLoader()

    with pytest.raises(
        DocumentLoadError,
        match="Invalid metadata",
    ):
        loader.load(invalid_document)