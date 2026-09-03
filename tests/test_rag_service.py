"""Tests for grounded HR policy answer generation."""

from datetime import date
from unittest.mock import Mock

import pytest

from app.generation.ollama_client import OllamaClient
from app.generation.rag_service import (
    NO_CONTEXT_ANSWER,
    RAGService,
)
from app.retrieval.policy_retriever import PolicyRetriever
from app.schemas.document import ChunkMetadata, PolicyChunk
from app.schemas.retrieval import SearchResult


def make_search_result() -> SearchResult:
    """Create one retrieved policy chunk."""

    chunk = PolicyChunk(
        content=(
            "Karyawan memperoleh 12 hari kerja cuti tahunan "
            "setelah menyelesaikan masa kerja selama 12 bulan."
        ),
        metadata=ChunkMetadata(
            document_id="HR-POL-001",
            title="Kebijakan Cuti dan Izin Karyawan",
            version="1.0",
            effective_date=date(2026, 1, 1),
            owner="Human Resources Department",
            classification="Synthetic Test",
            chunk_id="HR-POL-001-S03-P01",
            section_title="3. Cuti Tahunan",
            section_index=3,
            part_index=1,
            source="data/sample/kebijakan_cuti.md",
        ),
    )

    return SearchResult(
        chunk=chunk,
        score=0.70,
    )


def test_answer_generates_response_from_retrieved_context() -> None:
    """Service should generate an answer and expose its sources."""

    retriever = Mock(spec=PolicyRetriever)
    llm_client = Mock(spec=OllamaClient)
    search_result = make_search_result()

    retriever.retrieve.return_value = [search_result]
    llm_client.generate.return_value = (
        "Karyawan memperoleh 12 hari kerja cuti tahunan [S1]."
    )

    service = RAGService(
        retriever=retriever,
        llm_client=llm_client,
    )

    response = service.answer("Berapa hari hak cuti tahunan?")

    retriever.retrieve.assert_called_once_with(
        query="Berapa hari hak cuti tahunan?",
        top_k=3,
        min_score=0.50,
    )

    prompt = llm_client.generate.call_args.args[0]

    assert "Berapa hari hak cuti tahunan?" in prompt
    assert "[S1]" in prompt
    assert "12 hari kerja cuti tahunan" in prompt

    assert response.context_found is True
    assert response.answer.endswith("[S1].")
    assert len(response.sources) == 1
    assert response.sources[0].document_id == "HR-POL-001"
    assert response.sources[0].score == pytest.approx(0.70)


def test_answer_skips_llm_when_context_is_not_found() -> None:
    """Service should not call the LLM without relevant context."""

    retriever = Mock(spec=PolicyRetriever)
    llm_client = Mock(spec=OllamaClient)

    retriever.retrieve.return_value = []

    service = RAGService(
        retriever=retriever,
        llm_client=llm_client,
    )

    response = service.answer("Di mana lokasi parkir karyawan?")

    assert response.context_found is False
    assert response.answer == NO_CONTEXT_ANSWER
    assert response.sources == []
    llm_client.generate.assert_not_called()


def test_answer_rejects_empty_question() -> None:
    """Service should reject blank questions."""

    retriever = Mock(spec=PolicyRetriever)
    llm_client = Mock(spec=OllamaClient)

    service = RAGService(
        retriever=retriever,
        llm_client=llm_client,
    )

    with pytest.raises(ValueError, match="must not be empty"):
        service.answer("   ")

    retriever.retrieve.assert_not_called()
    llm_client.generate.assert_not_called()
