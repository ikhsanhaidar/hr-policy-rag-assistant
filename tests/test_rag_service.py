"""Tests for grounded HR policy answer generation."""

import logging
from datetime import date
from unittest.mock import Mock

import pytest

from app.generation.ollama_client import OllamaClient, OllamaClientError
from app.generation.rag_service import (
    NO_CONTEXT_ANSWER,
    RAGService,
)
from app.retrieval.policy_retriever import PolicyRetriever
from app.schemas.document import ChunkMetadata, PolicyChunk
from app.schemas.retrieval import SearchResult


def make_search_result(chunk_id: str = "HR-POL-001-S03-P01") -> SearchResult:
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
            chunk_id=chunk_id,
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
    llm_client.generate_stream.return_value = iter(
        ["Karyawan memperoleh 12 hari kerja cuti tahunan [S1]."]
    )

    service = RAGService(
        retriever=retriever,
        llm_client=llm_client,
    )

    response = service.answer("Berapa hari hak cuti tahunan?")

    retriever.retrieve.assert_called_once_with(
        query="Berapa hari hak cuti tahunan?",
        top_k=None,
    )

    prompt = llm_client.generate_stream.call_args.args[0]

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
    llm_client.generate_stream.assert_not_called()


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
    llm_client.generate_stream.assert_not_called()


def make_service(
    results: list[SearchResult], tokens: list[str] | None = None
) -> tuple[RAGService, Mock]:
    """Build a service with mocked retriever and streaming LLM."""
    retriever = Mock(spec=PolicyRetriever)
    llm_client = Mock(spec=OllamaClient)
    retriever.retrieve.return_value = results
    llm_client.generate_stream.return_value = iter(tokens or [])
    return RAGService(retriever=retriever, llm_client=llm_client), llm_client


def test_answer_stream_event_order() -> None:
    """Events arrive as sources, tokens, then done with cited flags."""
    service, _ = make_service(
        [make_search_result()], ["Karyawan memperoleh ", "12 hari [S1]."]
    )

    events = list(service.answer_stream("Berapa hari hak cuti tahunan?"))

    assert [event.name for event in events] == ["sources", "token", "token", "done"]
    assert events[0].data["sources"][0]["cited"] is False
    assert events[1].data == {"text": "Karyawan memperoleh "}
    done = events[-1].data
    assert done["sources"][0]["cited"] is True
    assert "12 hari kerja cuti tahunan" in done["sources"][0]["excerpt"]


def test_answer_marks_only_cited_sources() -> None:
    """Only sources with a valid marker are flagged."""
    service, _ = make_service(
        [make_search_result("A"), make_search_result("B")], ["Jawaban [S2]."]
    )

    response = service.answer("Pertanyaan?")

    assert [source.cited for source in response.sources] == [False, True]


def test_invalid_citation_is_logged_and_text_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Out-of-range markers leave the text alone and log a warning."""
    service, _ = make_service([make_search_result()], ["Jawaban [S3]."])

    with caplog.at_level(logging.INFO):
        response = service.answer("Pertanyaan?")

    assert response.answer.endswith("[S3].")
    assert [source.cited for source in response.sources] == [False]
    warnings = [r for r in caplog.records if r.getMessage() == "invalid_citation"]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert warnings[0].fields["invalid_markers"] == [3]


def test_rag_answer_log_has_metrics(caplog: pytest.LogCaptureFixture) -> None:
    """One rag_answer record carries the metrics fields."""
    service, _ = make_service([make_search_result()], ["Jawaban [S1]."])

    with caplog.at_level(logging.INFO):
        service.answer("Pertanyaan?")

    records = [r for r in caplog.records if r.getMessage() == "rag_answer"]
    assert len(records) == 1
    fields = records[0].fields
    assert fields["context_found"] is True
    assert fields["source_count"] == 1
    assert fields["cited_count"] == 1
    assert fields["question_chars"] == len("Pertanyaan?")
    assert fields["top_score"] == pytest.approx(0.70)
    assert {"retrieval_ms", "generation_ms"} <= fields.keys()


def test_abstention_does_not_call_llm() -> None:
    """No context yields sources and done without generation."""
    service, llm_client = make_service([])

    events = list(service.answer_stream("Di mana parkir?"))

    assert [event.name for event in events] == ["sources", "done"]
    assert events[0].data == {"sources": []}
    assert events[1].data["answer"] == NO_CONTEXT_ANSWER
    llm_client.generate_stream.assert_not_called()


def test_empty_generation_raises() -> None:
    """A blank generated answer is a dependency failure."""
    service, _ = make_service([make_search_result()], ["  ", "\n"])

    with pytest.raises(OllamaClientError):
        service.answer("Pertanyaan?")


def test_logs_never_contain_question_text(caplog: pytest.LogCaptureFixture) -> None:
    """No log record exposes the question."""
    caplog.set_level(logging.DEBUG)
    service, _ = make_service([make_search_result()], ["Jawaban [S1]."])

    service.answer("Rahasia pribadi saya?")

    for record in caplog.records:
        assert "Rahasia" not in record.getMessage()
        assert "Rahasia" not in str(getattr(record, "fields", ""))


def test_excerpt_keeps_full_chunk_text() -> None:
    """Long chunks and line breaks survive in the excerpt."""
    result = make_search_result()
    long_text = "Baris pertama.\n\n" + "kalimat panjang " * 60 + "akhir."
    result.chunk.content = long_text
    service, _ = make_service([result], ["Jawaban [S1]."])

    response = service.answer("Pertanyaan?")

    assert len(long_text) > 300
    assert response.sources[0].excerpt == long_text


def test_mid_stream_error_propagates_unchanged() -> None:
    """An LLM failure after a token escapes answer_stream as-is."""
    service, llm_client = make_service([make_search_result()])
    error = OllamaClientError("boom")

    def failing_stream(prompt: str):
        yield "Sebagian "
        raise error

    llm_client.generate_stream.side_effect = failing_stream
    stream = service.answer_stream("Pertanyaan?")

    assert next(stream).name == "sources"
    assert next(stream).name == "token"
    with pytest.raises(OllamaClientError) as raised:
        next(stream)
    assert raised.value is error
