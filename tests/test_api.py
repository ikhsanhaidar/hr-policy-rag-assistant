"""Tests for the HR policy RAG HTTP API."""

import json
import logging
import re
from collections.abc import Iterator
from datetime import date
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.routes import stream_events
from app.generation.ollama_client import OllamaClientError
from app.generation.rag_service import RAGService
from app.retrieval.qdrant_store import IndexNotReadyError
from app.schemas.api import ComponentCheck, DocumentSummary, ReadinessResponse
from app.schemas.rag import RAGResponse, SourceReference, StreamEvent


@pytest.fixture
def rag_service() -> Mock:
    """Provide a mocked RAG service."""

    return Mock(spec=RAGService)


@pytest.fixture
def client(rag_service: Mock) -> Iterator[TestClient]:
    """Provide an API client without external service calls."""

    application = create_app(rag_service=rag_service)

    with TestClient(application) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    """Health endpoint should report a successful liveness status."""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "hr-policy-rag-assistant",
    }


def test_ask_endpoint_returns_grounded_answer(
    client: TestClient,
    rag_service: Mock,
) -> None:
    """Ask endpoint should return the RAG service response."""

    rag_service.answer.return_value = RAGResponse(
        question="Berapa hari hak cuti tahunan?",
        answer="Karyawan memperoleh 12 hari cuti tahunan [S1].",
        context_found=True,
        sources=[
            SourceReference(
                rank=1,
                document_id="HR-POL-001",
                title="Kebijakan Cuti dan Izin Karyawan",
                section_title="3. Cuti Tahunan",
                chunk_id="HR-POL-001-S03-P01",
                score=0.70,
                excerpt="Karyawan memperoleh 12 hari cuti tahunan.",
            )
        ],
    )

    response = client.post(
        "/ask",
        json={
            "question": "  Berapa hari hak cuti tahunan?  ",
        },
    )

    assert response.status_code == 200

    response_data = response.json()

    assert response_data["context_found"] is True
    assert response_data["answer"].endswith("[S1].")
    assert response_data["sources"][0]["document_id"] == "HR-POL-001"

    rag_service.answer.assert_called_once_with(
        question="Berapa hari hak cuti tahunan?",
        top_k=None,
    )


def test_ask_endpoint_ignores_client_min_score(
    client: TestClient,
    rag_service: Mock,
) -> None:
    """Old clients may still send min_score; the server threshold applies."""

    rag_service.answer.return_value = RAGResponse(
        question="Berapa hak cuti?",
        answer="Maaf.",
        context_found=False,
        sources=[],
    )

    response = client.post(
        "/ask",
        json={"question": "Berapa hak cuti?", "min_score": -1},
    )

    assert response.status_code == 200
    rag_service.answer.assert_called_once_with(
        question="Berapa hak cuti?",
        top_k=None,
    )


def test_ask_endpoint_rejects_blank_question(
    client: TestClient,
    rag_service: Mock,
) -> None:
    """Ask endpoint should reject a whitespace-only question."""

    response = client.post(
        "/ask",
        json={"question": "   "},
    )

    assert response.status_code == 422
    rag_service.answer.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        {
            "question": "Berapa hak cuti?",
            "top_k": 0,
        },
    ],
)
def test_ask_endpoint_validates_retrieval_parameters(
    client: TestClient,
    rag_service: Mock,
    payload: dict[str, object],
) -> None:
    """Ask endpoint should validate retrieval parameters."""

    response = client.post("/ask", json=payload)

    assert response.status_code == 422
    rag_service.answer.assert_not_called()


def test_response_echoes_request_id(client: TestClient) -> None:
    """A valid inbound request ID should be echoed back."""

    response = client.get("/health", headers={"X-Request-ID": "test-123"})

    assert response.headers["X-Request-ID"] == "test-123"


def test_response_generates_request_id(client: TestClient) -> None:
    """A missing request ID should be generated."""

    response = client.get("/health")

    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["X-Request-ID"])


def test_invalid_request_id_is_replaced(client: TestClient) -> None:
    """A malformed request ID should be replaced with a generated one."""

    response = client.get("/health", headers={"X-Request-ID": "bad id!"})

    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["X-Request-ID"])


def test_access_log_has_no_body_text(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """The access log should record request metadata only."""

    with caplog.at_level(logging.INFO, logger="app.access"):
        client.get("/health", headers={"X-Request-ID": "log-1"})

    record = next(r for r in caplog.records if r.getMessage() == "http_request")
    assert set(record.fields) == {"method", "path", "status", "duration_ms"}
    assert record.fields["status"] == 200


@pytest.fixture
def failing_client(rag_service: Mock) -> Iterator[TestClient]:
    """Provide a client whose app has a route raising an unhandled error."""

    application = create_app(rag_service=rag_service)

    @application.get("/boom")
    def boom() -> None:
        raise RuntimeError("boom")

    with TestClient(application, raise_server_exceptions=False) as test_client:
        yield test_client


def test_unhandled_error_response_carries_request_id(
    failing_client: TestClient,
) -> None:
    """A 500 response should echo the request ID in header and body."""

    response = failing_client.get("/boom", headers={"X-Request-ID": "err-1"})

    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "err-1"
    assert response.json() == {
        "detail": "Terjadi kesalahan internal.",
        "request_id": "err-1",
    }


def test_unhandled_error_is_logged_once_with_status_500(
    failing_client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """An unhandled error should produce exactly one 500 access-log record."""

    with caplog.at_level(logging.INFO, logger="app.access"):
        failing_client.get("/boom", headers={"X-Request-ID": "err-2"})

    records = [r for r in caplog.records if r.getMessage() == "http_request"]
    assert len(records) == 1
    assert records[0].fields["status"] == 500


def test_ask_returns_503_when_dependency_unavailable(
    client: TestClient, rag_service: Mock
) -> None:
    """A dependency failure should be a 503 without leaking internal text."""

    rag_service.answer.side_effect = OllamaClientError(
        "connect refused http://10.0.0.1"
    )

    response = client.post("/ask", json={"question": "Berapa hak cuti?"})

    assert response.status_code == 503
    body = response.json()
    assert body["detail"] == "Layanan model bahasa sedang tidak tersedia."
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert "10.0.0.1" not in response.text


def test_ask_returns_503_when_index_missing(
    client: TestClient, rag_service: Mock
) -> None:
    """A missing index should be reported as 503 with an actionable message."""

    rag_service.answer.side_effect = IndexNotReadyError("missing")

    response = client.post("/ask", json={"question": "Berapa hak cuti?"})

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Indeks kebijakan belum dibangun. Jalankan proses indexing terlebih dahulu."
    )


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        name_line, data_line = block.split("\n")
        events.append(
            (
                name_line.removeprefix("event: "),
                json.loads(data_line.removeprefix("data: ")),
            )
        )
    return events


def event_stream(events: list[StreamEvent]) -> Iterator[StreamEvent]:
    yield from events


def test_ask_stream_emits_events_in_order(
    client: TestClient, rag_service: Mock
) -> None:
    """The stream should emit sources, tokens and done as SSE events."""

    rag_service.answer_stream.return_value = event_stream(
        [
            StreamEvent(name="sources", data={"sources": []}),
            StreamEvent(name="token", data={"text": "Cuti 12 hari"}),
            StreamEvent(name="done", data={"answer": "Cuti 12 hari"}),
        ]
    )

    response = client.post("/ask/stream", json={"question": "Berapa hak cuti?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["sources", "token", "done"]
    assert events[1][1] == {"text": "Cuti 12 hari"}


def test_ask_stream_returns_503_before_first_event(
    client: TestClient, rag_service: Mock
) -> None:
    """A retrieval failure should be a normal 503 JSON response."""

    rag_service.answer_stream.side_effect = IndexNotReadyError("x")

    response = client.post("/ask/stream", json={"question": "Berapa hak cuti?"})

    assert response.status_code == 503
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


def test_ask_stream_emits_error_event_mid_stream(
    client: TestClient, rag_service: Mock
) -> None:
    """A failure after the first event should end the stream with an error event."""

    def failing_stream() -> Iterator[StreamEvent]:
        yield StreamEvent(name="sources", data={"sources": []})
        raise OllamaClientError("connect refused http://10.0.0.1")

    rag_service.answer_stream.return_value = failing_stream()

    response = client.post("/ask/stream", json={"question": "Berapa hak cuti?"})

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["sources", "error"]
    assert events[-1][1]["detail"] == "Layanan model bahasa sedang tidak tersedia."
    assert events[-1][1]["request_id"] == response.headers["X-Request-ID"]
    assert "10.0.0.1" not in response.text


def test_ask_stream_abstention_has_no_token_events(
    client: TestClient, rag_service: Mock
) -> None:
    """An abstention should stream sources and done without any token."""

    rag_service.answer_stream.return_value = event_stream(
        [
            StreamEvent(name="sources", data={"sources": []}),
            StreamEvent(name="done", data={"context_found": False}),
        ]
    )

    response = client.post("/ask/stream", json={"question": "Apa kabar?"})

    assert [name for name, _ in parse_sse(response.text)] == ["sources", "done"]


def test_stream_events_closes_upstream_on_early_termination() -> None:
    """Closing the SSE iterator early should close the upstream generator."""

    closed = []

    def upstream() -> Iterator[StreamEvent]:
        try:
            yield StreamEvent(name="token", data={"text": "a"})
            yield StreamEvent(name="token", data={"text": "b"})
        except GeneratorExit:
            closed.append(True)
            raise

    events = upstream()
    frames = stream_events(next(events), events, "rid")
    next(frames)
    next(frames)
    frames.close()

    assert closed == [True]


def make_report(ready: bool) -> ReadinessResponse:
    return ReadinessResponse(
        status="ready" if ready else "not_ready",
        checks={
            "ollama": ComponentCheck(ok=True, detail="Siap"),
            "qdrant": ComponentCheck(
                ok=ready, detail="Siap" if ready else "Koleksi kosong"
            ),
        },
    )


def test_ready_endpoint_returns_503_when_not_ready(
    client: TestClient, rag_service: Mock
) -> None:
    rag_service.check_readiness.return_value = make_report(False)

    response = client.get("/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["qdrant"] == {"ok": False, "detail": "Koleksi kosong"}


def test_ready_endpoint_returns_200_when_ready(
    client: TestClient, rag_service: Mock
) -> None:
    rag_service.check_readiness.return_value = make_report(True)

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_documents_endpoint_lists_documents(
    client: TestClient, rag_service: Mock
) -> None:
    rag_service.list_documents.return_value = [
        DocumentSummary(
            document_id="HR-POL-001",
            title="Kebijakan Cuti",
            version="1.0",
            effective_date=date(2026, 1, 1),
        )
    ]

    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json() == [
        {
            "document_id": "HR-POL-001",
            "title": "Kebijakan Cuti",
            "version": "1.0",
            "effective_date": "2026-01-01",
        }
    ]


def test_documents_endpoint_returns_503_when_index_missing(
    client: TestClient, rag_service: Mock
) -> None:
    rag_service.list_documents.side_effect = IndexNotReadyError("missing")

    response = client.get("/documents")

    assert response.status_code == 503
    assert response.json()["detail"].startswith("Indeks kebijakan belum dibangun")


def test_ask_stream_unexpected_error_mid_stream_emits_error_event(
    client: TestClient,
    rag_service: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A non-dependency failure should end the stream with a generic error event."""

    def broken_stream() -> Iterator[StreamEvent]:
        yield StreamEvent(name="sources", data={"sources": []})
        raise RuntimeError("secret question text")

    rag_service.answer_stream.return_value = broken_stream()

    with caplog.at_level(logging.ERROR):
        response = client.post("/ask/stream", json={"question": "Berapa hak cuti?"})

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["sources", "error"]
    assert events[-1][1] == {
        "detail": "Terjadi kesalahan internal.",
        "request_id": response.headers["X-Request-ID"],
    }
    assert "secret question text" not in response.text
    assert any(r.getMessage() == "stream_failed" for r in caplog.records)
