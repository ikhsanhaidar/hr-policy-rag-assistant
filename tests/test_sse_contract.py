"""Contract test: the API's SSE body parses with the UI client's parser."""

from collections.abc import Iterator
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.generation.rag_service import RAGService
from app.schemas.rag import StreamEvent
from ui.api_client import SseEvent, parse_sse


def test_stream_body_round_trips_through_ui_parser() -> None:
    events = [
        StreamEvent(name="sources", data={"sources": [{"rank": 1}]}),
        StreamEvent(name="token", data={"text": "Cuti 12 hari\nberikutnya"}),
        StreamEvent(name="done", data={"answer": "Cuti 12 hari [S1].", "n": 1}),
    ]
    service = Mock(spec=RAGService)
    service.answer_stream.side_effect = lambda **_: (event for event in events)

    with TestClient(create_app(rag_service=service)) as client:
        response = client.post("/ask/stream", json={"question": "Berapa hak cuti?"})

    parsed = list(parse_sse(response.iter_lines()))

    assert parsed == [
        SseEvent("sources", {"sources": [{"rank": 1}]}),
        SseEvent("token", {"text": "Cuti 12 hari\nberikutnya"}),
        SseEvent("done", {"answer": "Cuti 12 hari [S1].", "n": 1}),
    ]


def test_error_event_round_trips_through_ui_parser() -> None:
    def broken() -> Iterator[StreamEvent]:
        yield StreamEvent(name="sources", data={"sources": []})
        raise RuntimeError("x")

    service = Mock(spec=RAGService)
    service.answer_stream.side_effect = lambda **_: broken()

    with TestClient(create_app(rag_service=service)) as client:
        response = client.post("/ask/stream", json={"question": "Berapa hak cuti?"})

    parsed = list(parse_sse(response.iter_lines()))

    assert [event.name for event in parsed] == ["sources", "error"]
    assert parsed[-1].data["detail"] == "Terjadi kesalahan internal."
