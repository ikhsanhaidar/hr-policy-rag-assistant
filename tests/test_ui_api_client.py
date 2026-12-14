import httpx
import pytest

from ui.api_client import ApiError, PolicyApiClient, SseEvent, parse_sse

BASE_URL = "http://api:8000"


def make_client(handler) -> PolicyApiClient:
    http_client = httpx.Client(
        base_url=BASE_URL, transport=httpx.MockTransport(handler)
    )
    return PolicyApiClient(BASE_URL, http_client=http_client)


def sse_response(body: str, status_code: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code,
        headers={"content-type": "text/event-stream", "X-Request-ID": "r1"},
        content=body.encode(),
    )


def test_parse_sse_reads_multiple_events():
    lines = [
        ": keep-alive",
        "event: sources",
        'data: {"sources": []}',
        "",
        "event: token",
        'data: {"text": "Halo"}',
        "",
        'data: {"text": "default"}',
        "",
        "event: orphan",
        "",
    ]

    assert list(parse_sse(lines)) == [
        SseEvent("sources", {"sources": []}),
        SseEvent("token", {"text": "Halo"}),
        SseEvent("message", {"text": "default"}),
    ]


def test_stream_answer_yields_events():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = request.content
        return sse_response(
            'event: sources\ndata: {"sources": []}\n\n'
            'event: token\ndata: {"text": "Halo"}\n\n'
            'event: done\ndata: {"answer": "Halo"}\n\n'
        )

    events = list(make_client(handler).stream_answer("Berapa cuti?"))

    assert [event.name for event in events] == ["sources", "token", "done"]
    assert events[1].data == {"text": "Halo"}
    assert seen["path"] == "/ask/stream"
    assert b"Berapa cuti?" in seen["body"]


def test_stream_answer_raises_on_error_event():
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(
            'event: token\ndata: {"text": "Ha"}\n\n'
            'event: error\ndata: {"detail": "Gagal", "request_id": "r1"}\n\n'
        )

    stream = make_client(handler).stream_answer("q")
    assert next(stream).name == "token"

    with pytest.raises(ApiError) as exc_info:
        next(stream)

    assert exc_info.value.message == "Gagal"
    assert exc_info.value.request_id == "r1"


def test_stream_answer_raises_on_503_with_detail():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503, json={"detail": "Indeks belum dibangun", "request_id": "r2"}
        )

    with pytest.raises(ApiError) as exc_info:
        list(make_client(handler).stream_answer("q"))

    assert exc_info.value.message == "Indeks belum dibangun"
    assert exc_info.value.request_id == "r2"


def test_non_json_error_uses_generic_message_and_header():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, headers={"X-Request-ID": "r3"}, text="bad gateway")

    with pytest.raises(ApiError) as exc_info:
        make_client(handler).list_documents()

    assert exc_info.value.message == "Permintaan gagal (HTTP 502)."
    assert exc_info.value.request_id == "r3"


def test_unreachable_api_message_names_base_url():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = make_client(handler)

    for call in (
        lambda: list(client.stream_answer("q")),
        client.get_readiness,
        client.list_documents,
    ):
        with pytest.raises(ApiError) as exc_info:
            call()
        assert "http://api:8000" in exc_info.value.message
        assert exc_info.value.request_id is None


def test_get_readiness_returns_body_on_503():
    body = {
        "status": "not_ready",
        "checks": {
            "ollama": {"ok": True, "detail": "ok"},
            "qdrant": {"ok": False, "detail": "down"},
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json=body)

    assert make_client(handler).get_readiness() == body


def test_list_documents_returns_rows():
    rows = [
        {
            "document_id": "d1",
            "title": "Cuti",
            "version": "1",
            "effective_date": "2025-01-01",
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=rows)

    assert make_client(handler).list_documents() == rows


def test_owned_client_is_closed_and_injected_client_is_not():
    owned = PolicyApiClient(BASE_URL)
    with owned:
        pass
    assert owned._client.is_closed

    injected = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200))
    )
    PolicyApiClient(BASE_URL, http_client=injected).close()
    assert not injected.is_closed


def test_malformed_json_raises_api_error_with_request_id():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ask/stream":
            return sse_response("event: token\ndata: not json\n\n")
        return httpx.Response(200, headers={"X-Request-ID": "r1"}, text="<html>")

    client = make_client(handler)

    for call in (
        lambda: list(client.stream_answer("q")),
        client.get_readiness,
        client.list_documents,
    ):
        with pytest.raises(ApiError) as exc_info:
            call()
        assert exc_info.value.message == "Respons API tidak valid."
        assert exc_info.value.request_id == "r1"


def test_get_readiness_waits_longer_than_the_api_worst_case():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["timeout"] = request.extensions["timeout"]
        return httpx.Response(200, json={"status": "ready", "checks": {}})

    make_client(handler).get_readiness()

    assert seen["timeout"]["read"] >= 30
