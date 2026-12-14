"""Tests for the Ollama generation client."""

import json

import httpx
import pytest

from app.core.config import Settings
from app.generation.ollama_client import OllamaClient, OllamaClientError


def _client(handler: httpx.MockTransport) -> OllamaClient:
    """Build a client backed by a mock transport."""
    settings = Settings(ollama_base_url="http://ollama.test")
    http_client = httpx.Client(base_url="http://ollama.test", transport=handler)
    return OllamaClient(settings=settings, http_client=http_client)


def _ndjson(*lines: str) -> bytes:
    return ("\n".join(lines) + "\n").encode()


def test_generate_stream_yields_tokens() -> None:
    """Non-empty response fields are yielded until the done line."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=_ndjson(
                '{"response":"Karyawan ","done":false}',
                '{"response":"12 hari [S1].","done":false}',
                '{"response":"","done":true}',
            ),
        )

    client = _client(httpx.MockTransport(handler))

    assert list(client.generate_stream("halo", system_prompt="sys")) == [
        "Karyawan ",
        "12 hari [S1].",
    ]
    assert seen[0]["stream"] is True
    assert seen[0]["system"] == "sys"


def test_generate_stream_raises_on_http_error() -> None:
    """HTTP errors become OllamaClientError."""
    client = _client(httpx.MockTransport(lambda request: httpx.Response(500)))

    with pytest.raises(OllamaClientError):
        list(client.generate_stream("halo"))


def test_generate_stream_raises_on_error_line() -> None:
    """A line carrying an error field aborts the stream."""
    client = _client(
        httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=_ndjson('{"error":"model not found"}')
            )
        )
    )

    with pytest.raises(OllamaClientError):
        list(client.generate_stream("halo"))


def test_generate_stream_raises_on_invalid_json_line() -> None:
    """A malformed line aborts the stream."""
    client = _client(
        httpx.MockTransport(
            lambda request: httpx.Response(200, content=_ndjson("not json"))
        )
    )

    with pytest.raises(OllamaClientError):
        list(client.generate_stream("halo"))


def test_generate_stream_wraps_timeout_during_iteration() -> None:
    """A read timeout mid-stream becomes OllamaClientError."""

    class TimingOut(httpx.SyncByteStream):
        def __iter__(self):
            yield b'{"response":"a","done":false}\n'
            raise httpx.ReadTimeout("slow")

    client = _client(
        httpx.MockTransport(lambda request: httpx.Response(200, stream=TimingOut()))
    )
    stream = client.generate_stream("halo")

    assert next(stream) == "a"
    with pytest.raises(OllamaClientError):
        next(stream)


def test_list_models_uses_short_probe_timeout() -> None:
    """The readiness probe is bounded while generation keeps the long timeout."""
    timeouts: dict[str, dict] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts[request.url.path] = request.extensions["timeout"]
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(200, content=_ndjson('{"response":"a","done":true}'))

    settings = Settings(
        ollama_base_url="http://ollama.test", ollama_timeout_seconds=300
    )
    http_client = httpx.Client(
        base_url="http://ollama.test",
        transport=httpx.MockTransport(handler),
        timeout=settings.ollama_timeout_seconds,
    )
    client = OllamaClient(settings=settings, http_client=http_client)

    client.list_models()
    list(client.generate_stream("halo"))

    assert timeouts["/api/tags"]["read"] == 5.0
    assert timeouts["/api/generate"]["read"] == 300
