"""HTTP client used by the Streamlit UI to talk to the policy API."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

import httpx

DEFAULT_TIMEOUT_SECONDS = 10.0
STREAM_READ_TIMEOUT_SECONDS = 300.0
READINESS_TIMEOUT_SECONDS = 30.0
REQUEST_ID_HEADER = "X-Request-ID"


class ApiError(Exception):
    """Raised when the policy API cannot be reached or reports a failure."""

    def __init__(self, message: str, request_id: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.request_id = request_id


@dataclass(frozen=True)
class SseEvent:
    """One server-sent event with a decoded JSON payload."""

    name: str
    data: dict[str, Any]


def parse_sse(lines: Iterable[str]) -> Iterator[SseEvent]:
    """Decode server-sent event lines into events."""
    name: str | None = None
    data_lines: list[str] = []

    for line in lines:
        if line == "":
            if data_lines:
                yield SseEvent(
                    name or "message",
                    json.loads("\n".join(data_lines)),
                )
            name = None
            data_lines = []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            name = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data_lines.append(line.removeprefix("data:").removeprefix(" "))

    if data_lines:
        yield SseEvent(name or "message", json.loads("\n".join(data_lines)))


class PolicyApiClient:
    """Typed access to the policy API endpoints used by the UI."""

    def __init__(
        self,
        base_url: str,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=base_url,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the internally managed HTTP connection."""
        if self._owns_client:
            self._client.close()

    def stream_answer(self, question: str) -> Iterator[SseEvent]:
        """Stream answer events; an error event raises ApiError."""
        timeout = httpx.Timeout(
            DEFAULT_TIMEOUT_SECONDS,
            read=STREAM_READ_TIMEOUT_SECONDS,
        )

        try:
            with self._client.stream(
                "POST",
                "/ask/stream",
                json={"question": question},
                timeout=timeout,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    raise self._error_from_response(response)

                try:
                    for event in parse_sse(response.iter_lines()):
                        if event.name == "error":
                            raise ApiError(
                                str(event.data.get("detail", "")),
                                event.data.get("request_id"),
                            )
                        yield event
                except ValueError as error:
                    raise self._invalid_response_error(response) from error
        except httpx.TransportError as error:
            raise self._unreachable_error() from error

    def get_readiness(self) -> dict[str, Any]:
        """Return the readiness report for both ready and not-ready states."""
        response = self._request(
            "GET",
            "/ready",
            allowed_statuses={503},
            timeout=READINESS_TIMEOUT_SECONDS,
        )
        return self._json(response)

    def list_documents(self) -> list[dict[str, Any]]:
        """Return the indexed policy documents."""
        return self._json(self._request("GET", "/documents"))

    def _request(
        self,
        method: str,
        path: str,
        allowed_statuses: set[int] | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        try:
            response = self._client.request(
                method,
                path,
                timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT,
            )
        except httpx.TransportError as error:
            raise self._unreachable_error() from error

        if response.status_code >= 400 and response.status_code not in (
            allowed_statuses or set()
        ):
            raise self._error_from_response(response)

        return response

    def _json(self, response: httpx.Response) -> Any:
        try:
            return response.json()
        except ValueError as error:
            raise self._invalid_response_error(response) from error

    @staticmethod
    def _invalid_response_error(response: httpx.Response) -> ApiError:
        return ApiError(
            "Respons API tidak valid.",
            response.headers.get(REQUEST_ID_HEADER),
        )

    def _unreachable_error(self) -> ApiError:
        return ApiError(f"Layanan API tidak dapat dihubungi di {self.base_url}.")

    @staticmethod
    def _error_from_response(response: httpx.Response) -> ApiError:
        request_id = response.headers.get(REQUEST_ID_HEADER)

        try:
            payload = response.json()
        except ValueError:
            payload = None

        if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
            return ApiError(
                payload["detail"],
                payload.get("request_id") or request_id,
            )

        return ApiError(
            f"Permintaan gagal (HTTP {response.status_code}).",
            request_id,
        )
