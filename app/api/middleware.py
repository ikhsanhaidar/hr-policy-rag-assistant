"""ASGI middleware for request IDs and access logging."""

import logging
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.logging import request_id_var

REQUEST_ID_HEADER = "X-Request-ID"
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9-]{1,64}")

logger = logging.getLogger("app.access")


class RequestContextMiddleware:
    """Assign a request ID, echo it, and log each completed request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        supplied = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
        request_id = (
            supplied if _VALID_REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex
        )
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status = 500
        response_started = False
        logged = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status, response_started, logged

            if message["type"] == "http.response.start":
                status = message["status"]
                response_started = True
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id

            await send(message)

            if message["type"] == "http.response.body" and not message.get(
                "more_body", False
            ):
                logged = True
                self._log(scope, status, started)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            if not response_started:
                await JSONResponse(
                    {
                        "detail": "Terjadi kesalahan internal.",
                        "request_id": request_id,
                    },
                    status_code=500,
                )(scope, receive, send_wrapper)
            elif not logged:
                self._log(scope, status, started)

            raise
        finally:
            request_id_var.reset(token)

    @staticmethod
    def _log(scope: Scope, status: int, started: float) -> None:
        logger.info(
            "http_request",
            extra={
                "fields": {
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                }
            },
        )
