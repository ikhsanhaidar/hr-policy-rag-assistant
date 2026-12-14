"""HTTP routes for the HR policy RAG API."""

import json
import logging
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.dependencies import get_rag_service
from app.core.errors import DependencyUnavailableError
from app.core.logging import request_id_var
from app.generation.rag_service import RAGService
from app.schemas.api import (
    AskRequest,
    DocumentSummary,
    HealthResponse,
    ReadinessResponse,
)
from app.schemas.rag import RAGResponse, StreamEvent

logger = logging.getLogger(__name__)

router = APIRouter()


def format_sse(name: str, data: dict) -> str:
    """Encode one server-sent event with compact single-line JSON."""

    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {name}\ndata: {payload}\n\n"


def stream_events(
    first: StreamEvent, events: Iterator[StreamEvent], request_id: str | None
) -> Iterator[str]:
    """Yield SSE frames, turning a mid-stream failure into an error event."""

    try:
        yield format_sse(first.name, first.data)
        for event in events:
            yield format_sse(event.name, event.data)
    except DependencyUnavailableError as error:
        logger.error(
            "dependency_unavailable",
            extra={
                "fields": {
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "path": "/ask/stream",
                }
            },
        )
        yield format_sse(
            "error",
            {"detail": error.public_message, "request_id": request_id},
        )
    except Exception:
        logger.exception(
            "stream_failed",
            extra={"fields": {"path": "/ask/stream"}},
        )
        yield format_sse(
            "error",
            {"detail": "Terjadi kesalahan internal.", "request_id": request_id},
        )
    finally:
        events.close()


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["system"],
)
def health_check() -> HealthResponse:
    """Return API liveness status."""

    return HealthResponse()


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    tags=["system"],
    responses={503: {"model": ReadinessResponse}},
)
def readiness_check(
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> ReadinessResponse | JSONResponse:
    """Report whether dependencies can serve questions."""

    report = service.check_readiness()

    if report.status != "ready":
        return JSONResponse(status_code=503, content=report.model_dump(mode="json"))

    return report


@router.get(
    "/documents",
    response_model=list[DocumentSummary],
    tags=["rag"],
)
def list_documents(
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> list[DocumentSummary]:
    """List the policy documents currently indexed."""

    return service.list_documents()


@router.post(
    "/ask",
    response_model=RAGResponse,
    tags=["rag"],
)
def ask_policy(
    payload: AskRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> RAGResponse:
    """Answer one grounded HR policy question."""

    return service.answer(
        question=payload.question,
        top_k=payload.top_k,
    )


@router.post(
    "/ask/stream",
    tags=["rag"],
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
def ask_policy_stream(
    payload: AskRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> StreamingResponse:
    """Stream one grounded HR policy answer as server-sent events."""

    events = service.answer_stream(
        question=payload.question,
        top_k=payload.top_k,
    )
    first = next(events)
    return StreamingResponse(
        stream_events(first, events, request_id_var.get()),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
