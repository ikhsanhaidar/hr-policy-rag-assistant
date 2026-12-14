"""HTTP routes for the HR policy RAG API."""

from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.api.dependencies import get_rag_service
from app.generation.rag_service import RAGService
from app.schemas.api import (
    AskRequest,
    DocumentSummary,
    HealthResponse,
    ReadinessResponse,
)
from app.schemas.rag import RAGResponse

router = APIRouter()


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
