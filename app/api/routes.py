"""HTTP routes for the HR policy RAG API."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_rag_service
from app.generation.rag_service import RAGService
from app.schemas.api import AskRequest, HealthResponse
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
        min_score=payload.min_score,
    )
