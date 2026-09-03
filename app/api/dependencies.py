"""FastAPI dependencies."""

from fastapi import Request

from app.generation.rag_service import RAGService


def get_rag_service(request: Request) -> RAGService:
    """Return the RAG service stored in application state."""

    return request.app.state.rag_service
