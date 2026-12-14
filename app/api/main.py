"""FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.middleware import RequestContextMiddleware
from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.generation.rag_service import RAGService


def create_app(
    rag_service: RAGService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(
        application: FastAPI,
    ) -> AsyncIterator[None]:
        configure_logging(get_settings().log_level)
        service = rag_service or RAGService()
        application.state.rag_service = service

        try:
            yield
        finally:
            if rag_service is None:
                service.close()

    application = FastAPI(
        title="HR Policy RAG Assistant",
        description=(
            "Grounded question-answering API for synthetic HR policy documents."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(RequestContextMiddleware)
    application.include_router(router)

    return application


app = create_app()
