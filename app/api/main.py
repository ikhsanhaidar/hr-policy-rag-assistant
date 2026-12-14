"""FastAPI application entry point."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.middleware import RequestContextMiddleware
from app.api.routes import router
from app.core.config import get_settings
from app.core.errors import DependencyUnavailableError
from app.core.logging import configure_logging, request_id_var
from app.generation.rag_service import RAGService

logger = logging.getLogger(__name__)


async def handle_dependency_unavailable(
    request: Request, error: Exception
) -> JSONResponse:
    """Map an unavailable dependency to a 503 without leaking internals."""

    assert isinstance(error, DependencyUnavailableError)
    logger.error(
        "dependency_unavailable",
        extra={
            "fields": {
                "error_type": type(error).__name__,
                "error": str(error),
                "path": request.url.path,
            }
        },
    )
    return JSONResponse(
        status_code=503,
        content={
            "detail": error.public_message,
            "request_id": request_id_var.get(),
        },
    )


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
    application.add_exception_handler(
        DependencyUnavailableError, handle_dependency_unavailable
    )
    application.add_middleware(RequestContextMiddleware)
    application.include_router(router)

    return application


app = create_app()
