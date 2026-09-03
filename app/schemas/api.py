"""Request and response schemas for the HTTP API."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.retrieval.policy_retriever import (
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
)


class HealthResponse(BaseModel):
    """API liveness response."""

    status: Literal["ok"] = "ok"
    service: str = "hr-policy-rag-assistant"


class AskRequest(BaseModel):
    """Request payload for grounded policy questions."""

    question: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=10)
    min_score: float | None = Field(
        default=DEFAULT_MIN_SCORE,
        ge=-1.0,
        le=1.0,
    )

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        """Trim and reject blank questions."""

        normalized = value.strip()

        if not normalized:
            raise ValueError("Question must not be empty.")

        return normalized
