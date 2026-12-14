"""Request and response schemas for the HTTP API."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """API liveness response."""

    status: Literal["ok"] = "ok"
    service: str = "hr-policy-rag-assistant"


class AskRequest(BaseModel):
    """Request payload for grounded policy questions."""

    question: str = Field(min_length=1, max_length=500)
    top_k: int | None = Field(default=None, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        """Trim and reject blank questions."""

        normalized = value.strip()

        if not normalized:
            raise ValueError("Question must not be empty.")

        return normalized
