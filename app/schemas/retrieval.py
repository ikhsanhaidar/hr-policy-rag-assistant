"""Schemas returned by semantic retrieval."""

from pydantic import BaseModel

from app.schemas.document import PolicyChunk


class SearchResult(BaseModel):
    """A policy chunk returned by vector similarity search."""

    chunk: PolicyChunk
    score: float
