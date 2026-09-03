"""Schemas for grounded RAG responses."""

from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    """Policy source used to produce an answer."""

    rank: int = Field(ge=1)
    document_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    section_title: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    score: float


class RAGResponse(BaseModel):
    """Answer generated from retrieved HR policy context."""

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    context_found: bool
    sources: list[SourceReference] = Field(default_factory=list)
