"""Data models for loaded policy documents."""

from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata extracted from a policy document."""

    document_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    version: str = Field(min_length=1)
    effective_date: date
    owner: str = Field(min_length=1)
    classification: str = Field(min_length=1)


class PolicyDocument(BaseModel):
    """A policy document loaded from the source dataset."""

    content: str = Field(min_length=1)
    metadata: DocumentMetadata
    source: Path
    
class ChunkMetadata(DocumentMetadata):
    """Metadata attached to one policy text chunk."""

    chunk_id: str = Field(min_length=1)
    section_title: str = Field(min_length=1)
    section_index: int = Field(ge=1)
    part_index: int = Field(ge=1)
    source: str = Field(min_length=1)


class PolicyChunk(BaseModel):
    """A retrievable text chunk from a policy document."""

    content: str = Field(min_length=1)
    metadata: ChunkMetadata