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