"""Heading-aware text chunking for policy documents."""

from __future__ import annotations

import re
from collections.abc import Iterable

from app.schemas.document import (
    ChunkMetadata,
    PolicyChunk,
    PolicyDocument,
)

SECTION_PATTERN = re.compile(
    r"^##\s+(?P<title>.+?)\s*$",
    flags=re.MULTILINE,
)


class HeadingChunker:
    """Split policy documents using Markdown level-two headings."""

    def __init__(
        self,
        max_words: int = 250,
        overlap_words: int = 40,
    ) -> None:
        if max_words <= 0:
            raise ValueError("max_words must be greater than zero.")

        if overlap_words < 0:
            raise ValueError("overlap_words cannot be negative.")

        if overlap_words >= max_words:
            raise ValueError(
                "overlap_words must be smaller than max_words."
            )

        self.max_words = max_words
        self.overlap_words = overlap_words

    def split_documents(
        self,
        documents: Iterable[PolicyDocument],
    ) -> list[PolicyChunk]:
        """Split multiple policy documents into chunks."""
        chunks: list[PolicyChunk] = []

        for document in documents:
            chunks.extend(self.split_document(document))

        return chunks

    def split_document(
        self,
        document: PolicyDocument,
    ) -> list[PolicyChunk]:
        """Split one policy document into heading-aware chunks."""
        sections = self._extract_sections(
            document.content,
            fallback_title=document.metadata.title,
        )

        chunks: list[PolicyChunk] = []

        for section_index, (section_title, section_body) in enumerate(
            sections,
            start=1,
        ):
            section_parts = self._split_section(
                section_title,
                section_body,
            )

            for part_index, chunk_content in enumerate(
                section_parts,
                start=1,
            ):
                chunk_id = (
                    f"{document.metadata.document_id}"
                    f"-S{section_index:02d}"
                    f"-P{part_index:02d}"
                )

                chunk_metadata = ChunkMetadata(
                    **document.metadata.model_dump(),
                    chunk_id=chunk_id,
                    section_title=section_title,
                    section_index=section_index,
                    part_index=part_index,
                    source=document.source.as_posix(),
                )

                chunks.append(
                    PolicyChunk(
                        content=chunk_content,
                        metadata=chunk_metadata,
                    )
                )

        return chunks

    def _split_section(
        self,
        section_title: str,
        section_body: str,
    ) -> list[str]:
        """Split an oversized section using a sliding word window."""
        heading = f"## {section_title}"
        section_body = section_body.strip()

        if not section_body:
            return [heading]

        words = section_body.split()

        if len(words) <= self.max_words:
            return [f"{heading}\n\n{section_body}"]

        parts: list[str] = []
        step_size = self.max_words - self.overlap_words

        for start_index in range(0, len(words), step_size):
            end_index = min(
                start_index + self.max_words,
                len(words),
            )
            part_body = " ".join(words[start_index:end_index])
            parts.append(f"{heading}\n\n{part_body}")

            if end_index == len(words):
                break

        return parts

    @staticmethod
    def _extract_sections(
        content: str,
        fallback_title: str,
    ) -> list[tuple[str, str]]:
        """Extract level-two Markdown sections."""
        matches = list(SECTION_PATTERN.finditer(content))

        if not matches:
            return [(fallback_title, content.strip())]

        sections: list[tuple[str, str]] = []

        for index, match in enumerate(matches):
            body_start = match.end()
            body_end = (
                matches[index + 1].start()
                if index + 1 < len(matches)
                else len(content)
            )

            section_title = match.group("title").strip()
            section_body = content[body_start:body_end].strip()

            sections.append((section_title, section_body))

        return sections