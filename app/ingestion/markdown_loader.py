"""Loader for Markdown policy documents."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from app.schemas.document import DocumentMetadata, PolicyDocument


class DocumentLoadError(ValueError):
    """Raised when a policy document cannot be loaded."""


class MarkdownDocumentLoader:
    """Load policy documents containing YAML front matter."""

    def load(self, path: str | Path) -> PolicyDocument:
        """Load and validate one Markdown policy document."""
        source_path = Path(path)

        if source_path.suffix.lower() != ".md":
            raise DocumentLoadError(
                f"Unsupported document format: {source_path.suffix}"
            )

        try:
            raw_text = source_path.read_text(encoding="utf-8")
        except OSError as error:
            raise DocumentLoadError(
                f"Unable to read document: {source_path}"
            ) from error

        metadata_payload, content = self._parse_front_matter(
            raw_text,
            source_path,
        )

        try:
            metadata = DocumentMetadata.model_validate(metadata_payload)
        except ValidationError as error:
            raise DocumentLoadError(
                f"Invalid metadata in document: {source_path}"
            ) from error

        if not content:
            raise DocumentLoadError(
                f"Document content is empty: {source_path}"
            )

        return PolicyDocument(
            content=content,
            metadata=metadata,
            source=source_path,
        )

    def load_directory(
        self,
        directory: str | Path,
    ) -> list[PolicyDocument]:
        """Load all policy Markdown files from a directory."""
        directory_path = Path(directory)

        if not directory_path.is_dir():
            raise DocumentLoadError(
                f"Document directory does not exist: {directory_path}"
            )

        document_paths = sorted(
            directory_path.glob("kebijakan_*.md")
        )

        if not document_paths:
            raise DocumentLoadError(
                f"No policy documents found in: {directory_path}"
            )

        return [
            self.load(document_path)
            for document_path in document_paths
        ]

    @staticmethod
    def _parse_front_matter(
        raw_text: str,
        source_path: Path,
    ) -> tuple[dict[str, Any], str]:
        """Separate YAML front matter from Markdown content."""
        parts = raw_text.split("---", maxsplit=2)

        if len(parts) != 3 or parts[0].strip():
            raise DocumentLoadError(
                f"Missing YAML front matter: {source_path}"
            )

        try:
            metadata_payload = yaml.safe_load(parts[1])
        except yaml.YAMLError as error:
            raise DocumentLoadError(
                f"Invalid YAML front matter: {source_path}"
            ) from error

        if not isinstance(metadata_payload, dict):
            raise DocumentLoadError(
                f"Metadata must be a mapping: {source_path}"
            )

        content = parts[2].strip()

        return metadata_payload, content