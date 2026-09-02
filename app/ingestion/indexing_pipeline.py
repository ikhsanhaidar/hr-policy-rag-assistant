"""End-to-end indexing pipeline for HR policy documents."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from app.ingestion.heading_chunker import HeadingChunker
from app.ingestion.markdown_loader import MarkdownDocumentLoader
from app.retrieval.embedding_client import EmbeddingClient
from app.retrieval.qdrant_store import QdrantVectorStore
from app.schemas.document import PolicyChunk


@dataclass(frozen=True)
class IndexingResult:
    """Summary produced after an indexing pipeline run."""

    documents_loaded: int
    chunks_created: int
    points_upserted: int
    points_in_collection: int


class PolicyIndexingPipeline:
    """Load, chunk, embed, and index HR policy documents."""

    def __init__(
        self,
        loader: MarkdownDocumentLoader | None = None,
        chunker: HeadingChunker | None = None,
        embedding_client: EmbeddingClient | None = None,
        vector_store: QdrantVectorStore | None = None,
    ) -> None:
        self.loader = loader or MarkdownDocumentLoader()
        self.chunker = chunker or HeadingChunker()
        self.embedding_client = embedding_client or EmbeddingClient()
        self.vector_store = vector_store or QdrantVectorStore()

        self._owns_embedding_client = embedding_client is None
        self._owns_vector_store = vector_store is None

    def close(self) -> None:
        """Close clients created internally by the pipeline."""

        if self._owns_embedding_client:
            self.embedding_client.close()

        if self._owns_vector_store:
            self.vector_store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def run(self, source_directory: str | Path) -> IndexingResult:
        """Run the complete policy indexing pipeline."""

        documents = self.loader.load_directory(source_directory)
        chunks = self.chunker.split_documents(documents)

        if not chunks:
            raise ValueError("No policy chunks were produced for indexing.")

        embedding_texts = self._build_embedding_texts(chunks)
        vectors = self.embedding_client.embed_texts(embedding_texts)
        points_upserted = self.vector_store.upsert(chunks, vectors)

        return IndexingResult(
            documents_loaded=len(documents),
            chunks_created=len(chunks),
            points_upserted=points_upserted,
            points_in_collection=self.vector_store.count(),
        )

    @staticmethod
    def _build_embedding_texts(
        chunks: Sequence[PolicyChunk],
    ) -> list[str]:
        """Enrich chunk content with document and section context."""

        return [
            (
                f"Dokumen: {chunk.metadata.title}\n"
                f"Bagian: {chunk.metadata.section_title}\n\n"
                f"{chunk.content}"
            )
            for chunk in chunks
        ]
