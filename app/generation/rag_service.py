"""Grounded question-answering service for HR policies."""

from collections.abc import Sequence
from typing import Self

from app.generation.ollama_client import OllamaClient
from app.retrieval.policy_retriever import (
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    PolicyRetriever,
)
from app.schemas.rag import RAGResponse, SourceReference
from app.schemas.retrieval import SearchResult

NO_CONTEXT_ANSWER = (
    "Maaf, informasi tersebut tidak ditemukan dalam dokumen kebijakan HR yang tersedia."
)


class RAGService:
    """Generate grounded answers from retrieved policy chunks."""

    def __init__(
        self,
        retriever: PolicyRetriever | None = None,
        llm_client: OllamaClient | None = None,
    ) -> None:
        self.retriever = retriever or PolicyRetriever()
        self.llm_client = llm_client or OllamaClient()

        self._owns_retriever = retriever is None
        self._owns_llm_client = llm_client is None

    def close(self) -> None:
        """Close clients created internally by this service."""

        if self._owns_retriever:
            self.retriever.close()

        if self._owns_llm_client:
            self.llm_client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def answer(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float | None = DEFAULT_MIN_SCORE,
    ) -> RAGResponse:
        """Answer one question using retrieved policy context."""

        normalized_question = question.strip()

        if not normalized_question:
            raise ValueError("Question must not be empty.")

        results = self.retriever.retrieve(
            query=normalized_question,
            top_k=top_k,
            min_score=min_score,
        )

        if not results:
            return RAGResponse(
                question=normalized_question,
                answer=NO_CONTEXT_ANSWER,
                context_found=False,
                sources=[],
            )

        prompt = self._build_prompt(
            question=normalized_question,
            results=results,
        )
        generated_answer = self.llm_client.generate(prompt).strip()

        return RAGResponse(
            question=normalized_question,
            answer=generated_answer,
            context_found=True,
            sources=self._build_sources(results),
        )

    @staticmethod
    def _build_prompt(
        question: str,
        results: Sequence[SearchResult],
    ) -> str:
        """Build a strict grounded-generation prompt."""

        context_blocks: list[str] = []

        for rank, result in enumerate(results, start=1):
            metadata = result.chunk.metadata

            context_blocks.append(
                (
                    f"[S{rank}]\n"
                    f"Dokumen: {metadata.title}\n"
                    f"Document ID: {metadata.document_id}\n"
                    f"Bagian: {metadata.section_title}\n"
                    f"Isi:\n{result.chunk.content}"
                )
            )

        context = "\n\n".join(context_blocks)

        return (
            "Anda adalah asisten kebijakan HR perusahaan.\n\n"
            "ATURAN WAJIB:\n"
            "1. Jawab hanya berdasarkan konteks yang diberikan.\n"
            "2. Jangan menambahkan aturan, angka, atau asumsi baru.\n"
            "3. Jangan membuat klaim yang lebih luas daripada isi konteks.\n"
            "4. Fokus hanya pada informasi yang menjawab pertanyaan.\n"
            "5. Gunakan Bahasa Indonesia yang jelas dan ringkas.\n"
            "6. Cantumkan sumber menggunakan format [S1], [S2], dan seterusnya.\n"
            "7. Jika konteks tidak cukup, nyatakan bahwa informasinya "
            "tidak cukup.\n\n"
            f"PERTANYAAN:\n{question}\n\n"
            f"KONTEKS:\n{context}\n\n"
            "JAWABAN:"
        )

    @staticmethod
    def _build_sources(
        results: Sequence[SearchResult],
    ) -> list[SourceReference]:
        """Convert retrieval results into response source references."""

        return [
            SourceReference(
                rank=rank,
                document_id=result.chunk.metadata.document_id,
                title=result.chunk.metadata.title,
                section_title=result.chunk.metadata.section_title,
                chunk_id=result.chunk.metadata.chunk_id,
                score=result.score,
            )
            for rank, result in enumerate(results, start=1)
        ]
