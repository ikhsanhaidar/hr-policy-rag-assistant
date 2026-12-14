"""Grounded question-answering service for HR policies."""

import logging
import re
import time
from collections.abc import Iterator, Sequence
from typing import Self

from app.core.config import Settings, get_settings
from app.core.errors import DependencyUnavailableError
from app.generation.ollama_client import OllamaClient, OllamaClientError
from app.retrieval.policy_retriever import PolicyRetriever
from app.retrieval.qdrant_store import IndexNotReadyError
from app.schemas.api import ComponentCheck, DocumentSummary, ReadinessResponse
from app.schemas.rag import RAGResponse, SourceReference, StreamEvent
from app.schemas.retrieval import SearchResult

logger = logging.getLogger(__name__)

CITATION_PATTERN = re.compile(r"\[S(\d+)\]")

NO_CONTEXT_ANSWER = (
    "Maaf, informasi tersebut tidak ditemukan dalam dokumen kebijakan HR yang tersedia."
)


def with_default_tag(model: str) -> str:
    """Return the model name with Ollama's implicit ':latest' tag made explicit."""
    return model if ":" in model else f"{model}:latest"


def _elapsed_ms(started: float) -> float:
    """Return milliseconds since a perf_counter reading, to one decimal."""

    return round((time.perf_counter() - started) * 1000, 1)


class RAGService:
    """Generate grounded answers from retrieved policy chunks."""

    def __init__(
        self,
        retriever: PolicyRetriever | None = None,
        llm_client: OllamaClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or PolicyRetriever(settings=self.settings)
        self.llm_client = llm_client or OllamaClient(settings=self.settings)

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

    def check_readiness(self) -> ReadinessResponse:
        """Report whether Ollama and the policy index can serve questions."""

        checks = {
            "ollama": self._check_ollama(),
            "qdrant": self._check_qdrant(),
        }
        ready = all(check.ok for check in checks.values())

        return ReadinessResponse(
            status="ready" if ready else "not_ready",
            checks=checks,
        )

    def list_documents(self) -> list[DocumentSummary]:
        """Return the policy documents currently indexed."""

        return [
            DocumentSummary(
                document_id=metadata.document_id,
                title=metadata.title,
                version=metadata.version,
                effective_date=metadata.effective_date,
            )
            for metadata in self.retriever.vector_store.list_documents()
        ]

    def _check_ollama(self) -> ComponentCheck:
        try:
            available = self.llm_client.list_models()
        except DependencyUnavailableError:
            return ComponentCheck(ok=False, detail="Tidak dapat dihubungi")

        installed = {with_default_tag(name) for name in available}
        required = [self.settings.ollama_model, self.settings.embedding_model]
        missing = [
            model for model in required if with_default_tag(model) not in installed
        ]

        if missing:
            return ComponentCheck(
                ok=False,
                detail=f"Model belum tersedia: {', '.join(missing)}",
            )

        return ComponentCheck(ok=True, detail="Siap")

    def _check_qdrant(self) -> ComponentCheck:
        try:
            count = self.retriever.vector_store.count()
        except IndexNotReadyError:
            return ComponentCheck(ok=False, detail="Koleksi belum dibuat")
        except DependencyUnavailableError:
            return ComponentCheck(ok=False, detail="Tidak dapat dihubungi")

        if count == 0:
            return ComponentCheck(ok=False, detail="Koleksi kosong")

        return ComponentCheck(ok=True, detail="Siap")

    def answer(
        self,
        question: str,
        top_k: int | None = None,
    ) -> RAGResponse:
        """Answer one question using retrieved policy context."""

        done: StreamEvent | None = None

        for event in self.answer_stream(question, top_k=top_k):
            if event.name == "done":
                done = event

        if done is None:
            raise RuntimeError("Answer stream ended without a done event.")

        return RAGResponse.model_validate(done.data)

    def answer_stream(
        self,
        question: str,
        top_k: int | None = None,
    ) -> Iterator[StreamEvent]:
        """Yield sources, answer tokens, then the final response."""

        normalized_question = question.strip()

        if not normalized_question:
            raise ValueError("Question must not be empty.")

        retrieval_started = time.perf_counter()
        results = self.retriever.retrieve(
            query=normalized_question,
            top_k=top_k,
        )
        retrieval_ms = _elapsed_ms(retrieval_started)

        sources = self._build_sources(results)

        yield StreamEvent(
            name="sources",
            data={"sources": [source.model_dump(mode="json") for source in sources]},
        )

        generation_ms = 0.0
        invalid_markers: list[int] = []

        if not results:
            answer = NO_CONTEXT_ANSWER
        else:
            prompt = self._build_prompt(
                question=normalized_question,
                results=results,
            )
            fragments: list[str] = []
            generation_started = time.perf_counter()

            for fragment in self.llm_client.generate_stream(prompt):
                fragments.append(fragment)
                yield StreamEvent(name="token", data={"text": fragment})

            generation_ms = _elapsed_ms(generation_started)
            answer = "".join(fragments).strip()

            if not answer:
                raise OllamaClientError("Ollama returned an empty answer.")

            invalid_markers = self._mark_cited_sources(answer, sources)

        response = RAGResponse(
            question=normalized_question,
            answer=answer,
            context_found=bool(results),
            sources=sources,
        )

        self._log_answer(
            response=response,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            top_score=results[0].score if results else None,
            invalid_markers=invalid_markers,
        )

        yield StreamEvent(name="done", data=response.model_dump(mode="json"))

    @staticmethod
    def _mark_cited_sources(
        answer: str,
        sources: Sequence[SourceReference],
    ) -> list[int]:
        """Flag cited sources in place and return out-of-range marker numbers."""

        invalid: list[int] = []

        for match in CITATION_PATTERN.finditer(answer):
            number = int(match.group(1))

            if 1 <= number <= len(sources):
                sources[number - 1].cited = True
            elif number not in invalid:
                invalid.append(number)

        return invalid

    @staticmethod
    def _log_answer(
        response: RAGResponse,
        retrieval_ms: float,
        generation_ms: float,
        top_score: float | None,
        invalid_markers: list[int],
    ) -> None:
        """Emit the per-answer metrics log without question or answer text."""

        logger.info(
            "rag_answer",
            extra={
                "fields": {
                    "retrieval_ms": retrieval_ms,
                    "generation_ms": generation_ms,
                    "top_score": top_score,
                    "context_found": response.context_found,
                    "source_count": len(response.sources),
                    "cited_count": sum(source.cited for source in response.sources),
                    "question_chars": len(response.question),
                }
            },
        )

        if invalid_markers:
            logger.warning(
                "invalid_citation",
                extra={"fields": {"invalid_markers": invalid_markers}},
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
                f"[S{rank}]\n"
                f"Dokumen: {metadata.title}\n"
                f"Document ID: {metadata.document_id}\n"
                f"Bagian: {metadata.section_title}\n"
                f"Isi:\n{result.chunk.content}"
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
                excerpt=result.chunk.content.strip(),
            )
            for rank, result in enumerate(results, start=1)
        ]
