# Project Roadmap

## v0.1.0 — Initial MVP

Status: Complete

- Synthetic HR policy dataset
- Markdown document loader
- Heading-aware chunking
- Local embeddings with EmbeddingGemma
- Qdrant vector storage
- Semantic retrieval with score threshold
- Grounded generation with Qwen 2.5
- Source citations and abstention behavior
- FastAPI backend
- Streamlit chat interface
- Automated tests
- Retrieval evaluation
- RAG answer evaluation
- Project documentation

## v0.2.0 — Production hardening

Status: Complete

- Packaging with uv and a locked `uv.lock`
- One Docker image for the API, the UI and the indexer
- Docker Compose stack with an optional `ollama` profile
- GitHub Actions workflow: lint, format check, tests with coverage, image build
- Shared error hierarchy: dependency failures return 503 with an Indonesian message
- Request IDs on every response and JSON logs without question or answer text
- `/ready` readiness probe and `/documents` listing
- Streaming answers through `/ask/stream` (server-sent events)
- Citation validation: sources carry `cited`, invalid markers are logged
- Source excerpts returned with every answer
- Retrieval threshold is server policy (`RETRIEVAL_MIN_SCORE`), not a client option
- No automatic index creation on read
- Redesigned Streamlit interface with a tested HTTP client module

## v0.3.0 — Retrieval Quality

Planned:

- Expand evaluation datasets
- Add adversarial and paraphrased questions
- Compare multiple chunking strategies
- Add hybrid dense and keyword retrieval
- Add candidate reranking
- Evaluate retrieval methods using Hit@k, Recall@k, and MRR

## v0.4.0 — Performance

Planned:

- Measure time to first token
- Add query and response caching
- Record retrieval and generation latency
- Compare smaller and quantized generation models
- Wire a GPU override for the Compose stack

## v1.0.0 — Production-Like System

Planned:

- PDF and DOCX ingestion
- Document upload interface
- Incremental indexing
- Stale chunk cleanup
- Document version management
- Authentication
- Role-based access control
- Document-level permissions
- Prompt-injection protection
- Audit logging
- Production deployment documentation

## Current Limitations

The current release uses a small synthetic dataset and local CPU inference.
Evaluation results should be interpreted as baseline development results,
not as production-level accuracy.
