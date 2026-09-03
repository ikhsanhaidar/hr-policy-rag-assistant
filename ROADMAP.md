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

## v0.2.0 — Retrieval Quality

Planned:

- Expand evaluation datasets
- Add adversarial and paraphrased questions
- Compare multiple chunking strategies
- Add hybrid dense and keyword retrieval
- Add candidate reranking
- Evaluate retrieval methods using Hit@k, Recall@k, and MRR
- Add citation validation

## v0.3.0 — Performance and Observability

Planned:

- Stream generated responses
- Measure time to first token
- Add query and response caching
- Add structured application logging
- Record retrieval and generation latency
- Add request IDs and tracing
- Add service readiness checks
- Compare smaller and quantized generation models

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
- Full application containerization
- CI/CD workflow
- Production deployment documentation

## Current Limitations

The current MVP uses a small synthetic dataset and local CPU inference.
Evaluation results should be interpreted as baseline development results,
not as production-level accuracy.