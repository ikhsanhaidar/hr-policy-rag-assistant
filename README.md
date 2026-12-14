# HR Policy RAG Assistant

A local-first Retrieval-Augmented Generation (RAG) application for answering questions about synthetic Human Resources policies with grounded answers and traceable citations.

The project demonstrates an end-to-end Machine Learning Engineering workflow covering document ingestion, chunking, embeddings, vector search, grounded generation, API serving, user interface, automated testing, and evaluation.

> This repository uses synthetic HR policy documents created specifically for development and portfolio purposes. It does not contain confidential company data.

## Demo

![HR Policy RAG Assistant UI](docs/images/ui-demo.png)

Example question:

```text
Berapa hari hak cuti tahunan karyawan?
```

Example answer:

```text
Karyawan memperoleh 12 hari kerja cuti tahunan setelah
menyelesaikan masa kerja selama 12 bulan berturut-turut [S1].
```

Each answer lists its supporting documents with section, chunk ID, similarity score, the full chunk text (`excerpt`) and whether the answer cited the source (`cited`).

## Key Features

- Local LLM inference using Ollama and Qwen 2.5
- Local text embeddings using EmbeddingGemma
- Heading-aware Markdown document chunking
- Qdrant vector database with cosine similarity
- Deterministic and idempotent document indexing
- Semantic retrieval with a server-side score threshold
- Grounded answer generation with source citations and source excerpts
- Automatic rejection of unsupported questions
- FastAPI backend with OpenAPI documentation, streaming answers and a readiness probe
- Request IDs and JSON logs that never contain question or answer text
- Streamlit chat interface
- Unit and API testing with Pytest, linted and tested in GitHub Actions
- Retrieval and RAG evaluation benchmarks
- Docker Compose stack for the API, UI, indexer, Qdrant and optionally Ollama

## Architecture

The system contains two primary pipelines: an offline indexing pipeline and an online question-answering pipeline.

### Indexing Pipeline

```mermaid
flowchart TD
    A["Synthetic HR Policies"] --> B["Markdown Loader"]
    B --> C["Metadata Validation"]
    C --> D["Heading-Aware Chunker"]
    D --> E["Policy Chunks"]
    E --> F["EmbeddingGemma"]
    F --> G["768-Dimensional Vectors"]
    G --> H["Qdrant"]
```

The current sample dataset contains:

- 3 synthetic HR policy documents
- 39 retrievable policy chunks
- 768-dimensional embedding vectors

### Question-Answering Pipeline

```mermaid
flowchart TD
    A["User Question"] --> B["Streamlit UI"]
    B --> C["FastAPI /ask or /ask/stream"]
    C --> D["PolicyRetriever"]
    D --> E["Query Embedding"]
    E --> F["Qdrant Search"]
    F --> G{"Score ≥ 0.50?"}
    G -- "No" --> H["Abstain Without LLM"]
    G -- "Yes" --> I["Grounded Prompt"]
    I --> J["Qwen 2.5"]
    J --> K["Answer and Citations"]
    K --> B
```

If no retrieved chunk reaches the minimum similarity threshold (`RETRIEVAL_MIN_SCORE`), the system returns a deterministic rejection response without invoking Qwen. This reduces hallucination risk and unnecessary inference latency.

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Package manager | uv |
| LLM runtime | Ollama |
| Generation model | Qwen 2.5 |
| Embedding model | EmbeddingGemma |
| Vector database | Qdrant |
| Data validation | Pydantic |
| Backend API | FastAPI |
| ASGI server | Uvicorn |
| User interface | Streamlit |
| HTTP client | HTTPX |
| Testing | Pytest, pytest-cov |
| Code quality | Ruff |
| Containers | Docker, Docker Compose |
| CI | GitHub Actions |
| Version control | Git |

## Project Structure

```text
hr-policy-rag-assistant/
├── .github/
│   └── workflows/
│       └── ci.yml
├── .streamlit/
│   └── config.toml
├── app/
│   ├── api/
│   │   ├── dependencies.py
│   │   ├── main.py
│   │   ├── middleware.py
│   │   └── routes.py
│   ├── core/
│   │   ├── config.py
│   │   ├── errors.py
│   │   └── logging.py
│   ├── generation/
│   │   ├── ollama_client.py
│   │   └── rag_service.py
│   ├── ingestion/
│   │   ├── heading_chunker.py
│   │   ├── indexing_pipeline.py
│   │   └── markdown_loader.py
│   ├── retrieval/
│   │   ├── embedding_client.py
│   │   ├── policy_retriever.py
│   │   └── qdrant_store.py
│   └── schemas/
├── data/
│   ├── processed/
│   ├── raw/
│   └── sample/
├── docs/
│   └── images/
├── evaluation/
│   ├── results/
│   ├── rag_cases.json
│   └── retrieval_cases.json
├── scripts/
│   ├── ask_policy.py
│   ├── evaluate_rag.py
│   ├── evaluate_retrieval.py
│   ├── index_policies.py
│   └── search_policies.py
├── tests/
├── ui/
│   ├── api_client.py
│   └── streamlit_app.py
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── ROADMAP.md
├── uv.lock
└── README.md
```

## Sample Dataset

The repository includes three synthetic policies:

| Document ID | Policy |
|---|---|
| `HR-POL-001` | Leave and Employee Permission |
| `HR-POL-002` | Working Hours and Attendance |
| `HR-POL-003` | Employee Code of Conduct and Discipline |

Each Markdown document contains YAML metadata such as:

```yaml
document_id: HR-POL-001
title: Kebijakan Cuti dan Izin Karyawan
version: "1.0"
effective_date: "2026-01-01"
owner: Human Resources Department
classification: Synthetic Public Sample
```

## Quick Start with Docker Compose

Requirements: Docker with Compose v2 and Git.

```bash
git clone <repository-url>
cd hr-policy-rag-assistant
docker compose --profile ollama up
```

Replace `<repository-url>` after the repository has been published to GitHub.

With the `ollama` profile, Compose starts these services in order:

| Service | Role |
|---|---|
| `ollama` | Ollama server, models stored in the `ollama_models` volume |
| `ollama-pull` | Pulls `qwen2.5:latest` and `embeddinggemma:latest`, then exits |
| `qdrant` | Vector database, data stored in the `qdrant_storage` volume |
| `indexer` | Runs `python -m scripts.index_policies`, then exits |
| `api` | FastAPI on port `8000` |
| `ui` | Streamlit on port `8501` |

The first run downloads about 5.3 GB of models (Qwen 2.5 and EmbeddingGemma). Later runs reuse the `ollama_models` volume. Do not use `docker compose down -v` unless you want to delete the models and the index.

When the stack is up:

| Address | Purpose |
|---|---|
| http://localhost:8501 | Streamlit interface |
| http://localhost:8000 | API |
| http://localhost:8000/docs | Swagger UI |

Stop the stack and keep the volumes:

```bash
docker compose --profile ollama down
```

### Using Ollama on the host

Without the `ollama` profile no Ollama container starts. Point the containers at an Ollama server running on the host by setting `DOCKER_OLLAMA_BASE_URL`, for example in `.env`:

```env
DOCKER_OLLAMA_BASE_URL=http://host.docker.internal:11434
```

Then run:

```bash
docker compose up
```

The host Ollama must already have both models (`ollama pull qwen2.5` and `ollama pull embeddinggemma`) and must listen on an address reachable from containers. On Windows and macOS with Docker Desktop, `host.docker.internal` resolves by default. The `indexer` and `api` services also map it to the host gateway so it resolves on Linux.

### GPU

Generation in the measured runs below used the CPU. The Compose file does not request a GPU. To use an NVIDIA GPU you would add a `deploy.resources.reservations.devices` entry to the `ollama` service in your own override file. That override is not part of this repository and has not been tested here.

### Running scripts inside the stack

The scripts are in the image. For example:

```bash
docker compose --profile ollama run --rm --no-deps api \
  python -m scripts.search_policies "Apa yang harus dilakukan jika karyawan terlambat?"
```

## Local Development

`uv` is required. The project sets `package = false` in `pyproject.toml`, so it is not an installable package and `pip install -e .` is not supported.

Prerequisites: Python 3.11, [uv](https://docs.astral.sh/uv/), Docker (for Qdrant) and a reachable Ollama with `qwen2.5` and `embeddinggemma` pulled.

```bash
uv sync
```

Copy the example configuration if you need to change defaults:

```bash
cp .env.example .env
```

Start Qdrant:

```bash
docker compose up -d qdrant
```

Index the policy documents:

```bash
uv run python -m scripts.index_policies
```

Expected output:

```text
Documents loaded   : 3
Chunks created     : 39
Points upserted    : 39
Points in Qdrant   : 39
```

Indexing is idempotent. Running the command again updates the same point IDs instead of creating duplicates.

Start the API:

```bash
uv run python -m uvicorn app.api.main:app
```

Start the UI in another terminal:

```bash
uv run python -m streamlit run ui/streamlit_app.py
```

The API listens on `http://localhost:8000` and the UI on `http://localhost:8501`.

### Windows host and WSL2

If Ollama runs on Windows while the application runs inside WSL2, Ollama must listen on an address accessible from WSL. Set this in Windows and restart Ollama:

```cmd
setx OLLAMA_HOST "0.0.0.0:11434"
```

When the application detects WSL it takes the Windows host address from the default route and uses it for `OLLAMA_BASE_URL`. To set it yourself:

```bash
WINDOWS_HOST_IP=$(ip route show | awk '/default/ {print $3; exit}')
curl http://$WINDOWS_HOST_IP:11434/api/tags
```

```env
OLLAMA_BASE_URL=http://<WINDOWS_HOST_IP>:11434
```

## Configuration

Local `uv run` processes read settings from environment variables or `.env`. `.env.example` lists all of them.

| Variable | Default | Meaning |
|---|---|---|
| `APP_ENV` | `development` | Environment name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API URL (WSL: Windows host address) |
| `OLLAMA_MODEL` | `qwen2.5:latest` | Generation model |
| `OLLAMA_TIMEOUT_SECONDS` | `300` | Ollama request timeout |
| `OLLAMA_TEMPERATURE` | `0.1` | Sampling temperature |
| `OLLAMA_NUM_CTX` | `2048` | Context window |
| `EMBEDDING_MODEL` | `embeddinggemma:latest` | Embedding model |
| `EMBEDDING_DIMENSION` | `768` | Vector size |
| `EMBEDDING_BATCH_SIZE` | `16` | Chunks per embedding request |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant URL |
| `QDRANT_COLLECTION_NAME` | `hr_policies` | Collection name |
| `QDRANT_TIMEOUT_SECONDS` | `10` | Qdrant request timeout |
| `RETRIEVAL_TOP_K` | `3` | Default number of chunks retrieved |
| `RETRIEVAL_MIN_SCORE` | `0.50` | Minimum similarity; below it the system abstains |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |
| `API_BASE_URL` | `http://localhost:8000` | API address used by the Streamlit UI |
| `DOCKER_OLLAMA_BASE_URL` | `http://ollama:11434` | Compose only: Ollama address seen by containers |

Compose containers do not read `.env`: it is excluded from the image build and the services have no `env_file`, because a host `.env` points `OLLAMA_BASE_URL` at `localhost`, which does not work inside a container. Compose passes only these variables to the `indexer`, `api` and `ui` services:

| Variable | Value under Compose |
|---|---|
| `OLLAMA_BASE_URL` | `DOCKER_OLLAMA_BASE_URL`, default `http://ollama:11434` |
| `OLLAMA_MODEL` | from the shell or the project `.env`, default `qwen2.5:latest` |
| `EMBEDDING_MODEL` | from the shell or the project `.env`, default `embeddinggemma:latest` |
| `LOG_LEVEL` | from the shell or the project `.env`, default `INFO` |
| `QDRANT_URL` | fixed to `http://qdrant:6333` |
| `API_BASE_URL` | fixed to `http://api:8000` |

Compose reads `.env` in the project directory only to fill in these `${...}` values. Every other setting (for example `RETRIEVAL_MIN_SCORE`, `RETRIEVAL_TOP_K`, `QDRANT_TIMEOUT_SECONDS`, `OLLAMA_NUM_CTX`) keeps its default in containers. Setting it in `.env` has no effect there; add it to `x-app-env` in `docker-compose.yml` to change it.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness: the process is running |
| `GET` | `/ready` | Readiness: `200` when Ollama and Qdrant can serve, otherwise `503` |
| `GET` | `/documents` | List the indexed policy documents |
| `POST` | `/ask` | Ask a question, JSON response |
| `POST` | `/ask/stream` | Ask a question, server-sent events |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/openapi.json` | OpenAPI schema |

`/ready` returns `{"status": "ready" | "not_ready", "checks": {"ollama": {...}, "qdrant": {...}}}`, where each check has `ok` and `detail`. The Ollama probe has a 5 second timeout.

### Ask a question

```bash
curl --max-time 120 \
  -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Berapa hari hak cuti tahunan karyawan?",
    "top_k": 3
  }'
```

Request fields: `question` (1 to 500 characters) and optional `top_k` (1 to 10, default `RETRIEVAL_TOP_K`).

Example response (`excerpt` shortened here):

```json
{
  "question": "Berapa hari hak cuti tahunan karyawan?",
  "answer": "Karyawan memperoleh 12 hari kerja cuti tahunan setelah menyelesaikan masa kerja selama 12 bulan berturut-turut [S1].",
  "context_found": true,
  "sources": [
    {
      "rank": 1,
      "document_id": "HR-POL-001",
      "title": "Kebijakan Cuti dan Izin Karyawan",
      "section_title": "3. Cuti Tahunan",
      "chunk_id": "HR-POL-001-S03-P01",
      "score": 0.6673,
      "excerpt": "## 3. Cuti Tahunan\n\n1. Karyawan memperoleh 12 hari kerja ...",
      "cited": true
    }
  ]
}
```

`excerpt` is the full text of the retrieved chunk. `cited` is true when the answer contains the matching `[S<rank>]` marker.

Unsupported questions return:

```json
{
  "question": "Di mana lokasi parkir kendaraan karyawan?",
  "answer": "Maaf, informasi tersebut tidak ditemukan dalam dokumen kebijakan HR yang tersedia.",
  "context_found": false,
  "sources": []
}
```

### The similarity threshold is not a client option

Clients can no longer send `min_score`. A request that still includes it is accepted and the field is ignored. The threshold is server policy, set by `RETRIEVAL_MIN_SCORE` (default `0.50`), so a client cannot lower it to force an answer from weak context and bypass abstention.

### Streaming

`POST /ask/stream` takes the same body as `/ask` and returns `text/event-stream`. Events:

| Event | Data |
|---|---|
| `sources` | `{"sources": [...]}`, sent first |
| `token` | `{"text": "..."}`, one per generated fragment |
| `done` | The complete response, same shape as `/ask` |
| `error` | `{"detail": "...", "request_id": "..."}`, sent if a dependency fails mid-stream |

```bash
curl -N --max-time 180 \
  -X POST http://localhost:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Berapa hari hak cuti tahunan karyawan?"}'
```

A failure before the stream starts is a normal `503` response, not an `error` event.

## Behaviour on Failure

- Dependency failures (Ollama or Qdrant unreachable, timed out or erroring) return `503` with `{"detail": "...", "request_id": "..."}`. The `detail` text is Indonesian and does not expose internal error messages.
- Every response has an `X-Request-ID` header. The same ID appears in the 503 body and in the logs, so a user report can be matched to a log line.
- The API's logs are JSON, one object per line on stdout (uvicorn's own records included; the request middleware writes the single access line), and include the request ID. They never contain question or answer text. Set the level with `LOG_LEVEL`.
- The API never creates the index on a read. If the collection does not exist (for example a fresh Qdrant volume before indexing), `/ask`, `/ask/stream` and `/documents` return `503` with "Indeks kebijakan belum dibangun…", and `/ready` reports Qdrant as not ready. Run the indexer to build it.
- If Ollama fails halfway through a streamed answer, the client receives an `error` event after the tokens already sent. The Streamlit UI shows the partial text and the error message.
- If the model cites a source number that does not exist, the answer is returned unchanged, `cited` is false for sources without a valid marker, and one `invalid_citation` warning is logged.

## Command-Line Usage

These scripts need a reachable Ollama and Qdrant, as configured in `.env`.

Semantic search:

```bash
uv run python -m scripts.search_policies \
  "Apa yang harus dilakukan jika karyawan terlambat?"
```

Grounded question answering:

```bash
uv run python -m scripts.ask_policy \
  "Apakah karyawan boleh menerima uang tunai dari vendor?"
```

## Testing

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The suite has 117 tests and 93% coverage of `app/` and `ui/`. Unit tests never call a real Ollama or Qdrant: they use mocks, `httpx.MockTransport` or an in-memory Qdrant client. To measure coverage as CI does:

```bash
uv run pytest --cov=app --cov=ui --cov-report=term --cov-fail-under=80
```

The tests cover configuration, logging, Markdown loading, chunking, the Ollama and embedding clients, Qdrant storage, indexing, retrieval, grounded generation and citation checks, the FastAPI endpoints including streaming and error mapping, and the Streamlit client.

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request: `uv sync --locked`, ruff lint, ruff format check, tests with coverage of at least 80%, and a `docker build`.

## Evaluation

The evaluation scripts call Ollama and Qdrant, so they need both reachable (see Local Development). The figures below are from the most recent measured run, on 2026-12-15, with CPU inference against the Compose stack. The report files committed under `evaluation/results/` are the v0.1.0 baseline run, so they differ from the table below.

The scripts read `evaluation/*.json` relative to the working directory and need to reach the Compose `ollama` service, which publishes no host port. The figures were produced by running them inside the Compose network, with `qdrant` and `ollama` already running and the index built (`--no-deps` stops `run` from starting them):

```bash
docker compose --profile ollama run --rm --no-deps -v ./evaluation:/app/evaluation api python -m scripts.evaluate_retrieval
docker compose --profile ollama run --rm --no-deps -v ./evaluation:/app/evaluation api python -m scripts.evaluate_rag
```

With a local Ollama and Qdrant, `uv run python -m scripts.evaluate_retrieval` and `uv run python -m scripts.evaluate_rag` give the same measurements.

### Retrieval Evaluation

The retrieval benchmark contains 12 positive questions and 3 unsupported questions.

```bash
uv run python -m scripts.evaluate_retrieval
```

| Metric | Result |
|---|---:|
| Hit@3 | 100.00% |
| MRR | 1.0000 |
| Negative rejection rate | 100.00% |
| Average retrieval latency | 181.4 ms |

### RAG Evaluation

The RAG benchmark contains 4 positive questions and 2 unsupported questions.

```bash
uv run python -m scripts.evaluate_rag
```

| Metric | Result |
|---|---:|
| Case pass rate | 83.33% (5/6) |
| Context decision accuracy | 100.00% |
| Source accuracy | 100.00% |
| Keyword correctness | 100.00% |
| Citation compliance | 75.00% |
| Negative rejection rate | 100.00% |
| Average positive latency | 25.4 seconds |

The failing case is RAG-001. The answer was correct but did not include the `[S1]` marker. Asked through `/ask/stream`, the same question did cite `[S1]`, which points to sampling variance in the model rather than a fixed defect. It has not been fixed.

> These results were obtained from a small synthetic benchmark. They demonstrate baseline system behavior and must not be interpreted as production-level accuracy.

## Design Decisions

### Why Heading-Aware Chunking?

HR policies are naturally organized into sections. Preserving section boundaries improves retrieval relevance and produces traceable citations.

### Why Qdrant?

Qdrant provides local vector storage, cosine similarity search, metadata payloads, and a straightforward path toward hybrid retrieval.

### Why a Similarity Threshold?

Without threshold filtering, a vector database always returns the nearest chunks, even when none are truly relevant. A threshold of `0.50` was selected from the initial evaluation:

- lowest observed positive top score: `0.5949`;
- highest observed unsupported top score: `0.4320`.

The threshold is enforced on the server only, so clients cannot change it.

### Why Skip the LLM Without Context?

When no relevant context is found, the system returns a deterministic response instead of asking the LLM. This:

- reduces hallucination risk;
- avoids unnecessary inference;
- reduces negative-query latency;
- makes system behavior more predictable.

## Current Limitations

- The dataset contains only three synthetic HR policies.
- Evaluation datasets are intentionally small.
- Generation runs on CPU and takes roughly 25 seconds per answer in the measured run.
- Retrieval uses dense vector search without BM25 or reranking.
- Document ingestion supports Markdown only.
- Re-indexing does not remove stale chunks from deleted documents.
- Authentication and role-based access control are not implemented.
- The Compose stack has no GPU configuration.
- The application has not been validated using confidential or production HR documents.

## Future Improvements

See [ROADMAP.md](ROADMAP.md). Planned work includes larger and adversarial evaluation datasets, hybrid retrieval, reranking, document upload with incremental indexing, stale chunk cleanup, authentication, prompt-injection defenses, and a GPU override.

## Responsible Use

This project is intended for learning and portfolio demonstration.

Before using a similar system with real HR documents:

- obtain proper organizational authorization;
- remove or protect personally identifiable information;
- enforce document-level access control;
- encrypt sensitive data;
- maintain audit logs;
- perform legal and security reviews;
- validate answers with qualified HR personnel.

## Author

**Mohamad Ikhsan Haidar**

Machine Learning Engineer portfolio project focused on local LLM inference, Retrieval-Augmented Generation, evaluation, and ML system serving.

## Project Status

```text
Version : 0.2.0
Status  : Production hardening complete
```
