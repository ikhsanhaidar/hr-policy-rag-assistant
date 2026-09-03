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

Each answer exposes its supporting document, section, chunk ID, and similarity score.

## Key Features

- Local LLM inference using Ollama and Qwen 2.5
- Local text embeddings using EmbeddingGemma
- Heading-aware Markdown document chunking
- Qdrant vector database with cosine similarity
- Deterministic and idempotent document indexing
- Semantic retrieval with configurable score filtering
- Grounded answer generation with source citations
- Automatic rejection of unsupported questions
- FastAPI backend with OpenAPI documentation
- Streamlit chat interface
- Unit and API testing with Pytest
- Retrieval and RAG evaluation benchmarks
- Docker Compose configuration for Qdrant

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
    B --> C["FastAPI /ask"]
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

If no retrieved chunk reaches the minimum similarity threshold, the system returns a deterministic rejection response without invoking Qwen. This reduces hallucination risk and unnecessary inference latency.

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| LLM runtime | Ollama |
| Generation model | Qwen 2.5 |
| Embedding model | EmbeddingGemma |
| Vector database | Qdrant |
| Data validation | Pydantic |
| Backend API | FastAPI |
| ASGI server | Uvicorn |
| User interface | Streamlit |
| HTTP client | HTTPX |
| Testing | Pytest |
| Code quality | Ruff |
| Infrastructure | Docker Compose |
| Version control | Git |

## Project Structure

```text
hr-policy-rag-assistant/
├── app/
│   ├── api/
│   │   ├── dependencies.py
│   │   ├── main.py
│   │   └── routes.py
│   ├── core/
│   │   └── config.py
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
│   └── streamlit_app.py
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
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

## Prerequisites

Install the following tools before running the project:

- Python 3.11
- Conda or another Python environment manager
- Docker Desktop
- Ollama
- Git

The project was developed using Windows with WSL2, while Ollama runs on the Windows host.

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd hr-policy-rag-assistant
```

Replace `<repository-url>` after the repository has been published to GitHub.

### 2. Create the Python Environment

Using Conda:

```bash
conda create --name hr-rag python=3.11 -y
conda activate hr-rag
```

Install application and development dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

### 3. Install Ollama Models

```bash
ollama pull qwen2.5
ollama pull embeddinggemma
```

Verify the models:

```bash
ollama list
```

Expected models:

```text
qwen2.5:latest
embeddinggemma:latest
```

### 4. Configure Environment Variables

Copy the example configuration:

```bash
cp .env.example .env
```

Main configuration:

```env
APP_ENV=development

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:latest
OLLAMA_TIMEOUT_SECONDS=300
OLLAMA_TEMPERATURE=0.1
OLLAMA_NUM_CTX=2048

EMBEDDING_MODEL=embeddinggemma:latest
EMBEDDING_DIMENSION=768
EMBEDDING_BATCH_SIZE=16

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION_NAME=hr_policies

API_BASE_URL=http://localhost:8000
```

### Windows Host and WSL2

If Ollama runs on Windows while the application runs inside WSL2, Ollama must listen on an address accessible from WSL.

Set this environment variable in Windows:

```cmd
setx OLLAMA_HOST "0.0.0.0:11434"
```

Restart Ollama after changing the variable.

Retrieve the Windows host address from WSL:

```bash
WINDOWS_HOST_IP=$(ip route show | awk '/default/ {print $3; exit}')
echo "$WINDOWS_HOST_IP"
```

Then update the application configuration:

```env
OLLAMA_BASE_URL=http://<WINDOWS_HOST_IP>:11434
```

Verify the connection:

```bash
curl http://<WINDOWS_HOST_IP>:11434/api/tags
```

## Running the Application

Four components are involved:

| Service | Default port |
|---|---:|
| Ollama | `11434` |
| Qdrant REST | `6333` |
| FastAPI | `8000` |
| Streamlit | `8501` |

### 1. Start Ollama

If Ollama is not already running:

```bash
ollama serve
```

When Ollama runs as a Windows background application, starting another server is unnecessary.

### 2. Start Qdrant

```bash
docker compose up -d qdrant
```

Verify:

```bash
docker compose ps
curl http://localhost:6333/collections
```

### 3. Index the Policy Documents

```bash
python -m scripts.index_policies
```

Expected output:

```text
Documents loaded   : 3
Chunks created     : 39
Points upserted    : 39
Points in Qdrant   : 39
```

Indexing is idempotent. Running the command again updates the same point IDs instead of creating duplicates.

### 4. Start FastAPI

```bash
python -m uvicorn app.api.main:app \
  --host 0.0.0.0 \
  --port 8000
```

Available endpoints:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | API liveness status |
| `POST` | `/ask` | Ask a grounded HR policy question |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/openapi.json` | OpenAPI schema |

Open the API documentation:

```text
http://localhost:8000/docs
```

### 5. Start Streamlit

Open another terminal:

```bash
python -m streamlit run ui/streamlit_app.py \
  --server.address 0.0.0.0 \
  --server.port 8501
```

Open:

```text
http://localhost:8501
```

## API Usage

Example request:

```bash
curl --max-time 120 \
  -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Berapa hari hak cuti tahunan karyawan?",
    "top_k": 3,
    "min_score": 0.5
  }'
```

Example response:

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
      "score": 0.6678
    }
  ]
}
```

Unsupported questions return:

```json
{
  "question": "Di mana lokasi parkir kendaraan karyawan?",
  "answer": "Maaf, informasi tersebut tidak ditemukan dalam dokumen kebijakan HR yang tersedia.",
  "context_found": false,
  "sources": []
}
```

## Command-Line Usage

### Semantic Search

```bash
python -m scripts.search_policies \
  "Apa yang harus dilakukan jika karyawan terlambat?"
```

### Grounded Question Answering

```bash
python -m scripts.ask_policy \
  "Apakah karyawan boleh menerima uang tunai dari vendor?"
```

## Testing

Run all automated tests:

```bash
python -m pytest -q
```

Run code-quality checks:

```bash
ruff check app tests scripts ui
```

Format the code:

```bash
ruff format app tests scripts ui
```

Validate installed dependencies:

```bash
python -m pip check
```

The automated tests cover:

- configuration;
- Markdown document loading;
- heading-aware chunking;
- Ollama embedding client;
- Qdrant vector storage;
- indexing pipeline;
- semantic retrieval;
- grounded generation;
- FastAPI endpoints.

External services are replaced with mocks during unit tests.

## Evaluation

### Retrieval Evaluation

The retrieval benchmark contains:

- 12 positive questions
- 3 unsupported questions

Run:

```bash
python -m scripts.evaluate_retrieval
```

Baseline results:

| Metric | Result |
|---|---:|
| Hit@3 | 100% |
| MRR | 1.0000 |
| Negative rejection rate | 100% |
| Average retrieval latency | 172.2 ms |

### RAG Evaluation

The RAG benchmark contains:

- 4 positive questions
- 2 unsupported questions

Run:

```bash
python -m scripts.evaluate_rag
```

Baseline results:

| Metric | Result |
|---|---:|
| Case pass rate | 100% |
| Context decision accuracy | 100% |
| Source accuracy | 100% |
| Keyword correctness | 100% |
| Citation compliance | 100% |
| Negative rejection rate | 100% |
| Average positive latency | 25.2 seconds |
| Average negative latency | 69.9 ms |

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

### Why Skip the LLM Without Context?

When no relevant context is found, the system returns a deterministic response instead of asking the LLM. This:

- reduces hallucination risk;
- avoids unnecessary inference;
- reduces negative-query latency;
- makes system behavior more predictable.

## Current Limitations

- The dataset contains only three synthetic HR policies.
- Evaluation datasets are intentionally small.
- Generation runs on CPU and takes approximately 25 seconds.
- Retrieval uses dense vector search without BM25 or reranking.
- Document ingestion currently supports Markdown only.
- Re-indexing does not yet remove stale chunks from deleted documents.
- Authentication and role-based access control are not implemented.
- The application has not been validated using confidential or production HR documents.

## Future Improvements

Planned improvements for a future expert version include:

- larger and adversarial evaluation datasets;
- hybrid dense and keyword retrieval;
- cross-encoder reranking;
- streaming generation;
- document upload and incremental indexing;
- stale chunk cleanup;
- structured logging and observability;
- authentication and role-based access control;
- prompt-injection defenses;
- CI/CD and full application containerization.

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
Version : 0.1.0
Status  : MVP Complete
```