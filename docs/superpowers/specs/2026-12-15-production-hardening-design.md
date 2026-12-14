# Production Hardening — Design

Date: 2026-12-15
Branch: `feat/production-hardening`
Target version: `0.2.0`

## Intent

The HR Policy RAG Assistant is a Machine Learning Engineer portfolio project.
"Industry level" here means a technical reviewer can clone the repository, run
one command, and get a working system, and that the code survives the failures
a real deployment meets (dependency down, index missing, bad input) with clear,
honest behaviour.

The core pipeline (loader, chunker, embeddings, Qdrant, grounded generation,
abstention) is sound and stays. This work fixes defects found in review, then
adds production robustness.

## Goals

1. A fresh clone installs and passes tests with a single locked toolchain.
2. `docker compose --profile ollama up` brings up Ollama (with models),
   Qdrant, the index, the API and the UI with no manual steps.
3. Dependency failures surface as explicit HTTP 503 responses, never raw 500s.
4. Clients cannot bypass the abstention guard.
5. Answers stream to the UI token by token.
6. Every request is traceable through structured logs with a request ID.
7. CI enforces lint, format, tests and the Docker build on every push and PR.

## Non-goals

- Retrieval quality work: hybrid search, reranking, larger evaluation sets
  (stays in the roadmap as the next release).
- Authentication, RBAC, audit logging.
- Kubernetes, Helm, OpenTelemetry, metrics backends.
- PDF/DOCX ingestion, uploads, stale-chunk cleanup.

## Anti-goals

- Anything that makes `docker compose up` slower or more fragile to start for
  a reviewer than it is to read about.
- Logging question text or answers: HR questions can be personal. Logs carry
  sizes, scores, timings and IDs only.
- Fake or hard-coded figures in the UI.

## Constraints

- Python 3.11+ (`typing.Self` is already used).
- Developer works on Windows with WSL2 and may keep Ollama on the Windows host;
  that path must keep working.
- Unit tests stay offline: external services are mocked or in-memory (the
  existing Qdrant `:memory:` pattern).
- Existing `/ask` response stays backward compatible except for the removed
  `min_score` request field (deliberate, see below).

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| A. Harden on top of `requirements.txt`, Ollama stays on host | Smallest diff, but reviewer must install Ollama and pull models; versions not locked | Rejected |
| **B. Fully reproducible: `pyproject.toml` + `uv.lock`, Ollama in Compose as an optional profile with automatic model pull** | One-command start, locked versions; first run downloads ~2–5 GB of models; pip users move to `pip install -e ".[dev]"` | **Chosen by the owner** |
| C. Kubernetes/Helm + OpenTelemetry | Signals "enterprise" but adds machinery a three-service local app does not need | Rejected |

## Part 1 — Defect fixes

### 1.1 Packaging

- Replace `requirements.txt` and `requirements-dev.txt` with `pyproject.toml`
  (`requires-python = ">=3.11"`, version `0.2.0`) and a committed `uv.lock`.
- Runtime dependencies: everything currently in `requirements.txt` plus
  `fastapi` and `uvicorn` (both missing today; a clean install fails
  `tests/test_api.py`).
- Dev dependency group: pytest, pytest-cov, ruff, httpx2 (Starlette's
  TestClient prefers it).
- Ruff and pytest configuration move into `pyproject.toml`. Apply
  `ruff format` once (8 files currently fail the check).

### 1.2 Dependency failures become 503

- New `app/core/errors.py` with one base class,
  `DependencyUnavailableError(RuntimeError)`.
- `OllamaClientError` and `EmbeddingClientError` subclass it.
- `QdrantVectorStore` wraps qdrant-client transport/response exceptions in a
  new `VectorStoreError(DependencyUnavailableError)`.
- New `IndexNotReadyError(VectorStoreError)`, raised when the collection is
  missing at query time. An existing but empty collection is not checked per
  query (that would add a count round trip to every request): it yields no
  results, the service abstains, and `/ready` reports it. *(Designer's call.)*
- One FastAPI exception handler maps `DependencyUnavailableError` to HTTP 503
  with body `{"detail": "<safe message>", "request_id": "<id>"}`. The safe
  message names the component ("Model service unavailable", "Policy index not
  built") and never echoes internal URLs or stack traces.

### 1.3 No silent empty collection

- `QdrantVectorStore.search()` no longer calls `ensure_collection()`. If the
  collection does not exist it raises `IndexNotReadyError`.
- `ensure_collection()` stays on the write path (`upsert`) only.

### 1.4 Abstention guard is server policy

- Remove `min_score` from `AskRequest`. New setting
  `RETRIEVAL_MIN_SCORE` (default `0.50`) and `RETRIEVAL_TOP_K` (default `3`)
  in `Settings`; `DEFAULT_*` constants in `policy_retriever.py` are replaced by
  the settings.
- `top_k` stays in the request, bounded 1–10.
- The CLI `scripts/search_policies.py` keeps its `--min-score` flag (it is a
  developer tool talking to the retriever directly, not the public API).
- Pydantic ignores unknown fields by default, so old clients that still send
  `min_score` keep working; it simply has no effect. Document this.

### 1.5 Separate Qdrant timeout

- New setting `QDRANT_TIMEOUT_SECONDS` (default `10`); stop reusing the
  300-second Ollama timeout for Qdrant.

### 1.6 Citation check

- After the answer is complete, parse `[S<n>]` markers.
- `SourceReference` gains `cited: bool` (additive field).
- Markers whose number exceeds the number of sources are logged as a warning
  (`invalid_citation`) and left in the text; the answer is not rewritten.
- Applies identically to `/ask` and the streaming endpoint.

### 1.7 UI honesty

- Remove the hard-coded "100%" metrics from the sidebar.
- Replace them with live component status from `/ready`.
- Remove the hard-coded "port 8000" from the error message; show the
  configured `API_BASE_URL` instead.

## Part 2 — Production robustness

### 2.1 Health and readiness

- `GET /health`: liveness, unchanged.
- `GET /ready`: checks, with short timeouts,
  - Ollama reachable and both configured models present (`/api/tags`);
  - Qdrant reachable, collection exists, point count > 0.
  Returns 200 when all pass, 503 otherwise, body:
  `{"status": "ready"|"not_ready", "checks": {"ollama": {...}, "qdrant": {...}}}`
  with a per-check `ok: bool` and a short `detail`.

### 2.2 Streaming

- `POST /ask/stream`, same request body as `/ask`, response
  `text/event-stream` (Server-Sent Events, formatted by hand; no new
  dependency).
- Event order:
  1. `sources` — the retrieved sources (sent right after retrieval);
  2. `token` — `{"text": "..."}`, repeated;
  3. `done` — the full `RAGResponse` including `cited` flags.
  On abstention: `sources` (empty) then `done` with the fixed no-context
  answer, no LLM call. On a failure after the stream has started: an `error`
  event with the safe message and request ID, then the stream closes. A
  failure before the first byte (retrieval) returns a normal 503.
- `OllamaClient.generate_stream()` uses Ollama's `stream: true` NDJSON.
- `RAGService` gets one internal path that both `answer()` and
  `answer_stream()` share, so prompt building, abstention and citation checks
  are not duplicated.
- `/ask` stays (curl, evaluation scripts, backward compatibility).
- The Streamlit UI switches to `/ask/stream` and renders tokens as they arrive.

### 2.3 Structured logging and request IDs

- `app/core/logging.py`: stdlib `logging` with a JSON formatter; level from
  `LOG_LEVEL` (default `INFO`). No new dependency.
- Middleware: read `X-Request-ID` or generate a UUID4, store it in a
  `contextvars.ContextVar`, attach it to every log record, echo it in the
  response header.
- One access log line per request: method, path, status, duration_ms.
- One RAG log line per answer: `retrieval_ms`, `generation_ms`, `top_score`,
  `context_found`, `source_count`, `question_chars`. Never question or answer
  text.

### 2.4 Containers

- One `Dockerfile`, multi-stage: `uv sync --locked --no-dev` in a builder
  stage, `python:3.11-slim` runtime, non-root user, no build tools in the
  final image. The same image serves API, UI and indexer with different
  commands.
- Container healthchecks use `python -c` with `urllib` (slim has no curl).
- `docker-compose.yml` services:

  | Service | Profile | Role | Starts after |
  |---|---|---|---|
  | `qdrant` | default | vector DB, healthcheck on `/readyz` | — |
  | `ollama` | `ollama` | model server, named volume for models | — |
  | `ollama-pull` | `ollama` | one-shot: pulls `OLLAMA_MODEL` and `EMBEDDING_MODEL`, exits | `ollama` healthy |
  | `indexer` | default | one-shot: `python -m scripts.index_policies` | `qdrant` healthy, `ollama-pull` completed (`required: false`) |
  | `api` | default | FastAPI on 8000 | `indexer` completed |
  | `ui` | default | Streamlit on 8501 | `api` healthy |

- Ollama location inside Compose comes from `DOCKER_OLLAMA_BASE_URL`
  (default `http://ollama:11434`). It is a separate variable from
  `OLLAMA_BASE_URL` on purpose: the developer's `.env` holds a host URL that
  is wrong inside a container. Host-Ollama users run
  `DOCKER_OLLAMA_BASE_URL=http://host.docker.internal:11434 docker compose up`
  without the profile.
- Containers set `QDRANT_URL=http://qdrant:6333` and
  `API_BASE_URL=http://api:8000` explicitly.
- The indexer runs on every `up`. Indexing is idempotent and the sample set is
  39 chunks, so this costs seconds and guarantees the index matches the
  documents in the image. *(Designer's call.)*
- Ollama runs on CPU by default. GPU use is documented as an optional Compose
  override, not wired in, because it depends on the host's drivers.
  *(Designer's call.)*
- `ollama-pull` uses the `ollama/ollama` image with `OLLAMA_HOST` pointed at
  the `ollama` service, so no extra image is needed.

### 2.5 CI

- `.github/workflows/ci.yml` on push and pull request:
  `uv sync --locked`, `ruff check`, `ruff format --check`,
  `pytest --cov=app --cov-fail-under=80`, `docker build`.
- No integration job against real Ollama in CI (model download is too heavy);
  integration is verified manually and documented.

### 2.6 Documentation

- README: Compose quick start first, local development second, new
  endpoints, logging, readiness, the `min_score` change.
- ROADMAP: mark this work as `v0.2.0 — Production hardening`; retrieval
  quality moves to `v0.3.0`.
- `.env.example`: new settings.

## Part 3 — Interface redesign (added 2026-12-15 at the owner's request)

### Shortcomings found in the current UI

| # | Shortcoming | Effect on the person asking |
|---|---|---|
| 1 | Sidebar shows hard-coded "100%" metrics and the internal pipeline (EmbeddingGemma, Qdrant) | Employees see developer trivia and figures that are not live |
| 2 | Sources show chunk ID and raw similarity score, but not the policy text | The answer cannot be checked against the policy it cites |
| 3 | Sources sit in a collapsed expander; `[S1]` in the answer has no visible link to a named document | Citations look decorative |
| 4 | "Not found" answers look identical to real answers | People cannot tell an abstention from an answer, and get no next step |
| 5 | Chat input stays enabled while generating; a second question interrupts the first and leaves an unanswered message (visible in `docs/images/ui-demo.png`) | Lost questions |
| 6 | 25-second spinner with no streaming | The app looks frozen |
| 7 | Emoji as logo/page icon, default Streamlit red, "Deploy" toolbar visible | Reads as an unbranded prototype |
| 8 | Empty state is one grey hint line | First-time users do not know the scope (three policies) |
| 9 | Errors say "Status HTTP: 500" or name a hard-coded port | No cause, no next step, no reference for support |
| 10 | No statement of which documents and versions the assistant covers | HR answers without a version are not trustworthy |

### Direction

- Stays on Streamlit (existing stack; a separate frontend is out of scope).
- Audience: employees asking about their own policies, in Indonesian. The
  screen's one job is "get a trustworthy answer and see where it comes from".
- Style: restrained Swiss/minimal, navy as the single accent, light and dark
  themes both defined and following the OS setting. Streamlit's bundled
  Source Sans is kept: the app is local-first, so no Google Fonts CDN.
- Palette (all text pairs checked, WCAG AA):

  | Token | Light | Dark |
  |---|---|---|
  | background | `#F7F8FA` | `#0F172A` |
  | secondary background | `#EEF1F5` | `#192134` |
  | text | `#1B2430` (14.7:1) | `#E6EAF0` (14.8:1) |
  | primary | `#1E3A5F` (white on it 11.5:1) | `#8FB3E0` (7.4:1 on secondary) |
  | muted text | `#5B6675` (5.5:1) | `#94A3B8` (6.3:1) |

### Behaviour

- Header: "Asisten Kebijakan HR", one caption line stating that answers come
  from internal policy documents with sources, and that official decisions
  should be confirmed with HR. No emoji.
- Empty state: one sentence of scope plus three example-question buttons, one
  per policy; clicking sends that question.
- Chat input uses `submit_mode="disable"` while an answer is being produced.
- Streaming: a status line ("Mencari di dokumen kebijakan…") until the
  `sources` event arrives, then tokens render as they arrive.
- Sources under every answer, not collapsed by default as a group: each cited
  source is a row "[S1] Document title — Section", expandable to show the
  policy excerpt, with document ID and score as a small caption. Retrieved but
  uncited sources go into one collapsed "Sumber lain yang ditemukan" group.
- Abstention renders as an info state with a next step (rephrase with a
  topic, or contact HR), visibly different from an answer.
- Errors show the API's safe message plus "Kode referensi: <request_id>".
- Sidebar: "Dokumen kebijakan" (title, ID, version, effective date from a new
  `GET /documents`), "Status layanan" from `/ready` in words, not colour alone,
  and a "Percakapan baru" button. Pipeline description and metrics removed
  (they live in the README).
- Avatars use Material icons, not the default emoji faces.
- Streamlit toolbar set to minimal; usage statistics collection off.

### API additions this requires

- `SourceReference.excerpt: str` (the chunk text) — additive.
- `GET /documents` → list of `{document_id, title, version, effective_date}`
  read from the index; 503 when the index is missing.

## Implementation standards

- Comment hygiene per the antislop-code rules: no comments restating code.
- UI changes per antislop-ui rules: no emoji as an icon, no fake figures,
  accessible status messaging.
- Test-first for behaviour changes. Every item in Part 1 gets a regression
  test that fails before the fix.
- Commits are small and scoped, matching the existing history style
  (`feat:`, `fix:`, `test:`, `chore:`, `docs:`, `infra:`).

## Verification

- `uv run pytest` green, coverage ≥ 80%, ruff clean, format clean.
- `docker compose --profile ollama up` from a clean volume reaches a UI that
  answers "Berapa hari hak cuti tahunan karyawan?" with a streamed, cited
  answer, and `/ready` returns 200.
- Stopping Qdrant makes `/ask` return 503 with a request ID; `/ready` reports
  which check failed.
- `uv run python -m scripts.evaluate_rag` still passes all cases.

## Left to the builder

- Exact JSON field names inside readiness `checks` details and log records
  beyond those listed.
- Internal structure of the shared answer path in `RAGService`.
- Test file organisation for new modules.
- Whether the Dockerfile uses uv's official image or installs uv via pip in
  the builder stage.
