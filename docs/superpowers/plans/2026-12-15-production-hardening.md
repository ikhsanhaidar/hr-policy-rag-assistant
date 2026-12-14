# Production Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the HR Policy RAG Assistant install, run and fail like a production service, and give it an interface employees can trust.

**Architecture:** Keep the existing layers (ingestion → retrieval → generation → FastAPI → Streamlit). Add a shared error hierarchy mapped to 503, request-scoped JSON logging, readiness and document listing, one streaming answer path that `/ask` and `/ask/stream` share, and a redesigned Streamlit client backed by a small tested HTTP module. Package with uv; ship one Docker image and a Compose stack with Ollama as an optional profile.

**Tech Stack:** Python 3.11, uv, FastAPI, Uvicorn, Pydantic Settings, httpx, qdrant-client, Streamlit 1.63, pytest, ruff, Docker Compose, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-15-production-hardening-design.md`

## Global Constraints

- `requires-python = ">=3.11"`; project version `0.2.0`.
- No new runtime dependency beyond `fastapi` and `uvicorn` (SSE and JSON logging are hand-written).
- Unit tests never touch real Ollama or Qdrant: mocks, `httpx.MockTransport`, or `QdrantClient(location=":memory:")`.
- Logs never contain question or answer text.
- User-facing text in the API error bodies and the UI is Indonesian.
- No emoji anywhere in the UI. No hard-coded metrics.
- Comments follow antislop-code: no comment restates the code; docstrings stay one line, matching the existing style.
- Every command below runs through `uv run` from the repository root.
- Commit messages follow existing history (`feat:`, `fix:`, `test:`, `chore:`, `docs:`, `infra:`) and end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Ollama dies halfway through a streamed answer → the client receives an `error` event with a request ID, and the UI shows the partial text plus the error, not a hung spinner. (Task 7, Task 9)
2. The index was never built (fresh Qdrant volume) → `/ask`, `/ask/stream` and `/documents` return 503 "Indeks kebijakan belum dibangun…", and `/ready` names Qdrant. Nothing creates an empty collection on a read. (Task 4, Task 6)
3. An old client still sends `min_score: -1` → the request succeeds and the server threshold still applies. (Task 2)
4. The model cites `[S7]` with three sources → the answer is returned unchanged, `cited` is false on all three if no valid marker exists, and one `invalid_citation` warning is logged. (Task 5)
5. A user submits a second question while the first is streaming → impossible, the input is disabled. (Task 9)

---

### Task 1: Packaging with uv

**Files:**
- Create: `pyproject.toml`, `uv.lock`, `.python-version`
- Delete: `requirements.txt`, `requirements-dev.txt`
- Modify: every Python file `ruff format` touches (8 files today)

**Interfaces:**
- Produces: `uv sync --locked` installs runtime + dev group; `uv run pytest` and `uv run ruff check .` work from the root.

- [ ] **Step 1: Confirm the defect.** In a clean env from `requirements-dev.txt`, `pytest tests/test_api.py` fails with `ModuleNotFoundError: No module named 'fastapi'`.
- [ ] **Step 2: Write `pyproject.toml`.** `[project]` name `hr-policy-rag-assistant`, version `0.2.0`, `requires-python = ">=3.11"`, dependencies = current `requirements.txt` pins plus `fastapi>=0.115,<1.0` and `uvicorn>=0.30,<1.0`. `[dependency-groups] dev` = pytest, pytest-cov, ruff, httpx2 with the current pins. `[tool.uv] package = false`. `[tool.ruff]` `target-version = "py311"`, `line-length = 88`, `extend-exclude = [".venv"]`; `[tool.ruff.lint] select = ["E", "F", "I", "B", "UP"]`. `[tool.pytest.ini_options] testpaths = ["tests"]`, `addopts = "-q"`. `.python-version` holds `3.11`.
- [ ] **Step 3: Lock and sync.** Run `uv lock` then `uv sync --locked`. Expected: `uv.lock` created, no errors.
- [ ] **Step 4: Format and lint.** Run `uv run ruff format .` then `uv run ruff check . --fix`; fix any new findings from the wider rule set by hand.
- [ ] **Step 5: Verify.** `uv run pytest` → 36 passed. `uv run ruff format --check .` → no changes.
- [ ] **Step 6: Delete `requirements*.txt` and commit** (`chore: move packaging to pyproject and uv lockfile`).

### Task 2: Server-side retrieval settings

**Files:**
- Modify: `app/core/config.py`, `app/retrieval/policy_retriever.py`, `app/retrieval/qdrant_store.py`, `app/schemas/api.py`, `app/generation/rag_service.py`, `app/api/routes.py`, `scripts/search_policies.py`
- Test: `tests/test_config.py`, `tests/test_policy_retriever.py`, `tests/test_api.py`, `tests/test_rag_service.py`

**Interfaces:**
- Produces:
  - `Settings.retrieval_top_k: int = Field(default=3, ge=1, le=10)`
  - `Settings.retrieval_min_score: float = Field(default=0.50, ge=-1.0, le=1.0)`
  - `Settings.qdrant_timeout_seconds: float = Field(default=10, gt=0)`
  - `Settings.log_level: str = "INFO"`
  - `PolicyRetriever.__init__(self, embedding_client=None, vector_store=None, settings: Settings | None = None)`
  - `PolicyRetriever.retrieve(self, query: str, top_k: int | None = None, min_score: float | None = None) -> list[SearchResult]` — `None` means "use settings". Passing `-1.0` disables filtering in practice (cosine floor).
  - `RAGService.answer(self, question: str, top_k: int | None = None) -> RAGResponse` (no `min_score`).
  - `AskRequest`: `question` unchanged; `top_k: int | None = Field(default=None, ge=1, le=10)`; no `min_score`.
  - `DEFAULT_TOP_K` and `DEFAULT_MIN_SCORE` constants are deleted.

- [ ] **Step 1: Write failing tests.**
  - `test_retrieval_settings_defaults`: `Settings(ollama_base_url="http://x")` has `retrieval_top_k == 3`, `retrieval_min_score == 0.50`, `qdrant_timeout_seconds == 10`.
  - `test_retrieve_uses_settings_threshold`: retriever built with `Settings(ollama_base_url="http://x", retrieval_min_score=0.65)` and results scored 0.70 and 0.60 → only 0.70 returned; `vector_store.search` called with `limit=3`.
  - Rewrite `test_retrieve_can_disable_score_filter` to pass `min_score=-1.0`.
  - `test_ask_endpoint_ignores_client_min_score`: POST `{"question": "Berapa hak cuti?", "min_score": -1}` → 200 and `rag_service.answer.assert_called_once_with(question="Berapa hak cuti?", top_k=None)`.
  - Update `test_ask_endpoint_returns_grounded_answer` to expect `answer(question=..., top_k=None)`; remove the `min_score: 1.1` case from the parametrized validation test.
  - Update `test_rag_service` to expect `retrieve(query=..., top_k=None)`.
  - `test_qdrant_store_uses_qdrant_timeout`: patch `app.retrieval.qdrant_store.QdrantClient`, build `QdrantVectorStore(settings=Settings(ollama_base_url="http://x", qdrant_timeout_seconds=7))`, assert called with `timeout=7`.
- [ ] **Step 2: Run** `uv run pytest tests/test_config.py tests/test_policy_retriever.py tests/test_api.py tests/test_rag_service.py tests/test_qdrant_store.py` → new/updated tests FAIL.
- [ ] **Step 3: Implement** the interfaces above. `RAGService.answer` passes `top_k` through unchanged; the retriever resolves `None`. `search_policies.py` defaults `--top-k` and `--min-score` to `None` with help text saying "default from settings".
- [ ] **Step 4: Run** the same tests → PASS; full `uv run pytest` → PASS.
- [ ] **Step 5: Commit** (`fix: make retrieval threshold server policy and separate Qdrant timeout`).

### Task 3: Request IDs and JSON logging

**Files:**
- Create: `app/core/logging.py`, `app/api/middleware.py`
- Modify: `app/api/main.py`
- Test: `tests/test_logging.py`, `tests/test_api.py`

**Interfaces:**
- Produces:
  - `app.core.logging.request_id_var: ContextVar[str | None]` (default `None`)
  - `app.core.logging.JsonFormatter(logging.Formatter)` — one JSON object per line with `timestamp` (ISO 8601 UTC), `level`, `logger`, `message`, `request_id`, plus every key passed via `extra={"fields": {...}}` merged at top level.
  - `app.core.logging.configure_logging(level: str) -> None` — idempotent; replaces root handlers with one stdout handler using `JsonFormatter`.
  - `app.api.middleware.RequestContextMiddleware` — pure ASGI middleware (not `BaseHTTPMiddleware`, so it works with streaming responses). Reads `X-Request-ID` (accept only `[A-Za-z0-9-]{1,64}`, otherwise generate `uuid4().hex`), sets `request_id_var`, adds `X-Request-ID` to the response headers, and after the response body completes logs `http_request` with fields `method`, `path`, `status`, `duration_ms`.
  - `create_app()` calls `configure_logging(get_settings().log_level)` inside lifespan and adds the middleware.

- [ ] **Step 1: Write failing tests.**
  - `test_json_formatter_includes_request_id_and_fields`: set `request_id_var` to `"abc"`, format a record with `extra={"fields": {"retrieval_ms": 12}}`; `json.loads` of the output has `request_id == "abc"`, `retrieval_ms == 12`, `level == "INFO"`.
  - `test_response_echoes_request_id`: GET `/health` with header `X-Request-ID: test-123` → response header equals `test-123`.
  - `test_response_generates_request_id`: GET `/health` without header → response header matches `^[0-9a-f]{32}$`.
  - `test_invalid_request_id_is_replaced`: header `X-Request-ID: bad id!` → response header matches `^[0-9a-f]{32}$`.
- [ ] **Step 2: Run** `uv run pytest tests/test_logging.py tests/test_api.py` → FAIL.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** (`feat: add request IDs and structured JSON logging`).

### Task 4: Dependency errors become 503; no empty collection on read

**Files:**
- Create: `app/core/errors.py`
- Modify: `app/generation/ollama_client.py`, `app/retrieval/embedding_client.py`, `app/retrieval/qdrant_store.py`, `app/api/main.py`
- Test: `tests/test_qdrant_store.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `request_id_var` (Task 3).
- Produces:
  - `app.core.errors.DependencyUnavailableError(RuntimeError)` with class attribute `public_message: str`.
  - `OllamaClientError(DependencyUnavailableError)`, `public_message = "Layanan model bahasa sedang tidak tersedia."`
  - `EmbeddingClientError(DependencyUnavailableError)`, `public_message = "Layanan pencarian kebijakan sedang tidak tersedia."`
  - `app.retrieval.qdrant_store.VectorStoreError(DependencyUnavailableError)`, same `public_message` as embedding.
  - `app.retrieval.qdrant_store.IndexNotReadyError(VectorStoreError)`, `public_message = "Indeks kebijakan belum dibangun. Jalankan proses indexing terlebih dahulu."`
  - `QdrantVectorStore.search()` and `count()` raise `IndexNotReadyError` when the collection does not exist; neither calls `ensure_collection()`. `upsert()` still does.
  - Every qdrant-client call in `QdrantVectorStore` wraps `qdrant_client.http.exceptions.UnexpectedResponse` and `ResponseHandlingException` into `VectorStoreError`.
  - Exception handler: `DependencyUnavailableError` → `JSONResponse(status_code=503, content={"detail": error.public_message, "request_id": request_id_var.get()})`, and logs `dependency_unavailable` at ERROR with `error_type` and `str(error)` (the internal message goes to the log only).

- [ ] **Step 1: Write failing tests.**
  - `test_search_raises_when_collection_missing`: fresh in-memory store, `search([0.1, 0.2, 0.3])` raises `IndexNotReadyError`; afterwards `client.collection_exists("test_hr_policies") is False`.
  - `test_count_raises_when_collection_missing`: same for `count()`.
  - `test_transport_error_becomes_vector_store_error`: a `Mock(spec=QdrantClient)` whose `collection_exists` raises `ResponseHandlingException(Exception("down"))` → `search` raises `VectorStoreError`.
  - `test_ask_returns_503_when_dependency_unavailable`: `rag_service.answer.side_effect = OllamaClientError("connect refused http://10.0.0.1")` → 503, body `detail == "Layanan model bahasa sedang tidak tersedia."`, `request_id` equals the response `X-Request-ID` header, and `"10.0.0.1"` not in `response.text`.
  - `test_ask_returns_503_when_index_missing`: side effect `IndexNotReadyError("missing")` → 503 with the index message.
  - Update any existing Qdrant test that relied on search auto-creating the collection to call `ensure_collection()` first.
- [ ] **Step 2: Run** `uv run pytest tests/test_qdrant_store.py tests/test_api.py` → FAIL.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** → PASS; full suite → PASS.
- [ ] **Step 5: Commit** (`fix: return 503 for unavailable dependencies and stop creating empty collections on read`).

### Task 5: One answer path with citation check, excerpts and RAG metrics log

**Files:**
- Modify: `app/generation/ollama_client.py`, `app/generation/rag_service.py`, `app/schemas/rag.py`
- Test: `tests/test_ollama_client.py` (create), `tests/test_rag_service.py`

**Interfaces:**
- Produces:
  - `OllamaClient.__init__(self, settings: Settings | None = None, http_client: httpx.Client | None = None)` — same ownership rule as `EmbeddingClient`.
  - `OllamaClient.generate_stream(self, prompt: str, system_prompt: str | None = None) -> Iterator[str]` — POST `/api/generate` with `"stream": True` via `self._client.stream(...)`; yields each non-empty `response` field; stops on `"done": true`; raises `OllamaClientError` on HTTP error, invalid JSON line, or a line containing `"error"`. `generate()` is deleted (no remaining caller after this task).
  - `SourceReference` gains `excerpt: str = Field(min_length=1)` and `cited: bool = False`.
  - `app.schemas.rag.StreamEvent` — `BaseModel` with `name: Literal["sources", "token", "done"]` and `data: dict[str, Any]`.
  - `RAGService.answer_stream(self, question: str, top_k: int | None = None) -> Iterator[StreamEvent]` — yields `sources` (`{"sources": [...]}` with `cited=False`), then zero or more `token` (`{"text": str}`), then `done` (`RAGResponse.model_dump(mode="json")` with `cited` flags set). Abstention yields `sources` (empty list) then `done` with `NO_CONTEXT_ANSWER`, without calling the LLM. Retrieval runs on the first `next()`.
  - `RAGService.answer(self, question: str, top_k: int | None = None) -> RAGResponse` — drains `answer_stream` and validates the `done` payload.
  - Citation rule: markers matching `\[S(\d+)\]`; a number `n` with `1 <= n <= len(sources)` marks `sources[n-1].cited = True`; any other number is invalid. The answer text is never modified.
  - At `done`, one INFO log `rag_answer` with fields `retrieval_ms`, `generation_ms`, `top_score` (or `null`), `context_found`, `source_count`, `cited_count`, `question_chars`; if invalid markers exist, one WARNING `invalid_citation` with `invalid_markers` (list of ints).

- [ ] **Step 1: Write failing tests.**
  - `test_generate_stream_yields_tokens`: `httpx.MockTransport` returning NDJSON lines `{"response":"Karyawan ","done":false}`, `{"response":"12 hari [S1].","done":false}`, `{"response":"","done":true}` → `list(...) == ["Karyawan ", "12 hari [S1]."]`; request JSON has `stream is True`.
  - `test_generate_stream_raises_on_http_error`: transport returns 500 → `OllamaClientError`.
  - `test_generate_stream_raises_on_error_line`: line `{"error":"model not found"}` → `OllamaClientError`.
  - `test_answer_stream_event_order`: mocked retriever returns one result, `llm_client.generate_stream.return_value = iter(["Karyawan memperoleh ", "12 hari [S1]."])` → event names `["sources", "token", "token", "done"]`; `done.data["sources"][0]["cited"] is True`; `done.data["sources"][0]["excerpt"]` contains `"12 hari kerja cuti tahunan"`.
  - `test_answer_marks_only_cited_sources`: two results, answer `"... [S2]."` → `cited` is `[False, True]`.
  - `test_invalid_citation_is_logged_and_text_kept` (use `caplog`): one result, answer `"... [S3]."` → `response.answer` ends with `"[S3]."`, `cited == [False]`, a WARNING record with message `invalid_citation` exists.
  - `test_abstention_does_not_call_llm`: retriever returns `[]` → events `["sources", "done"]`, `llm_client.generate_stream.assert_not_called()`.
  - `test_logs_never_contain_question_text` (use `caplog`): question `"Rahasia pribadi saya?"` → no record's formatted output contains `"Rahasia"`.
  - Update the existing `test_answer_generates_response_from_retrieved_context` to mock `generate_stream` and read the prompt from `generate_stream.call_args.args[0]`.
- [ ] **Step 2: Run** `uv run pytest tests/test_ollama_client.py tests/test_rag_service.py` → FAIL.
- [ ] **Step 3: Implement** the interfaces above. Prompt building stays as it is.
- [ ] **Step 4: Run** → PASS; full suite → PASS.
- [ ] **Step 5: Commit** (`feat: stream generation, flag cited sources and log RAG metrics`).

### Task 6: Readiness and document listing

**Files:**
- Modify: `app/retrieval/qdrant_store.py`, `app/generation/rag_service.py`, `app/schemas/api.py`, `app/api/routes.py`
- Test: `tests/test_qdrant_store.py`, `tests/test_rag_service.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `IndexNotReadyError`, `DependencyUnavailableError` (Task 4); `OllamaClient.list_models()` (exists).
- Produces:
  - `QdrantVectorStore.list_documents(self) -> list[DocumentMetadata]` — scrolls all points with payload, de-duplicates on `metadata.document_id`, sorted by `document_id`; raises `IndexNotReadyError` if the collection is missing.
  - `app.schemas.api.ComponentCheck(ok: bool, detail: str)`
  - `app.schemas.api.ReadinessResponse(status: Literal["ready", "not_ready"], checks: dict[str, ComponentCheck])` with keys `"ollama"` and `"qdrant"`.
  - `app.schemas.api.DocumentSummary(document_id: str, title: str, version: str, effective_date: date)`
  - `RAGService.__init__(self, retriever=None, llm_client=None, settings: Settings | None = None)` stores `self.settings = settings or get_settings()`; tests pass explicit settings.
  - `RAGService.check_readiness(self) -> ReadinessResponse` — Ollama ok when both `settings.ollama_model` and `settings.embedding_model` are in `list_models()`; detail lists missing models. Qdrant ok when `count() > 0`; details: `"Koleksi belum dibuat"` (IndexNotReadyError), `"Koleksi kosong"` (count 0), `"Tidak dapat dihubungi"` (other `DependencyUnavailableError`). Never raises.
  - `RAGService.list_documents(self) -> list[DocumentSummary]`.
  - `GET /ready` → 200 with body when `status == "ready"`, else 503 with the same body shape.
  - `GET /documents` → `list[DocumentSummary]`; 503 through the Task 4 handler when the index is missing.

- [ ] **Step 1: Write failing tests.**
  - `test_list_documents_deduplicates`: upsert two chunks of `HR-POL-TEST` and one of `HR-POL-ZZZ` → two entries, first `document_id == "HR-POL-TEST"`.
  - `test_list_documents_raises_when_collection_missing` → `IndexNotReadyError`.
  - `test_readiness_reports_missing_model`: `list_models` returns `["qwen2.5:latest"]` → `status == "not_ready"`, `checks["ollama"].ok is False`, `"embeddinggemma:latest"` in its detail.
  - `test_readiness_reports_empty_collection`: `count` returns 0 → `checks["qdrant"].detail == "Koleksi kosong"`.
  - `test_readiness_survives_ollama_down`: `list_models.side_effect = OllamaClientError("x")` → returns, `checks["ollama"].ok is False`.
  - `test_ready_endpoint_returns_503_when_not_ready` and `test_ready_endpoint_returns_200_when_ready` (mock `check_readiness`).
  - `test_documents_endpoint_lists_documents` and `test_documents_endpoint_returns_503_when_index_missing`.
- [ ] **Step 2: Run** the three test files → FAIL.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** (`feat: add readiness and indexed document endpoints`).

### Task 7: `POST /ask/stream` (Server-Sent Events)

**Files:**
- Modify: `app/api/routes.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `RAGService.answer_stream` and `StreamEvent` (Task 5); error classes (Task 4); `request_id_var` (Task 3).
- Produces: `POST /ask/stream`, body `AskRequest`, response `text/event-stream` with header `Cache-Control: no-cache`. Each event is `event: <name>\ndata: <compact JSON>\n\n`. The route calls `next()` on the generator before building the `StreamingResponse`, so a retrieval failure becomes a normal 503. A `DependencyUnavailableError` raised later is caught inside the streaming generator, logged, and emitted as `event: error` with `{"detail": public_message, "request_id": ...}`, then the stream ends.

- [ ] **Step 1: Write failing tests.**
  - `test_ask_stream_emits_events_in_order`: mock `answer_stream` returning sources/token/done events → `response.headers["content-type"]` starts with `text/event-stream`; the parsed event names are `["sources", "token", "done"]`.
  - `test_ask_stream_returns_503_before_first_event`: `answer_stream.side_effect = IndexNotReadyError("x")` → status 503 JSON.
  - `test_ask_stream_emits_error_event_mid_stream`: the generator yields `sources` and then raises `OllamaClientError("x")` → status 200, last event `error` whose data has `detail == "Layanan model bahasa sedang tidak tersedia."` and a non-empty `request_id`.
  - Add a small `parse_sse(text: str) -> list[tuple[str, dict]]` helper in the test file.
- [ ] **Step 2: Run** `uv run pytest tests/test_api.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** (`feat: add streaming answer endpoint`).

### Task 8: UI HTTP client module

**Files:**
- Create: `ui/__init__.py`, `ui/api_client.py`
- Test: `tests/test_ui_api_client.py`

**Interfaces:**
- Produces:
  - `ui.api_client.ApiError(Exception)` with attributes `message: str` and `request_id: str | None`.
  - `ui.api_client.SseEvent` — frozen dataclass `name: str`, `data: dict[str, Any]`.
  - `ui.api_client.parse_sse(lines: Iterable[str]) -> Iterator[SseEvent]` — handles `event:`/`data:` lines and blank-line separators.
  - `ui.api_client.PolicyApiClient(base_url: str, http_client: httpx.Client | None = None)`:
    - `stream_answer(self, question: str) -> Iterator[SseEvent]` — POST `/ask/stream` (read timeout 300 s); an `error` event raises `ApiError(detail, request_id)`.
    - `get_readiness(self) -> dict[str, Any]` — returns the body for both 200 and 503.
    - `list_documents(self) -> list[dict[str, Any]]`.
  - Error mapping for every method: a response ≥ 400 with JSON `detail` → `ApiError(detail, request_id)`; other ≥ 400 → `ApiError("Permintaan gagal (HTTP <code>).", header X-Request-ID)`; `httpx.TransportError` → `ApiError(f"Layanan API tidak dapat dihubungi di {base_url}.", None)`.

- [ ] **Step 1: Write failing tests** (all with `httpx.MockTransport`):
  - `test_parse_sse_reads_multiple_events`.
  - `test_stream_answer_yields_events`.
  - `test_stream_answer_raises_on_error_event`: `ApiError.request_id == "r1"`.
  - `test_stream_answer_raises_on_503_with_detail`.
  - `test_unreachable_api_message_names_base_url`: transport raises `httpx.ConnectError` → message contains `"http://api:8000"`.
  - `test_get_readiness_returns_body_on_503`.
- [ ] **Step 2: Run** `uv run pytest tests/test_ui_api_client.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** (`feat: add tested HTTP client for the Streamlit UI`).

### Task 9: Interface redesign

**Files:**
- Create: `.streamlit/config.toml`
- Rewrite: `ui/streamlit_app.py`
- Test: `tests/test_streamlit_app.py`

**Interfaces:**
- Consumes: `PolicyApiClient`, `ApiError`, `SseEvent` (Task 8). The app imports `from ui.api_client import ...` and is started with `python -m streamlit run ui/streamlit_app.py` from the repository root (cwd on `sys.path`).
- Produces: the screen described in spec Part 3.

Exact values:
- `.streamlit/config.toml`: `[theme] base` unset; `[theme.light]` and `[theme.dark]` use the palette table in spec Part 3 (`backgroundColor`, `secondaryBackgroundColor`, `textColor`, `primaryColor`); `baseRadius = "0.5rem"`; `[client] toolbarMode = "minimal"`; `[browser] gatherUsageStats = false`; `[server] headless = true`.
- `st.set_page_config(page_title="Asisten Kebijakan HR", page_icon=":material/menu_book:", layout="centered")`.
- Title `"Asisten Kebijakan HR"`. Caption: `"Jawaban disusun dari dokumen kebijakan internal dan selalu menyertakan sumbernya. Untuk keputusan resmi, konfirmasi ke tim HR."`
- Empty state text: `"Tanyakan tentang cuti, jam kerja, atau kode etik. Contoh:"` and buttons: `"Berapa hari hak cuti tahunan karyawan?"`, `"Kapan karyawan dianggap terlambat?"`, `"Apakah karyawan boleh menerima hadiah dari vendor?"`.
- `st.chat_input("Tulis pertanyaan tentang kebijakan HR…", submit_mode="disable", max_chars=500)`.
- Avatars: user `":material/person:"`, assistant `":material/menu_book:"`.
- Status before the `sources` event: `"Mencari di dokumen kebijakan…"`; tokens through `st.write_stream`.
- Cited source row label: `"[S{rank}] {title} — {section_title}"` in an `st.expander` containing the excerpt and caption `"{document_id} · skor {score:.2f}"`. Uncited sources go in one collapsed expander `"Sumber lain yang ditemukan"`.
- Abstention: `st.info(answer)` followed by caption `"Coba tulis ulang dengan menyebut topiknya, misalnya cuti, keterlambatan, atau hadiah dari vendor. Jika tetap tidak ditemukan, hubungi tim HR."`
- Error: `st.error(error.message)` plus caption `"Kode referensi: {request_id}"` when present. Partial streamed text stays visible above the error.
- Sidebar: subheader `"Dokumen kebijakan"` listing `"**{title}**"` and caption `"{document_id} · versi {version} · berlaku {effective_date:%d %b %Y}"`; on `ApiError` show caption `"Daftar dokumen belum tersedia."`. Subheader `"Status layanan"`: ready → `st.success("Semua layanan siap.")`; otherwise `st.warning` with one line per failing check, `"{name}: {detail}"`. Button `"Periksa ulang"` clears the caches. Button `"Percakapan baru"` clears messages.
- `list_documents` cached with `st.cache_data(ttl=60)`, readiness with `ttl=10`.
- Stored messages keep `context_found`, `sources`, `error`, `request_id` so reruns render the same states.

- [ ] **Step 1: Write failing tests** with `streamlit.testing.v1.AppTest.from_file("ui/streamlit_app.py")`, patching `ui.api_client.PolicyApiClient` methods via `monkeypatch`:
  - `test_empty_state_shows_three_examples`: the three button labels above are present; no element text contains `"100%"`.
  - `test_sidebar_lists_documents`: `list_documents` returns one document → sidebar markdown contains its title.
  - `test_unreachable_api_shows_message`: every method raises `ApiError("Layanan API tidak dapat dihubungi di http://x.", None)` → app runs with no exception and shows `"Daftar dokumen belum tersedia."`.
  - `test_abstention_renders_info`: `stream_answer` yields `sources` (empty) and `done` with `context_found: False`; after submitting `"lokasi parkir"` through `at.chat_input[0].set_value(...).run()`, `at.info` has one element.
- [ ] **Step 2: Run** `uv run pytest tests/test_streamlit_app.py` → FAIL.
- [ ] **Step 3: Implement** `.streamlit/config.toml` and the new `ui/streamlit_app.py`.
- [ ] **Step 4: Run** → PASS; full suite → PASS.
- [ ] **Step 5: Manual check.** Run API + UI against a live stack and confirm: light and dark themes, keyboard-only flow (Tab to example button, Enter sends), the status line, streaming, cited sources, abstention, the error with reference code (stop Ollama mid-answer), narrow window at 375 px.
- [ ] **Step 6: Commit** (`feat: redesign Streamlit interface around trustworthy answers`).

### Task 10: Container image and Compose stack

**Files:**
- Create: `Dockerfile`, `.dockerignore`
- Modify: `docker-compose.yml`

**Interfaces:**
- Produces: image serving three commands:
  - API: `python -m uvicorn app.api.main:app --host 0.0.0.0 --port 8000`
  - UI: `python -m streamlit run ui/streamlit_app.py --server.address 0.0.0.0 --server.port 8501`
  - Indexer: `python -m scripts.index_policies`

Decisions:
- Builder stage `ghcr.io/astral-sh/uv:python3.11-bookworm-slim`, `uv sync --locked --no-dev`; runtime `python:3.11-slim` with `/app/.venv` copied and on `PATH`, user `app` (uid 10001), `WORKDIR /app`. Copy only `app/`, `ui/`, `scripts/`, `data/sample/`, `.streamlit/`.
- `.dockerignore` excludes `.git`, `.venv`, caches, `tests`, `docs`, `evaluation/results`, `.env*`.
- Compose services, profiles, order and the variables `DOCKER_OLLAMA_BASE_URL` (default `http://ollama:11434`), `QDRANT_URL=http://qdrant:6333`, `API_BASE_URL=http://api:8000` exactly as in spec 2.4. `ollama-pull` runs `ollama pull ${OLLAMA_MODEL:-qwen2.5:latest} && ollama pull ${EMBEDDING_MODEL:-embeddinggemma:latest}` with `OLLAMA_HOST=ollama:11434`. The indexer's dependency on `ollama-pull` is `condition: service_completed_successfully` with `required: false`.
- Healthchecks: qdrant uses `bash -c ':> /dev/tcp/127.0.0.1/6333'` (the image has no curl); api uses `python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"`; ollama uses `ollama list`.
- The `ollama` service does not publish port 11434 to the host, so it never collides with an Ollama already running on the host. Qdrant keeps 6333/6334, API 8000, UI 8501.
- Qdrant image stays `qdrant/qdrant:v1.19.0`; Ollama pinned to a specific `ollama/ollama` tag current at implementation time.

- [ ] **Step 1: Verify the build.** `docker build -t hr-policy-rag:dev .` → success; `docker run --rm hr-policy-rag:dev id -u` → `10001`.
- [ ] **Step 2: Verify the Compose model.** `docker compose --profile ollama config --quiet` → exit 0; `docker compose config --quiet` (no profile) → exit 0.
- [ ] **Step 3: End-to-end.** `docker compose --profile ollama up -d`, wait for the indexer to exit 0, then `curl -s localhost:8000/ready` → `"status":"ready"`; `curl -N -X POST localhost:8000/ask/stream -H 'Content-Type: application/json' -d '{"question":"Berapa hari hak cuti tahunan karyawan?"}'` shows `sources`, `token` events and `done`.
- [ ] **Step 3b: Answer quality unchanged.** With Compose Qdrant up and a reachable Ollama in `.env`, `uv run python -m scripts.evaluate_rag` → case pass rate 100%, and `uv run python -m scripts.evaluate_retrieval` → Hit@3 100%.
- [ ] **Step 4: Failure path.** `docker compose stop qdrant`; `/ask` → 503 with `request_id`; `/ready` → 503 naming qdrant. `docker compose start qdrant`.
- [ ] **Step 5: Commit** (`infra: containerize API, UI and indexer with Ollama compose profile`).

### Task 11: Continuous integration

**Files:**
- Create: `.github/workflows/ci.yml`

Decisions: triggers `push` to any branch and `pull_request`; one `checks` job on `ubuntu-latest` using `astral-sh/setup-uv` (pinned major) with cache, steps `uv sync --locked`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest --cov=app --cov=ui --cov-report=term --cov-fail-under=80`; a second `docker` job running `docker build .`. `permissions: contents: read`.

- [ ] **Step 1: Run the exact CI commands locally** → all pass, coverage ≥ 80%.
- [ ] **Step 2: Validate the workflow file** parses as YAML (`uv run python -c "import yaml,sys; yaml.safe_load(open('.github/workflows/ci.yml'))"`).
- [ ] **Step 3: Commit** (`ci: add lint, test, coverage and image build workflow`).

### Task 12: Documentation

**Files:**
- Modify: `README.md`, `ROADMAP.md`, `.env.example`
- Replace: `docs/images/ui-demo.png`

- [ ] **Step 1: `.env.example`** adds `RETRIEVAL_TOP_K=3`, `RETRIEVAL_MIN_SCORE=0.50`, `QDRANT_TIMEOUT_SECONDS=10`, `LOG_LEVEL=INFO`, and a commented `DOCKER_OLLAMA_BASE_URL` with the host-Ollama example.
- [ ] **Step 2: README.** Quick start with Compose first (with and without the `ollama` profile, first-run download size note, GPU as an optional override); local development with `uv sync` second (and `pip install -e .` is not offered, since `package = false`: say `uv` is required); endpoint table adds `/ready`, `/documents`, `/ask/stream` with the SSE event list; a "Behaviour on failure" section (503 bodies, request IDs, logs without question text); state that `min_score` is no longer accepted from clients and why; update the tech stack, project structure, testing commands, status `0.2.0`. Remove claims the code no longer supports.
- [ ] **Step 3: ROADMAP.** Add `v0.2.0 — Production hardening` (complete) listing this work; renumber retrieval quality to `v0.3.0` and remove items now done from the later sections.
- [ ] **Step 4: Screenshot.** Capture the redesigned UI from the running Compose stack after a cited answer, replacing `docs/images/ui-demo.png`.
- [ ] **Step 5: Verify** every command in the README runs as written on this machine (Compose and uv paths).
- [ ] **Step 6: Commit** (`docs: document production setup, endpoints and new interface`).
