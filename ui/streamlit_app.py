"""Streamlit interface for the HR Policy RAG Assistant."""

import os
from collections.abc import Iterator
from datetime import date
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from ui.api_client import ApiError, PolicyApiClient, SseEvent

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/menu_book:"
EXAMPLE_QUESTIONS = (
    "Berapa hari hak cuti tahunan karyawan?",
    "Kapan karyawan dianggap terlambat?",
    "Apakah karyawan boleh menerima hadiah dari vendor?",
)
CHECK_LABELS = {"ollama": "Model bahasa", "qdrant": "Indeks kebijakan"}
INTERRUPTED_MESSAGE = "Jawaban terhenti sebelum selesai. Kirim ulang pertanyaan."
ABSTENTION_HINT = (
    "Coba tulis ulang dengan menyebut topiknya, misalnya cuti, keterlambatan, "
    "atau hadiah dari vendor. Jika tetap tidak ditemukan, hubungi tim HR."
)
MONTH_ABBREVIATIONS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "Mei",
    "Jun",
    "Jul",
    "Agu",
    "Sep",
    "Okt",
    "Nov",
    "Des",
)


@st.cache_data(ttl=60, show_spinner=False)
def load_documents(base_url: str) -> list[dict[str, Any]]:
    """Return the indexed policy documents."""
    with PolicyApiClient(base_url) as client:
        return client.list_documents()


@st.cache_data(ttl=10, show_spinner=False)
def load_readiness(base_url: str) -> dict[str, Any]:
    """Return the API readiness report."""
    with PolicyApiClient(base_url) as client:
        return client.get_readiness()


def clear_caches() -> None:
    """Forget cached documents and readiness so the next run asks the API."""
    load_documents.clear()
    load_readiness.clear()


def start_new_conversation() -> None:
    """Remove every stored message."""
    st.session_state.messages = []


def ask_example(question: str) -> None:
    """Queue an example question to be sent on this run."""
    st.session_state.pending_question = question


def format_effective_date(value: str) -> str:
    """Format an ISO date with an Indonesian month abbreviation."""
    day = date.fromisoformat(value)
    return f"{day.day:02d} {MONTH_ABBREVIATIONS[day.month - 1]} {day.year}"


def render_documents() -> None:
    """List the policy documents the assistant answers from."""
    st.subheader("Dokumen kebijakan")

    try:
        documents = load_documents(API_BASE_URL)
    except ApiError:
        documents = []

    if not documents:
        st.caption("Daftar dokumen belum tersedia.")
        return

    for document in documents:
        st.markdown(f"**{document['title']}**")
        st.caption(
            f"{document['document_id']} · versi {document['version']} · "
            f"berlaku {format_effective_date(document['effective_date'])}"
        )


def render_service_status(busy: bool) -> None:
    """Describe in words whether the API and its dependencies are ready."""
    st.subheader("Status layanan")

    try:
        readiness = load_readiness(API_BASE_URL)
    except ApiError as error:
        st.warning(error.message)
    else:
        if readiness.get("status") == "ready":
            st.success("Semua layanan siap.")
        else:
            failing = [
                f"{CHECK_LABELS.get(name, name)}: {check.get('detail', '')}"
                for name, check in readiness.get("checks", {}).items()
                if not check.get("ok")
            ]
            st.warning("  \n".join(failing) or "Layanan belum siap.")

    st.button(
        "Periksa ulang",
        on_click=clear_caches,
        width="stretch",
        disabled=busy,
    )


def render_sidebar(busy: bool) -> None:
    """Render documents, service status and the conversation reset."""
    with st.sidebar:
        st.button(
            "Percakapan baru",
            on_click=start_new_conversation,
            width="stretch",
            disabled=busy,
        )
        render_documents()
        render_service_status(busy)


def render_source_body(source: dict[str, Any]) -> None:
    """Show a source's policy excerpt and its identifiers."""
    st.markdown(source.get("excerpt", ""))
    st.caption(f"{source['document_id']} · skor {source['score']:.2f}")


def source_label(source: dict[str, Any]) -> str:
    """Name a source by rank, document title and section."""
    return f"[S{source['rank']}] {source['title']} — {source['section_title']}"


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Show cited sources as rows and group the uncited ones."""
    cited = [source for source in sources if source.get("cited")]
    uncited = [source for source in sources if not source.get("cited")]
    uncited_label = "Sumber lain yang ditemukan" if cited else "Sumber yang ditemukan"

    for source in cited:
        with st.expander(source_label(source)):
            render_source_body(source)

    if uncited:
        with st.expander(uncited_label):
            for source in uncited:
                st.markdown(f"**{source_label(source)}**")
                render_source_body(source)


def render_reply(message: dict[str, Any]) -> None:
    """Render an assistant reply in its answer, abstention or error state."""
    if message.get("error"):
        if message["content"]:
            st.markdown(message["content"])
        st.error(message["error"])
        if message.get("request_id"):
            st.caption(f"Kode referensi: {message['request_id']}")
    elif not message.get("context_found"):
        st.info(message["content"])
        st.caption(ABSTENTION_HINT)
    else:
        st.markdown(message["content"])
        render_sources(message.get("sources", []))


def render_message(message: dict[str, Any]) -> None:
    """Render one stored chat message."""
    if message["role"] == "user":
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(message["content"])
    else:
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            render_reply(message)


def record_error(reply: dict[str, Any], error: ApiError) -> None:
    """Store an API failure on the reply being built."""
    reply["error"] = error.message
    reply["request_id"] = error.request_id


def answer_tokens(events: Iterator[SseEvent], reply: dict[str, Any]) -> Iterator[str]:
    """Yield answer text and record the final answer or a mid-stream error."""
    try:
        for event in events:
            if event.name == "token":
                text = str(event.data.get("text", ""))
                reply["content"] += text
                yield text
            elif event.name == "done":
                reply["content"] = event.data["answer"]
                reply["context_found"] = event.data["context_found"]
                reply["sources"] = event.data.get("sources", [])
    except ApiError as error:
        record_error(reply, error)


def stream_reply(question: str) -> dict[str, Any]:
    """Stream an answer into the current chat message and return it for storage."""
    reply: dict[str, Any] = {
        "role": "assistant",
        "content": "",
        "context_found": False,
        "sources": [],
        "error": None,
        "request_id": None,
    }
    body = st.empty()

    with body.container():
        try:
            with PolicyApiClient(API_BASE_URL) as client:
                events = client.stream_answer(question)
                with st.spinner("Mencari di dokumen kebijakan…"):
                    for event in events:
                        if event.name == "sources":
                            reply["sources"] = event.data.get("sources", [])
                            break
                st.write_stream(answer_tokens(events, reply))
        except ApiError as error:
            record_error(reply, error)

    with body.container():
        render_reply(reply)

    return reply


def heal_interrupted_conversation() -> None:
    """Answer a trailing user message that never got a reply."""
    messages = st.session_state.messages

    if messages and messages[-1]["role"] == "user":
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "context_found": False,
                "sources": [],
                "error": INTERRUPTED_MESSAGE,
                "request_id": None,
            }
        )


st.set_page_config(
    page_title="Asisten Kebijakan HR",
    page_icon=":material/menu_book:",
    layout="centered",
)

if "messages" not in st.session_state:
    st.session_state.messages = []

pending_question = st.session_state.pop("pending_question", None)
typed_question = st.chat_input(
    "Tulis pertanyaan tentang kebijakan HR…",
    submit_mode="disable",
    max_chars=500,
    disabled=pending_question is not None,
)
question = typed_question or pending_question

if not question:
    heal_interrupted_conversation()

render_sidebar(busy=bool(question))

st.title("Asisten Kebijakan HR")
st.caption(
    "Jawaban disusun dari dokumen kebijakan internal dan selalu menyertakan "
    "sumbernya. Untuk keputusan resmi, konfirmasi ke tim HR."
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})

if not st.session_state.messages:
    st.markdown("Tanyakan tentang cuti, jam kerja, atau kode etik. Contoh:")
    for example in EXAMPLE_QUESTIONS:
        st.button(example, on_click=ask_example, args=(example,))

for stored_message in st.session_state.messages:
    render_message(stored_message)

if question:
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        st.session_state.messages.append(stream_reply(question))
    st.rerun()
