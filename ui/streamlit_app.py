"""Streamlit interface for the HR Policy RAG Assistant."""

import os
from typing import Any

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://localhost:8000",
).rstrip("/")
API_TIMEOUT_SECONDS = 120.0


def ask_api(question: str) -> dict[str, Any]:
    """Send one policy question to the FastAPI backend."""

    response = httpx.post(
        f"{API_BASE_URL}/ask",
        json={"question": question},
        timeout=API_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


def check_api_health() -> bool:
    """Return whether the FastAPI backend is reachable."""

    try:
        response = httpx.get(
            f"{API_BASE_URL}/health",
            timeout=5.0,
        )
        response.raise_for_status()
    except httpx.HTTPError:
        return False

    return response.json().get("status") == "ok"


def render_sources(
    sources: list[dict[str, Any]],
) -> None:
    """Render policy source references."""

    if not sources:
        return

    with st.expander("Lihat sumber kebijakan"):
        for source in sources:
            st.markdown(
                (
                    f"**[S{source['rank']}] "
                    f"{source['section_title']}**  \n"
                    f"Document ID: `{source['document_id']}`  \n"
                    f"Chunk ID: `{source['chunk_id']}`  \n"
                    f"Similarity score: `{source['score']:.4f}`"
                )
            )


st.set_page_config(
    page_title="HR Policy RAG Assistant",
    page_icon="📘",
    layout="centered",
)

st.title("📘 HR Policy RAG Assistant")
st.caption(
    "Asisten tanya jawab berbasis RAG untuk kebijakan HR sintetis."
)

with st.sidebar:
    st.header("Tentang sistem")
    st.markdown(
        """
        **Pipeline**

        1. EmbeddingGemma
        2. Qdrant vector search
        3. Qwen 2.5 generation
        4. Citation sumber kebijakan
        """
    )

    st.divider()
    st.metric("Retrieval Hit@3", "100%")
    st.metric("RAG test pass rate", "100%")
    st.caption("Baseline pada dataset sintetis berukuran kecil.")

    if st.button("Periksa koneksi API", use_container_width=True):
        if check_api_health():
            st.success("FastAPI terhubung.")
        else:
            st.error("FastAPI tidak dapat diakses.")

    if st.button("Hapus percakapan", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.info(
        "Contoh: Berapa hari hak cuti tahunan karyawan?"
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources", []))

question = st.chat_input(
    "Tanyakan kebijakan cuti, kehadiran, atau kode etik..."
)

if question:
    user_message = {
        "role": "user",
        "content": question,
        "sources": [],
    }
    st.session_state.messages.append(user_message)

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner(
                "Mencari kebijakan dan menyusun jawaban..."
            ):
                api_response = ask_api(question)

            answer = str(api_response["answer"])
            sources = api_response.get("sources", [])

            st.markdown(answer)
            render_sources(sources)

        except httpx.HTTPStatusError as error:
            answer = (
                "Backend menolak permintaan. "
                f"Status HTTP: {error.response.status_code}."
            )
            sources = []
            st.error(answer)

        except httpx.RequestError:
            answer = (
                "FastAPI tidak dapat diakses. Pastikan backend "
                "sedang berjalan pada port 8000."
            )
            sources = []
            st.error(answer)

    assistant_message = {
        "role": "assistant",
        "content": answer,
        "sources": sources,
    }
    st.session_state.messages.append(assistant_message)