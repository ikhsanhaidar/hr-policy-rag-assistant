from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ui.api_client import ApiError, PolicyApiClient, SseEvent

APP_PATH = str(Path(__file__).parents[1] / "ui" / "streamlit_app.py")
EXAMPLE_QUESTIONS = [
    "Berapa hari hak cuti tahunan karyawan?",
    "Kapan karyawan dianggap terlambat?",
    "Apakah karyawan boleh menerima hadiah dari vendor?",
]
READY = {
    "status": "ready",
    "checks": {
        "ollama": {"ok": True, "detail": "ok"},
        "qdrant": {"ok": True, "detail": "ok"},
    },
}


@pytest.fixture(autouse=True)
def fake_api(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setattr(PolicyApiClient, "list_documents", lambda self: [])
    monkeypatch.setattr(PolicyApiClient, "get_readiness", lambda self: READY)


def run_app() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=10).run()


def all_text(at: AppTest) -> str:
    return "\n".join(
        str(node.proto)
        for node in [*at.main, *at.sidebar]
        if getattr(node, "proto", None) is not None
    )


def test_empty_state_shows_three_examples():
    at = run_app()

    assert not at.exception
    assert [button.label for button in at.main.button] == EXAMPLE_QUESTIONS
    assert "100%" not in all_text(at)


def test_sidebar_lists_documents(monkeypatch):
    document = {
        "document_id": "hr-leave-001",
        "title": "Kebijakan Cuti Karyawan",
        "version": "1.0",
        "effective_date": "2025-01-01",
    }
    monkeypatch.setattr(PolicyApiClient, "list_documents", lambda self: [document])

    at = run_app()

    assert not at.exception
    assert any(
        "Kebijakan Cuti Karyawan" in markdown.value for markdown in at.sidebar.markdown
    )
    assert any(
        caption.value == "hr-leave-001 · versi 1.0 · berlaku 01 Jan 2025"
        for caption in at.sidebar.caption
    )


@pytest.mark.parametrize(
    ("effective_date", "expected"),
    [("2026-08-17", "17 Agu 2026"), ("2026-05-01", "01 Mei 2026")],
)
def test_sidebar_effective_date_uses_indonesian_month(
    monkeypatch, effective_date, expected
):
    document = {
        "document_id": "hr-leave-001",
        "title": "Kebijakan Cuti Karyawan",
        "version": "1.0",
        "effective_date": effective_date,
    }
    monkeypatch.setattr(PolicyApiClient, "list_documents", lambda self: [document])

    at = run_app()

    assert not at.exception
    assert f"hr-leave-001 · versi 1.0 · berlaku {expected}" in [
        caption.value for caption in at.sidebar.caption
    ]


def test_unreachable_api_shows_message(monkeypatch):
    def unreachable(self, *args):
        raise ApiError("Layanan API tidak dapat dihubungi di http://x.", None)

    for name in ("list_documents", "get_readiness", "stream_answer"):
        monkeypatch.setattr(PolicyApiClient, name, unreachable)

    at = run_app()

    assert not at.exception
    assert "Daftar dokumen belum tersedia." in [
        caption.value for caption in at.sidebar.caption
    ]


def test_abstention_renders_info(monkeypatch):
    def stream_answer(self, question):
        yield SseEvent("sources", {"sources": []})
        yield SseEvent(
            "done",
            {
                "question": question,
                "answer": "Informasi tersebut tidak ditemukan.",
                "context_found": False,
                "sources": [],
            },
        )

    monkeypatch.setattr(PolicyApiClient, "stream_answer", stream_answer)

    at = run_app()
    at.chat_input[0].set_value("lokasi parkir").run()

    assert not at.exception
    assert len(at.info) == 1
    assert at.info[0].value == "Informasi tersebut tidak ditemukan."


def make_source(rank: int, cited: bool) -> dict:
    return {
        "rank": rank,
        "document_id": "hr-leave-001",
        "title": "Kebijakan Cuti Karyawan",
        "section_title": f"Bagian {rank}",
        "chunk_id": f"hr-leave-001-{rank}",
        "score": 0.8123,
        "excerpt": f"Isi bagian {rank}.",
        "cited": cited,
    }


def test_answer_shows_cited_sources_and_groups_the_rest(monkeypatch):
    sources = [make_source(1, cited=True), make_source(2, cited=False)]

    def stream_answer(self, question):
        yield SseEvent("sources", {"sources": sources})
        yield SseEvent("token", {"text": "Hak cuti 12 hari "})
        yield SseEvent("token", {"text": "[S1]."})
        yield SseEvent(
            "done",
            {
                "question": question,
                "answer": "Hak cuti 12 hari [S1].",
                "context_found": True,
                "sources": sources,
            },
        )

    monkeypatch.setattr(PolicyApiClient, "stream_answer", stream_answer)

    at = run_app()
    at.main.button[0].click().run()

    assert not at.exception
    assert [expander.label for expander in at.expander] == [
        "[S1] Kebijakan Cuti Karyawan — Bagian 1",
        "Sumber lain yang ditemukan",
    ]
    captions = [caption.value for caption in at.main.caption]
    assert "hr-leave-001 · skor 0.81" in captions
    assert [m.value for m in at.markdown].count("Hak cuti 12 hari [S1].") == 1
    assert at.chat_message[0].markdown[0].value == EXAMPLE_QUESTIONS[0]


def test_mid_stream_error_keeps_partial_text_after_rerun(monkeypatch):
    def stream_answer(self, question):
        yield SseEvent("sources", {"sources": [make_source(1, cited=False)]})
        yield SseEvent("token", {"text": "Hak cuti "})
        raise ApiError("Model bahasa tidak dapat dihubungi.", "req-123")

    monkeypatch.setattr(PolicyApiClient, "stream_answer", stream_answer)

    at = run_app()
    at.chat_input[0].set_value("Berapa cuti?").run()

    for _ in range(2):
        assert not at.exception
        assert at.error[0].value == "Model bahasa tidak dapat dihubungi."
        assert "Kode referensi: req-123" in [c.value for c in at.main.caption]
        assert [m.value.strip() for m in at.main.markdown].count("Hak cuti") == 1
        at.run()
