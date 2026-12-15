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


def stream_cited_none(self, question):
    sources = [make_source(1, cited=False), make_source(2, cited=False)]
    yield SseEvent("sources", {"sources": sources})
    yield SseEvent(
        "done",
        {
            "question": question,
            "answer": "Jawaban tanpa penanda.",
            "context_found": True,
            "sources": sources,
        },
    )


def test_uncited_answer_labels_sources_neutrally(monkeypatch):
    monkeypatch.setattr(PolicyApiClient, "stream_answer", stream_cited_none)

    at = run_app()
    at.main.button[0].click().run()

    assert not at.exception
    assert [expander.label for expander in at.expander] == ["Sumber yang ditemukan"]


def test_status_panel_uses_plain_component_names(monkeypatch):
    not_ready = {
        "status": "not_ready",
        "checks": {
            "ollama": {"ok": False, "detail": "Tidak dapat dihubungi"},
            "qdrant": {"ok": False, "detail": "Koleksi kosong"},
            "cache": {"ok": False, "detail": "Penuh"},
        },
    }
    monkeypatch.setattr(PolicyApiClient, "get_readiness", lambda self: not_ready)

    at = run_app()

    warning = at.sidebar.warning[0].value
    assert "Model bahasa: Tidak dapat dihubungi" in warning
    assert "Indeks kebijakan: Koleksi kosong" in warning
    assert "cache: Penuh" in warning
    assert "ollama" not in warning
    assert "qdrant" not in warning


def test_orphan_user_message_gets_an_error_reply():
    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.session_state["messages"] = [{"role": "user", "content": "Berapa cuti?"}]
    at.run()

    assert not at.exception
    assert [m["role"] for m in at.session_state["messages"]] == ["user", "assistant"]
    assert (
        at.error[0].value == "Jawaban terhenti sebelum selesai. Kirim ulang pertanyaan."
    )

    at.run()

    assert len(at.session_state["messages"]) == 2


def test_orphan_is_answered_before_a_new_question(monkeypatch):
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
    at.session_state["messages"] = [{"role": "user", "content": "Berapa cuti?"}]
    at.chat_input[0].set_value("lokasi parkir").run()

    assert not at.exception
    messages = at.session_state["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[1]["error"] == (
        "Jawaban terhenti sebelum selesai. Kirim ulang pertanyaan."
    )
    assert messages[2]["content"] == "lokasi parkir"


def test_controls_are_disabled_while_an_example_is_answered(monkeypatch):
    chat_input_calls = []
    original = st.chat_input

    def spy(*args, **kwargs):
        chat_input_calls.append(kwargs.get("disabled"))
        return original(*args, **kwargs)

    monkeypatch.setattr(st, "chat_input", spy)

    def stream_answer(self, question):
        yield SseEvent("sources", {"sources": []})
        yield SseEvent(
            "done",
            {"answer": "x", "context_found": False, "sources": []},
        )

    monkeypatch.setattr(PolicyApiClient, "stream_answer", stream_answer)

    at = run_app()
    assert chat_input_calls[-1] is False
    at.main.button[0].click().run()

    assert not at.exception
    assert True in chat_input_calls
    assert chat_input_calls[-1] is False
    assert all(not button.disabled for button in at.sidebar.button)
    assert len(at.session_state["messages"]) == 2
