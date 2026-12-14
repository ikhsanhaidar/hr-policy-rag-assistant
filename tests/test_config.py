"""Tests for application configuration."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_ollama_base_url_removes_trailing_slash() -> None:
    """The Ollama URL should not contain a trailing slash."""
    settings = Settings(
        ollama_base_url="http://localhost:11434/",
    )

    assert settings.ollama_base_url == "http://localhost:11434"


def test_default_ollama_model() -> None:
    """The default generation model should be Qwen 2.5."""
    settings = Settings(
        ollama_base_url="http://localhost:11434",
    )

    assert settings.ollama_model == "qwen2.5:latest"


def test_invalid_temperature_is_rejected() -> None:
    """Temperature values above the configured limit should fail."""
    with pytest.raises(ValidationError):
        Settings(
            ollama_base_url="http://localhost:11434",
            ollama_temperature=3,
        )


def test_retrieval_settings_defaults() -> None:
    """Retrieval and Qdrant timeout defaults should be server policy."""
    settings = Settings(ollama_base_url="http://x")

    assert settings.retrieval_top_k == 3
    assert settings.retrieval_min_score == 0.50
    assert settings.qdrant_timeout_seconds == 10


def test_log_level_is_normalized_to_upper_case() -> None:
    """Log levels should be accepted case-insensitively."""
    settings = Settings(ollama_base_url="http://x", log_level="debug")

    assert settings.log_level == "DEBUG"


def test_invalid_log_level_is_rejected() -> None:
    """Unknown log levels should fail validation."""
    with pytest.raises(ValidationError):
        Settings(ollama_base_url="http://x", log_level="verbose")
