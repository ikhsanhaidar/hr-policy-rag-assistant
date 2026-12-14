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
