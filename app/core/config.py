"""Application configuration."""

from __future__ import annotations

import platform
import subprocess
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def _is_wsl() -> bool:
    """Check whether the application is running inside WSL."""
    platform_info = f"{platform.release()} {platform.version()}".lower()
    return "microsoft" in platform_info or "wsl" in platform_info


def _detect_windows_host_ip() -> str | None:
    """Detect the Windows host IP from inside WSL."""
    if not _is_wsl():
        return None

    try:
        result = subprocess.run(
            ["ip", "route", "show", "default"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if result.returncode != 0:
        return None

    fields = result.stdout.split()

    if "via" not in fields:
        return None

    index = fields.index("via")

    if index + 1 >= len(fields):
        return None

    return fields[index + 1]


def default_ollama_base_url() -> str:
    """Determine the default Ollama API URL."""
    windows_host_ip = _detect_windows_host_ip()

    if windows_host_ip:
        return f"http://{windows_host_ip}:11434"

    return "http://localhost:11434"


class Settings(BaseSettings):
    """Environment-driven application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: str = "development"
    ollama_base_url: str = Field(default_factory=default_ollama_base_url)
    ollama_model: str = "qwen2.5:latest"
    ollama_timeout_seconds: float = Field(default=300, gt=0)
    ollama_temperature: float = Field(default=0.1, ge=0, le=2)
    ollama_num_ctx: int = Field(default=2048, ge=512)
    embedding_model: str = "embeddinggemma:latest"
    embedding_dimension: int = Field(default=768, gt=0)
    embedding_batch_size: int = Field(default=16, ge=1, le=128)
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection_name: str = "hr_policies"
    qdrant_timeout_seconds: float = Field(default=10, gt=0)
    retrieval_top_k: int = Field(default=3, ge=1, le=10)
    retrieval_min_score: float = Field(default=0.50, ge=-1.0, le=1.0)
    log_level: str = "INFO"

    @field_validator("ollama_base_url")
    @classmethod
    def normalize_base_url(cls, value: str) -> str:
        """Remove trailing slashes from the URL."""
        return value.rstrip("/")

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        """Upper-case the level and reject unknown names."""
        level = value.upper()

        if level not in _LOG_LEVELS:
            raise ValueError(f"log_level must be one of {sorted(_LOG_LEVELS)}")

        return level


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()
