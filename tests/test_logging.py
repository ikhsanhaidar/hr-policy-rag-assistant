"""Tests for structured JSON logging."""

import json
import logging

from app.core.logging import (
    JsonFormatter,
    configure_logging,
    request_id_var,
)


def test_json_formatter_includes_request_id_and_fields() -> None:
    """Formatted records should carry the request ID and extra fields."""
    token = request_id_var.set("abc")
    try:
        record = logging.LogRecord(
            "test", logging.INFO, __file__, 1, "hello", None, None
        )
        record.fields = {"retrieval_ms": 12}
        payload = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)

    assert payload["request_id"] == "abc"
    assert payload["retrieval_ms"] == 12
    assert payload["level"] == "INFO"
    assert payload["message"] == "hello"
    assert payload["logger"] == "test"
    assert payload["timestamp"].endswith("+00:00")


def test_configure_logging_is_idempotent_and_keeps_foreign_handlers() -> None:
    """Repeated configuration should leave one own handler and no others removed."""
    root = logging.getLogger()
    original_level = root.level
    foreign = logging.NullHandler()
    root.addHandler(foreign)
    try:
        configure_logging("INFO")
        configure_logging("INFO")

        own = [h for h in root.handlers if getattr(h, "_hr_json", False)]
        assert len(own) == 1
        assert foreign in root.handlers
    finally:
        for handler in [h for h in root.handlers if getattr(h, "_hr_json", False)]:
            root.removeHandler(handler)
        root.removeHandler(foreign)
        root.setLevel(original_level)


def test_configure_logging_routes_uvicorn_and_quiets_http_clients() -> None:
    """Uvicorn should use the JSON root handler and HTTP clients stay quiet."""
    names = ("uvicorn", "uvicorn.error", "uvicorn.access", "httpx", "httpcore")
    saved = {
        name: (
            logging.getLogger(name).handlers[:],
            logging.getLogger(name).propagate,
            logging.getLogger(name).level,
            logging.getLogger(name).disabled,
        )
        for name in names
    }
    root = logging.getLogger()
    original_level = root.level
    stray = logging.StreamHandler()
    logging.getLogger("uvicorn").addHandler(stray)
    logging.getLogger("uvicorn").propagate = False
    try:
        configure_logging("INFO")

        for name in ("uvicorn", "uvicorn.error"):
            logger = logging.getLogger(name)
            assert logger.handlers == []
            assert logger.propagate is True
        assert logging.getLogger("uvicorn.access").disabled is True
        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("httpcore").level == logging.WARNING
    finally:
        for handler in [h for h in root.handlers if getattr(h, "_hr_json", False)]:
            root.removeHandler(handler)
        root.setLevel(original_level)
        for name, (handlers, propagate, level, disabled) in saved.items():
            logger = logging.getLogger(name)
            logger.handlers = handlers
            logger.propagate = propagate
            logger.setLevel(level)
            logger.disabled = disabled
