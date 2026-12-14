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
