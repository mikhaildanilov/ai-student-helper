import json
import logging

import pytest

from ai_student_helper.logging import configure_logging, log_context, log_event


@pytest.fixture(autouse=True)
def restore_logging():
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    yield
    root.handlers.clear()
    root.handlers.extend(handlers)
    root.setLevel(level)


def test_json_log_has_required_fields_and_context(capsys) -> None:
    configure_logging("api")
    log_event("query.created", query_id="q-1")

    payload = json.loads(capsys.readouterr().out.strip())

    assert set(payload) >= {"timestamp", "level", "service", "event"}
    assert payload["level"] == "INFO"
    assert payload["service"] == "api"
    assert payload["event"] == "query.created"
    assert payload["query_id"] == "q-1"


def test_log_context_binds_correlation_ids(capsys) -> None:
    configure_logging("worker")
    with log_context(query_id="q-1", attempt_id="a-2", delivery_id="d-3"):
        log_event("attempt.started", error_code=None)

    payload = json.loads(capsys.readouterr().out.strip())

    assert payload["query_id"] == "q-1"
    assert payload["attempt_id"] == "a-2"
    assert payload["delivery_id"] == "d-3"
    assert "error_code" not in payload


def test_error_log_includes_error_code(capsys) -> None:
    configure_logging("worker", level="ERROR")
    log_event("attempt.failed", level=logging.ERROR, error_code="MODEL_TIMEOUT")

    payload = json.loads(capsys.readouterr().out.strip())

    assert payload["level"] == "ERROR"
    assert payload["error_code"] == "MODEL_TIMEOUT"
