import contextvars
import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, TextIO

LOG_FIELDS = ("error_code", "query_id", "attempt_id", "delivery_id", "message_id")

_service_var: contextvars.ContextVar[str] = contextvars.ContextVar("log_service", default="")
_fields_var: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "log_fields", default=None
)


class JsonFormatter(logging.Formatter):
    """Форматирует записи логов в однострочный JSON с обязательными полями."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "service": getattr(record, "service", "") or _service_var.get(),
            "event": getattr(record, "event", "") or record.getMessage(),
        }
        bound = _fields_var.get() or {}
        for field in LOG_FIELDS:
            value = getattr(record, field, None)
            if value is None:
                value = bound.get(field)
            if value is not None:
                payload[field] = str(value)
        return json.dumps(payload, ensure_ascii=False)


@contextmanager
def log_context(**fields: str | None) -> Iterator[None]:
    """Привязать идентификаторы корреляции к записям логов в текущем контексте."""

    current = dict(_fields_var.get() or {})
    current.update({key: value for key, value in fields.items() if value is not None})
    token = _fields_var.set(current)
    try:
        yield
    finally:
        _fields_var.reset(token)


def configure_logging(
    service: str,
    level: str = "INFO",
    stream: TextIO | None = None,
) -> None:
    """Настроить корневой логгер на JSON-вывод в указанный поток."""

    _service_var.set(service)
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    logging.getLogger("ai_student_helper").disabled = False


def log_event(event: str, *, level: int = logging.INFO, **fields: str | None) -> None:
    """Записать структурированное событие с допустимыми полями корреляции."""

    extra: dict[str, Any] = {"event": event}
    extra.update({key: value for key, value in fields.items() if key in LOG_FIELDS})
    logging.getLogger("ai_student_helper").log(level, event, extra=extra)
