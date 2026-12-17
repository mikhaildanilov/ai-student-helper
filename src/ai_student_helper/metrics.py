import logging
import os
from datetime import UTC, datetime
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
    start_http_server,
)
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_student_helper.db.models import Delivery, OutboxEvent, Query
from ai_student_helper.logging import log_event

_multiprocess_directory = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
if _multiprocess_directory:
    os.makedirs(_multiprocess_directory, exist_ok=True)

ALLOWED_RAG_STAGES = (
    "prepare",
    "embedding",
    "retrieval",
    "generation",
    "validation",
    "persist",
)
ALLOWED_OUTCOMES = (
    "answered",
    "partial",
    "insufficient_evidence",
    "needs_clarification",
    "conflicting_sources",
)
ALLOWED_MODES = ("private", "inline")
ALLOWED_ERROR_CODES = frozenset(
    {
        "MODEL_UNAVAILABLE",
        "MODEL_ERROR",
        "HISTORICAL_DATA_UNAVAILABLE",
        "INVALID_MODEL_OUTPUT",
        "ANSWER_TOO_LONG",
        "QUERY_REPHRASE_FAILED",
        "LEASE_EXPIRED",
        "PREPARE_TIMEOUT",
        "MAX_ATTEMPTS_EXCEEDED",
        "CONFIGURATION_MISMATCH",
        "QUERY_NOT_FOUND",
        "PROMPT_NOT_FOUND",
        "PIPELINE_ERROR",
        "EMBEDDING_MODEL_UNAVAILABLE",
        "EMBEDDING_INFERENCE_FAILED",
        "EMBEDDING_ARTIFACT_MISMATCH",
        "EMBEDDING_INPUT_TOO_LONG",
        "EMBEDDING_DIMENSION_MISMATCH",
        "EMBEDDING_INVALID_OUTPUT",
        "MESSAGE_TOO_LONG",
        "MESSAGE_NOT_FOUND",
        "CHAT_NOT_FOUND",
        "BOT_BLOCKED",
        "TELEGRAM_BAD_REQUEST",
        "TELEGRAM_FORBIDDEN",
        "TELEGRAM_RETRY_AFTER",
        "TELEGRAM_UNAVAILABLE",
        "TELEGRAM_API_ERROR",
        "TELEGRAM_ERROR",
        "INVALID_DELIVERY_RESULT",
        "INVALID_DELIVERY_ADDRESS",
    }
)
LATENCY_BUCKETS = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    30.0,
    60.0,
    300.0,
)

api_accept_latency_seconds = Histogram(
    "api_accept_latency_seconds",
    "Время POST /v1/queries и /ready без ожидания RAG",
    buckets=LATENCY_BUCKETS,
)
outbox_pending = Gauge(
    "outbox_pending",
    "Количество неопубликованных событий outbox",
)
outbox_oldest_age_seconds = Gauge(
    "outbox_oldest_age_seconds",
    "Возраст старейшего неопубликованного события outbox",
)
queue_wait_seconds = Histogram(
    "queue_wait_seconds",
    "Ожидание запроса в очереди",
    labelnames=("stage",),
    buckets=LATENCY_BUCKETS,
)
rag_latency_seconds = Histogram(
    "rag_latency_seconds",
    "Длительность стадий RAG-конвейера",
    labelnames=("stage",),
    buckets=LATENCY_BUCKETS,
)
rag_attempts_total = Counter(
    "rag_attempts_total",
    "Попытки обработки запросов",
    labelnames=("result", "error_code"),
)
answers_total = Counter(
    "answers_total",
    "Исходы завершённых запросов",
    labelnames=("outcome", "mode"),
)
delivery_latency_seconds = Histogram(
    "delivery_latency_seconds",
    "Длительность доставки",
    buckets=LATENCY_BUCKETS,
)
delivery_attempts_total = Counter(
    "delivery_attempts_total",
    "Попытки доставки и их ошибки",
    labelnames=("result", "error_code"),
)
end_to_end_latency_seconds = Histogram(
    "end_to_end_latency_seconds",
    "Время от /ready до delivered",
    buckets=LATENCY_BUCKETS,
)
stale_leases = Gauge(
    "stale_leases",
    "Количество просроченных аренд запросов и доставок",
)
corpus_last_success_timestamp = Gauge(
    "corpus_last_success_timestamp",
    "Unix-время последней успешной сборки корпуса",
)
corpus_validation_failures_total = Counter(
    "corpus_validation_failures_total",
    "Количество отклонённых сборок корпуса",
)


def sanitize_error_code(error_code: str | None) -> str:
    """Ограничить набор значений метки error_code известными кодами."""

    if not error_code:
        return "none"
    return error_code if error_code in ALLOWED_ERROR_CODES else "OTHER"


def observe_api_accept_latency(seconds: float) -> None:
    api_accept_latency_seconds.observe(max(0.0, seconds))


def observe_queue_wait(stage: str, seconds: float) -> None:
    if stage in ("published_to_started", "created_to_started"):
        queue_wait_seconds.labels(stage=stage).observe(max(0.0, seconds))


def observe_rag_timings(timings_ms: dict[str, Any] | None) -> None:
    if not timings_ms:
        return
    for stage, value in timings_ms.items():
        if stage not in ALLOWED_RAG_STAGES:
            continue
        if isinstance(value, (int, float)):
            rag_latency_seconds.labels(stage=stage).observe(max(0.0, value / 1000.0))


def record_rag_attempt(result: str, error_code: str | None = None) -> None:
    normalized_result = result if result in ("completed", "failed") else "failed"
    rag_attempts_total.labels(
        result=normalized_result,
        error_code=sanitize_error_code(error_code),
    ).inc()


def record_answer(outcome: str, mode: str) -> None:
    if outcome not in ALLOWED_OUTCOMES or mode not in ALLOWED_MODES:
        return
    answers_total.labels(outcome=outcome, mode=mode).inc()


def record_delivery_attempt(result: str, error_code: str | None = None) -> None:
    normalized_result = result if result in ("delivered", "retry", "failed") else "failed"
    delivery_attempts_total.labels(
        result=normalized_result,
        error_code=sanitize_error_code(error_code),
    ).inc()


def observe_delivery_latency(seconds: float) -> None:
    delivery_latency_seconds.observe(max(0.0, seconds))


def observe_end_to_end_latency(seconds: float) -> None:
    end_to_end_latency_seconds.observe(max(0.0, seconds))


def mark_corpus_success(at: datetime | None = None) -> None:
    moment = at or datetime.now(UTC)
    corpus_last_success_timestamp.set(moment.timestamp())


def record_corpus_validation_failure() -> None:
    corpus_validation_failures_total.inc()


async def refresh_outbox_metrics(
    session: AsyncSession,
    *,
    now: datetime | None = None,
) -> None:
    """Обновить gauge-метрики неопубликованных событий outbox."""

    moment = now or datetime.now(UTC)
    pending = await session.scalar(
        select(func.count()).select_from(OutboxEvent).where(OutboxEvent.published_at.is_(None))
    )
    oldest = await session.scalar(
        select(func.min(OutboxEvent.created_at)).where(OutboxEvent.published_at.is_(None))
    )
    outbox_pending.set(int(pending or 0))
    if oldest is not None:
        outbox_oldest_age_seconds.set(max(0.0, (moment - oldest).total_seconds()))
    else:
        outbox_oldest_age_seconds.set(0.0)


async def refresh_stale_leases(
    session: AsyncSession,
    *,
    now: datetime | None = None,
) -> None:
    """Обновить gauge просроченных аренд запросов и доставок."""

    moment = now or datetime.now(UTC)
    stale_queries = await session.scalar(
        select(func.count())
        .select_from(Query)
        .where(
            Query.status == "processing",
            or_(Query.lease_until.is_(None), Query.lease_until < moment),
        )
    )
    stale_deliveries = await session.scalar(
        select(func.count())
        .select_from(Delivery)
        .where(
            Delivery.status == "claimed",
            or_(Delivery.lease_until.is_(None), Delivery.lease_until < moment),
        )
    )
    stale_leases.set(int(stale_queries or 0) + int(stale_deliveries or 0))


def _collector_registry() -> CollectorRegistry:
    directory = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if not directory:
        return REGISTRY
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=directory)
    return registry


def metrics_payload() -> bytes:
    return generate_latest(_collector_registry())


def metrics_content_type() -> str:
    return CONTENT_TYPE_LATEST


def start_metrics_server(port: int, host: str = "0.0.0.0") -> None:
    """Запустить HTTP-сервер Prometheus для фоновых сервисов."""

    try:
        start_http_server(port, addr=host, registry=_collector_registry())
    except OSError:
        log_event(
            "metrics.server_start_failed",
            level=logging.ERROR,
            error_code="METRICS_SERVER_FAILED",
        )
