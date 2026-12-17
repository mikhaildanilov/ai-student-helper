import asyncio
import json
import logging
import os
import socket
import uuid
from datetime import UTC, datetime
from typing import Protocol

import aio_pika
from aio_pika.abc import AbstractChannel, AbstractIncomingMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_student_helper.config import Settings, get_settings
from ai_student_helper.db.session import create_engine, create_session_factory
from ai_student_helper.logging import configure_logging, log_event
from ai_student_helper.metrics import (
    observe_rag_timings,
    record_rag_attempt,
    start_metrics_server,
)
from ai_student_helper.queue.topology import QUERY_QUEUE, declare_topology
from ai_student_helper.rag.pipeline import (
    AttemptContext,
    PipelinePermanentError,
    PipelineSuccess,
    PipelineTransientError,
    RagPipeline,
    build_pipeline,
)
from ai_student_helper.worker.lifecycle import (
    ClaimStatus,
    claim_query,
    finalize_permanent_error,
    finalize_success,
    finalize_transient_error,
    run_recovery_loop,
)

SUPPORTED_SCHEMA_VERSION = 1


class InvalidMessageError(Exception):
    """Сообщение RabbitMQ не соответствует схеме команды RAG."""


class WorkerMessage(Protocol):
    body: bytes

    async def ack(self, multiple: bool = False) -> None: ...

    async def nack(self, multiple: bool = False, requeue: bool = True) -> None: ...

    async def reject(self, requeue: bool = False) -> None: ...


def parse_query_message(body: bytes) -> uuid.UUID:
    """Извлечь query_id из сообщения RabbitMQ и проверить формат."""

    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidMessageError("invalid json") from exc
    if not isinstance(payload, dict):
        raise InvalidMessageError("message must be object")
    if payload.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        raise InvalidMessageError("unsupported schema_version")
    query_id = payload.get("query_id")
    if not isinstance(query_id, str):
        raise InvalidMessageError("missing query_id")
    try:
        return uuid.UUID(query_id)
    except ValueError as exc:
        raise InvalidMessageError("invalid query_id") from exc


def default_worker_id() -> str:
    """Сформировать идентификатор экземпляра воркера."""

    return f"worker-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


class WorkerService:
    """Обработать одно сообщение запроса с подменяемым RAG-конвейером."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        pipeline: RagPipeline,
        worker_id: str | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._pipeline = pipeline
        self.worker_id = worker_id or default_worker_id()

    async def process_query(
        self,
        query_id: uuid.UUID,
        *,
        now: datetime | None = None,
    ) -> str:
        claim_now = now or datetime.now(UTC)
        claim = await claim_query(
            self._session_factory,
            query_id,
            self.worker_id,
            now=claim_now,
        )
        if claim.status != ClaimStatus.CLAIMED or claim.context is None:
            return claim.status.value
        context: AttemptContext = claim.context
        try:
            success: PipelineSuccess = await self._pipeline.run(context)
        except PipelineTransientError as exc:
            applied = await finalize_transient_error(
                self._session_factory,
                context,
                exc.error_code,
                now=now,
            )
            if not applied:
                log_event(
                    "worker.stale_attempt",
                    level=logging.WARNING,
                    query_id=str(context.query_id),
                    attempt_id=str(context.attempt_id),
                )
                return "stale"
            record_rag_attempt("failed", exc.error_code)
            log_event(
                "worker.attempt_transient_error",
                level=logging.WARNING,
                query_id=str(context.query_id),
                attempt_id=str(context.attempt_id),
                error_code=exc.error_code,
            )
            return "transient_error"
        except PipelinePermanentError as exc:
            applied = await finalize_permanent_error(
                self._session_factory,
                context,
                exc.error_code,
                now=now,
            )
            if not applied:
                log_event(
                    "worker.stale_attempt",
                    level=logging.WARNING,
                    query_id=str(context.query_id),
                    attempt_id=str(context.attempt_id),
                )
                return "stale"
            record_rag_attempt("failed", exc.error_code)
            log_event(
                "worker.attempt_permanent_error",
                level=logging.ERROR,
                query_id=str(context.query_id),
                attempt_id=str(context.attempt_id),
                error_code=exc.error_code,
            )
            return "permanent_error"
        except Exception:
            applied = await finalize_transient_error(
                self._session_factory,
                context,
                "PIPELINE_ERROR",
                now=now,
            )
            if not applied:
                return "stale"
            record_rag_attempt("failed", "PIPELINE_ERROR")
            log_event(
                "worker.attempt_pipeline_error",
                level=logging.ERROR,
                query_id=str(context.query_id),
                attempt_id=str(context.attempt_id),
                error_code="PIPELINE_ERROR",
            )
            return "transient_error"
        applied = await finalize_success(
            self._session_factory,
            context,
            success,
            now=now,
        )
        if not applied:
            log_event(
                "worker.stale_attempt",
                level=logging.WARNING,
                query_id=str(context.query_id),
                attempt_id=str(context.attempt_id),
            )
            return "stale"
        observe_rag_timings(success.timings_ms)
        record_rag_attempt("completed")
        log_event(
            "worker.attempt_completed",
            query_id=str(context.query_id),
            attempt_id=str(context.attempt_id),
        )
        return "completed"


async def handle_message(message: WorkerMessage, service: WorkerService) -> None:
    """Обработать сообщение и подтвердить его только после завершения работы."""

    try:
        query_id = parse_query_message(message.body)
    except InvalidMessageError:
        log_event(
            "worker.invalid_message",
            level=logging.WARNING,
            error_code="INVALID_MESSAGE",
        )
        await message.reject(requeue=False)
        return
    try:
        await service.process_query(query_id)
    except Exception:
        log_event(
            "worker.message_processing_failed",
            level=logging.ERROR,
            query_id=str(query_id),
            error_code="WORKER_PROCESSING_FAILED",
        )
        await message.nack(requeue=True)
        return
    await message.ack()


class RabbitMQConsumer:
    """Consumer очереди rag.queries с ручным ack и prefetch=1."""

    def __init__(self, rabbitmq_url: str, service: WorkerService) -> None:
        self._rabbitmq_url = rabbitmq_url
        self._service = service
        self._connection: aio_pika.abc.AbstractRobustConnection | None = None
        self._channel: AbstractChannel | None = None
        self._consumer_tag: str | None = None

    async def connect(self) -> None:
        self._connection = await aio_pika.connect_robust(self._rabbitmq_url)
        self._channel = await self._connection.channel()
        await self._channel.set_qos(prefetch_count=1)
        await declare_topology(self._channel)
        queue = await self._channel.get_queue(QUERY_QUEUE)
        self._consumer_tag = await queue.consume(self._on_message)

    async def _on_message(self, message: AbstractIncomingMessage) -> None:
        await handle_message(message, self._service)

    async def run(self, stop_event: asyncio.Event | None = None) -> None:
        await self.connect()
        try:
            if stop_event is None:
                await asyncio.Future()
            else:
                await stop_event.wait()
        finally:
            await self.close()

    async def close(self) -> None:
        connection = self._connection
        self._connection = None
        self._channel = None
        self._consumer_tag = None
        if connection is not None:
            await connection.close()


async def run_worker(
    session_factory: async_sessionmaker[AsyncSession],
    pipeline: RagPipeline,
    *,
    rabbitmq_url: str,
    worker_id: str | None = None,
    stop_event: asyncio.Event | None = None,
    recovery_interval: float = 15.0,
) -> None:
    """Запустить consumer RabbitMQ и фоновое восстановление одновременно."""

    service = WorkerService(session_factory, pipeline, worker_id=worker_id)
    consumer = RabbitMQConsumer(rabbitmq_url, service)
    await asyncio.gather(
        consumer.run(stop_event),
        run_recovery_loop(
            session_factory,
            interval=recovery_interval,
            stop_event=stop_event,
        ),
    )


async def _run_forever(settings: Settings) -> None:
    configure_logging("rag-worker", settings.log_level)
    start_metrics_server(settings.metrics_port, settings.metrics_host)
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        pipeline = build_pipeline(settings, session_factory)
        await run_worker(
            session_factory,
            pipeline,
            rabbitmq_url=settings.rabbitmq_url,
        )
    finally:
        await engine.dispose()


def main() -> None:
    """Точка входа RAG-воркера."""

    asyncio.run(_run_forever(get_settings()))
