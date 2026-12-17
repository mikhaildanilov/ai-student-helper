import asyncio
import json
import logging
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

import aio_pika
from aio_pika.exceptions import AMQPError, DeliveryError, PublishError
from sqlalchemy import or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_student_helper.config import get_settings
from ai_student_helper.db.models import OutboxEvent
from ai_student_helper.db.session import create_engine, create_session_factory
from ai_student_helper.logging import configure_logging, log_event
from ai_student_helper.metrics import refresh_outbox_metrics, start_metrics_server
from ai_student_helper.queue.topology import (
    COMMANDS_EXCHANGE,
    QUERY_ROUTING_KEY,
    declare_topology,
)

PUBLISH_LEASE_SECONDS = 60
PUBLISH_MAX_RETRY_DELAY_SECONDS = 300


@dataclass(frozen=True)
class OutboxEventMessage:
    id: uuid.UUID
    query_id: uuid.UUID
    schema_version: int
    claim_token: str
    publish_attempts: int


class CommandBroker(Protocol):
    async def publish(self, event: OutboxEventMessage) -> None: ...


def publish_retry_delay(publish_attempts: int) -> timedelta:
    """Вернуть экспоненциальную задержку повторной публикации события."""

    exponent = max(publish_attempts - 1, 0)
    seconds = min(2**exponent, PUBLISH_MAX_RETRY_DELAY_SECONDS)
    return timedelta(seconds=seconds)


def classify_publish_error(exc: Exception) -> str:
    """Преобразовать ошибку брокера в ограниченный код ошибки outbox."""

    if isinstance(exc, PublishError):
        return "PUBLISH_ROUTING_FAILED"
    if isinstance(exc, DeliveryError):
        return "PUBLISH_NOT_CONFIRMED"
    if isinstance(exc, (AMQPError, ConnectionError, OSError, TimeoutError)):
        return "BROKER_UNAVAILABLE"
    return "PUBLISH_FAILED"


def build_message_body(event: OutboxEventMessage) -> bytes:
    """Собрать тело сообщения RabbitMQ только из schema_version и query_id."""

    payload = {
        "schema_version": event.schema_version,
        "query_id": str(event.query_id),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def build_amqp_message(event: OutboxEventMessage) -> aio_pika.Message:
    """Собрать persistent-сообщение с идентификаторами события и запроса."""

    return aio_pika.Message(
        body=build_message_body(event),
        content_type="application/json",
        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        message_id=str(event.id),
        correlation_id=str(event.query_id),
    )


async def claim_publish_batch(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    limit: int = 20,
    now: datetime | None = None,
) -> list[OutboxEventMessage]:
    """Захватить пачку неопубликованных событий с арендой публикации."""

    moment = now or datetime.now(UTC)
    query = (
        select(OutboxEvent)
        .where(
            OutboxEvent.published_at.is_(None),
            OutboxEvent.next_publish_at <= moment,
            or_(
                OutboxEvent.lease_until.is_(None),
                OutboxEvent.lease_until < moment,
            ),
        )
        .order_by(OutboxEvent.next_publish_at, OutboxEvent.created_at, OutboxEvent.id)
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    async with session_factory() as session:
        async with session.begin():
            events = list((await session.scalars(query)).all())
            claimed: list[OutboxEventMessage] = []
            for event in events:
                token = secrets.token_urlsafe(32)
                event.claim_token = token
                event.lease_until = moment + timedelta(seconds=PUBLISH_LEASE_SECONDS)
                claimed.append(
                    OutboxEventMessage(
                        id=event.id,
                        query_id=event.query_id,
                        schema_version=event.schema_version,
                        claim_token=token,
                        publish_attempts=event.publish_attempts,
                    )
                )
            await session.flush()
            return claimed


async def mark_event_published(
    session_factory: async_sessionmaker[AsyncSession],
    event: OutboxEventMessage,
    *,
    now: datetime | None = None,
) -> bool:
    """Зафиксировать публикацию только текущим claim_token события."""

    moment = now or datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            result = await session.execute(
                update(OutboxEvent)
                .where(
                    OutboxEvent.id == event.id,
                    OutboxEvent.published_at.is_(None),
                    OutboxEvent.claim_token == event.claim_token,
                )
                .values(
                    published_at=moment,
                    claim_token=None,
                    lease_until=None,
                    last_error_code=None,
                )
            )
            return bool(result.rowcount)


async def mark_event_failed(
    session_factory: async_sessionmaker[AsyncSession],
    event: OutboxEventMessage,
    error_code: str,
    *,
    now: datetime | None = None,
) -> bool:
    """Зафиксировать неудачную публикацию и запланировать повтор с задержкой."""

    moment = now or datetime.now(UTC)
    next_attempts = event.publish_attempts + 1
    next_publish_at = moment + publish_retry_delay(next_attempts)
    async with session_factory() as session:
        async with session.begin():
            result = await session.execute(
                update(OutboxEvent)
                .where(
                    OutboxEvent.id == event.id,
                    OutboxEvent.published_at.is_(None),
                    OutboxEvent.claim_token == event.claim_token,
                )
                .values(
                    publish_attempts=OutboxEvent.publish_attempts + 1,
                    next_publish_at=next_publish_at,
                    last_error_code=error_code,
                    claim_token=None,
                    lease_until=None,
                )
            )
            return bool(result.rowcount)


class OutboxPublisher:
    """Публиковать события outbox в RabbitMQ и фиксировать результат в БД."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        broker: CommandBroker,
        *,
        batch_size: int = 20,
    ) -> None:
        self._session_factory = session_factory
        self._broker = broker
        self._batch_size = batch_size

    async def process_once(self, *, now: datetime | None = None) -> int:
        moment = now or datetime.now(UTC)
        events = await claim_publish_batch(
            self._session_factory,
            limit=self._batch_size,
            now=moment,
        )
        published = 0
        for event in events:
            try:
                await self._broker.publish(event)
            except Exception as exc:
                error_code = classify_publish_error(exc)
                await mark_event_failed(
                    self._session_factory,
                    event,
                    error_code,
                    now=moment,
                )
                log_event(
                    "outbox.publish_failed",
                    level=logging.ERROR,
                    query_id=str(event.query_id),
                    message_id=str(event.id),
                    error_code=error_code,
                )
            else:
                marked = await mark_event_published(self._session_factory, event, now=moment)
                if marked:
                    published += 1
                    log_event(
                        "outbox.published",
                        query_id=str(event.query_id),
                        message_id=str(event.id),
                    )
                else:
                    log_event(
                        "outbox.stale_claim",
                        level=logging.WARNING,
                        query_id=str(event.query_id),
                        message_id=str(event.id),
                    )
        async with self._session_factory() as session:
            await refresh_outbox_metrics(session, now=moment)
        return published


class RabbitMQCommandPublisher:
    """Адаптер публикации команд в RabbitMQ поверх aio-pika."""

    def __init__(self, rabbitmq_url: str) -> None:
        self._rabbitmq_url = rabbitmq_url
        self._connection: aio_pika.abc.AbstractRobustConnection | None = None
        self._channel: aio_pika.abc.AbstractChannel | None = None
        self._exchange: aio_pika.abc.AbstractExchange | None = None

    async def connect(self) -> None:
        self._connection = await aio_pika.connect_robust(self._rabbitmq_url)
        self._channel = await self._connection.channel(
            publisher_confirms=True,
            on_return_raises=True,
        )
        await declare_topology(self._channel)
        self._exchange = await self._channel.get_exchange(COMMANDS_EXCHANGE)

    async def publish(self, event: OutboxEventMessage) -> None:
        if self._exchange is None:
            await self.connect()
        exchange = self._exchange
        if exchange is None:
            raise RuntimeError("exchange is not initialized")
        message = build_amqp_message(event)
        try:
            await exchange.publish(
                message,
                routing_key=QUERY_ROUTING_KEY,
                mandatory=True,
            )
        except Exception:
            await self._reset()
            raise

    async def _reset(self) -> None:
        connection = self._connection
        self._connection = None
        self._channel = None
        self._exchange = None
        if connection is not None:
            try:
                await connection.close()
            except Exception:
                pass

    async def close(self) -> None:
        await self._reset()


async def run_publisher(
    session_factory: async_sessionmaker[AsyncSession],
    broker: CommandBroker,
    *,
    stop_event: asyncio.Event | None = None,
    batch_size: int = 20,
    busy_interval: float = 1.0,
    idle_interval: float = 2.0,
) -> None:
    """Крутить цикл публикации до установки stop_event."""

    publisher = OutboxPublisher(session_factory, broker, batch_size=batch_size)
    while stop_event is None or not stop_event.is_set():
        try:
            published = await publisher.process_once()
        except Exception:
            log_event(
                "outbox.loop_error",
                level=logging.ERROR,
                error_code="OUTBOX_LOOP_FAILED",
            )
            published = 0
        await asyncio.sleep(busy_interval if published else idle_interval)


async def _run_forever() -> None:
    settings = get_settings()
    configure_logging("outbox-publisher", settings.log_level)
    start_metrics_server(settings.metrics_port, settings.metrics_host)
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    broker = RabbitMQCommandPublisher(settings.rabbitmq_url)
    try:
        await run_publisher(session_factory, broker)
    finally:
        await broker.close()
        await engine.dispose()


def main() -> None:
    """Точка входа outbox publisher."""

    asyncio.run(_run_forever())
