import json
import uuid
from datetime import UTC, datetime, timedelta

import aio_pika
import pytest
from aio_pika.exceptions import DeliveryError, PublishError
from sqlalchemy import select

from ai_student_helper.db.models import OutboxEvent
from ai_student_helper.queue.publisher import (
    PUBLISH_LEASE_SECONDS,
    OutboxEventMessage,
    OutboxPublisher,
    build_amqp_message,
    build_message_body,
    claim_publish_batch,
    mark_event_published,
)
from ai_student_helper.queue.topology import (
    COMMANDS_EXCHANGE,
    DEAD_LETTER_EXCHANGE,
    DEAD_QUEUE,
    DEAD_ROUTING_KEY,
    QUERY_QUEUE,
    QUERY_ROUTING_KEY,
    declare_topology,
)
from tests.api_helpers import BOT_HEADERS, private_key, private_payload, seed_corpus


@pytest.fixture
async def pending_event(client, session_factory):
    await seed_corpus(session_factory)
    created = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )
    query_id = uuid.UUID(created.json()["query_id"])
    ready = await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 101},
        headers=BOT_HEADERS,
    )
    assert ready.status_code == 200
    async with session_factory() as session:
        event = await session.scalar(select(OutboxEvent).where(OutboxEvent.query_id == query_id))
        assert event is not None
        return event.id, query_id


class RecordingBroker:
    def __init__(self) -> None:
        self.events: list[OutboxEventMessage] = []
        self.error: Exception | None = None

    async def publish(self, event: OutboxEventMessage) -> None:
        if self.error is not None:
            raise self.error
        self.events.append(event)


def make_delivery_error() -> DeliveryError:
    error = DeliveryError.__new__(DeliveryError)
    Exception.__init__(error, "nack")
    return error


def make_publish_error() -> PublishError:
    error = PublishError.__new__(PublishError)
    Exception.__init__(error, "unroutable")
    return error


async def fetch_event(session_factory, event_id: uuid.UUID) -> OutboxEvent:
    async with session_factory() as session:
        event = await session.get(OutboxEvent, event_id)
        assert event is not None
        return event


def test_message_body_contains_only_schema_version_and_query_id() -> None:
    event = OutboxEventMessage(
        id=uuid.uuid4(),
        query_id=uuid.uuid4(),
        schema_version=1,
        claim_token="token",
        publish_attempts=0,
    )

    body = json.loads(build_message_body(event))
    assert body == {
        "schema_version": 1,
        "query_id": str(event.query_id),
    }
    assert set(body) == {"schema_version", "query_id"}

    message = build_amqp_message(event)
    assert json.loads(message.body) == body
    assert message.message_id == str(event.id)
    assert message.correlation_id == str(event.query_id)
    assert message.content_type == "application/json"
    assert message.delivery_mode == aio_pika.DeliveryMode.PERSISTENT


async def test_declare_topology_is_durable_with_dead_letter() -> None:
    class FakeQueue:
        def __init__(self, name: str, durable: bool, arguments: dict | None) -> None:
            self.name = name
            self.durable = durable
            self.arguments = arguments
            self.bindings: list[tuple[str, str]] = []

        async def bind(self, exchange, *, routing_key: str) -> None:
            self.bindings.append((exchange.name, routing_key))

    class FakeExchange:
        def __init__(self, name: str, type_: str, durable: bool) -> None:
            self.name = name
            self.type = type_
            self.durable = durable

    class FakeChannel:
        def __init__(self) -> None:
            self.exchanges: dict[str, FakeExchange] = {}
            self.queues: dict[str, FakeQueue] = {}

        async def declare_exchange(self, name: str, type_: str, durable: bool = False):
            exchange = FakeExchange(name, type_, durable)
            self.exchanges[name] = exchange
            return exchange

        async def declare_queue(
            self,
            name: str,
            durable: bool = False,
            arguments: dict | None = None,
        ):
            queue = FakeQueue(name, durable, arguments)
            self.queues[name] = queue
            return queue

    channel = FakeChannel()
    await declare_topology(channel)

    assert set(channel.exchanges) == {COMMANDS_EXCHANGE, DEAD_LETTER_EXCHANGE}
    assert all(exchange.durable for exchange in channel.exchanges.values())
    assert all(
        exchange.type == aio_pika.ExchangeType.DIRECT for exchange in channel.exchanges.values()
    )
    assert set(channel.queues) == {QUERY_QUEUE, DEAD_QUEUE}
    assert all(queue.durable for queue in channel.queues.values())
    assert channel.queues[QUERY_QUEUE].arguments == {
        "x-dead-letter-exchange": DEAD_LETTER_EXCHANGE,
        "x-dead-letter-routing-key": DEAD_ROUTING_KEY,
    }
    assert channel.queues[QUERY_QUEUE].bindings == [(COMMANDS_EXCHANGE, QUERY_ROUTING_KEY)]
    assert channel.queues[DEAD_QUEUE].bindings == [(DEAD_LETTER_EXCHANGE, DEAD_ROUTING_KEY)]


async def test_publisher_publishes_event_once(
    pending_event,
    session_factory,
) -> None:
    event_id, query_id = pending_event
    broker = RecordingBroker()
    publisher = OutboxPublisher(session_factory, broker)

    published = await publisher.process_once()

    assert published == 1
    assert len(broker.events) == 1
    assert broker.events[0].id == event_id
    assert broker.events[0].query_id == query_id
    stored = await fetch_event(session_factory, event_id)
    assert stored.published_at is not None
    assert stored.claim_token is None
    assert stored.lease_until is None
    assert stored.last_error_code is None

    assert await publisher.process_once() == 0
    assert len(broker.events) == 1


async def test_publisher_handles_unavailable_broker_and_retries_after_delay(
    pending_event,
    session_factory,
) -> None:
    event_id, _ = pending_event
    broker = RecordingBroker()
    broker.error = ConnectionError("broker down")
    publisher = OutboxPublisher(session_factory, broker)
    now = datetime.now(UTC)

    assert await publisher.process_once(now=now) == 0

    stored = await fetch_event(session_factory, event_id)
    assert stored.published_at is None
    assert stored.publish_attempts == 1
    assert stored.last_error_code == "BROKER_UNAVAILABLE"
    assert stored.claim_token is None
    assert stored.lease_until is None
    assert stored.next_publish_at is not None
    assert stored.next_publish_at > now

    broker.error = None
    assert await publisher.process_once(now=now) == 0
    assert len(broker.events) == 0

    assert await publisher.process_once(now=stored.next_publish_at + timedelta(seconds=1)) == 1
    assert len(broker.events) == 1
    stored = await fetch_event(session_factory, event_id)
    assert stored.published_at is not None
    assert stored.publish_attempts == 1


async def test_publisher_records_not_confirmed_and_routing_failure(
    pending_event,
    session_factory,
) -> None:
    event_id, _ = pending_event
    broker = RecordingBroker()
    publisher = OutboxPublisher(session_factory, broker)
    now = datetime.now(UTC)

    broker.error = make_delivery_error()
    assert await publisher.process_once(now=now) == 0
    stored = await fetch_event(session_factory, event_id)
    assert stored.publish_attempts == 1
    assert stored.last_error_code == "PUBLISH_NOT_CONFIRMED"
    first_next = stored.next_publish_at

    broker.error = make_publish_error()
    assert await publisher.process_once(now=first_next + timedelta(seconds=1)) == 0
    stored = await fetch_event(session_factory, event_id)
    assert stored.publish_attempts == 2
    assert stored.last_error_code == "PUBLISH_ROUTING_FAILED"
    assert stored.next_publish_at is not None
    assert stored.next_publish_at > first_next


async def test_mark_published_only_with_current_claim_token(
    pending_event,
    session_factory,
) -> None:
    event_id, _ = pending_event
    start = datetime.now(UTC)

    first_batch = await claim_publish_batch(session_factory, now=start)
    assert len(first_batch) == 1
    first = first_batch[0]
    second_batch = await claim_publish_batch(
        session_factory,
        now=start + timedelta(seconds=PUBLISH_LEASE_SECONDS + 1),
    )
    assert len(second_batch) == 1
    second = second_batch[0]
    assert second.id == first.id
    assert second.claim_token != first.claim_token

    assert await mark_event_published(session_factory, first) is False
    stored = await fetch_event(session_factory, event_id)
    assert stored.published_at is None
    assert stored.claim_token == second.claim_token

    assert await mark_event_published(session_factory, second) is True
    stored = await fetch_event(session_factory, event_id)
    assert stored.published_at is not None
    assert stored.claim_token is None


async def test_republish_after_crash_before_database_mark(
    pending_event,
    session_factory,
) -> None:
    event_id, query_id = pending_event
    broker = RecordingBroker()
    start = datetime.now(UTC)

    first_batch = await claim_publish_batch(session_factory, now=start)
    await broker.publish(first_batch[0])
    second_batch = await claim_publish_batch(
        session_factory,
        now=start + timedelta(seconds=PUBLISH_LEASE_SECONDS + 1),
    )
    assert len(second_batch) == 1
    await broker.publish(second_batch[0])
    assert await mark_event_published(session_factory, second_batch[0]) is True

    assert [event.query_id for event in broker.events] == [query_id, query_id]
    assert [event.id for event in broker.events] == [event_id, event_id]
    stored = await fetch_event(session_factory, event_id)
    assert stored.published_at is not None
