import json
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from ai_student_helper.db.models import (
    Delivery,
    Message,
    OutboxEvent,
    Query,
    QueryAttempt,
)
from ai_student_helper.rag.pipeline import (
    AttemptContext,
    PipelinePermanentError,
    PipelineSuccess,
    PipelineTransientError,
)
from ai_student_helper.worker.app import WorkerService, handle_message
from ai_student_helper.worker.lifecycle import (
    LEASE_DURATION,
    claim_query,
    finalize_permanent_error,
    finalize_success,
    finalize_transient_error,
    recover_once,
)
from tests.api_helpers import (
    BOT_HEADERS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_SHA,
    get_query,
    inline_key,
    inline_payload,
    private_key,
    private_payload,
    seed_corpus,
)
from tests.rag_helpers import DEFAULT_GENERATION_MODEL


class FakeMessage:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.ack_count = 0
        self.nack_count = 0
        self.reject_count = 0
        self.nack_requeue: bool | None = None
        self.reject_requeue: bool | None = None

    async def ack(self, multiple: bool = False) -> None:
        self.ack_count += 1

    async def nack(self, multiple: bool = False, requeue: bool = True) -> None:
        self.nack_count += 1
        self.nack_requeue = requeue

    async def reject(self, requeue: bool = False) -> None:
        self.reject_count += 1
        self.reject_requeue = requeue


class FakePipeline:
    def __init__(
        self,
        *,
        result: PipelineSuccess | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result or PipelineSuccess()
        self.error = error
        self.calls: list[AttemptContext] = []

    async def run(self, context: AttemptContext) -> PipelineSuccess:
        self.calls.append(context)
        if self.error is not None:
            raise self.error
        return self.result


def make_message(query_id: uuid.UUID) -> FakeMessage:
    body = json.dumps({"schema_version": 1, "query_id": str(query_id)}).encode("utf-8")
    return FakeMessage(body)


@pytest.fixture
async def corpus_id(session_factory):
    return await seed_corpus(session_factory)


async def create_ready_query(
    client,
    *,
    chat_id: int = 100,
    source_message_id: int = 1,
) -> uuid.UUID:
    created = await client.post(
        "/v1/queries",
        json=private_payload(chat_id=chat_id, source_message_id=source_message_id),
        headers={
            **BOT_HEADERS,
            "Idempotency-Key": private_key(chat_id, source_message_id),
        },
    )
    query_id = uuid.UUID(created.json()["query_id"])
    ready = await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 100 + source_message_id},
        headers=BOT_HEADERS,
    )
    assert ready.status_code == 200
    return query_id


async def fetch_attempts(session_factory, query_id: uuid.UUID) -> list[QueryAttempt]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(
                    select(QueryAttempt)
                    .where(QueryAttempt.query_id == query_id)
                    .order_by(QueryAttempt.attempt_no)
                )
            ).all()
        )


async def fetch_outbox(session_factory, query_id: uuid.UUID) -> list[OutboxEvent]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(
                    select(OutboxEvent)
                    .where(OutboxEvent.query_id == query_id)
                    .order_by(OutboxEvent.created_at, OutboxEvent.id)
                )
            ).all()
        )


async def fetch_delivery(session_factory, query_id: uuid.UUID) -> Delivery:
    async with session_factory() as session:
        delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query_id))
        assert delivery is not None
        return delivery


async def test_worker_completes_query_and_acks_once(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_query(client)
    pipeline = FakePipeline(result=PipelineSuccess(timings_ms={"total": 12}))
    service = WorkerService(session_factory, pipeline, worker_id="worker-1")
    message = make_message(query_id)

    await handle_message(message, service)

    assert message.ack_count == 1
    assert message.nack_count == 0
    assert message.reject_count == 0
    assert len(pipeline.calls) == 1
    context = pipeline.calls[0]
    assert context.query_id == query_id
    assert context.attempt_no == 1
    assert context.worker_id == "worker-1"
    assert context.generation_model_id == DEFAULT_GENERATION_MODEL
    assert context.embedding_model_id == DEFAULT_EMBEDDING_MODEL
    assert context.embedding_artifact_sha256 == DEFAULT_EMBEDDING_SHA
    assert context.prompt_version == "v1"
    assert context.corpus_snapshot_id == corpus_id
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "completed"
    assert query.finished_at is not None
    assert query.lease_until is None
    attempts = await fetch_attempts(session_factory, query_id)
    assert len(attempts) == 1
    assert attempts[0].status == "completed"
    assert attempts[0].timings_ms == {"total": 12}
    delivery = await fetch_delivery(session_factory, query_id)
    assert delivery.status == "ready"
    async with session_factory() as session:
        assistant = (
            await session.scalars(select(Message).where(Message.role == "assistant"))
        ).all()
    assert assistant == []

    duplicate = make_message(query_id)
    await handle_message(duplicate, service)

    assert duplicate.ack_count == 1
    assert len(pipeline.calls) == 1
    assert len(await fetch_attempts(session_factory, query_id)) == 1


async def test_worker_does_not_run_parallel_attempt_for_active_lease(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_query(client)
    base = datetime.now(UTC)
    active = await claim_query(session_factory, query_id, "worker-1", now=base)
    assert active.context is not None
    pipeline = FakePipeline()
    service = WorkerService(session_factory, pipeline, worker_id="worker-2")
    message = make_message(query_id)

    await handle_message(message, service)

    assert message.ack_count == 1
    assert pipeline.calls == []
    attempts = await fetch_attempts(session_factory, query_id)
    assert len(attempts) == 1
    assert attempts[0].id == active.context.attempt_id
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "processing"


async def test_invalid_messages_are_dead_lettered(
    session_factory,
    corpus_id,
) -> None:
    pipeline = FakePipeline()
    service = WorkerService(session_factory, pipeline, worker_id="worker-1")
    invalid_bodies = [
        b"not-json",
        json.dumps({"schema_version": 1}).encode("utf-8"),
        json.dumps({"schema_version": 1, "query_id": "bad"}).encode("utf-8"),
        json.dumps({"schema_version": 2, "query_id": str(uuid.uuid4())}).encode("utf-8"),
        json.dumps([]).encode("utf-8"),
    ]

    for body in invalid_bodies:
        message = FakeMessage(body)
        await handle_message(message, service)
        assert message.reject_count == 1
        assert message.reject_requeue is False
        assert message.ack_count == 0
        assert message.nack_count == 0
    assert pipeline.calls == []


async def test_transient_error_retry_ladder_and_exhaustion(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_query(client)
    pipeline = FakePipeline(error=PipelineTransientError("MODEL_TIMEOUT"))
    service = WorkerService(session_factory, pipeline, worker_id="worker-1")
    message = make_message(query_id)

    await handle_message(message, service)
    assert message.ack_count == 1
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "accepted"
    assert query.attempt_count == 1
    assert query.finished_at is None
    attempts = await fetch_attempts(session_factory, query_id)
    assert len(attempts) == 1
    assert attempts[0].status == "failed"
    assert attempts[0].error_code == "MODEL_TIMEOUT"
    delivery = await fetch_delivery(session_factory, query_id)
    assert delivery.status == "pending"
    outbox = await fetch_outbox(session_factory, query_id)
    assert len(outbox) == 2
    first_retry = outbox[-1]
    assert query.next_attempt_at == first_retry.next_publish_at
    assert query.next_attempt_at is not None
    assert 29 <= (query.next_attempt_at - first_retry.created_at).total_seconds() <= 31

    second_now = query.next_attempt_at + timedelta(seconds=1)
    result = await service.process_query(query_id, now=second_now)
    assert result == "transient_error"
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "accepted"
    assert query.attempt_count == 2
    outbox = await fetch_outbox(session_factory, query_id)
    assert len(outbox) == 3
    second_retry = outbox[-1]
    assert second_retry.next_publish_at is not None
    assert 119 <= (second_retry.next_publish_at - second_now).total_seconds() <= 121

    third_now = second_retry.next_publish_at + timedelta(seconds=1)
    result = await service.process_query(query_id, now=third_now)
    assert result == "transient_error"
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "accepted"
    assert query.attempt_count == 3
    outbox = await fetch_outbox(session_factory, query_id)
    assert len(outbox) == 4
    third_retry = outbox[-1]
    assert third_retry.next_publish_at is not None
    assert 599 <= (third_retry.next_publish_at - third_now).total_seconds() <= 601
    delivery = await fetch_delivery(session_factory, query_id)
    assert delivery.status == "pending"

    exhausted = await claim_query(
        session_factory,
        query_id,
        "worker-1",
        now=third_retry.next_publish_at + timedelta(seconds=1),
    )
    assert exhausted.status.value == "exhausted"
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "MODEL_TIMEOUT"
    assert query.finished_at is not None
    assert query.attempt_count == 3
    delivery = await fetch_delivery(session_factory, query_id)
    assert delivery.status == "ready"
    outbox = await fetch_outbox(session_factory, query_id)
    assert len(outbox) == 4
    attempts = await fetch_attempts(session_factory, query_id)
    assert [attempt.attempt_no for attempt in attempts] == [1, 2, 3]
    assert all(attempt.status == "failed" for attempt in attempts)


async def test_permanent_error_fails_query_and_prepares_delivery(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_query(client)
    pipeline = FakePipeline(error=PipelinePermanentError("INVALID_MODEL_OUTPUT"))
    service = WorkerService(session_factory, pipeline, worker_id="worker-1")
    message = make_message(query_id)

    await handle_message(message, service)

    assert message.ack_count == 1
    assert message.reject_count == 0
    assert message.nack_count == 0
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "INVALID_MODEL_OUTPUT"
    assert query.finished_at is not None
    attempts = await fetch_attempts(session_factory, query_id)
    assert len(attempts) == 1
    assert attempts[0].status == "failed"
    assert attempts[0].error_code == "INVALID_MODEL_OUTPUT"
    delivery = await fetch_delivery(session_factory, query_id)
    assert delivery.status == "ready"
    assert len(await fetch_outbox(session_factory, query_id)) == 1


async def test_unexpected_pipeline_error_is_transient_and_acked(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_query(client)
    pipeline = FakePipeline(error=RuntimeError("unexpected"))
    service = WorkerService(session_factory, pipeline, worker_id="worker-1")
    message = make_message(query_id)

    await handle_message(message, service)

    assert message.ack_count == 1
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "accepted"
    attempts = await fetch_attempts(session_factory, query_id)
    assert attempts[0].error_code == "PIPELINE_ERROR"


async def test_old_attempt_cannot_finalize_after_takeover(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_query(client)
    base = datetime.now(UTC)
    first = await claim_query(session_factory, query_id, "worker-1", now=base)
    assert first.context is not None
    second = await claim_query(
        session_factory,
        query_id,
        "worker-2",
        now=base + LEASE_DURATION + timedelta(seconds=1),
    )
    assert second.context is not None
    assert second.context.attempt_no == 2
    attempts = await fetch_attempts(session_factory, query_id)
    assert attempts[0].status == "failed"
    assert attempts[0].error_code == "LEASE_EXPIRED"

    assert (
        await finalize_success(
            session_factory,
            first.context,
            PipelineSuccess(),
            now=base + LEASE_DURATION + timedelta(seconds=2),
        )
        is False
    )
    assert (
        await finalize_permanent_error(
            session_factory,
            first.context,
            "OLD_ERROR",
            now=base + LEASE_DURATION + timedelta(seconds=2),
        )
        is False
    )
    assert (
        await finalize_transient_error(
            session_factory,
            first.context,
            "OLD_ERROR",
            now=base + LEASE_DURATION + timedelta(seconds=2),
        )
        is False
    )

    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "processing"
    assert query.current_attempt_id == second.context.attempt_id
    delivery = await fetch_delivery(session_factory, query_id)
    assert delivery.status == "pending"

    assert (
        await finalize_success(
            session_factory,
            second.context,
            PipelineSuccess(),
            now=base + LEASE_DURATION + timedelta(seconds=3),
        )
        is True
    )
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "completed"
    attempts = await fetch_attempts(session_factory, query_id)
    assert [attempt.status for attempt in attempts] == ["failed", "completed"]
    delivery = await fetch_delivery(session_factory, query_id)
    assert delivery.status == "ready"


async def test_recovery_schedules_retry_for_expired_lease(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_query(client)
    base = datetime.now(UTC)
    claim = await claim_query(session_factory, query_id, "worker-1", now=base)
    assert claim.context is not None
    recover_at = base + LEASE_DURATION + timedelta(seconds=1)

    result = await recover_once(session_factory, now=recover_at)

    assert result.expired_leases == 1
    assert result.retries_scheduled == 1
    assert result.failed_queries == 0
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "accepted"
    assert query.lease_until is None
    assert query.next_attempt_at == recover_at + timedelta(seconds=30)
    attempts = await fetch_attempts(session_factory, query_id)
    assert attempts[0].status == "failed"
    assert attempts[0].error_code == "LEASE_EXPIRED"
    outbox = await fetch_outbox(session_factory, query_id)
    assert len(outbox) == 2
    assert outbox[-1].next_publish_at == query.next_attempt_at
    delivery = await fetch_delivery(session_factory, query_id)
    assert delivery.status == "pending"

    next_claim = await claim_query(
        session_factory,
        query_id,
        "worker-2",
        now=query.next_attempt_at + timedelta(seconds=1),
    )
    assert next_claim.context is not None
    assert next_claim.context.attempt_no == 2


async def test_recovery_fails_query_after_exhausted_expired_lease(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_query(client)
    base = datetime.now(UTC)
    claim = await claim_query(session_factory, query_id, "worker-1", now=base)
    assert claim.context is not None
    async with session_factory() as session:
        async with session.begin():
            query = await session.get(Query, query_id)
            assert query is not None
            query.attempt_count = query.max_attempts

    result = await recover_once(
        session_factory,
        now=base + LEASE_DURATION + timedelta(seconds=1),
    )

    assert result.expired_leases == 1
    assert result.failed_queries == 1
    assert result.retries_scheduled == 0
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "LEASE_EXPIRED"
    delivery = await fetch_delivery(session_factory, query_id)
    assert delivery.status == "ready"
    assert len(await fetch_outbox(session_factory, query_id)) == 1


async def test_recovery_fails_stale_preparing_and_frees_dialog(
    client,
    session_factory,
    corpus_id,
) -> None:
    created = await client.post(
        "/v1/queries",
        json=private_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key()},
    )
    query_id = uuid.UUID(created.json()["query_id"])
    now = datetime.now(UTC)

    untouched = await recover_once(session_factory, now=now)
    assert untouched.preparing_failed == 0
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "preparing"

    async with session_factory() as session:
        async with session.begin():
            query = await session.get(Query, query_id)
            assert query is not None
            query.prepare_expires_at = now - timedelta(seconds=1)

    result = await recover_once(session_factory, now=now)

    assert result.preparing_failed == 1
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "PREPARE_TIMEOUT"
    assert query.finished_at is not None
    assert await fetch_outbox(session_factory, query_id) == []
    async with session_factory() as session:
        delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query_id))
    assert delivery is None

    second = await client.post(
        "/v1/queries",
        json=private_payload(source_message_id=2, text="Второй вопрос"),
        headers={**BOT_HEADERS, "Idempotency-Key": private_key(source_message_id=2)},
    )
    assert second.status_code == 202
    second_query = await get_query(session_factory, uuid.UUID(second.json()["query_id"]))
    assert second_query is not None
    assert second_query.dialog_id == query.dialog_id


async def test_handle_message_nacks_when_service_raises(corpus_id, session_factory) -> None:
    class FailingService:
        async def process_query(self, query_id: uuid.UUID) -> str:
            raise RuntimeError("db unavailable")

    message = make_message(uuid.uuid4())

    await handle_message(message, FailingService())

    assert message.nack_count == 1
    assert message.nack_requeue is True
    assert message.ack_count == 0
    assert message.reject_count == 0


async def test_finalize_success_runs_persist_only_for_current_attempt(
    client,
    session_factory,
    corpus_id,
) -> None:
    query_id = await create_ready_query(client)
    base = datetime.now(UTC)
    first = await claim_query(session_factory, query_id, "worker-1", now=base)
    assert first.context is not None
    second = await claim_query(
        session_factory,
        query_id,
        "worker-2",
        now=base + LEASE_DURATION + timedelta(seconds=1),
    )
    assert second.context is not None
    persisted: list[tuple[uuid.UUID, uuid.UUID, uuid.UUID]] = []

    async def persist(session, query, attempt) -> None:
        persisted.append((query.id, attempt.id, query.current_attempt_id))

    success = PipelineSuccess(persist=persist)
    assert (
        await finalize_success(
            session_factory,
            first.context,
            success,
            now=base + LEASE_DURATION + timedelta(seconds=2),
        )
        is False
    )
    assert persisted == []

    assert (
        await finalize_success(
            session_factory,
            second.context,
            success,
            now=base + LEASE_DURATION + timedelta(seconds=3),
        )
        is True
    )
    assert persisted == [(query_id, second.context.attempt_id, second.context.attempt_id)]


async def test_inline_query_can_be_processed(
    client,
    session_factory,
    corpus_id,
) -> None:
    created = await client.post(
        "/v1/queries",
        json=inline_payload(),
        headers={**BOT_HEADERS, "Idempotency-Key": inline_key()},
    )
    query_id = uuid.UUID(created.json()["query_id"])
    ready = await client.post(
        f"/v1/queries/{query_id}/ready",
        headers=BOT_HEADERS,
    )
    assert ready.status_code == 200
    pipeline = FakePipeline()
    service = WorkerService(session_factory, pipeline, worker_id="worker-1")

    result = await service.process_query(query_id)

    assert result == "completed"
    query = await get_query(session_factory, query_id)
    assert query is not None
    assert query.status == "completed"
    delivery = await fetch_delivery(session_factory, query_id)
    assert delivery.status == "ready"
