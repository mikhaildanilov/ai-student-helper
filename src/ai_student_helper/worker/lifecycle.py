import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_student_helper.db.models import (
    Answer,
    AttemptStatus,
    Delivery,
    DeliveryStatus,
    OutboxEvent,
    Query,
    QueryAttempt,
    QueryStatus,
    RagConfig,
)
from ai_student_helper.logging import log_event
from ai_student_helper.metrics import (
    observe_queue_wait,
    record_answer,
    record_rag_attempt,
    refresh_stale_leases,
)
from ai_student_helper.rag.pipeline import (
    AttemptContext,
    PipelineSuccess,
)

LEASE_DURATION = timedelta(minutes=5)
RETRY_DELAYS = (
    timedelta(seconds=30),
    timedelta(minutes=2),
    timedelta(minutes=10),
)
PREPARE_TIMEOUT_ERROR = "PREPARE_TIMEOUT"
LEASE_EXPIRED_ERROR = "LEASE_EXPIRED"
MAX_ATTEMPTS_ERROR = "MAX_ATTEMPTS_EXCEEDED"


class ClaimStatus(StrEnum):
    CLAIMED = "claimed"
    SKIPPED = "skipped"
    NOT_FOUND = "not_found"
    TERMINAL = "terminal"
    ACTIVE_LEASE = "active_lease"
    NOT_READY = "not_ready"
    EXHAUSTED = "exhausted"


@dataclass(frozen=True)
class ClaimResult:
    status: ClaimStatus
    context: AttemptContext | None = None


@dataclass(frozen=True)
class RecoveryResult:
    expired_leases: int = 0
    retries_scheduled: int = 0
    failed_queries: int = 0
    preparing_failed: int = 0


def retry_delay(attempt_no: int) -> timedelta:
    """Вернуть задержку повтора запроса после указанного номера попытки."""

    index = min(max(attempt_no - 1, 0), len(RETRY_DELAYS) - 1)
    return RETRY_DELAYS[index]


async def _fail_query_and_ready_delivery(
    session: AsyncSession,
    query: Query,
    error_code: str,
    moment: datetime,
) -> None:
    query.status = QueryStatus.FAILED.value
    query.error_code = error_code
    query.finished_at = moment
    query.lease_until = None
    delivery = await session.scalar(
        select(Delivery).where(Delivery.query_id == query.id).with_for_update()
    )
    if delivery is not None and delivery.status not in (
        DeliveryStatus.DELIVERED.value,
        DeliveryStatus.FAILED.value,
    ):
        delivery.status = DeliveryStatus.READY.value
        delivery.next_attempt_at = moment
        delivery.updated_at = moment


def _create_retry_outbox(
    session: AsyncSession, query: Query, next_at: datetime, moment: datetime
) -> None:
    session.add(
        OutboxEvent(
            id=uuid.uuid4(),
            query_id=query.id,
            event_type="rag.query.requested",
            schema_version=1,
            created_at=moment,
            next_publish_at=next_at,
            publish_attempts=0,
            published_at=None,
            claim_token=None,
            lease_until=None,
            last_error_code=None,
        )
    )


async def claim_query(
    session_factory: async_sessionmaker[AsyncSession],
    query_id: uuid.UUID,
    worker_id: str,
    *,
    now: datetime | None = None,
) -> ClaimResult:
    """Захватить запрос на обработку и создать новую попытку."""

    moment = now or datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            query = await session.scalar(
                select(Query).where(Query.id == query_id).with_for_update()
            )
            if query is None:
                return ClaimResult(ClaimStatus.NOT_FOUND)
            if query.status in (
                QueryStatus.COMPLETED.value,
                QueryStatus.FAILED.value,
            ):
                return ClaimResult(ClaimStatus.TERMINAL)
            expired_lease = False
            if query.status == QueryStatus.PROCESSING.value:
                if query.lease_until is not None and query.lease_until > moment:
                    return ClaimResult(ClaimStatus.ACTIVE_LEASE)
                expired_lease = True
                if query.current_attempt_id is not None:
                    previous_attempt = await session.scalar(
                        select(QueryAttempt)
                        .where(QueryAttempt.id == query.current_attempt_id)
                        .with_for_update()
                    )
                    if (
                        previous_attempt is not None
                        and previous_attempt.status == AttemptStatus.PROCESSING.value
                    ):
                        previous_attempt.status = AttemptStatus.FAILED.value
                        previous_attempt.error_code = LEASE_EXPIRED_ERROR
                        previous_attempt.finished_at = moment
                        record_rag_attempt("failed", LEASE_EXPIRED_ERROR)
            elif query.status == QueryStatus.ACCEPTED.value:
                if query.next_attempt_at > moment:
                    return ClaimResult(ClaimStatus.NOT_READY)
            else:
                return ClaimResult(ClaimStatus.NOT_READY)

            if query.attempt_count >= query.max_attempts:
                error_code = (
                    LEASE_EXPIRED_ERROR
                    if expired_lease
                    else (query.error_code or MAX_ATTEMPTS_ERROR)
                )
                await _fail_query_and_ready_delivery(session, query, error_code, moment)
                return ClaimResult(ClaimStatus.EXHAUSTED)

            rag_config = await session.get(RagConfig, query.rag_config_id)
            if rag_config is None:
                await _fail_query_and_ready_delivery(
                    session,
                    query,
                    "CONFIGURATION_MISMATCH",
                    moment,
                )
                return ClaimResult(ClaimStatus.EXHAUSTED)

            published_at = await session.scalar(
                select(func.max(OutboxEvent.published_at)).where(
                    OutboxEvent.query_id == query.id,
                    OutboxEvent.published_at.is_not(None),
                    OutboxEvent.published_at <= moment,
                )
            )
            observe_queue_wait(
                "created_to_started",
                (moment - query.created_at).total_seconds(),
            )
            if published_at is not None:
                observe_queue_wait(
                    "published_to_started",
                    (moment - published_at).total_seconds(),
                )

            attempt_no = query.attempt_count + 1
            attempt = QueryAttempt(
                id=uuid.uuid4(),
                query_id=query.id,
                attempt_no=attempt_no,
                worker_id=worker_id,
                status=AttemptStatus.PROCESSING.value,
                error_code=None,
                timings_ms=None,
                generation_model_id=rag_config.generation_model_id,
                embedding_model_id=rag_config.embedding_model_id,
                prompt_version=rag_config.prompt_version,
                started_at=moment,
                finished_at=None,
            )
            session.add(attempt)
            await session.flush()
            query.attempt_count = attempt_no
            query.current_attempt_id = attempt.id
            query.lease_until = moment + LEASE_DURATION
            query.status = QueryStatus.PROCESSING.value
            query.started_at = query.started_at or moment
            query.error_code = None
            context = AttemptContext(
                query_id=query.id,
                attempt_id=attempt.id,
                attempt_no=attempt_no,
                worker_id=worker_id,
                rag_config_id=query.rag_config_id,
                corpus_snapshot_id=query.corpus_snapshot_id,
                prompt_version=rag_config.prompt_version,
                generation_model_id=rag_config.generation_model_id,
                embedding_model_id=rag_config.embedding_model_id,
                embedding_artifact_sha256=rag_config.embedding_artifact_sha256,
            )
            return ClaimResult(ClaimStatus.CLAIMED, context)


async def _lock_owned_attempt(
    session: AsyncSession,
    context: AttemptContext,
) -> tuple[Query, QueryAttempt] | None:
    query = await session.scalar(
        select(Query).where(Query.id == context.query_id).with_for_update()
    )
    if (
        query is None
        or query.current_attempt_id != context.attempt_id
        or query.status != QueryStatus.PROCESSING.value
    ):
        return None
    attempt = await session.scalar(
        select(QueryAttempt).where(QueryAttempt.id == context.attempt_id).with_for_update()
    )
    if attempt is None or attempt.status != AttemptStatus.PROCESSING.value:
        return None
    return query, attempt


async def finalize_success(
    session_factory: async_sessionmaker[AsyncSession],
    context: AttemptContext,
    success: PipelineSuccess,
    *,
    now: datetime | None = None,
) -> bool:
    """Записать успешный результат только при владении актуальной попыткой."""

    moment = now or datetime.now(UTC)
    answer_outcome: str | None = None
    query_mode: str | None = None
    async with session_factory() as session:
        async with session.begin():
            owned = await _lock_owned_attempt(session, context)
            if owned is None:
                return False
            query, attempt = owned
            if success.persist is not None:
                await success.persist(session, query, attempt)
            attempt.status = AttemptStatus.COMPLETED.value
            attempt.error_code = None
            attempt.timings_ms = success.timings_ms
            attempt.finished_at = moment
            query.status = QueryStatus.COMPLETED.value
            query.error_code = None
            query.lease_until = None
            query.finished_at = moment
            delivery = await session.scalar(
                select(Delivery).where(Delivery.query_id == query.id).with_for_update()
            )
            if delivery is not None and delivery.status not in (
                DeliveryStatus.DELIVERED.value,
                DeliveryStatus.FAILED.value,
            ):
                delivery.status = DeliveryStatus.READY.value
                delivery.next_attempt_at = moment
                delivery.updated_at = moment
            await session.flush()
            answer_outcome = await session.scalar(
                select(Answer.outcome).where(Answer.query_id == query.id)
            )
            query_mode = query.mode
    if answer_outcome is not None and query_mode is not None:
        record_answer(answer_outcome, query_mode)
    return True


async def finalize_transient_error(
    session_factory: async_sessionmaker[AsyncSession],
    context: AttemptContext,
    error_code: str,
    *,
    now: datetime | None = None,
) -> bool:
    """Записать временную ошибку и запланировать повтор или исчерпание попыток."""

    moment = now or datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            owned = await _lock_owned_attempt(session, context)
            if owned is None:
                return False
            query, attempt = owned
            attempt.status = AttemptStatus.FAILED.value
            attempt.error_code = error_code
            attempt.finished_at = moment
            next_at = moment + retry_delay(attempt.attempt_no)
            query.status = QueryStatus.ACCEPTED.value
            query.lease_until = None
            query.next_attempt_at = next_at
            query.error_code = error_code
            query.finished_at = None
            _create_retry_outbox(session, query, next_at, moment)
            return True


async def finalize_permanent_error(
    session_factory: async_sessionmaker[AsyncSession],
    context: AttemptContext,
    error_code: str,
    *,
    now: datetime | None = None,
) -> bool:
    """Записать постоянную ошибку, завершить запрос и подготовить доставку."""

    moment = now or datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            owned = await _lock_owned_attempt(session, context)
            if owned is None:
                return False
            query, attempt = owned
            attempt.status = AttemptStatus.FAILED.value
            attempt.error_code = error_code
            attempt.finished_at = moment
            await _fail_query_and_ready_delivery(session, query, error_code, moment)
            return True


async def recover_once(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    now: datetime | None = None,
    limit: int = 20,
) -> RecoveryResult:
    """Восстановить просроченные аренды и зависшие preparing-запросы."""

    moment = now or datetime.now(UTC)
    expired_leases = 0
    retries_scheduled = 0
    failed_queries = 0
    preparing_failed = 0
    async with session_factory() as session:
        async with session.begin():
            expired_queries = list(
                (
                    await session.scalars(
                        select(Query)
                        .where(
                            Query.status == QueryStatus.PROCESSING.value,
                            or_(
                                Query.lease_until.is_(None),
                                Query.lease_until < moment,
                            ),
                        )
                        .order_by(Query.lease_until, Query.id)
                        .limit(limit)
                        .with_for_update(skip_locked=True)
                    )
                ).all()
            )
            for query in expired_queries:
                expired_leases += 1
                if query.current_attempt_id is not None:
                    attempt = await session.scalar(
                        select(QueryAttempt)
                        .where(QueryAttempt.id == query.current_attempt_id)
                        .with_for_update()
                    )
                    if attempt is not None and attempt.status == AttemptStatus.PROCESSING.value:
                        attempt.status = AttemptStatus.FAILED.value
                        attempt.error_code = LEASE_EXPIRED_ERROR
                        attempt.finished_at = moment
                if query.attempt_count >= query.max_attempts:
                    await _fail_query_and_ready_delivery(
                        session,
                        query,
                        LEASE_EXPIRED_ERROR,
                        moment,
                    )
                    failed_queries += 1
                else:
                    next_at = moment + retry_delay(query.attempt_count)
                    query.status = QueryStatus.ACCEPTED.value
                    query.lease_until = None
                    query.next_attempt_at = next_at
                    query.finished_at = None
                    _create_retry_outbox(session, query, next_at, moment)
                    retries_scheduled += 1

            stale_preparing = list(
                (
                    await session.scalars(
                        select(Query)
                        .where(
                            Query.status == QueryStatus.PREPARING.value,
                            Query.prepare_expires_at < moment,
                        )
                        .order_by(Query.prepare_expires_at, Query.id)
                        .limit(limit)
                        .with_for_update(skip_locked=True)
                    )
                ).all()
            )
            for query in stale_preparing:
                query.status = QueryStatus.FAILED.value
                query.error_code = PREPARE_TIMEOUT_ERROR
                query.finished_at = moment
                query.lease_until = None
                preparing_failed += 1
    for _ in range(expired_leases):
        record_rag_attempt("failed", LEASE_EXPIRED_ERROR)
    return RecoveryResult(
        expired_leases=expired_leases,
        retries_scheduled=retries_scheduled,
        failed_queries=failed_queries,
        preparing_failed=preparing_failed,
    )


async def run_recovery_loop(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    interval: float = 15.0,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Периодически запускать восстановление каждые interval секунд."""

    while stop_event is None or not stop_event.is_set():
        try:
            await recover_once(session_factory)
            async with session_factory() as session:
                await refresh_stale_leases(session)
        except Exception:
            log_event(
                "worker.recovery_failed",
                level=logging.ERROR,
                error_code="RECOVERY_FAILED",
            )
        if stop_event is None:
            await asyncio.sleep(interval)
        else:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
            except TimeoutError:
                pass
