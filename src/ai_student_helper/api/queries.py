import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Header, Response
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_student_helper.api.dependencies import Role, get_session, require_role
from ai_student_helper.api.errors import ApiError
from ai_student_helper.api.results import build_completed_result
from ai_student_helper.api.schemas import CreateQueryRequest, ReadyRequest, TelegramPrivate
from ai_student_helper.db.models import (
    CorpusState,
    CorpusStatus,
    CorpusVersion,
    Delivery,
    DeliveryChannel,
    DeliveryStatus,
    Dialog,
    Message,
    MessageRole,
    OutboxEvent,
    Query,
    QueryMode,
    QueryStatus,
    RagConfig,
    RagState,
)

router = APIRouter(prefix="/v1/queries", tags=["queries"])

ACTIVE_QUERY_STATUSES = (
    QueryStatus.PREPARING.value,
    QueryStatus.ACCEPTED.value,
    QueryStatus.PROCESSING.value,
)
FINAL_QUERY_STATUSES = (QueryStatus.COMPLETED.value, QueryStatus.FAILED.value)
FINAL_DELIVERY_STATUSES = (DeliveryStatus.DELIVERED.value, DeliveryStatus.FAILED.value)
INLINE_KEY_PREFIX = "telegram:inline:"


def canonical_request_hash(payload: CreateQueryRequest) -> str:
    """Посчитать SHA-256 канонического JSON тела создания запроса."""

    canonical = json.dumps(
        payload.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _inline_message_id(query: Query) -> str | None:
    if not query.idempotency_key.startswith(INLINE_KEY_PREFIX):
        return None
    inline_message_id = query.idempotency_key[len(INLINE_KEY_PREFIX) :]
    return inline_message_id or None


async def _load_active_configuration(session: AsyncSession) -> tuple[RagConfig, CorpusVersion]:
    rag_config = await session.scalar(
        select(RagConfig)
        .join(RagState, RagState.active_rag_config_id == RagConfig.id)
        .where(RagState.scope == "production")
    )
    corpus = await session.scalar(
        select(CorpusVersion)
        .join(CorpusState, CorpusState.active_corpus_version_id == CorpusVersion.id)
        .where(CorpusState.scope == "production")
    )
    if (
        rag_config is None
        or corpus is None
        or corpus.status != CorpusStatus.PUBLISHED.value
        or corpus.embedding_model_id != rag_config.embedding_model_id
        or corpus.embedding_artifact_sha256 != rag_config.embedding_artifact_sha256
    ):
        raise ApiError(
            503,
            "configuration_mismatch",
            "Конфигурация RAG не соответствует активной сборке корпуса",
        )
    return rag_config, corpus


async def _lock_or_create_dialog(session: AsyncSession, telegram: TelegramPrivate) -> Dialog:
    dialog = await session.scalar(
        select(Dialog)
        .where(
            Dialog.telegram_chat_id == telegram.chat_id,
            Dialog.closed_at.is_(None),
        )
        .with_for_update()
    )
    if dialog is not None:
        return dialog
    now = datetime.now(UTC)
    dialog = Dialog(
        id=uuid.uuid4(),
        telegram_user_id=telegram.user_id,
        telegram_chat_id=telegram.chat_id,
        last_seq_no=0,
        created_at=now,
        updated_at=now,
        closed_at=None,
    )
    session.add(dialog)
    await session.flush()
    return dialog


async def _dialog_busy(session: AsyncSession, dialog_id: uuid.UUID) -> bool:
    statement = (
        select(Query.id)
        .outerjoin(Delivery, Delivery.query_id == Query.id)
        .where(
            Query.dialog_id == dialog_id,
            or_(
                Query.status.in_(ACTIVE_QUERY_STATUSES),
                and_(
                    Query.status.in_(FINAL_QUERY_STATUSES),
                    Delivery.id.is_not(None),
                    Delivery.status.notin_(FINAL_DELIVERY_STATUSES),
                ),
            ),
        )
        .limit(1)
    )
    return await session.scalar(statement) is not None


def _created_query_response(
    query: Query,
    corpus: CorpusVersion,
    status_code: int,
    response: Response,
) -> dict[str, Any]:
    response.status_code = status_code
    return {
        "query_id": str(query.id),
        "status": query.status,
        "corpus_version": corpus.version_label,
        "rag_config_id": str(query.rag_config_id),
    }


@router.post("", status_code=202)
async def create_query(
    payload: CreateQueryRequest,
    response: Response,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1)],
    _role: Annotated[Role, Depends(require_role(Role.BOT))],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> dict[str, Any]:
    """Создать запрос в preparing или вернуть существующий по ключу идемпотентности."""

    if payload.mode == QueryMode.INLINE.value:
        inline_message_id = payload.telegram.inline_message_id
        if idempotency_key != f"{INLINE_KEY_PREFIX}{inline_message_id}":
            raise ApiError(422, "validation_error", "Некорректный ключ идемпотентности")

    request_hash = canonical_request_hash(payload)
    async with session.begin():
        existing = await session.scalar(
            select(Query).where(Query.idempotency_key == idempotency_key)
        )
        if existing is not None:
            if existing.request_hash != request_hash:
                raise ApiError(
                    409,
                    "idempotency_conflict",
                    "Ключ идемпотентности уже использован с другим запросом",
                )
            corpus = await session.get(CorpusVersion, existing.corpus_version_id)
            if corpus is None:
                raise RuntimeError("query has no corpus version")
            return _created_query_response(existing, corpus, 200, response)

        rag_config, corpus = await _load_active_configuration(session)
        dialog: Dialog | None = None
        if payload.mode == QueryMode.PRIVATE.value:
            dialog = await _lock_or_create_dialog(session, payload.telegram)
            if await _dialog_busy(session, dialog.id):
                raise ApiError(409, "dialog_busy", "Предыдущий вопрос ещё обрабатывается")

        now = datetime.now(UTC)
        query = Query(
            id=uuid.uuid4(),
            mode=payload.mode,
            original_text=payload.text,
            telegram_user_id=payload.telegram.user_id,
            status=QueryStatus.PREPARING.value,
            dialog_id=dialog.id if dialog is not None else None,
            user_message_id=None,
            context_before_seq=None,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            corpus_version_id=corpus.id,
            rag_config_id=rag_config.id,
            as_of_date=now.date(),
            attempt_count=0,
            max_attempts=3,
            current_attempt_id=None,
            lease_until=None,
            next_attempt_at=now,
            prepare_expires_at=now + timedelta(minutes=2),
            error_code=None,
            created_at=now,
            started_at=None,
            finished_at=None,
        )
        session.add(query)
        await session.flush()
        return _created_query_response(query, corpus, 202, response)


@router.post("/{query_id}/ready")
async def ready_query(
    query_id: uuid.UUID,
    _role: Annotated[Role, Depends(require_role(Role.BOT))],
    session: Annotated[AsyncSession, Depends(get_session)],
    payload: Annotated[ReadyRequest | None, Body()] = None,
) -> dict[str, str]:
    """Подтвердить подготовку сообщения и перевести запрос в accepted."""

    now = datetime.now(UTC)
    async with session.begin():
        query = await session.scalar(select(Query).where(Query.id == query_id).with_for_update())
        if query is None:
            raise ApiError(404, "query_not_found", "Запрос не найден")

        placeholder_message_id = payload.placeholder_message_id if payload is not None else None
        if query.mode == QueryMode.PRIVATE.value and placeholder_message_id is None:
            raise ApiError(422, "validation_error", "Некорректный запрос")
        if query.mode == QueryMode.INLINE.value and placeholder_message_id is not None:
            raise ApiError(409, "address_conflict", "Адрес доставки не совпадает")

        if query.status == QueryStatus.PREPARING.value:
            if query.mode == QueryMode.PRIVATE.value:
                if query.dialog_id is None:
                    raise ApiError(
                        409, "invalid_state", "Запрос не находится в состоянии подготовки"
                    )
                dialog = await session.scalar(
                    select(Dialog).where(Dialog.id == query.dialog_id).with_for_update()
                )
                if dialog is None:
                    raise RuntimeError("query dialog does not exist")
                seq_no = dialog.last_seq_no + 1
                dialog.last_seq_no = seq_no
                dialog.updated_at = now
                message = Message(
                    id=uuid.uuid4(),
                    dialog_id=dialog.id,
                    seq_no=seq_no,
                    role=MessageRole.USER.value,
                    text=query.original_text,
                    telegram_message_id=None,
                    query_id=query.id,
                    created_at=now,
                )
                session.add(message)
                await session.flush()
                query.user_message_id = message.id
                query.context_before_seq = seq_no
                delivery = Delivery(
                    id=uuid.uuid4(),
                    query_id=query.id,
                    channel=DeliveryChannel.TELEGRAM_PRIVATE.value,
                    chat_id=dialog.telegram_chat_id,
                    placeholder_message_id=placeholder_message_id,
                    inline_message_id=None,
                    status=DeliveryStatus.PENDING.value,
                    attempt_count=0,
                    max_attempts=5,
                    lease_token=None,
                    lease_until=None,
                    next_attempt_at=now,
                    last_error_code=None,
                    created_at=now,
                    updated_at=now,
                    delivered_at=None,
                )
            else:
                inline_message_id = _inline_message_id(query)
                if inline_message_id is None:
                    raise ApiError(
                        409, "invalid_state", "Запрос не находится в состоянии подготовки"
                    )
                delivery = Delivery(
                    id=uuid.uuid4(),
                    query_id=query.id,
                    channel=DeliveryChannel.TELEGRAM_INLINE.value,
                    chat_id=None,
                    placeholder_message_id=None,
                    inline_message_id=inline_message_id,
                    status=DeliveryStatus.PENDING.value,
                    attempt_count=0,
                    max_attempts=5,
                    lease_token=None,
                    lease_until=None,
                    next_attempt_at=now,
                    last_error_code=None,
                    created_at=now,
                    updated_at=now,
                    delivered_at=None,
                )
            session.add(delivery)
            session.add(
                OutboxEvent(
                    id=uuid.uuid4(),
                    query_id=query.id,
                    event_type="rag.query.requested",
                    schema_version=1,
                    created_at=now,
                    next_publish_at=now,
                    publish_attempts=0,
                    published_at=None,
                    claim_token=None,
                    lease_until=None,
                    last_error_code=None,
                )
            )
            query.status = QueryStatus.ACCEPTED.value
            query.next_attempt_at = now
            await session.flush()
            return {"status": query.status}

        delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query.id))
        if delivery is None:
            raise ApiError(409, "invalid_state", "Запрос не находится в состоянии подготовки")
        if (
            query.mode == QueryMode.PRIVATE.value
            and placeholder_message_id != delivery.placeholder_message_id
        ):
            raise ApiError(409, "address_conflict", "Адрес доставки не совпадает")
        return {"status": query.status}


@router.get("/{query_id}")
async def get_query(
    query_id: uuid.UUID,
    _role: Annotated[
        Role,
        Depends(require_role(Role.BOT, Role.OPERATOR_READ)),
    ],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> dict[str, Any]:
    """Вернуть публичное состояние запроса без диагностики."""

    query = await session.get(Query, query_id)
    if query is None:
        raise ApiError(404, "query_not_found", "Запрос не найден")
    corpus = await session.get(CorpusVersion, query.corpus_version_id)
    if corpus is None:
        raise RuntimeError("query has no corpus version")
    result: dict[str, Any] = {
        "query_id": str(query.id),
        "mode": query.mode,
        "status": query.status,
        "corpus_version": corpus.version_label,
        "created_at": query.created_at,
        "finished_at": query.finished_at,
    }
    if query.status == QueryStatus.COMPLETED.value:
        completed = await build_completed_result(session, query, include_reason_code=True)
        result.update(
            {
                "outcome": completed["outcome"],
                "text": completed["text"],
                "reason_code": completed["reason_code"],
                "citations": completed["citations"],
            }
        )
    elif query.status == QueryStatus.FAILED.value:
        result["error_code"] = query.error_code
    return result
