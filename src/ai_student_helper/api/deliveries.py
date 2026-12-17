import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_student_helper.api.dependencies import Role, get_session, require_role
from ai_student_helper.api.errors import ApiError
from ai_student_helper.api.results import build_completed_result
from ai_student_helper.api.schemas import DeliveryClaimRequest, DeliveryReportRequest
from ai_student_helper.db.models import (
    Delivery,
    DeliveryChannel,
    DeliveryStatus,
    Dialog,
    Message,
    MessageRole,
    Query,
    QueryMode,
    QueryStatus,
)
from ai_student_helper.metrics import (
    observe_delivery_latency,
    observe_end_to_end_latency,
    record_delivery_attempt,
)

router = APIRouter(prefix="/v1/deliveries", tags=["deliveries"])

DELIVERY_LEASE_SECONDS = 60
DELIVERY_RETRY_DELAYS = (
    timedelta(seconds=10),
    timedelta(minutes=1),
    timedelta(minutes=5),
)


def retry_delay(attempt_count: int) -> timedelta:
    """Вернуть задержку следующей попытки доставки по лестнице 10с/1м/5м."""

    index = max(0, min(attempt_count - 1, len(DELIVERY_RETRY_DELAYS) - 1))
    return DELIVERY_RETRY_DELAYS[index]


async def _build_delivery_result(session: AsyncSession, query: Query) -> dict[str, Any]:
    if query.status == QueryStatus.FAILED.value:
        return {
            "query_status": QueryStatus.FAILED.value,
            "technical_failure": True,
        }
    if query.status != QueryStatus.COMPLETED.value:
        raise ApiError(500, "internal_error", "Внутренняя ошибка")
    completed = await build_completed_result(session, query, include_reason_code=False)
    return {
        "query_status": QueryStatus.COMPLETED.value,
        "outcome": completed["outcome"],
        "text": completed["text"],
        "citations": completed["citations"],
    }


@router.post("/claim")
async def claim_deliveries(
    payload: DeliveryClaimRequest,
    _role: Annotated[Role, Depends(require_role(Role.BOT))],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> dict[str, list[dict[str, Any]]]:
    """Захватить готовые или просроченные доставки с арендой."""

    now = datetime.now(UTC)
    failed_attempt_codes: list[str] = []
    items: list[dict[str, Any]] = []
    async with session.begin():
        statement = (
            select(Delivery)
            .where(
                or_(
                    (Delivery.status == DeliveryStatus.READY.value)
                    & (Delivery.next_attempt_at <= now),
                    (Delivery.status == DeliveryStatus.CLAIMED.value)
                    & or_(
                        Delivery.lease_until.is_(None),
                        Delivery.lease_until < now,
                    ),
                )
            )
            .order_by(Delivery.next_attempt_at, Delivery.created_at, Delivery.id)
            .limit(payload.limit)
            .with_for_update(skip_locked=True)
        )
        deliveries = list((await session.scalars(statement)).all())
        for delivery in deliveries:
            if delivery.attempt_count >= delivery.max_attempts:
                expired_claim = delivery.status == DeliveryStatus.CLAIMED.value
                error_code = "LEASE_EXPIRED" if expired_claim else "MAX_ATTEMPTS_EXCEEDED"
                delivery.status = DeliveryStatus.FAILED.value
                delivery.last_error_code = error_code
                delivery.lease_until = None
                delivery.updated_at = now
                failed_attempt_codes.append(error_code)
                continue
            query = await session.get(Query, delivery.query_id)
            if query is None:
                raise ApiError(500, "internal_error", "Внутренняя ошибка")
            lease_token = secrets.token_urlsafe(32)
            delivery.status = DeliveryStatus.CLAIMED.value
            delivery.attempt_count += 1
            delivery.lease_token = lease_token
            delivery.lease_until = now + timedelta(seconds=DELIVERY_LEASE_SECONDS)
            delivery.updated_at = now
            item: dict[str, Any] = {
                "delivery_id": str(delivery.id),
                "lease_token": lease_token,
                "channel": delivery.channel,
            }
            if delivery.channel == DeliveryChannel.TELEGRAM_PRIVATE.value:
                item["chat_id"] = delivery.chat_id
                item["placeholder_message_id"] = delivery.placeholder_message_id
            else:
                item["inline_message_id"] = delivery.inline_message_id
            item["result"] = await _build_delivery_result(session, query)
            items.append(item)
        await session.flush()
    for error_code in failed_attempt_codes:
        record_delivery_attempt("failed", error_code)
    return {"deliveries": items}


@router.post("/{delivery_id}/report")
async def report_delivery(
    delivery_id: uuid.UUID,
    payload: DeliveryReportRequest,
    _role: Annotated[Role, Depends(require_role(Role.BOT))],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> dict[str, str]:
    """Принять отчёт бота о результате редактирования сообщения."""

    now = datetime.now(UTC)
    metric_result: str | None = None
    metric_error: str | None = None
    attempt_seconds: float | None = None
    end_to_end_seconds: float | None = None
    async with session.begin():
        delivery = await session.scalar(
            select(Delivery).where(Delivery.id == delivery_id).with_for_update()
        )
        if delivery is None:
            raise ApiError(404, "delivery_not_found", "Доставка не найдена")
        if delivery.lease_token is None or not secrets.compare_digest(
            delivery.lease_token.encode("utf-8"),
            payload.lease_token.encode("utf-8"),
        ):
            raise ApiError(409, "stale_lease", "Аренда доставки устарела")

        if delivery.status in (
            DeliveryStatus.DELIVERED.value,
            DeliveryStatus.FAILED.value,
            DeliveryStatus.READY.value,
        ):
            return {"status": delivery.status}
        if delivery.status != DeliveryStatus.CLAIMED.value:
            raise ApiError(409, "stale_lease", "Аренда доставки устарела")

        attempt_seconds = max(0.0, (now - delivery.updated_at).total_seconds())
        if payload.status == "delivered":
            delivery.status = DeliveryStatus.DELIVERED.value
            delivery.delivered_at = now
            delivery.lease_until = None
            delivery.last_error_code = None
            delivery.updated_at = now
            query = await session.scalar(
                select(Query).where(Query.id == delivery.query_id).with_for_update()
            )
            if query is None:
                raise ApiError(500, "internal_error", "Внутренняя ошибка")
            end_to_end_seconds = max(0.0, (now - delivery.created_at).total_seconds())
            if (
                query.status == QueryStatus.COMPLETED.value
                and query.mode == QueryMode.PRIVATE.value
            ):
                completed = await build_completed_result(
                    session,
                    query,
                    include_reason_code=False,
                )
                existing_message = await session.scalar(
                    select(Message.id).where(
                        Message.query_id == query.id,
                        Message.role == MessageRole.ASSISTANT.value,
                    )
                )
                if existing_message is None:
                    if query.dialog_id is None:
                        raise ApiError(500, "internal_error", "Внутренняя ошибка")
                    dialog = await session.scalar(
                        select(Dialog).where(Dialog.id == query.dialog_id).with_for_update()
                    )
                    if dialog is None:
                        raise ApiError(500, "internal_error", "Внутренняя ошибка")
                    seq_no = dialog.last_seq_no + 1
                    dialog.last_seq_no = seq_no
                    dialog.updated_at = now
                    session.add(
                        Message(
                            id=uuid.uuid4(),
                            dialog_id=dialog.id,
                            seq_no=seq_no,
                            role=MessageRole.ASSISTANT.value,
                            text=completed["text"],
                            telegram_message_id=(
                                payload.telegram_message_id
                                if payload.telegram_message_id is not None
                                else delivery.placeholder_message_id
                            ),
                            query_id=query.id,
                            created_at=now,
                        )
                    )
            metric_result = "delivered"
            metric_error = None
        elif payload.status == "retry":
            if delivery.attempt_count >= delivery.max_attempts:
                delivery.status = DeliveryStatus.FAILED.value
                delivery.last_error_code = "MAX_ATTEMPTS_EXCEEDED"
                delivery.lease_until = None
                delivery.updated_at = now
                metric_result = "failed"
                metric_error = "MAX_ATTEMPTS_EXCEEDED"
            else:
                delivery.status = DeliveryStatus.READY.value
                delivery.next_attempt_at = now + retry_delay(delivery.attempt_count)
                delivery.last_error_code = payload.error_code
                delivery.lease_until = None
                delivery.updated_at = now
                metric_result = "retry"
                metric_error = payload.error_code
        else:
            delivery.status = DeliveryStatus.FAILED.value
            delivery.last_error_code = payload.error_code
            delivery.lease_until = None
            delivery.updated_at = now
            metric_result = "failed"
            metric_error = payload.error_code
        await session.flush()
        result_status = delivery.status
    if metric_result is not None:
        record_delivery_attempt(metric_result, metric_error)
        if attempt_seconds is not None:
            observe_delivery_latency(attempt_seconds)
        if end_to_end_seconds is not None:
            observe_end_to_end_latency(end_to_end_seconds)
    return {"status": result_status}
