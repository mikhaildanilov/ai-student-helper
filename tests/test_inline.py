import io
import json
import logging
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from ai_student_helper.bot.app import build_inline_results
from ai_student_helper.bot.handlers import (
    INLINE_CARD_TEXT,
    INLINE_PENDING_CALLBACK,
    INLINE_STATUS_PREFIX,
    INLINE_WAITING_TEXT,
)
from ai_student_helper.bot.telegram import (
    EMPTY_INLINE_KEYBOARD,
    TelegramPermanentError,
    TelegramTransientError,
)
from ai_student_helper.db.models import (
    Delivery,
    Dialog,
    Message,
    OutboxEvent,
    Query,
)
from ai_student_helper.logging import configure_logging
from tests.api_helpers import mark_query_completed, mark_query_failed


async def fetch_queries(session_factory) -> list[Query]:
    async with session_factory() as session:
        return list((await session.scalars(select(Query))).all())


async def fetch_delivery(session_factory, query_id: uuid.UUID) -> Delivery:
    async with session_factory() as session:
        delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query_id))
        assert delivery is not None
        return delivery


async def fetch_outbox(session_factory, query_id: uuid.UUID) -> list[OutboxEvent]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(select(OutboxEvent).where(OutboxEvent.query_id == query_id))
            ).all()
        )


async def fetch_messages(session_factory) -> list[Message]:
    async with session_factory() as session:
        return list((await session.scalars(select(Message))).all())


async def fetch_dialogs(session_factory) -> list[Dialog]:
    async with session_factory() as session:
        return list((await session.scalars(select(Dialog))).all())


def test_inline_query_card_contains_required_text_and_keyboard() -> None:
    results = build_inline_results()

    assert len(results) == 1
    result = results[0]
    assert result.input_message_content.message_text == INLINE_CARD_TEXT
    keyboard = result.reply_markup.inline_keyboard
    assert len(keyboard) == 1
    assert len(keyboard[0]) == 1
    assert keyboard[0][0].callback_data == INLINE_PENDING_CALLBACK
    assert "?" not in result.input_message_content.message_text


async def test_chosen_inline_result_creates_inline_query_and_ready(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory

    await service.handle_chosen_inline_result(
        inline_message_id="inline-msg-1",
        user_id=100,
        result_id="result-1",
        query_text="Можно ли перенести пересдачу?",
    )

    assert len(gateway.edits) == 1
    edit = gateway.edits[0]
    assert edit["inline_message_id"] == "inline-msg-1"
    assert edit["text"] == INLINE_WAITING_TEXT
    keyboard = edit["reply_markup"]
    assert keyboard.rows[0][0].callback_data.startswith(INLINE_STATUS_PREFIX)

    queries = await fetch_queries(session_factory)
    assert len(queries) == 1
    query = queries[0]
    assert query.mode == "inline"
    assert query.status == "accepted"
    assert query.dialog_id is None
    assert query.user_message_id is None
    assert keyboard.rows[0][0].callback_data == f"status:{query.id}"
    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.channel == "telegram_inline"
    assert delivery.inline_message_id == "inline-msg-1"
    assert delivery.chat_id is None
    assert delivery.placeholder_message_id is None
    assert len(await fetch_outbox(session_factory, query.id)) == 1
    assert await fetch_messages(session_factory) == []
    assert await fetch_dialogs(session_factory) == []


async def test_chosen_inline_result_without_inline_message_id_creates_nothing(
    bot_env,
) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    stream = io.StringIO()
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    configure_logging("bot", stream=stream)
    try:
        await service.handle_chosen_inline_result(
            inline_message_id=None,
            user_id=100,
            result_id="result-1",
            query_text="Вопрос",
        )
    finally:
        root.handlers.clear()
        root.handlers.extend(handlers)
        root.setLevel(level)

    assert await fetch_queries(session_factory) == []
    assert gateway.edits == []
    log_events = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    assert any(
        entry["event"] == "bot.inline_missing_message_id"
        and entry["error_code"] == "INLINE_MESSAGE_ID_MISSING"
        and entry["service"] == "bot"
        for entry in log_events
    )


@pytest.mark.parametrize(
    "error",
    [
        TelegramTransientError("TELEGRAM_UNAVAILABLE"),
        TelegramPermanentError("MESSAGE_NOT_FOUND"),
    ],
)
async def test_inline_edit_failure_keeps_query_preparing(bot_env, error) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    gateway.edit_errors.append(error)

    await service.handle_chosen_inline_result(
        inline_message_id="inline-msg-1",
        user_id=100,
        result_id="result-1",
        query_text="Вопрос",
    )

    queries = await fetch_queries(session_factory)
    assert len(queries) == 1
    assert queries[0].status == "preparing"
    assert gateway.edit_attempts == 1
    async with session_factory() as session:
        delivery = await session.scalar(select(Delivery).where(Delivery.query_id == queries[0].id))
    assert delivery is None
    assert await fetch_outbox(session_factory, queries[0].id) == []


async def test_repeated_chosen_inline_event_does_not_overwrite_ready_card(
    bot_env,
) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    await service.handle_chosen_inline_result(
        inline_message_id="inline-msg-1",
        user_id=100,
        result_id="result-1",
        query_text="Можно ли перенести пересдачу?",
    )
    query = (await fetch_queries(session_factory))[0]

    await service.handle_chosen_inline_result(
        inline_message_id="inline-msg-1",
        user_id=100,
        result_id="result-1",
        query_text="Можно ли перенести пересдачу?",
    )
    assert len(gateway.edits) == 1

    await mark_query_completed(session_factory, query.id, text="Ответ по документу")
    await service.process_pending_deliveries()

    assert len(gateway.edits) == 2
    final_edit = gateway.edits[1]
    assert final_edit["inline_message_id"] == "inline-msg-1"
    assert final_edit["reply_markup"] == EMPTY_INLINE_KEYBOARD
    assert final_edit["parse_mode"] == "HTML"
    assert "Ответ по документу" in final_edit["text"]
    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.status == "delivered"

    await service.handle_chosen_inline_result(
        inline_message_id="inline-msg-1",
        user_id=100,
        result_id="result-1",
        query_text="Можно ли перенести пересдачу?",
    )

    assert len(gateway.edits) == 2
    assert gateway.edits[-1]["text"] == final_edit["text"]
    assert len(await fetch_queries(session_factory)) == 1
    assert len(await fetch_outbox(session_factory, query.id)) == 1
    assert await fetch_messages(session_factory) == []
    assert await fetch_dialogs(session_factory) == []


async def test_inline_transient_delivery_error_retries_same_card(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    await service.handle_chosen_inline_result(
        inline_message_id="inline-msg-1",
        user_id=100,
        result_id="result-1",
        query_text="Вопрос",
    )
    query = (await fetch_queries(session_factory))[0]
    await mark_query_completed(session_factory, query.id, text="Ответ")
    gateway.edit_errors.append(TelegramTransientError("TELEGRAM_UNAVAILABLE"))

    await service.process_pending_deliveries()

    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.status == "ready"
    assert delivery.last_error_code == "TELEGRAM_UNAVAILABLE"
    async with session_factory() as session:
        async with session.begin():
            stored = await session.scalar(select(Delivery).where(Delivery.query_id == query.id))
            assert stored is not None
            stored.next_attempt_at = datetime.now(UTC) - timedelta(seconds=1)

    await service.process_pending_deliveries()

    assert gateway.edit_attempts == 3
    final_edit = gateway.edits[-1]
    assert final_edit["inline_message_id"] == "inline-msg-1"
    assert final_edit["reply_markup"] == EMPTY_INLINE_KEYBOARD
    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.status == "delivered"
    assert await fetch_messages(session_factory) == []


async def test_status_callback_checks_owner_and_reports_status(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    await service.handle_chosen_inline_result(
        inline_message_id="inline-msg-1",
        user_id=100,
        result_id="result-1",
        query_text="Вопрос",
    )
    query = (await fetch_queries(session_factory))[0]

    await service.handle_callback_query(
        callback_query_id="cb-1",
        user_id=100,
        data=f"status:{query.id}",
    )
    assert gateway.callback_answers[-1] == {
        "callback_query_id": "cb-1",
        "text": "Ответ ещё готовится",
        "show_alert": False,
    }

    await mark_query_completed(session_factory, query.id, text="Ответ")
    await service.handle_callback_query(
        callback_query_id="cb-2",
        user_id=100,
        data=f"status:{query.id}",
    )
    assert gateway.callback_answers[-1]["text"] == "Ответ готов"

    await service.handle_callback_query(
        callback_query_id="cb-3",
        user_id=999,
        data=f"status:{query.id}",
    )
    assert gateway.callback_answers[-1]["text"] == "Нет доступа"

    await service.handle_callback_query(
        callback_query_id="cb-4",
        user_id=100,
        data="status:not-a-uuid",
    )
    assert gateway.callback_answers[-1]["text"] == "Некорректный статус"

    await service.handle_callback_query(
        callback_query_id="cb-5",
        user_id=100,
        data=INLINE_PENDING_CALLBACK,
    )
    assert gateway.callback_answers[-1]["text"] == "Ответ ещё готовится"


async def test_status_callback_reports_failed_query(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    await service.handle_chosen_inline_result(
        inline_message_id="inline-msg-2",
        user_id=100,
        result_id="result-1",
        query_text="Вопрос",
    )
    query = (await fetch_queries(session_factory))[0]
    await mark_query_failed(session_factory, query.id, error_code="MODEL_ERROR")

    await service.handle_callback_query(
        callback_query_id="cb-1",
        user_id=100,
        data=f"status:{query.id}",
    )

    assert gateway.callback_answers[-1]["text"] == "Не удалось получить ответ"
