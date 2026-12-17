import asyncio
import uuid
from datetime import UTC, datetime, timedelta

from aiogram.client.session.aiohttp import AiohttpSession
from sqlalchemy import select

from ai_student_helper.bot.app import create_bot
from ai_student_helper.bot.handlers import BUSY_TEXT, PLACEHOLDER_TEXT
from ai_student_helper.bot.telegram import (
    MessageNotModifiedError,
    TelegramPermanentError,
    TelegramTransientError,
)
from ai_student_helper.config import Settings
from ai_student_helper.db.models import (
    Delivery,
    Dialog,
    Message,
    OutboxEvent,
    Query,
)
from tests.api_helpers import mark_query_completed, mark_query_failed


async def fetch_queries(session_factory) -> list[Query]:
    async with session_factory() as session:
        return list((await session.scalars(select(Query))).all())


async def fetch_delivery(session_factory, query_id: uuid.UUID) -> Delivery:
    async with session_factory() as session:
        delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query_id))
        assert delivery is not None
        return delivery


async def fetch_messages(session_factory) -> list[Message]:
    async with session_factory() as session:
        return list((await session.scalars(select(Message).order_by(Message.seq_no))).all())


async def test_private_chat_full_delivery_flow(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory

    await service.handle_private_message(
        chat_id=100,
        user_id=100,
        message_id=42,
        text="Можно ли перенести пересдачу?",
    )

    assert len(gateway.sent) == 1
    placeholder = gateway.sent[0]
    assert placeholder["chat_id"] == 100
    assert placeholder["reply_to_message_id"] == 42
    assert placeholder["text"] == PLACEHOLDER_TEXT
    placeholder_id = placeholder["message_id"]

    queries = await fetch_queries(session_factory)
    assert len(queries) == 1
    query = queries[0]
    assert query.status == "accepted"
    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.status == "pending"
    assert delivery.placeholder_message_id == placeholder_id
    async with session_factory() as session:
        outbox = await session.scalar(select(OutboxEvent).where(OutboxEvent.query_id == query.id))
    assert outbox is not None
    messages = await fetch_messages(session_factory)
    assert [message.role for message in messages] == ["user"]

    await mark_query_completed(
        session_factory,
        query.id,
        text="Пересдачу можно перенести при наличии справки.",
    )
    processed = await service.process_pending_deliveries()

    assert processed == 1
    assert len(gateway.edits) == 1
    edit = gateway.edits[0]
    assert edit["chat_id"] == 100
    assert edit["message_id"] == placeholder_id
    assert edit["parse_mode"] == "HTML"
    assert "<b>Ответ</b>" in edit["text"]
    assert "Пересдачу можно перенести при наличии справки." in edit["text"]
    assert "<b>Источники</b>" in edit["text"]
    assert "<a href=" in edit["text"]
    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.status == "delivered"
    messages = await fetch_messages(session_factory)
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[1].text == "Пересдачу можно перенести при наличии справки."
    assert messages[1].telegram_message_id == placeholder_id
    async with session_factory() as session:
        dialog = await session.scalar(select(Dialog).where(Dialog.telegram_chat_id == 100))
    assert dialog is not None
    assert dialog.last_seq_no == 2

    assert await service.process_pending_deliveries() == 0
    assert len(gateway.edits) == 1


async def test_placeholder_send_is_retried_after_unknown_outcome(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    gateway.send_errors.append(TelegramTransientError("TELEGRAM_UNAVAILABLE"))

    await service.handle_private_message(
        chat_id=100,
        user_id=100,
        message_id=42,
        text="Вопрос",
    )

    assert gateway.send_attempts == 2
    assert len(gateway.sent) == 1
    queries = await fetch_queries(session_factory)
    assert len(queries) == 1
    assert queries[0].status == "accepted"
    delivery = await fetch_delivery(session_factory, queries[0].id)
    assert delivery.placeholder_message_id == gateway.sent[0]["message_id"]


async def test_dialog_busy_replies_without_creating_second_query(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory

    await service.handle_private_message(
        chat_id=100,
        user_id=100,
        message_id=42,
        text="Первый вопрос",
    )
    await service.handle_private_message(
        chat_id=100,
        user_id=100,
        message_id=43,
        text="Второй вопрос",
    )

    assert len(gateway.sent) == 2
    assert gateway.sent[1]["text"] == BUSY_TEXT
    assert gateway.sent[1]["reply_to_message_id"] == 43
    assert len(await fetch_queries(session_factory)) == 1


async def test_concurrent_messages_same_chat_are_sequential(bot_env) -> None:
    service = bot_env.service
    session_factory = bot_env.session_factory

    await asyncio.gather(
        service.handle_private_message(
            chat_id=100,
            user_id=100,
            message_id=42,
            text="Первый вопрос",
        ),
        service.handle_private_message(
            chat_id=100,
            user_id=100,
            message_id=43,
            text="Второй вопрос",
        ),
    )

    assert len(await fetch_queries(session_factory)) == 1
    busy_messages = [item for item in bot_env.gateway.sent if item["text"] == BUSY_TEXT]
    assert len(busy_messages) == 1


async def test_repeated_telegram_event_does_not_send_new_placeholder(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory

    for _ in range(2):
        await service.handle_private_message(
            chat_id=100,
            user_id=100,
            message_id=42,
            text="Можно ли перенести пересдачу?",
        )

    assert len(gateway.sent) == 1
    assert len(await fetch_queries(session_factory)) == 1
    assert len(await fetch_messages(session_factory)) == 1
    delivery = await fetch_delivery(session_factory, (await fetch_queries(session_factory))[0].id)
    assert delivery is not None


async def test_message_without_text_is_ignored(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory

    await service.handle_private_message(
        chat_id=100,
        user_id=100,
        message_id=42,
        text=None,
    )

    assert gateway.sent == []
    assert await fetch_queries(session_factory) == []


async def test_message_is_not_modified_counts_as_success(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    await service.handle_private_message(
        chat_id=100,
        user_id=100,
        message_id=42,
        text="Вопрос",
    )
    query = (await fetch_queries(session_factory))[0]
    await mark_query_completed(session_factory, query.id, text="Ответ")
    gateway.edit_errors.append(MessageNotModifiedError())

    await service.process_pending_deliveries()

    assert gateway.edit_attempts == 1
    assert gateway.edits == []
    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.status == "delivered"
    messages = await fetch_messages(session_factory)
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[1].text == "Ответ"


async def test_message_too_long_fails_delivery_without_truncation(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    await service.handle_private_message(
        chat_id=100,
        user_id=100,
        message_id=42,
        text="Вопрос",
    )
    query = (await fetch_queries(session_factory))[0]
    await mark_query_completed(session_factory, query.id, text="А" * 4100)

    await service.process_pending_deliveries()

    assert gateway.edit_attempts == 0
    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.status == "failed"
    assert delivery.last_error_code == "MESSAGE_TOO_LONG"
    messages = await fetch_messages(session_factory)
    assert [message.role for message in messages] == ["user"]


async def test_transient_edit_error_retries_delivery_without_new_answer(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    await service.handle_private_message(
        chat_id=100,
        user_id=100,
        message_id=42,
        text="Вопрос",
    )
    query = (await fetch_queries(session_factory))[0]
    await mark_query_completed(session_factory, query.id, text="Ответ")
    gateway.edit_errors.append(TelegramTransientError("TELEGRAM_UNAVAILABLE"))

    await service.process_pending_deliveries()

    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.status == "ready"
    assert delivery.last_error_code == "TELEGRAM_UNAVAILABLE"
    assert delivery.next_attempt_at is not None
    assert delivery.next_attempt_at > datetime.now(UTC)
    assert (await fetch_messages(session_factory))[-1].role == "user"

    async with session_factory() as session:
        async with session.begin():
            stored = await session.scalar(select(Delivery).where(Delivery.query_id == query.id))
            assert stored is not None
            stored.next_attempt_at = datetime.now(UTC) - timedelta(seconds=1)

    await service.process_pending_deliveries()

    assert gateway.edit_attempts == 2
    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.status == "delivered"
    messages = await fetch_messages(session_factory)
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[1].text == "Ответ"


async def test_permanent_edit_error_marks_only_delivery_failed(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    await service.handle_private_message(
        chat_id=100,
        user_id=100,
        message_id=42,
        text="Вопрос",
    )
    query = (await fetch_queries(session_factory))[0]
    await mark_query_completed(session_factory, query.id, text="Ответ")
    gateway.edit_errors.append(TelegramPermanentError("MESSAGE_NOT_FOUND"))

    await service.process_pending_deliveries()

    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.status == "failed"
    assert delivery.last_error_code == "MESSAGE_NOT_FOUND"
    queries = await fetch_queries(session_factory)
    assert queries[0].status == "completed"
    assert [message.role for message in await fetch_messages(session_factory)] == ["user"]
    assert await service.process_pending_deliveries() == 0


async def test_failed_query_sends_generic_technical_message(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    await service.handle_private_message(
        chat_id=100,
        user_id=100,
        message_id=42,
        text="Вопрос",
    )
    query = (await fetch_queries(session_factory))[0]
    await mark_query_failed(session_factory, query.id, error_code="MODEL_ERROR")

    await service.process_pending_deliveries()

    assert len(gateway.edits) == 1
    text = gateway.edits[0]["text"]
    assert "MODEL_ERROR" not in text
    assert "техническим" in text
    delivery = await fetch_delivery(session_factory, query.id)
    assert delivery.status == "delivered"
    assert [message.role for message in await fetch_messages(session_factory)] == ["user"]


async def test_create_bot_uses_optional_telegram_proxy() -> None:
    token = "123456789:AAFakeTokenFakeTokenFakeTokenFakeToken"
    proxy = "socks5://user:password@127.0.0.1:1080"
    proxied = create_bot(
        Settings(
            _env_file=None,
            telegram_bot_token=token,
            telegram_proxy_url=proxy,
        )
    )
    try:
        assert isinstance(proxied.session, AiohttpSession)
        assert proxied.session.proxy == proxy
    finally:
        await proxied.session.close()

    direct = create_bot(
        Settings(
            _env_file=None,
            telegram_bot_token=token,
            telegram_proxy_url="",
        )
    )
    try:
        assert isinstance(direct.session, AiohttpSession)
        assert direct.session.proxy is None
    finally:
        await direct.session.close()


async def test_delivery_loop_claims_ready_deliveries(bot_env) -> None:
    service = bot_env.service
    gateway = bot_env.gateway
    session_factory = bot_env.session_factory
    await service.handle_private_message(
        chat_id=100,
        user_id=100,
        message_id=42,
        text="Вопрос",
    )
    query = (await fetch_queries(session_factory))[0]
    await mark_query_completed(session_factory, query.id, text="Ответ")
    stop_event = asyncio.Event()
    task = asyncio.create_task(service.run_delivery_loop(stop_event))
    try:
        for _ in range(100):
            delivery = await fetch_delivery(session_factory, query.id)
            if delivery.status == "delivered":
                break
            await asyncio.sleep(0.01)
    finally:
        stop_event.set()
        await asyncio.wait_for(task, timeout=1.0)
    assert delivery.status == "delivered"
    assert len(gateway.edits) == 1
