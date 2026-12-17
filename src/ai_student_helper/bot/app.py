import asyncio

from aiogram import Bot, Dispatcher, F
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.types import (
    CallbackQuery,
    ChosenInlineResult,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InlineQuery,
    InlineQueryResultArticle,
    InputTextMessageContent,
    Message,
)

from ai_student_helper.bot.api_client import BotApiClient
from ai_student_helper.bot.handlers import (
    INLINE_CARD_TEXT,
    INLINE_PENDING_BUTTON_TEXT,
    INLINE_PENDING_CALLBACK,
    BotService,
)
from ai_student_helper.bot.telegram import AiogramTelegramGateway
from ai_student_helper.config import Settings, get_settings
from ai_student_helper.logging import configure_logging


def build_inline_results() -> list[InlineQueryResultArticle]:
    """Собрать inline-карточку без обращения к FastAPI."""

    return [
        InlineQueryResultArticle(
            id="official-answer-card",
            title="Ответ по официальным документам",
            description=INLINE_CARD_TEXT,
            input_message_content=InputTextMessageContent(
                message_text=INLINE_CARD_TEXT,
            ),
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text=INLINE_PENDING_BUTTON_TEXT,
                            callback_data=INLINE_PENDING_CALLBACK,
                        )
                    ]
                ]
            ),
        )
    ]


def create_dispatcher(service: BotService) -> Dispatcher:
    """Создать aiogram Dispatcher с обработчиками чата и inline-режима."""

    dispatcher = Dispatcher()

    @dispatcher.message(F.chat.type == "private")
    async def handle_private_message(message: Message) -> None:
        if message.text is None:
            return
        user_id = message.from_user.id if message.from_user else message.chat.id
        await service.handle_private_message(
            chat_id=message.chat.id,
            user_id=user_id,
            message_id=message.message_id,
            text=message.text,
        )

    @dispatcher.inline_query()
    async def handle_inline_query(inline_query: InlineQuery) -> None:
        await inline_query.answer(results=build_inline_results(), cache_time=0)

    @dispatcher.chosen_inline_result()
    async def handle_chosen_inline_result(chosen: ChosenInlineResult) -> None:
        await service.handle_chosen_inline_result(
            inline_message_id=chosen.inline_message_id,
            user_id=chosen.from_user.id,
            result_id=chosen.result_id,
            query_text=chosen.query,
        )

    @dispatcher.callback_query()
    async def handle_callback_query(callback_query: CallbackQuery) -> None:
        await service.handle_callback_query(
            callback_query_id=callback_query.id,
            user_id=callback_query.from_user.id,
            data=callback_query.data,
        )

    return dispatcher


def create_bot(settings: Settings) -> Bot:
    """Создать Telegram-бота с необязательным proxy для Telegram Bot API."""

    session = (
        AiohttpSession(proxy=settings.telegram_proxy_url.strip())
        if settings.telegram_proxy_url.strip()
        else None
    )
    return Bot(token=settings.telegram_bot_token, session=session)


async def run_bot(settings: Settings) -> None:
    """Запустить long polling и периодический claim доставок."""

    api_client = BotApiClient(settings.api_base_url, settings.bot_api_token)
    bot = create_bot(settings)
    service = BotService(
        api_client,
        AiogramTelegramGateway(bot),
        claim_limit=settings.bot_claim_limit,
        poll_interval=settings.bot_delivery_poll_interval,
    )
    dispatcher = create_dispatcher(service)
    delivery_task = asyncio.create_task(service.run_delivery_loop())
    try:
        await dispatcher.start_polling(bot)
    finally:
        delivery_task.cancel()
        try:
            await delivery_task
        except asyncio.CancelledError:
            pass
        await api_client.close()
        await bot.session.close()


def main() -> None:
    """Точка входа Telegram-бота."""

    settings = get_settings()
    configure_logging("bot", settings.log_level)
    asyncio.run(run_bot(settings))
