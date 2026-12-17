from dataclasses import dataclass
from typing import Any, Protocol

from aiogram import Bot
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramEntityTooLarge,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup


@dataclass(frozen=True)
class InlineButton:
    text: str
    callback_data: str


@dataclass(frozen=True)
class InlineKeyboard:
    rows: tuple[tuple[InlineButton, ...], ...]


def single_button_keyboard(text: str, callback_data: str) -> InlineKeyboard:
    """Собрать однорядную inline-клавиатуру для карточки или статуса."""

    return InlineKeyboard(rows=((InlineButton(text=text, callback_data=callback_data),),))


EMPTY_INLINE_KEYBOARD = InlineKeyboard(rows=())


class TelegramTransientError(Exception):
    """Временная ошибка Telegram, допускающая повтор доставки."""

    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


class TelegramPermanentError(Exception):
    """Постоянная ошибка Telegram для конкретной доставки."""

    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


class MessageNotModifiedError(Exception):
    """Telegram сообщил, что редактируемый текст не изменился."""


class TelegramGateway(Protocol):
    async def send_message(
        self,
        *,
        chat_id: int,
        text: str,
        reply_to_message_id: int | None = None,
        parse_mode: str | None = None,
        reply_markup: Any | None = None,
    ) -> int: ...

    async def edit_message_text(
        self,
        *,
        chat_id: int | None = None,
        message_id: int | None = None,
        inline_message_id: str | None = None,
        text: str,
        parse_mode: str | None = None,
        reply_markup: Any | None = None,
    ) -> None: ...

    async def answer_callback_query(
        self,
        callback_query_id: str,
        text: str,
        show_alert: bool = False,
    ) -> None: ...


def map_telegram_error(exc: Exception) -> Exception:
    """Преобразовать исключение aiogram в ошибку временного или постоянного типа."""

    if isinstance(exc, TelegramEntityTooLarge):
        return TelegramPermanentError("MESSAGE_TOO_LONG")
    if isinstance(exc, TelegramBadRequest):
        lower = str(exc).lower()
        if "message is not modified" in lower:
            return MessageNotModifiedError()
        if "message to edit not found" in lower:
            return TelegramPermanentError("MESSAGE_NOT_FOUND")
        if "chat not found" in lower:
            return TelegramPermanentError("CHAT_NOT_FOUND")
        if "bot was blocked" in lower or "bot was kicked" in lower:
            return TelegramPermanentError("BOT_BLOCKED")
        return TelegramPermanentError("TELEGRAM_BAD_REQUEST")
    if isinstance(exc, TelegramForbiddenError):
        lower = str(exc).lower()
        if "blocked" in lower:
            return TelegramPermanentError("BOT_BLOCKED")
        if "chat not found" in lower:
            return TelegramPermanentError("CHAT_NOT_FOUND")
        return TelegramPermanentError("TELEGRAM_FORBIDDEN")
    if isinstance(exc, TelegramRetryAfter):
        return TelegramTransientError("TELEGRAM_RETRY_AFTER")
    if isinstance(exc, (TelegramNetworkError, TelegramServerError, TimeoutError, OSError)):
        return TelegramTransientError("TELEGRAM_UNAVAILABLE")
    if isinstance(exc, TelegramAPIError):
        return TelegramTransientError("TELEGRAM_API_ERROR")
    return TelegramTransientError("TELEGRAM_ERROR")


def _to_aiogram_markup(reply_markup: Any | None) -> Any | None:
    if isinstance(reply_markup, InlineKeyboard):
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text=button.text,
                        callback_data=button.callback_data,
                    )
                    for button in row
                ]
                for row in reply_markup.rows
            ]
        )
    return reply_markup


class AiogramTelegramGateway:
    """Адаптер Telegram Bot API через aiogram."""

    def __init__(self, bot: Bot) -> None:
        self._bot = bot

    async def send_message(
        self,
        *,
        chat_id: int,
        text: str,
        reply_to_message_id: int | None = None,
        parse_mode: str | None = None,
        reply_markup: Any | None = None,
    ) -> int:
        try:
            message = await self._bot.send_message(
                chat_id=chat_id,
                text=text,
                parse_mode=parse_mode,
                reply_to_message_id=reply_to_message_id,
                reply_markup=_to_aiogram_markup(reply_markup),
            )
        except Exception as exc:
            raise map_telegram_error(exc) from exc
        return message.message_id

    async def edit_message_text(
        self,
        *,
        chat_id: int | None = None,
        message_id: int | None = None,
        inline_message_id: str | None = None,
        text: str,
        parse_mode: str | None = None,
        reply_markup: Any | None = None,
    ) -> None:
        try:
            await self._bot.edit_message_text(
                text=text,
                chat_id=chat_id,
                message_id=message_id,
                inline_message_id=inline_message_id,
                parse_mode=parse_mode,
                reply_markup=_to_aiogram_markup(reply_markup),
            )
        except Exception as exc:
            raise map_telegram_error(exc) from exc

    async def answer_callback_query(
        self,
        callback_query_id: str,
        text: str,
        show_alert: bool = False,
    ) -> None:
        try:
            await self._bot.answer_callback_query(
                callback_query_id=callback_query_id,
                text=text,
                show_alert=show_alert,
            )
        except Exception as exc:
            raise map_telegram_error(exc) from exc
