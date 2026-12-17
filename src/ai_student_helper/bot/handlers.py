import asyncio
import logging
import uuid
from typing import Any

from ai_student_helper.bot.api_client import ApiTransportError, BotApiClient
from ai_student_helper.bot.render import (
    MAX_MESSAGE_LENGTH,
    render_answer,
    render_technical_failure,
    visible_text_length,
)
from ai_student_helper.bot.telegram import (
    EMPTY_INLINE_KEYBOARD,
    MessageNotModifiedError,
    TelegramGateway,
    TelegramPermanentError,
    TelegramTransientError,
    single_button_keyboard,
)
from ai_student_helper.logging import log_event

PLACEHOLDER_TEXT = "Вопрос принят. Ищу ответ в официальных документах…"
BUSY_TEXT = "Предыдущий вопрос ещё обрабатывается"
INLINE_CARD_TEXT = "Нажмите, чтобы получить ответ по официальным документам"
INLINE_WAITING_TEXT = "Ищу ответ…"
INLINE_PENDING_CALLBACK = "inline_pending"
INLINE_STATUS_PREFIX = "status:"
INLINE_PENDING_BUTTON_TEXT = "Получить ответ"
INLINE_STATUS_BUTTON_TEXT = "Статус"


class BotService:
    """Логика личного чата Telegram-бота и периодической доставки ответов."""

    def __init__(
        self,
        api_client: BotApiClient,
        telegram: TelegramGateway,
        *,
        claim_limit: int = 10,
        poll_interval: float = 2.0,
    ) -> None:
        self._api = api_client
        self._telegram = telegram
        self._claim_limit = claim_limit
        self._poll_interval = poll_interval
        self._chat_locks: dict[int, asyncio.Lock] = {}
        self._inline_owners: dict[str, int] = {}

    def _chat_lock(self, chat_id: int) -> asyncio.Lock:
        lock = self._chat_locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._chat_locks[chat_id] = lock
        return lock

    async def handle_private_message(
        self,
        *,
        chat_id: int,
        user_id: int,
        message_id: int,
        text: str | None,
    ) -> None:
        if text is None:
            return
        async with self._chat_lock(chat_id):
            await self._handle_private_locked(
                chat_id=chat_id,
                user_id=user_id,
                message_id=message_id,
                text=text,
            )

    async def _handle_private_locked(
        self,
        *,
        chat_id: int,
        user_id: int,
        message_id: int,
        text: str,
    ) -> None:
        payload = {
            "mode": "private",
            "text": text,
            "telegram": {
                "user_id": user_id,
                "chat_id": chat_id,
                "source_message_id": message_id,
            },
        }
        idempotency_key = f"telegram:private:{chat_id}:{message_id}"
        try:
            response = await self._api.create_query(payload, idempotency_key)
        except ApiTransportError:
            log_event(
                "bot.create_query_transport_error",
                level=logging.ERROR,
                error_code="API_UNAVAILABLE",
            )
            return
        if response.status_code == 409 and response.data.get("error_code") == "dialog_busy":
            await self._send_control_message(chat_id, BUSY_TEXT, reply_to_message_id=message_id)
            return
        if response.status_code not in (200, 202):
            log_event(
                "bot.create_query_failed",
                level=logging.ERROR,
                error_code=str(response.data.get("error_code") or "API_ERROR"),
            )
            return
        query_id = response.data.get("query_id")
        status = response.data.get("status")
        if not isinstance(query_id, str) or status != "preparing":
            return
        placeholder_message_id = await self._send_placeholder(chat_id, message_id)
        if placeholder_message_id is None:
            return
        try:
            ready = await self._api.ready_query(query_id, placeholder_message_id)
        except ApiTransportError:
            log_event(
                "bot.ready_transport_error",
                level=logging.ERROR,
                query_id=query_id,
                error_code="API_UNAVAILABLE",
            )
            return
        if ready.status_code != 200:
            log_event(
                "bot.ready_failed",
                level=logging.ERROR,
                query_id=query_id,
                error_code=str(ready.data.get("error_code") or "API_ERROR"),
            )

    async def _send_placeholder(self, chat_id: int, message_id: int) -> int | None:
        for attempt in range(2):
            try:
                return await self._telegram.send_message(
                    chat_id=chat_id,
                    text=PLACEHOLDER_TEXT,
                    reply_to_message_id=message_id,
                )
            except TelegramTransientError as exc:
                if attempt == 0:
                    continue
                log_event(
                    "bot.placeholder_failed",
                    level=logging.ERROR,
                    error_code=exc.error_code,
                )
                return None
            except TelegramPermanentError as exc:
                log_event(
                    "bot.placeholder_failed",
                    level=logging.ERROR,
                    error_code=exc.error_code,
                )
                return None
        return None

    async def _send_control_message(
        self,
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
    ) -> None:
        try:
            await self._telegram.send_message(
                chat_id=chat_id,
                text=text,
                reply_to_message_id=reply_to_message_id,
            )
        except (TelegramTransientError, TelegramPermanentError) as exc:
            log_event(
                "bot.control_message_failed",
                level=logging.ERROR,
                error_code=exc.error_code,
            )

    async def handle_chosen_inline_result(
        self,
        *,
        inline_message_id: str | None,
        user_id: int,
        result_id: str,
        query_text: str,
    ) -> None:
        if not inline_message_id:
            log_event(
                "bot.inline_missing_message_id",
                level=logging.WARNING,
                error_code="INLINE_MESSAGE_ID_MISSING",
            )
            return
        payload = {
            "mode": "inline",
            "text": query_text,
            "telegram": {
                "user_id": user_id,
                "result_id": result_id,
                "inline_message_id": inline_message_id,
            },
        }
        idempotency_key = f"telegram:inline:{inline_message_id}"
        try:
            response = await self._api.create_query(payload, idempotency_key)
        except ApiTransportError:
            log_event(
                "bot.inline_create_transport_error",
                level=logging.ERROR,
                error_code="API_UNAVAILABLE",
            )
            return
        if response.status_code not in (200, 202):
            log_event(
                "bot.inline_create_failed",
                level=logging.ERROR,
                error_code=str(response.data.get("error_code") or "API_ERROR"),
            )
            return
        query_id = response.data.get("query_id")
        status = response.data.get("status")
        if not isinstance(query_id, str):
            return
        owner = self._inline_owners.get(query_id)
        if owner is None:
            self._inline_owners[query_id] = user_id
        elif owner != user_id:
            log_event(
                "bot.inline_owner_conflict",
                level=logging.WARNING,
                query_id=query_id,
                error_code="INLINE_OWNER_CONFLICT",
            )
            return
        if status != "preparing":
            return
        keyboard = single_button_keyboard(
            INLINE_STATUS_BUTTON_TEXT,
            f"{INLINE_STATUS_PREFIX}{query_id}",
        )
        try:
            await self._telegram.edit_message_text(
                inline_message_id=inline_message_id,
                text=INLINE_WAITING_TEXT,
                parse_mode="HTML",
                reply_markup=keyboard,
            )
        except MessageNotModifiedError:
            pass
        except (TelegramTransientError, TelegramPermanentError) as exc:
            log_event(
                "bot.inline_waiting_edit_failed",
                level=logging.ERROR,
                query_id=query_id,
                error_code=exc.error_code,
            )
            return
        try:
            ready = await self._api.ready_query(query_id)
        except ApiTransportError:
            log_event(
                "bot.inline_ready_transport_error",
                level=logging.ERROR,
                query_id=query_id,
                error_code="API_UNAVAILABLE",
            )
            return
        if ready.status_code != 200:
            log_event(
                "bot.inline_ready_failed",
                level=logging.ERROR,
                query_id=query_id,
                error_code=str(ready.data.get("error_code") or "API_ERROR"),
            )

    async def handle_callback_query(
        self,
        *,
        callback_query_id: str,
        user_id: int,
        data: str | None,
    ) -> None:
        if not data:
            await self._answer_callback(callback_query_id, "")
            return
        if data == INLINE_PENDING_CALLBACK:
            await self._answer_callback(callback_query_id, "Ответ ещё готовится")
            return
        if not data.startswith(INLINE_STATUS_PREFIX):
            await self._answer_callback(callback_query_id, "")
            return
        raw_query_id = data[len(INLINE_STATUS_PREFIX) :]
        try:
            query_id = str(uuid.UUID(raw_query_id))
        except ValueError:
            await self._answer_callback(callback_query_id, "Некорректный статус")
            return
        owner = self._inline_owners.get(query_id)
        if owner != user_id:
            log_event(
                "bot.inline_status_denied",
                level=logging.WARNING,
                query_id=query_id,
                error_code="INLINE_ACCESS_DENIED",
            )
            await self._answer_callback(callback_query_id, "Нет доступа")
            return
        try:
            response = await self._api.get_query(query_id)
        except ApiTransportError:
            log_event(
                "bot.inline_status_transport_error",
                level=logging.ERROR,
                query_id=query_id,
                error_code="API_UNAVAILABLE",
            )
            await self._answer_callback(callback_query_id, "Статус временно недоступен")
            return
        if response.status_code != 200:
            await self._answer_callback(callback_query_id, "Статус временно недоступен")
            return
        await self._answer_callback(callback_query_id, self._status_text(response.data))

    async def _answer_callback(self, callback_query_id: str, text: str) -> None:
        try:
            await self._telegram.answer_callback_query(callback_query_id, text)
        except (TelegramTransientError, TelegramPermanentError) as exc:
            log_event(
                "bot.callback_answer_failed",
                level=logging.WARNING,
                error_code=exc.error_code,
            )

    def _status_text(self, data: dict[str, Any]) -> str:
        status = data.get("status")
        if status == "completed":
            return "Ответ готов"
        if status == "failed":
            return "Не удалось получить ответ"
        return "Ответ ещё готовится"

    async def process_pending_deliveries(self) -> int:
        try:
            response = await self._api.claim_deliveries(self._claim_limit)
        except ApiTransportError:
            log_event(
                "bot.claim_transport_error",
                level=logging.ERROR,
                error_code="API_UNAVAILABLE",
            )
            return 0
        if response.status_code != 200:
            log_event(
                "bot.claim_failed",
                level=logging.ERROR,
                error_code=str(response.data.get("error_code") or "API_ERROR"),
            )
            return 0
        deliveries = response.data.get("deliveries")
        if not isinstance(deliveries, list):
            return 0
        for item in deliveries:
            if not isinstance(item, dict):
                continue
            try:
                await self._process_delivery(item)
            except Exception:
                log_event(
                    "bot.delivery_processing_failed",
                    level=logging.ERROR,
                    delivery_id=str(item.get("delivery_id") or ""),
                    error_code="DELIVERY_PROCESSING_FAILED",
                )
        return len(deliveries)

    async def _process_delivery(self, item: dict[str, Any]) -> None:
        delivery_id = str(item.get("delivery_id") or "")
        lease_token = str(item.get("lease_token") or "")
        channel = item.get("channel")
        chat_id = item.get("chat_id")
        placeholder_message_id = item.get("placeholder_message_id")
        inline_message_id = item.get("inline_message_id")
        if channel == "telegram_private":
            if not isinstance(chat_id, int) or not isinstance(placeholder_message_id, int):
                await self._report(
                    delivery_id,
                    lease_token,
                    status="failed",
                    error_code="INVALID_DELIVERY_ADDRESS",
                )
                return
        elif channel == "telegram_inline":
            if not isinstance(inline_message_id, str) or not inline_message_id:
                await self._report(
                    delivery_id,
                    lease_token,
                    status="failed",
                    error_code="INVALID_DELIVERY_ADDRESS",
                )
                return
        else:
            log_event(
                "bot.unsupported_delivery_channel",
                level=logging.WARNING,
                delivery_id=delivery_id,
                error_code="UNSUPPORTED_CHANNEL",
            )
            return
        result = item.get("result")
        if not isinstance(result, dict):
            await self._report(
                delivery_id,
                lease_token,
                status="failed",
                error_code="INVALID_DELIVERY_RESULT",
            )
            return
        if result.get("technical_failure") is True or result.get("query_status") == "failed":
            html_text = render_technical_failure()
        else:
            try:
                html_text = render_answer(result)
            except ValueError:
                await self._report(
                    delivery_id,
                    lease_token,
                    status="failed",
                    error_code="INVALID_DELIVERY_RESULT",
                )
                return
        if visible_text_length(html_text) > MAX_MESSAGE_LENGTH:
            await self._report(
                delivery_id,
                lease_token,
                status="failed",
                error_code="MESSAGE_TOO_LONG",
            )
            return
        telegram_message_id = placeholder_message_id if channel == "telegram_private" else None
        try:
            if channel == "telegram_private":
                await self._telegram.edit_message_text(
                    chat_id=chat_id,
                    message_id=placeholder_message_id,
                    text=html_text,
                    parse_mode="HTML",
                )
            else:
                await self._telegram.edit_message_text(
                    inline_message_id=inline_message_id,
                    text=html_text,
                    parse_mode="HTML",
                    reply_markup=EMPTY_INLINE_KEYBOARD,
                )
        except MessageNotModifiedError:
            await self._report(
                delivery_id,
                lease_token,
                status="delivered",
                telegram_message_id=telegram_message_id,
            )
        except TelegramTransientError as exc:
            await self._report(
                delivery_id,
                lease_token,
                status="retry",
                error_code=exc.error_code,
            )
        except TelegramPermanentError as exc:
            await self._report(
                delivery_id,
                lease_token,
                status="failed",
                error_code=exc.error_code,
            )
        else:
            await self._report(
                delivery_id,
                lease_token,
                status="delivered",
                telegram_message_id=telegram_message_id,
            )

    async def _report(
        self,
        delivery_id: str,
        lease_token: str,
        *,
        status: str,
        error_code: str | None = None,
        telegram_message_id: int | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "lease_token": lease_token,
            "status": status,
        }
        if error_code is not None:
            payload["error_code"] = error_code
        if telegram_message_id is not None:
            payload["telegram_message_id"] = telegram_message_id
        try:
            response = await self._api.report_delivery(delivery_id, payload)
        except ApiTransportError:
            log_event(
                "bot.report_transport_error",
                level=logging.ERROR,
                delivery_id=delivery_id,
                error_code="API_UNAVAILABLE",
            )
            return
        if response.status_code not in (200, 409):
            log_event(
                "bot.report_failed",
                level=logging.ERROR,
                delivery_id=delivery_id,
                error_code=str(response.data.get("error_code") or "API_ERROR"),
            )
        elif response.status_code == 409:
            log_event(
                "bot.report_stale_lease",
                level=logging.WARNING,
                delivery_id=delivery_id,
                error_code=str(response.data.get("error_code") or "stale_lease"),
            )

    async def run_delivery_loop(self, stop_event: asyncio.Event | None = None) -> None:
        while stop_event is None or not stop_event.is_set():
            try:
                await self.process_pending_deliveries()
            except Exception:
                log_event(
                    "bot.delivery_loop_error",
                    level=logging.ERROR,
                    error_code="DELIVERY_LOOP_FAILED",
                )
            if stop_event is None:
                await asyncio.sleep(self._poll_interval)
            else:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=self._poll_interval)
                except TimeoutError:
                    pass
