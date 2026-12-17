from typing import Any


class FakeTelegramGateway:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.edits: list[dict[str, Any]] = []
        self.callback_answers: list[dict[str, Any]] = []
        self.send_errors: list[Exception | None] = []
        self.edit_errors: list[Exception | None] = []
        self.callback_errors: list[Exception | None] = []
        self.send_attempts = 0
        self.edit_attempts = 0
        self.callback_attempts = 0
        self.next_message_id = 1000

    async def send_message(
        self,
        *,
        chat_id: int,
        text: str,
        reply_to_message_id: int | None = None,
        parse_mode: str | None = None,
        reply_markup: Any | None = None,
    ) -> int:
        self.send_attempts += 1
        if self.send_errors:
            error = self.send_errors.pop(0)
            if error is not None:
                raise error
        self.next_message_id += 1
        self.sent.append(
            {
                "chat_id": chat_id,
                "message_id": self.next_message_id,
                "text": text,
                "reply_to_message_id": reply_to_message_id,
                "parse_mode": parse_mode,
                "reply_markup": reply_markup,
            }
        )
        return self.next_message_id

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
        self.edit_attempts += 1
        if self.edit_errors:
            error = self.edit_errors.pop(0)
            if error is not None:
                raise error
        self.edits.append(
            {
                "chat_id": chat_id,
                "message_id": message_id,
                "inline_message_id": inline_message_id,
                "text": text,
                "parse_mode": parse_mode,
                "reply_markup": reply_markup,
            }
        )

    async def answer_callback_query(
        self,
        callback_query_id: str,
        text: str,
        show_alert: bool = False,
    ) -> None:
        self.callback_attempts += 1
        if self.callback_errors:
            error = self.callback_errors.pop(0)
            if error is not None:
                raise error
        self.callback_answers.append(
            {
                "callback_query_id": callback_query_id,
                "text": text,
                "show_alert": show_alert,
            }
        )
