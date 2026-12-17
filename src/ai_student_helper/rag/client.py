from dataclasses import dataclass
from typing import Protocol

import httpx
from gigachat import GigaChat
from gigachat.exceptions import (
    AuthenticationError,
    BadRequestError,
    ForbiddenError,
    GigaChatException,
    ModelNotSpecifiedError,
    NotFoundError,
    RequestEntityTooLargeError,
    UnprocessableEntityError,
)
from gigachat.models import Chat, Messages, MessagesRole

from ai_student_helper.config import Settings

PERMANENT_SDK_ERRORS = (
    AuthenticationError,
    BadRequestError,
    ForbiddenError,
    ModelNotSpecifiedError,
    NotFoundError,
    RequestEntityTooLargeError,
    UnprocessableEntityError,
)


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


class ModelTransientError(Exception):
    """Временная ошибка сервиса модели."""

    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


class ModelPermanentError(Exception):
    """Постоянная ошибка конфигурации или отсутствующей модели."""

    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


class ChatClient(Protocol):
    async def chat(self, *, model: str, messages: list[ChatMessage]) -> str: ...


class GigaChatClient:
    """Асинхронный адаптер официального SDK GigaChat для чата и генерации."""

    def __init__(self, settings: Settings) -> None:
        credentials = settings.resolved_gigachat_credentials or None
        ca_bundle = settings.gigachat_ca_bundle_file
        ca_bundle_file = str(ca_bundle) if ca_bundle is not None and ca_bundle.exists() else None
        self._client = GigaChat(
            base_url=settings.gigachat_base_url,
            credentials=credentials,
            scope=settings.gigachat_scope,
            ca_bundle_file=ca_bundle_file,
            verify_ssl_certs=settings.gigachat_verify_ssl_certs,
        )

    def _map_error(self, exc: Exception) -> ModelTransientError | ModelPermanentError:
        if isinstance(exc, PERMANENT_SDK_ERRORS):
            return ModelPermanentError("MODEL_UNAVAILABLE")
        if isinstance(
            exc,
            (GigaChatException, httpx.HTTPError, TimeoutError, ConnectionError),
        ):
            return ModelTransientError("MODEL_UNAVAILABLE")
        return ModelTransientError("MODEL_ERROR")

    async def chat(self, *, model: str, messages: list[ChatMessage]) -> str:
        payload = Chat(
            model=model,
            messages=[
                Messages(role=MessagesRole(message.role), content=message.content)
                for message in messages
            ],
        )
        try:
            response = await self._client.achat(payload)
        except Exception as exc:
            raise self._map_error(exc) from exc
        if not response.choices:
            raise ModelPermanentError("INVALID_MODEL_OUTPUT")
        content = response.choices[0].message.content
        return content or ""

    async def close(self) -> None:
        await self._client.aclose()
