import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from enum import StrEnum
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from ai_student_helper.api.errors import ApiError
from ai_student_helper.config import Settings


class Role(StrEnum):
    BOT = "bot"
    OPERATOR_READ = "operator_read"


def get_settings(request: Request) -> Settings:
    """Вернуть настройки приложения из состояния FastAPI."""

    return request.app.state.settings


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Открыть асинхронную сессию БД на время обработки запроса."""

    async with request.app.state.session_factory() as session:
        yield session


def resolve_role(authorization: str | None, settings: Settings) -> Role | None:
    """Определить роль по заголовку Authorization за постоянное время сравнения."""

    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization[len("Bearer ") :]
    if not token:
        return None
    token_bytes = token.encode("utf-8")
    is_bot = bool(settings.bot_api_token) and secrets.compare_digest(
        token_bytes,
        settings.bot_api_token.encode("utf-8"),
    )
    is_operator = bool(settings.operator_api_token) and secrets.compare_digest(
        token_bytes,
        settings.operator_api_token.encode("utf-8"),
    )
    if is_bot:
        return Role.BOT
    if is_operator:
        return Role.OPERATOR_READ
    return None


async def get_auth_role(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> Role:
    """Требовать валидный токен и вернуть роль вызывающего сервиса."""

    role = resolve_role(request.headers.get("authorization"), settings)
    if role is None:
        raise ApiError(401, "unauthorized", "Требуется аутентификация")
    return role


def require_role(*allowed_roles: Role) -> Callable[..., Awaitable[Role]]:
    """Собрать зависимость, проверяющую допустимую роль."""

    async def guard(role: Annotated[Role, Depends(get_auth_role)]) -> Role:
        if role not in allowed_roles:
            raise ApiError(403, "forbidden", "Недостаточно прав")
        return role

    return guard
