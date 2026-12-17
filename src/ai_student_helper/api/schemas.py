from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_QUERY_TEXT_LENGTH = 4096


class TelegramPrivate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: int
    chat_id: int
    source_message_id: int


class TelegramInline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: int
    result_id: str = Field(min_length=1)
    inline_message_id: str = Field(min_length=1)


class CreateQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["private", "inline"]
    text: str
    telegram: TelegramPrivate | TelegramInline

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Текст вопроса не должен быть пустым")
        if len(trimmed) > MAX_QUERY_TEXT_LENGTH:
            raise ValueError("Текст вопроса слишком длинный")
        return value

    @model_validator(mode="after")
    def validate_telegram_block(self) -> "CreateQueryRequest":
        if self.mode == "private" and not isinstance(self.telegram, TelegramPrivate):
            raise ValueError("Для private требуется блок telegram с chat_id и source_message_id")
        if self.mode == "inline" and not isinstance(self.telegram, TelegramInline):
            raise ValueError("Для inline требуется блок telegram с result_id и inline_message_id")
        return self


class ReadyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    placeholder_message_id: int | None = None


class DeliveryClaimRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=10, ge=1, le=20)


class DeliveryReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lease_token: str = Field(min_length=1)
    status: Literal["delivered", "retry", "failed"]
    telegram_message_id: int | None = None
    error_code: str | None = None
