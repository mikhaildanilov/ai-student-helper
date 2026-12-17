import json
import re
import unicodedata
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ai_student_helper.db.models import Outcome
from ai_student_helper.rag.retrieval import ContextElement

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class InvalidInterpretationError(Exception):
    """Модель вернула невалидную интерпретацию вопроса."""


@dataclass(frozen=True)
class Interpretation:
    search_query: str
    time_scope: str
    evaluation_date: date | None
    clarification_question: str | None


class InterpretationPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    search_query: str
    time_scope: Literal["current", "explicit_date"]
    evaluation_date: str | None = None
    clarification_question: str | None = None

    @field_validator("search_query")
    @classmethod
    def validate_search_query(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("search_query не должен быть пустым")
        return trimmed

    @field_validator("evaluation_date")
    @classmethod
    def validate_evaluation_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            return None
        if not DATE_PATTERN.match(trimmed):
            raise ValueError("evaluation_date должен быть в формате YYYY-MM-DD")
        date.fromisoformat(trimmed)
        return trimmed

    @field_validator("clarification_question")
    @classmethod
    def validate_clarification(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None

    @model_validator(mode="after")
    def validate_time_scope(self) -> "InterpretationPayload":
        if self.time_scope == "explicit_date" and self.evaluation_date is None:
            raise ValueError("Для explicit_date требуется evaluation_date")
        if self.time_scope == "current":
            self.evaluation_date = None
        return self


def extract_json_text(content: str) -> str:
    """Снять возможные markdown-обёртки вокруг JSON-ответа модели."""

    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_interpretation(content: str) -> Interpretation:
    """Разобрать и проверить структурированную интерпретацию вопроса."""

    try:
        payload = json.loads(extract_json_text(content))
    except (json.JSONDecodeError, TypeError) as exc:
        raise InvalidInterpretationError("Интерпретация не является JSON") from exc
    if not isinstance(payload, dict):
        raise InvalidInterpretationError("Интерпретация должна быть JSON-объектом")
    try:
        validated = InterpretationPayload.model_validate(payload)
    except (ValidationError, ValueError) as exc:
        raise InvalidInterpretationError(str(exc)) from exc
    evaluation_date = (
        date.fromisoformat(validated.evaluation_date)
        if validated.evaluation_date is not None
        else None
    )
    return Interpretation(
        search_query=validated.search_query,
        time_scope=validated.time_scope,
        evaluation_date=evaluation_date,
        clarification_question=validated.clarification_question,
    )


class CitationPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    quote: str

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("label не должен быть пустым")
        return trimmed


class ClaimPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    citations: list[CitationPayload]

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Текст тезиса не должен быть пустым")
        return trimmed


class AnswerPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[ClaimPayload]
    unsupported_parts: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    conflicting: bool = False

    @field_validator("unsupported_parts")
    @classmethod
    def validate_unsupported_parts(cls, value: list[str]) -> list[str]:
        return [part.strip() for part in value if part.strip()]

    @field_validator("clarification_question")
    @classmethod
    def validate_clarification_question(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None


@dataclass(frozen=True)
class ValidationIssue:
    kind: Literal["schema", "citation", "length"]
    message: str


class InvalidAnswerError(Exception):
    def __init__(self, issues: list[ValidationIssue]) -> None:
        super().__init__("; ".join(issue.message for issue in issues))
        self.issues = issues


@dataclass(frozen=True)
class ValidatedCitation:
    label: str
    clause_id: uuid.UUID
    chunk_id: uuid.UUID | None
    quote: str


@dataclass(frozen=True)
class ValidatedClaim:
    text: str
    citations: tuple[ValidatedCitation, ...]


@dataclass(frozen=True)
class ValidatedAnswer:
    outcome: str
    reason_code: str | None
    answer_text: str
    clarification_question: str | None
    claims: tuple[ValidatedClaim, ...]


def normalize_quote(text: str) -> str:
    """Нормализовать текст для проверки цитаты по полному text_exact."""

    normalized = unicodedata.normalize("NFC", text).replace("\u00a0", " ")
    return " ".join(normalized.split())


def _find_chunk_id(element: ContextElement, quote: str) -> uuid.UUID | None:
    for ref in element.chunk_refs:
        fragment = element.text_exact[ref.char_start : ref.char_end]
        if quote in normalize_quote(fragment):
            return ref.chunk_id
    return None


def compose_answer_text(
    claims: list[ValidatedClaim],
    unsupported_parts: list[str],
    clarification_question: str | None,
    outcome: str,
) -> str:
    """Собрать канонический пользовательский текст без HTML и списка источников."""

    parts: list[str] = []
    if claims:
        parts.append("\n".join(claim.text for claim in claims))
    if unsupported_parts:
        parts.append(
            "Что не подтверждено:\n" + "\n".join(f"- {part}" for part in unsupported_parts)
        )
    if clarification_question:
        parts.append(clarification_question)
    if outcome == Outcome.CONFLICTING_SOURCES.value:
        parts.append("В официальных документах найдены противоречащие друг другу положения.")
    if outcome == Outcome.INSUFFICIENT_EVIDENCE.value and not parts:
        parts.append("Не удалось подтвердить ответ по официальным документам.")
    return "\n\n".join(parts)


def validate_answer_payload(
    payload: AnswerPayload,
    *,
    context: Mapping[str, ContextElement],
    max_answer_chars: int,
) -> ValidatedAnswer:
    """Проверить цитаты, определить исход и длину канонического ответа."""

    issues: list[ValidationIssue] = []
    validated_claims: list[ValidatedClaim] = []
    for claim_index, claim in enumerate(payload.claims):
        if not claim.citations:
            issues.append(
                ValidationIssue(
                    "citation",
                    f"Тезис {claim_index + 1} не содержит ни одной цитаты",
                )
            )
        citations: list[ValidatedCitation] = []
        for citation in claim.citations:
            element = context.get(citation.label)
            if element is None:
                issues.append(
                    ValidationIssue(
                        "citation",
                        f"Метка {citation.label} отсутствует в переданном контексте",
                    )
                )
                continue
            quote = normalize_quote(citation.quote)
            if not quote:
                issues.append(
                    ValidationIssue(
                        "citation",
                        f"Пустая цитата для метки {citation.label}",
                    )
                )
                continue
            if quote not in normalize_quote(element.text_exact):
                issues.append(
                    ValidationIssue(
                        "citation",
                        f"Цитата для метки {citation.label} не найдена в тексте положения",
                    )
                )
                continue
            citations.append(
                ValidatedCitation(
                    label=citation.label,
                    clause_id=element.clause_id,
                    chunk_id=_find_chunk_id(element, quote),
                    quote=quote,
                )
            )
        validated_claims.append(ValidatedClaim(text=claim.text, citations=tuple(citations)))
    if issues:
        raise InvalidAnswerError(issues)

    distinct_clauses = {
        citation.clause_id for claim in validated_claims for citation in claim.citations
    }
    clarification = payload.clarification_question
    if clarification is not None:
        outcome = Outcome.NEEDS_CLARIFICATION.value
        reason_code: str | None = None
    elif not validated_claims:
        outcome = Outcome.INSUFFICIENT_EVIDENCE.value
        reason_code = "NO_RELEVANT_CLAUSE"
    elif payload.conflicting and len(distinct_clauses) >= 2:
        outcome = Outcome.CONFLICTING_SOURCES.value
        reason_code = None
    elif payload.unsupported_parts:
        outcome = Outcome.PARTIAL.value
        reason_code = None
    else:
        outcome = Outcome.ANSWERED.value
        reason_code = None

    answer_text = compose_answer_text(
        validated_claims,
        payload.unsupported_parts,
        clarification,
        outcome,
    )
    if len(answer_text) > max_answer_chars:
        raise InvalidAnswerError(
            [
                ValidationIssue(
                    "length",
                    f"Длина ответа {len(answer_text)} превышает лимит {max_answer_chars}",
                )
            ]
        )
    return ValidatedAnswer(
        outcome=outcome,
        reason_code=reason_code,
        answer_text=answer_text,
        clarification_question=clarification,
        claims=tuple(validated_claims),
    )


def parse_and_validate_answer(
    content: str,
    *,
    context: Mapping[str, ContextElement],
    max_answer_chars: int,
) -> ValidatedAnswer:
    """Разобрать JSON модели и выполнить полную проверку ответа."""

    try:
        payload = json.loads(extract_json_text(content))
    except (json.JSONDecodeError, TypeError):
        raise InvalidAnswerError(
            [ValidationIssue("schema", "Ответ не является корректным JSON")]
        ) from None
    if not isinstance(payload, dict):
        raise InvalidAnswerError([ValidationIssue("schema", "Ответ должен быть JSON-объектом")])
    try:
        parsed = AnswerPayload.model_validate(payload)
    except ValidationError as exc:
        issues = [
            ValidationIssue(
                "schema",
                f"Нарушена схема ответа: {'.'.join(str(part) for part in error['loc'])}",
            )
            for error in exc.errors()
        ]
        raise InvalidAnswerError(issues) from exc
    return validate_answer_payload(
        parsed,
        context=context,
        max_answer_chars=max_answer_chars,
    )
