import json
from collections.abc import Mapping
from time import perf_counter
from typing import Protocol

from ai_student_helper.rag.client import ChatMessage
from ai_student_helper.rag.retrieval import ContextElement, HistoryMessage
from ai_student_helper.rag.validation import (
    Interpretation,
    InvalidAnswerError,
    InvalidInterpretationError,
    ValidatedAnswer,
    ValidationIssue,
    parse_and_validate_answer,
    parse_interpretation,
)


class GenerationFailure(Exception):
    """Логическая ошибка конвейера без повтора на уровне попытки."""

    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


class ChatCallable(Protocol):
    async def __call__(self, *, model: str, messages: list[ChatMessage]) -> str: ...


class TokenCounter(Protocol):
    async def __call__(self, texts: list[str]) -> list[int]: ...


def _add_timing(timings_ms: dict[str, float] | None, stage: str, started: float) -> None:
    if timings_ms is not None:
        timings_ms[stage] = timings_ms.get(stage, 0.0) + (perf_counter() - started) * 1000


async def run_interpretation(
    chat: ChatCallable,
    *,
    prompt: str,
    model: str,
    question: str,
    history: list[HistoryMessage],
    attempt_id: str,
) -> Interpretation:
    """Выполнить структурированную интерпретацию вопроса моделью."""

    payload = {
        "attempt_id": attempt_id,
        "question": question,
        "history": [{"role": item.role, "text": item.text} for item in history],
    }
    messages = [
        ChatMessage(role="system", content=prompt),
        ChatMessage(
            role="user",
            content=json.dumps(payload, ensure_ascii=False),
        ),
    ]
    content = await chat(model=model, messages=messages)
    try:
        return parse_interpretation(content)
    except InvalidInterpretationError as exc:
        raise GenerationFailure("INVALID_MODEL_OUTPUT") from exc


async def rephrase_search_query(
    chat: ChatCallable,
    count_tokens: TokenCounter,
    *,
    prompt: str,
    model: str,
    search_query: str,
    token_count: int,
    max_tokens: int,
    attempt_id: str,
) -> tuple[str, int]:
    """Сократить длинную поисковую формулировку с одной повторной попыткой."""

    error_message: str | None = None
    for _ in range(2):
        payload: dict[str, object] = {
            "attempt_id": attempt_id,
            "search_query": search_query,
            "token_count": token_count,
            "max_tokens": max_tokens,
        }
        if error_message is not None:
            payload["error"] = error_message
        messages = [
            ChatMessage(role="system", content=prompt),
            ChatMessage(
                role="user",
                content=json.dumps(payload, ensure_ascii=False),
            ),
        ]
        content = (await chat(model=model, messages=messages)).strip()
        if not content:
            error_message = "Поисковая формулировка пуста."
            continue
        counts = await count_tokens([content])
        result_tokens = counts[0]
        if result_tokens <= max_tokens:
            return content, result_tokens
        error_message = f"Длина формулировки {result_tokens} токенов превышает лимит {max_tokens}."
    raise GenerationFailure("QUERY_REPHRASE_FAILED")


def _context_fragments(context: Mapping[str, ContextElement]) -> list[dict[str, object]]:
    return [
        {
            "label": element.label,
            "clause_id": str(element.clause_id),
            "clause_ref": element.clause_ref,
            "section_path": element.section_path,
            "chunk_range": list(element.chunk_range) if element.chunk_range else None,
            "full_clause": element.full_clause,
            "text": element.context_text,
        }
        for element in context.values()
    ]


async def generate_validated_answer(
    chat: ChatCallable,
    *,
    prompt_generate: str,
    prompt_repair: str,
    model: str,
    question: str,
    context: Mapping[str, ContextElement],
    max_answer_chars: int,
    max_answer_repairs: int,
    attempt_id: str,
    timings_ms: dict[str, float] | None = None,
) -> ValidatedAnswer:
    """Сгенерировать ответ, проверить его и при необходимости выполнить repair."""

    fragments = _context_fragments(context)
    payload = {
        "attempt_id": attempt_id,
        "question": question,
        "max_answer_chars": max_answer_chars,
        "fragments": fragments,
    }
    started = perf_counter()
    content = await chat(
        model=model,
        messages=[
            ChatMessage(role="system", content=prompt_generate),
            ChatMessage(role="user", content=json.dumps(payload, ensure_ascii=False)),
        ],
    )
    _add_timing(timings_ms, "generation", started)

    issues: list[ValidationIssue]
    started = perf_counter()
    try:
        return parse_and_validate_answer(
            content,
            context=context,
            max_answer_chars=max_answer_chars,
        )
    except InvalidAnswerError as exc:
        issues = exc.issues
    finally:
        _add_timing(timings_ms, "validation", started)

    previous_output = content
    for _ in range(max_answer_repairs):
        repair_payload = {
            "attempt_id": attempt_id,
            "question": question,
            "fragments": fragments,
            "previous_output": previous_output,
            "errors": [issue.message for issue in issues],
        }
        started = perf_counter()
        repaired_content = await chat(
            model=model,
            messages=[
                ChatMessage(role="system", content=prompt_repair),
                ChatMessage(
                    role="user",
                    content=json.dumps(repair_payload, ensure_ascii=False),
                ),
            ],
        )
        _add_timing(timings_ms, "generation", started)
        started = perf_counter()
        try:
            return parse_and_validate_answer(
                repaired_content,
                context=context,
                max_answer_chars=max_answer_chars,
            )
        except InvalidAnswerError as exc:
            issues = exc.issues
            previous_output = repaired_content
        finally:
            _add_timing(timings_ms, "validation", started)

    if any(issue.kind in ("schema", "citation") for issue in issues):
        raise GenerationFailure("INVALID_MODEL_OUTPUT")
    raise GenerationFailure("ANSWER_TOO_LONG")
