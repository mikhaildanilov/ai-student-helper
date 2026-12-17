import asyncio
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_student_helper.corpus.validation_models import ValidationIssue
from ai_student_helper.db.models import (
    Clause,
    ClauseChunk,
    ClauseEmbedding,
    CorpusDocument,
    CorpusVersion,
)
from ai_student_helper.rag.client import ModelPermanentError, ModelTransientError
from ai_student_helper.rag.embeddings import EMBEDDING_DIMENSION, EmbeddingModel
from ai_student_helper.rag.retrieval import group_candidates, search_chunks

__all__ = ["ValidationIssue", "ValidationOutcome", "validate_corpus_snapshot"]


@dataclass(frozen=True)
class ValidationOutcome:
    status: str
    report: dict[str, Any]
    errors: tuple[ValidationIssue, ...]


def _issue(code: str, message: str) -> ValidationIssue:
    return ValidationIssue(code=code, message=message)


def _is_valid_http_url(value: str | None) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    split = urlsplit(value.strip())
    return split.scheme in ("http", "https") and bool(split.netloc)


def _normalize_ref(value: str) -> str:
    cleaned = value.strip().lower()
    if cleaned.startswith("п."):
        cleaned = cleaned[2:].strip()
    return cleaned


def _load_cases(path: Path) -> tuple[list[dict[str, Any]] | None, ValidationIssue | None]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        return None, _issue(
            "VALIDATION_CASES_INVALID", "Не удалось прочитать validation_cases.yaml"
        )
    if raw is None:
        return [], None
    if not isinstance(raw, list):
        return None, _issue("VALIDATION_CASES_INVALID", "validation_cases.yaml должен быть списком")
    cases: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            return None, _issue(
                "VALIDATION_CASES_INVALID",
                f"Запись {index} validation_cases.yaml должна быть объектом",
            )
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            return None, _issue(
                "VALIDATION_CASES_INVALID",
                f"В записи {index} не задан question",
            )
        clause_key = item.get("expected_clause_key")
        clause_ref = item.get("expected_clause_ref")
        for field_name, value in (
            ("expected_clause_key", clause_key),
            ("expected_clause_ref", clause_ref),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                return None, _issue(
                    "VALIDATION_CASES_INVALID",
                    f"Некорректный {field_name} в записи {index}",
                )
        if not clause_key and not clause_ref:
            return None, _issue(
                "VALIDATION_CASES_INVALID",
                f"В записи {index} нет expected_clause_key/expected_clause_ref",
            )
        document_key = item.get("document_key")
        if document_key is not None and (
            not isinstance(document_key, str) or not document_key.strip()
        ):
            return None, _issue(
                "VALIDATION_CASES_INVALID",
                f"Некорректный document_key в записи {index}",
            )
        cases.append(
            {
                "question": question.strip(),
                "expected_clause_key": clause_key.strip() if isinstance(clause_key, str) else None,
                "expected_clause_ref": clause_ref.strip() if isinstance(clause_ref, str) else None,
                "document_key": document_key.strip() if document_key else None,
            }
        )
    return cases, None


async def validate_corpus_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    corpus_version_id: uuid.UUID,
    *,
    embedding_model: EmbeddingModel,
    expected_model_id: str,
    expected_artifact_sha256: str,
    embedding_max_input_tokens: int,
    validation_cases_path: Path,
    extra_errors: list[ValidationIssue],
    extra_warnings: list[str],
) -> ValidationOutcome:
    """Провалидировать снимок корпуса и записать validation_report."""

    errors: list[ValidationIssue] = list(extra_errors)
    warnings: list[str] = list(extra_warnings)
    case_results: list[dict[str, Any]] = []

    async with session_factory() as session:
        corpus = await session.get(CorpusVersion, corpus_version_id)
        if corpus is None:
            raise ValueError("corpus version not found")
        if corpus.embedding_model_id != expected_model_id:
            errors.append(
                _issue("EMBEDDING_MODEL_MISMATCH", "embedding_model_id снимка не совпадает")
            )
        if corpus.embedding_artifact_sha256 != expected_artifact_sha256:
            errors.append(
                _issue(
                    "EMBEDDING_ARTIFACT_MISMATCH",
                    "embedding_artifact_sha256 снимка не совпадает",
                )
            )
        if not corpus.embedding_artifact_sha256:
            errors.append(
                _issue("MISSING_EMBEDDING_ARTIFACT_SHA", "Не задан SHA-256 ONNX-артефакта")
            )
        document_rows = list(
            (
                await session.scalars(
                    select(CorpusDocument)
                    .where(CorpusDocument.corpus_version_id == corpus_version_id)
                    .order_by(CorpusDocument.document_key)
                )
            ).all()
        )
        document_ids = [document.id for document in document_rows]
        clause_rows: list[Clause] = []
        if document_ids:
            clause_rows = list(
                (
                    await session.scalars(
                        select(Clause)
                        .where(Clause.corpus_document_id.in_(document_ids))
                        .order_by(Clause.corpus_document_id, Clause.ordinal)
                    )
                ).all()
            )
        clause_ids = [clause.id for clause in clause_rows]
        chunk_rows: list[ClauseChunk] = []
        if clause_ids:
            chunk_rows = list(
                (
                    await session.scalars(
                        select(ClauseChunk)
                        .where(
                            ClauseChunk.clause_id.in_(clause_ids),
                            ClauseChunk.chunker_version == corpus.chunker_version,
                        )
                        .order_by(ClauseChunk.clause_id, ClauseChunk.chunk_index)
                    )
                ).all()
            )
        embedding_map: dict[uuid.UUID, str] = {}
        if clause_ids:
            embedding_rows = (
                await session.execute(
                    select(ClauseEmbedding.chunk_id, ClauseEmbedding.input_hash)
                    .join(ClauseChunk, ClauseChunk.id == ClauseEmbedding.chunk_id)
                    .where(
                        ClauseChunk.clause_id.in_(clause_ids),
                        ClauseChunk.chunker_version == corpus.chunker_version,
                        ClauseEmbedding.embedding_model_id == corpus.embedding_model_id,
                    )
                )
            ).all()
            embedding_map = {chunk_id: input_hash for chunk_id, input_hash in embedding_rows}
        dimension_errors = await session.scalar(
            text(
                """
                SELECT count(*)
                FROM clause_embeddings ce
                JOIN clause_chunks cc ON cc.id = ce.chunk_id
                JOIN clauses c ON c.id = cc.clause_id
                JOIN corpus_documents cd ON cd.id = c.corpus_document_id
                WHERE cd.corpus_version_id = :corpus_id
                  AND ce.embedding_model_id = :model_id
                  AND vector_dims(ce.embedding) <> :dimension
                """
            ),
            {
                "corpus_id": corpus_version_id,
                "model_id": corpus.embedding_model_id,
                "dimension": EMBEDDING_DIMENSION,
            },
        )
        mismatched_embedding_models = await session.scalar(
            text(
                """
                SELECT count(*)
                FROM clause_embeddings ce
                JOIN clause_chunks cc ON cc.id = ce.chunk_id
                JOIN clauses c ON c.id = cc.clause_id
                JOIN corpus_documents cd ON cd.id = c.corpus_document_id
                WHERE cd.corpus_version_id = :corpus_id
                  AND cc.chunker_version = :chunker_version
                  AND ce.embedding_model_id <> :model_id
                """
            ),
            {
                "corpus_id": corpus_version_id,
                "chunker_version": corpus.chunker_version,
                "model_id": corpus.embedding_model_id,
            },
        )
        corpus_chunker_version = corpus.chunker_version
        corpus_chunk_max_tokens = corpus.chunk_max_tokens

    clauses_by_document: dict[uuid.UUID, list[Clause]] = {}
    for clause in clause_rows:
        clauses_by_document.setdefault(clause.corpus_document_id, []).append(clause)
    chunks_by_clause: dict[uuid.UUID, list[ClauseChunk]] = {}
    for chunk in chunk_rows:
        chunks_by_clause.setdefault(chunk.clause_id, []).append(chunk)
    chunk_token_counts: dict[uuid.UUID, int] = {}
    if chunk_rows:
        try:
            token_counts = await embedding_model.count_tokens(
                [chunk.embedding_text for chunk in chunk_rows]
            )
        except (ModelPermanentError, ModelTransientError) as exc:
            errors.append(_issue(exc.error_code, "Ошибка токенизатора Qwen"))
        else:
            if len(token_counts) != len(chunk_rows):
                errors.append(
                    _issue(
                        "TOKEN_COUNT_MISMATCH",
                        "Число подсчётов токенов не совпадает с числом chunks",
                    )
                )
            else:
                chunk_token_counts = {
                    chunk.id: count for chunk, count in zip(chunk_rows, token_counts, strict=True)
                }

    if dimension_errors:
        errors.append(
            _issue("EMBEDDING_DIMENSION_MISMATCH", "Размерность эмбеддинга не равна 1024")
        )
    if mismatched_embedding_models:
        errors.append(
            _issue(
                "EMBEDDING_MODEL_MISMATCH",
                "В снимке используются разные embedding_model_id",
            )
        )
    if not document_rows:
        errors.append(_issue("NO_CORPUS_DOCUMENTS", "В снимке нет документов"))
    if not clause_rows:
        errors.append(_issue("NO_CLAUSES", "В снимке нет положений"))

    for document in document_rows:
        if document.extraction_status != "extracted":
            errors.append(
                _issue(
                    "EXTRACTION_FAILED",
                    f"Документ {document.document_key} не извлечён",
                )
            )
        if not document.official_url:
            errors.append(
                _issue("MISSING_OFFICIAL_URL", f"Нет official_url у {document.document_key}")
            )
        elif not _is_valid_http_url(document.official_url):
            errors.append(
                _issue("INVALID_URL", f"Некорректный official_url у {document.document_key}")
            )
        if not document.artifact_uri:
            errors.append(
                _issue("MISSING_ARTIFACT_URI", f"Нет artifact_uri у {document.document_key}")
            )
        if not document.content_hash:
            errors.append(
                _issue("MISSING_CONTENT_HASH", f"Нет content_hash у {document.document_key}")
            )
        document_clauses = clauses_by_document.get(document.id, [])
        if not document_clauses:
            errors.append(
                _issue(
                    "NO_CLAUSES_FOR_DOCUMENT",
                    f"Нет положений у документа {document.document_key}",
                )
            )
        seen_clause_keys: set[str] = set()
        for clause in document_clauses:
            if not clause.text_exact.strip():
                errors.append(_issue("EMPTY_CLAUSE_TEXT", f"Пустой text_exact у {clause.id}"))
            if clause.clause_ref is None:
                warnings.append(f"UNRESOLVED_CLAUSE_REF:{clause.id}")
            if clause.anchor_url is not None and not _is_valid_http_url(clause.anchor_url):
                errors.append(_issue("INVALID_URL", f"Некорректный anchor_url у {clause.id}"))
            if clause.clause_key in seen_clause_keys:
                errors.append(
                    _issue("DUPLICATE_CLAUSE_KEY", f"Дубль clause_key {clause.clause_key}")
                )
            seen_clause_keys.add(clause.clause_key)
            clause_chunks = chunks_by_clause.get(clause.id, [])
            if not clause_chunks:
                errors.append(_issue("NO_CHUNKS_FOR_CLAUSE", f"Нет chunks у {clause.id}"))
                continue
            intervals: list[tuple[int, int]] = []
            for chunk in clause_chunks:
                if chunk.char_start < 0 or chunk.char_end <= chunk.char_start:
                    errors.append(
                        _issue("CHUNK_RANGE_INVALID", f"Некорректный диапазон {chunk.id}")
                    )
                if chunk.char_end > len(clause.text_exact):
                    errors.append(_issue("CHUNK_RANGE_INVALID", f"Выход за text_exact {chunk.id}"))
                if not chunk.embedding_text.strip():
                    errors.append(_issue("EMPTY_CHUNK_TEXT", f"Пустой embedding_text {chunk.id}"))
                actual_tokens = chunk_token_counts.get(chunk.id)
                if actual_tokens is not None and (
                    actual_tokens <= 0
                    or actual_tokens > corpus_chunk_max_tokens
                    or actual_tokens > embedding_max_input_tokens
                ):
                    errors.append(_issue("CHUNK_TOO_LONG", f"Chunk {chunk.id} превышает лимит"))
                if chunk.char_start >= 0 and chunk.char_end > chunk.char_start:
                    intervals.append((chunk.char_start, chunk.char_end))
                embedding_hash = embedding_map.get(chunk.id)
                if embedding_hash is None:
                    errors.append(_issue("MISSING_EMBEDDING", f"Нет эмбеддинга chunk {chunk.id}"))
                elif embedding_hash != chunk.input_hash:
                    errors.append(
                        _issue(
                            "EMBEDDING_INPUT_HASH_MISMATCH",
                            f"input_hash эмбеддинга не совпадает для {chunk.id}",
                        )
                    )
            significant = [
                index for index, char in enumerate(clause.text_exact) if not char.isspace()
            ]
            if significant:
                intervals.sort()
                for index in significant:
                    if not any(start <= index < end for start, end in intervals):
                        errors.append(
                            _issue(
                                "CHUNK_COVERAGE_GAP",
                                f"Пропуск в покрытии text_exact у {clause.id}",
                            )
                        )
                        break

    cases: list[dict[str, Any]] | None = None
    cases_present = await asyncio.to_thread(validation_cases_path.exists)
    if not cases_present:
        warnings.append("VALIDATION_CASES_MISSING")
    else:
        cases, case_error = await asyncio.to_thread(_load_cases, validation_cases_path)
        if case_error is not None:
            errors.append(case_error)
    if cases:
        for case_index, case in enumerate(cases):
            expected = {
                "expected_clause_key": case["expected_clause_key"],
                "expected_clause_ref": case["expected_clause_ref"],
                "document_key": case["document_key"],
            }
            try:
                vectors = await embedding_model.embed([case["question"]])
            except (ModelPermanentError, ModelTransientError) as exc:
                errors.append(
                    _issue(
                        "VALIDATION_CASE_EMBEDDING_FAILED",
                        "Не удалось закодировать контрольный вопрос "
                        f"{case_index}: {exc.error_code}",
                    )
                )
                case_results.append({**expected, "status": "failed"})
                continue
            if len(vectors) != 1 or len(vectors[0]) != EMBEDDING_DIMENSION:
                errors.append(
                    _issue(
                        "VALIDATION_CASE_EMBEDDING_FAILED",
                        f"Некорректный вектор контрольного вопроса {case_index}",
                    )
                )
                case_results.append({**expected, "status": "failed"})
                continue
            async with session_factory() as session:
                target_query = (
                    select(Clause.id, Clause.clause_key, Clause.clause_ref)
                    .join(
                        CorpusDocument,
                        Clause.corpus_document_id == CorpusDocument.id,
                    )
                    .where(CorpusDocument.corpus_version_id == corpus_version_id)
                )
                if case["document_key"] is not None:
                    target_query = target_query.where(
                        CorpusDocument.document_key == case["document_key"]
                    )
                target_rows = (await session.execute(target_query)).all()
                target_ids: set[uuid.UUID] = set()
                for clause_id, clause_key, clause_ref in target_rows:
                    if (
                        case["expected_clause_key"] is not None
                        and clause_key == case["expected_clause_key"]
                    ):
                        target_ids.add(clause_id)
                    if (
                        case["expected_clause_ref"] is not None
                        and clause_ref is not None
                        and _normalize_ref(clause_ref)
                        == _normalize_ref(case["expected_clause_ref"])
                    ):
                        target_ids.add(clause_id)
                if not target_ids:
                    errors.append(
                        _issue(
                            "VALIDATION_CASE_TARGET_MISSING",
                            f"Не найдено ожидаемое положение для вопроса {case_index}",
                        )
                    )
                    case_results.append({**expected, "status": "failed"})
                    continue
                retrieved = await search_chunks(
                    session,
                    corpus_version_id=corpus_version_id,
                    chunker_version=corpus_chunker_version,
                    embedding_vector=vectors[0],
                    embedding_model_id=expected_model_id,
                    chunk_top_k=20,
                )
                top_candidates = group_candidates(retrieved, top_k=5)
                top_ids = {candidate.clause.id for candidate in top_candidates}
                if not top_ids.intersection(target_ids):
                    errors.append(
                        _issue(
                            "VALIDATION_CASE_FAILED",
                            f"Ожидаемое положение не вошло в top_k=5 для вопроса {case_index}",
                        )
                    )
                    case_results.append({**expected, "status": "failed"})
                else:
                    case_results.append({**expected, "status": "passed"})

    report: dict[str, Any] = {
        "errors": [{"code": item.code, "message": item.message} for item in errors],
        "warnings": warnings,
        "validation_cases": {
            "present": cases_present,
            "cases": case_results,
        },
        "stats": {
            "documents": len(document_rows),
            "clauses": len(clause_rows),
            "chunks": len(chunk_rows),
        },
        "checked_at": datetime.now(UTC).isoformat(),
    }
    status = "failed" if errors else "building"
    async with session_factory() as session:
        async with session.begin():
            corpus = await session.get(CorpusVersion, corpus_version_id, with_for_update=True)
            if corpus is None:
                raise ValueError("corpus version not found")
            corpus.status = status
            corpus.validation_report = report
    return ValidationOutcome(status=status, report=report, errors=tuple(errors))
