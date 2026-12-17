import asyncio
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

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
    Document,
    DocumentVersion,
)
from ai_student_helper.rag.client import ModelPermanentError, ModelTransientError
from ai_student_helper.rag.embeddings import EMBEDDING_DIMENSION, EmbeddingModel
from ai_student_helper.rag.retrieval import group_candidates, search_chunks

__all__ = ["ValidationIssue", "ValidationOutcome", "validate_corpus_draft"]


@dataclass(frozen=True)
class ValidationOutcome:
    status: str
    report: dict[str, Any]
    errors: tuple[ValidationIssue, ...]


def _issue(code: str, message: str) -> ValidationIssue:
    return ValidationIssue(code=code, message=message)


def _normalize_ref(value: str) -> str:
    cleaned = value.strip().lower()
    if cleaned.startswith("п."):
        cleaned = cleaned[2:].strip()
    return cleaned


def _parse_case_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise ValueError("invalid date")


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
        time_scope = item.get("time_scope", "current")
        if time_scope not in ("current", "explicit_date"):
            return None, _issue(
                "VALIDATION_CASES_INVALID",
                f"Некорректный time_scope в записи {index}",
            )
        evaluation_date: date | None = None
        try:
            evaluation_date = _parse_case_date(item.get("evaluation_date"))
        except ValueError:
            return None, _issue(
                "VALIDATION_CASES_INVALID",
                f"Некорректная evaluation_date в записи {index}",
            )
        if time_scope == "explicit_date" and evaluation_date is None:
            return None, _issue(
                "VALIDATION_CASES_INVALID",
                f"Для explicit_date нужна evaluation_date в записи {index}",
            )
        cases.append(
            {
                "question": question.strip(),
                "expected_clause_key": clause_key.strip() if isinstance(clause_key, str) else None,
                "expected_clause_ref": clause_ref.strip() if isinstance(clause_ref, str) else None,
                "document_key": document_key.strip() if document_key else None,
                "time_scope": time_scope,
                "evaluation_date": evaluation_date,
            }
        )
    return cases, None


async def validate_corpus_draft(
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
    metadata_overrides: dict[uuid.UUID, dict[str, Any]] | None = None,
) -> ValidationOutcome:
    """Провалидировать черновик сборки и записать validation_report."""

    overrides = metadata_overrides or {}
    errors: list[ValidationIssue] = list(extra_errors)
    warnings: list[str] = list(extra_warnings)
    case_results: list[dict[str, Any]] = []
    effective_dates: dict[uuid.UUID, tuple[date | None, date | None]] = {}
    version_is_current: dict[uuid.UUID, bool] = {}

    async with session_factory() as session:
        corpus = await session.get(CorpusVersion, corpus_version_id)
        if corpus is None:
            raise ValueError("corpus version not found")
        if corpus.embedding_model_id != expected_model_id:
            errors.append(
                _issue("EMBEDDING_MODEL_MISMATCH", "embedding_model_id сборки не совпадает")
            )
        if corpus.embedding_artifact_sha256 != expected_artifact_sha256:
            errors.append(
                _issue(
                    "EMBEDDING_ARTIFACT_MISMATCH",
                    "embedding_artifact_sha256 сборки не совпадает",
                )
            )
        if not corpus.embedding_artifact_sha256:
            errors.append(
                _issue("MISSING_EMBEDDING_ARTIFACT_SHA", "Не задан SHA-256 ONNX-артефакта")
            )
        document_rows = (
            await session.execute(
                select(CorpusDocument, DocumentVersion, Document)
                .join(
                    DocumentVersion,
                    CorpusDocument.document_version_id == DocumentVersion.id,
                )
                .join(Document, DocumentVersion.document_id == Document.id)
                .where(CorpusDocument.corpus_version_id == corpus_version_id)
                .order_by(Document.document_key, DocumentVersion.fetched_at)
            )
        ).all()
        version_ids = [row[1].id for row in document_rows]
        clause_rows: list[Clause] = []
        if version_ids:
            clause_rows = list(
                (
                    await session.scalars(
                        select(Clause)
                        .where(Clause.document_version_id.in_(version_ids))
                        .order_by(Clause.document_version_id, Clause.ordinal)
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
                JOIN document_versions dv ON dv.id = c.document_version_id
                JOIN corpus_documents cd ON cd.document_version_id = dv.id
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
        corpus_chunker_version = corpus.chunker_version
        corpus_chunk_max_tokens = corpus.chunk_max_tokens

    clauses_by_version: dict[uuid.UUID, list[Clause]] = {}
    for clause in clause_rows:
        clauses_by_version.setdefault(clause.document_version_id, []).append(clause)
    chunks_by_clause: dict[uuid.UUID, list[ClauseChunk]] = {}
    for chunk in chunk_rows:
        chunks_by_clause.setdefault(chunk.clause_id, []).append(chunk)

    if dimension_errors:
        errors.append(
            _issue("EMBEDDING_DIMENSION_MISMATCH", "Размерность эмбеддинга не равна 1024")
        )
    if not document_rows:
        errors.append(_issue("NO_CORPUS_DOCUMENTS", "В сборке нет документов"))
    if not clause_rows:
        errors.append(_issue("NO_CLAUSES", "В сборке нет положений"))

    versions_by_document: dict[uuid.UUID, list[tuple[CorpusDocument, DocumentVersion]]] = {}
    for corpus_document, version, document in document_rows:
        version_overrides = overrides.get(version.id, {})
        official_url = version_overrides.get("official_url", version.official_url)
        effective_from = version_overrides.get("effective_from", version.effective_from)
        effective_to = version_overrides.get("effective_to", version.effective_to)
        effective_dates[version.id] = (effective_from, effective_to)
        version_is_current[version.id] = corpus_document.is_current
        versions_by_document.setdefault(document.id, []).append((corpus_document, version))
        if version.extraction_status != "extracted":
            errors.append(
                _issue(
                    "EXTRACTION_FAILED",
                    f"Редакция {version.id} документа {document.document_key} не извлечена",
                )
            )
        if not official_url:
            errors.append(_issue("MISSING_OFFICIAL_URL", f"Нет official_url у {version.id}"))
        if not version.artifact_uri:
            errors.append(_issue("MISSING_ARTIFACT_URI", f"Нет artifact_uri у {version.id}"))
        if not version.content_hash:
            errors.append(_issue("MISSING_CONTENT_HASH", f"Нет content_hash у {version.id}"))
        if effective_from is None and effective_to is None:
            warnings.append(f"MISSING_EFFECTIVE_DATES:{document.document_key}:{version.id}")
        version_clauses = clauses_by_version.get(version.id, [])
        if not version_clauses:
            errors.append(
                _issue(
                    "NO_CLAUSES_FOR_DOCUMENT",
                    f"Нет положений у документа {document.document_key}",
                )
            )
        seen_clause_keys: set[str] = set()
        for clause in version_clauses:
            if not clause.text_exact.strip():
                errors.append(_issue("EMPTY_CLAUSE_TEXT", f"Пустой text_exact у {clause.id}"))
            if clause.clause_ref is None:
                warnings.append(f"UNRESOLVED_CLAUSE_REF:{clause.id}")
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
                if (
                    chunk.token_count <= 0
                    or chunk.token_count > corpus_chunk_max_tokens
                    or chunk.token_count > embedding_max_input_tokens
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

    for document_id, document_versions in versions_by_document.items():
        current_count = sum(
            1 for corpus_document, _ in document_versions if corpus_document.is_current
        )
        if current_count != 1:
            errors.append(
                _issue(
                    "CURRENT_VERSION_COUNT",
                    f"У документа {document_id} должно быть ровно одна текущая редакция",
                )
            )
        dated: list[tuple[DocumentVersion, date, date | None]] = []
        for _, version in document_versions:
            start, end = effective_dates.get(
                version.id,
                (version.effective_from, version.effective_to),
            )
            if start is not None:
                dated.append((version, start, end))
        for left_index, left in enumerate(dated):
            left_version, left_start, left_end = left
            for right in dated[left_index + 1 :]:
                right_version, right_start, right_end = right
                overlap_start = max(left_start, right_start)
                left_bound = left_end or date.max
                right_bound = right_end or date.max
                if overlap_start < min(left_bound, right_bound):
                    errors.append(
                        _issue(
                            "OVERLAPPING_EFFECTIVE_INTERVALS",
                            "Пересекаются интервалы редакций "
                            f"{left_version.id} и {right_version.id}",
                        )
                    )

    search_date_overrides = {
        version_id: (
            effective_dates[version_id][0],
            effective_dates[version_id][1],
            version_is_current[version_id],
        )
        for version_id in overrides
        if version_id in effective_dates and version_id in version_is_current
    }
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
            time_scope = case["time_scope"]
            evaluation_date = case["evaluation_date"] or datetime.now(UTC).date()
            async with session_factory() as session:
                target_query = (
                    select(Clause.id)
                    .join(
                        DocumentVersion,
                        Clause.document_version_id == DocumentVersion.id,
                    )
                    .join(Document, DocumentVersion.document_id == Document.id)
                    .join(
                        CorpusDocument,
                        CorpusDocument.document_version_id == DocumentVersion.id,
                    )
                    .where(CorpusDocument.corpus_version_id == corpus_version_id)
                )
                if case["document_key"] is not None:
                    target_query = target_query.where(Document.document_key == case["document_key"])
                target_rows = (
                    await session.execute(
                        target_query.with_only_columns(
                            Clause.id,
                            Clause.clause_key,
                            Clause.clause_ref,
                        )
                    )
                ).all()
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
                    evaluation_date=evaluation_date,
                    time_scope=time_scope,
                    embedding_vector=vectors[0],
                    embedding_model_id=expected_model_id,
                    chunk_top_k=20,
                    date_overrides=search_date_overrides or None,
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
        "pending_metadata_updates": {
            str(version_id): {
                field: value.isoformat() if isinstance(value, date) else value
                for field, value in fields.items()
            }
            for version_id, fields in overrides.items()
        },
    }
    status = "validated" if not errors else "rejected"
    now = datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            corpus = await session.get(CorpusVersion, corpus_version_id, with_for_update=True)
            if corpus is None:
                raise ValueError("corpus version not found")
            corpus.status = status
            corpus.validation_report = report
            corpus.validated_at = now
    return ValidationOutcome(status=status, report=report, errors=tuple(errors))
