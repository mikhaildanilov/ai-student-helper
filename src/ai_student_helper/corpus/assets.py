import asyncio
import hashlib
import json
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_student_helper.config import Settings
from ai_student_helper.corpus.manifest import ManifestEntry, ManifestError, load_manifest
from ai_student_helper.corpus.parser import DocxParserError, parse_docx
from ai_student_helper.corpus.validation import (
    ValidationIssue,
    ValidationOutcome,
    validate_corpus_snapshot,
)
from ai_student_helper.db.models import (
    Clause,
    ClauseChunk,
    ClauseEmbedding,
    CorpusDocument,
    CorpusState,
    CorpusVersion,
    RagConfig,
    RagState,
)
from ai_student_helper.db.session import create_engine, create_session_factory
from ai_student_helper.metrics import (
    mark_corpus_success,
    record_corpus_validation_failure,
)
from ai_student_helper.rag.chunking import (
    CHUNKER_VERSION,
    ChunkerParams,
    ChunkingError,
    chunk_clause,
)
from ai_student_helper.rag.client import ModelPermanentError, ModelTransientError
from ai_student_helper.rag.embeddings import (
    EMBEDDING_DIMENSION,
    EmbeddingModel,
    OnnxEmbeddingModel,
)

CORPUS_BUILD_LOCK_KEY = 829374615


class CorpusBuildError(Exception):
    """Ошибка запуска сборки корпуса."""

    def __init__(self, error_code: str, message: str = "") -> None:
        super().__init__(message or error_code)
        self.error_code = error_code


class PublicationError(Exception):
    """Ошибка атомарной публикации снимка корпуса."""

    def __init__(self, error_code: str, message: str = "") -> None:
        super().__init__(message or error_code)
        self.error_code = error_code


@dataclass(frozen=True)
class CorpusBuildResult:
    corpus_version_id: uuid.UUID | None
    status: str
    published: bool
    no_changes: bool
    validation_report: dict[str, Any] | None = None


@dataclass(frozen=True)
class _FileEntry:
    entry: ManifestEntry
    path: Path
    data: bytes
    content_hash: str
    artifact_uri: str


def _copy_artifact(data: bytes, artifacts_dir: Path, content_hash: str) -> str:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    target = artifacts_dir / f"{content_hash}.docx"
    if not target.exists():
        temporary = artifacts_dir / f".{content_hash}.{uuid.uuid4().hex}.tmp"
        temporary.write_bytes(data)
        temporary.replace(target)
    return f"artifacts/{content_hash}.docx"


def _fingerprint(
    entries: list[ManifestEntry],
    content_hashes: dict[str, str],
    params: ChunkerParams,
    model_id: str,
    artifact_sha256: str,
) -> str:
    payload = {
        "documents": [
            {
                "document_key": entry.document_key,
                "title": entry.title,
                "document_type": entry.document_type,
                "issuer": entry.issuer,
                "source_location": entry.source_location,
                "official_url": entry.official_url,
                "parser_key": entry.parser_key,
                "content_hash": content_hashes.get(entry.document_key, ""),
            }
            for entry in sorted(entries, key=lambda item: item.document_key)
        ],
        "chunker_version": params.chunker_version,
        "chunk_target_tokens": params.chunk_target_tokens,
        "chunk_max_tokens": params.chunk_max_tokens,
        "chunk_overlap_tokens": params.chunk_overlap_tokens,
        "embedding_max_input_tokens": params.embedding_max_input_tokens,
        "embedding_model_id": model_id,
        "embedding_artifact_sha256": artifact_sha256,
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


async def _embedding_metadata(
    embedding_model: EmbeddingModel,
    settings: Settings,
    errors: list[ValidationIssue],
) -> tuple[str, str, int]:
    def read() -> tuple[str, str, int]:
        return (
            embedding_model.model_id,
            embedding_model.artifact_sha256,
            embedding_model.max_input_tokens,
        )

    try:
        return await asyncio.to_thread(read)
    except (ModelPermanentError, ModelTransientError) as exc:
        errors.append(
            ValidationIssue(
                code=exc.error_code,
                message="ONNX-модель эмбеддингов недоступна",
            )
        )
        model_id = getattr(embedding_model, "model_id", "") or settings.embedding_model_id
        return model_id, settings.embedding_model_sha256, settings.embedding_max_input_tokens


def _report_payload(
    errors: list[ValidationIssue],
    warnings: list[str],
    *,
    stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "errors": [{"code": item.code, "message": item.message} for item in errors],
        "warnings": warnings,
        "validation_cases": {"present": False, "cases": []},
        "stats": stats or {"documents": 0, "clauses": 0, "chunks": 0},
        "checked_at": datetime.now(UTC).isoformat(),
    }


async def _next_version_label(
    session: AsyncSession,
    now: datetime,
) -> str:
    prefix = f"corpus-{now.date().isoformat()}."
    labels = (
        await session.scalars(
            select(CorpusVersion.version_label).where(
                CorpusVersion.version_label.like(f"{prefix}%")
            )
        )
    ).all()
    next_suffix = 1
    for label in labels:
        try:
            next_suffix = max(next_suffix, int(label[len(prefix) :]) + 1)
        except ValueError:
            continue
    return f"{prefix}{next_suffix}"


async def _create_failed_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    params: ChunkerParams,
    model_id: str,
    artifact_sha256: str,
    fingerprint: str,
    errors: list[ValidationIssue],
    warnings: list[str],
    dagster_run_id: str | None,
    stats: dict[str, int] | None = None,
) -> CorpusBuildResult:
    report = _report_payload(errors, warnings, stats=stats)
    now = datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            label = await _next_version_label(session, now)
            corpus_version_id = uuid.uuid4()
            session.add(
                CorpusVersion(
                    id=corpus_version_id,
                    version_label=label,
                    status="failed",
                    fingerprint=fingerprint,
                    embedding_model_id=model_id,
                    embedding_artifact_sha256=artifact_sha256,
                    chunker_version=params.chunker_version,
                    chunk_target_tokens=params.chunk_target_tokens,
                    chunk_max_tokens=params.chunk_max_tokens,
                    chunk_overlap_tokens=params.chunk_overlap_tokens,
                    validation_report=report,
                    dagster_run_id=dagster_run_id,
                    created_at=now,
                    activated_at=None,
                )
            )
    record_corpus_validation_failure()
    return CorpusBuildResult(
        corpus_version_id=corpus_version_id,
        status="failed",
        published=False,
        no_changes=False,
        validation_report=report,
    )


async def _read_files(
    settings: Settings,
    entries: list[ManifestEntry],
) -> tuple[list[_FileEntry], dict[str, str], list[ValidationIssue]]:
    errors: list[ValidationIssue] = []
    files: list[_FileEntry] = []
    hashes: dict[str, str] = {}
    for entry in entries:
        path = settings.documents_dir / entry.source_location
        try:
            data = await asyncio.to_thread(path.read_bytes)
        except OSError:
            errors.append(
                ValidationIssue(
                    code="SOURCE_READ_ERROR",
                    message=f"Не удалось прочитать файл {entry.document_key}",
                )
            )
            continue
        content_hash = hashlib.sha256(data).hexdigest()
        hashes[entry.document_key] = content_hash
        try:
            artifact_uri = await asyncio.to_thread(
                _copy_artifact,
                data,
                settings.artifacts_dir,
                content_hash,
            )
        except OSError:
            errors.append(
                ValidationIssue(
                    code="ARTIFACT_WRITE_ERROR",
                    message=f"Не удалось сохранить артефакт {entry.document_key}",
                )
            )
            continue
        files.append(
            _FileEntry(
                entry=entry,
                path=path,
                data=data,
                content_hash=content_hash,
                artifact_uri=artifact_uri,
            )
        )
    return files, hashes, errors


async def _embed_texts(
    embedding_model: EmbeddingModel,
    texts: list[str],
    errors: list[ValidationIssue],
) -> list[list[float] | None]:
    results: list[list[float] | None] = [None] * len(texts)
    for start in range(0, len(texts), 32):
        batch = texts[start : start + 32]
        try:
            vectors = await embedding_model.embed(batch)
        except (ModelPermanentError, ModelTransientError) as exc:
            errors.append(
                ValidationIssue(
                    code=exc.error_code,
                    message="Ошибка ONNX-инференса эмбеддингов",
                )
            )
            continue
        if len(vectors) != len(batch):
            errors.append(
                ValidationIssue(
                    code="EMBEDDING_COUNT_MISMATCH",
                    message="Число эмбеддингов не совпадает с числом chunks",
                )
            )
            continue
        for offset, vector in enumerate(vectors):
            if len(vector) != EMBEDDING_DIMENSION:
                errors.append(
                    ValidationIssue(
                        code="EMBEDDING_DIMENSION_MISMATCH",
                        message="Размерность эмбеддинга не равна 1024",
                    )
                )
                continue
            results[start + offset] = vector
    return results


async def _prepare_documents(
    files: list[_FileEntry],
    *,
    params: ChunkerParams,
    embedding_model: EmbeddingModel,
    errors: list[ValidationIssue],
    warnings: list[str],
) -> tuple[list[CorpusDocument], list[Clause], list[ClauseChunk], list[ClauseEmbedding]]:
    documents: list[CorpusDocument] = []
    clauses: list[Clause] = []
    chunks: list[ClauseChunk] = []
    chunk_texts: list[str] = []
    now = datetime.now(UTC)
    for file_entry in files:
        entry = file_entry.entry
        document_id = uuid.uuid4()
        try:
            parsed = await asyncio.to_thread(parse_docx, file_entry.path)
        except Exception as exc:
            error_code = exc.error_code if isinstance(exc, DocxParserError) else "PARSE_ERROR"
            warnings.append(f"PARSER_ERROR:{entry.document_key}:{error_code}")
            documents.append(
                CorpusDocument(
                    id=document_id,
                    corpus_version_id=uuid.UUID(int=0),
                    document_key=entry.document_key,
                    title=entry.title,
                    document_type=entry.document_type,
                    issuer=entry.issuer,
                    source_location=entry.source_location,
                    official_url=entry.official_url,
                    content_hash=file_entry.content_hash,
                    artifact_uri=file_entry.artifact_uri,
                    extraction_status="failed",
                    created_at=now,
                )
            )
            continue
        for warning in parsed.warnings:
            warnings.append(f"PARSER_WARNING:{entry.document_key}:{warning}")
        documents.append(
            CorpusDocument(
                id=document_id,
                corpus_version_id=uuid.UUID(int=0),
                document_key=entry.document_key,
                title=entry.title,
                document_type=entry.document_type,
                issuer=entry.issuer,
                source_location=entry.source_location,
                official_url=entry.official_url,
                content_hash=file_entry.content_hash,
                artifact_uri=file_entry.artifact_uri,
                extraction_status="extracted",
                created_at=now,
            )
        )
        for parsed_clause in parsed.clauses:
            clause_id = uuid.uuid4()
            clauses.append(
                Clause(
                    id=clause_id,
                    corpus_document_id=document_id,
                    clause_key=parsed_clause.clause_key,
                    clause_ref=parsed_clause.clause_ref,
                    section_path=parsed_clause.section_path,
                    page_from=None,
                    page_to=None,
                    ordinal=parsed_clause.ordinal,
                    text_exact=parsed_clause.text_exact,
                    text_for_search=parsed_clause.text_for_search,
                    anchor_url=None,
                )
            )
            try:
                drafts = await chunk_clause(
                    text_exact=parsed_clause.text_exact,
                    document_title=entry.title,
                    section_path=parsed_clause.section_path,
                    clause_ref=parsed_clause.clause_ref,
                    params=params,
                    count_tokens=embedding_model.count_tokens,
                )
            except ChunkingError as exc:
                errors.append(
                    ValidationIssue(
                        code=exc.error_code,
                        message=f"Не удалось разбить положение {clause_id}",
                    )
                )
                continue
            except (ModelPermanentError, ModelTransientError) as exc:
                errors.append(
                    ValidationIssue(
                        code=exc.error_code,
                        message="Ошибка токенизатора Qwen",
                    )
                )
                continue
            for draft in drafts:
                chunk_id = uuid.uuid4()
                chunks.append(
                    ClauseChunk(
                        id=chunk_id,
                        clause_id=clause_id,
                        chunker_version=params.chunker_version,
                        chunk_index=draft.chunk_index,
                        char_start=draft.char_start,
                        char_end=draft.char_end,
                        token_count=draft.token_count,
                        embedding_text=draft.embedding_text,
                        input_hash=draft.input_hash,
                        created_at=now,
                    )
                )
                chunk_texts.append(draft.embedding_text)
    vectors = await _embed_texts(embedding_model, chunk_texts, errors)
    embeddings: list[ClauseEmbedding] = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        if vector is None:
            continue
        embeddings.append(
            ClauseEmbedding(
                chunk_id=chunk.id,
                embedding_model_id=embedding_model.model_id,
                embedding=vector,
                input_hash=chunk.input_hash,
                created_at=now,
            )
        )
    return documents, clauses, chunks, embeddings


async def _persist_documents(
    session_factory: async_sessionmaker[AsyncSession],
    corpus_version_id: uuid.UUID,
    documents: list[CorpusDocument],
    clauses: list[Clause],
    chunks: list[ClauseChunk],
    embeddings: list[ClauseEmbedding],
) -> None:
    for document in documents:
        document.corpus_version_id = corpus_version_id
    async with session_factory() as session:
        async with session.begin():
            for document in documents:
                session.add(document)
            await session.flush()
            for clause in clauses:
                session.add(clause)
            await session.flush()
            for chunk in chunks:
                session.add(chunk)
            await session.flush()
            for embedding in embeddings:
                session.add(embedding)
            await session.flush()


async def _mark_snapshot_failed(
    session_factory: async_sessionmaker[AsyncSession],
    corpus_version_id: uuid.UUID,
    report: dict[str, Any],
) -> None:
    async with session_factory() as session:
        async with session.begin():
            corpus = await session.get(
                CorpusVersion,
                corpus_version_id,
                with_for_update=True,
            )
            if corpus is not None:
                corpus.status = "failed"
                corpus.validation_report = report


async def publish_corpus(
    session_factory: async_sessionmaker[AsyncSession],
    corpus_version_id: uuid.UUID,
) -> None:
    """Атомарно опубликовать валидный снимок и перевести предыдущий в архив."""

    now = datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            state = await session.scalar(
                select(CorpusState).where(CorpusState.scope == "production").with_for_update()
            )
            corpus = await session.scalar(
                select(CorpusVersion).where(CorpusVersion.id == corpus_version_id).with_for_update()
            )
            if corpus is None:
                raise PublicationError("CORPUS_NOT_FOUND", "Снимок не найден")
            if corpus.status != "building":
                raise PublicationError("CORPUS_NOT_BUILDING", "Снимок не готов к публикации")
            rag_config = await session.scalar(
                select(RagConfig)
                .join(RagState, RagState.active_rag_config_id == RagConfig.id)
                .where(RagState.scope == "production")
            )
            if rag_config is None:
                raise PublicationError("RAG_CONFIG_MISSING", "Нет активной конфигурации RAG")
            if (
                rag_config.embedding_model_id != corpus.embedding_model_id
                or rag_config.embedding_artifact_sha256 != corpus.embedding_artifact_sha256
            ):
                raise PublicationError(
                    "CONFIGURATION_MISMATCH",
                    "Снимок не совместим с активной конфигурацией RAG",
                )
            if state is None:
                session.add(
                    CorpusState(
                        scope="production",
                        active_corpus_version_id=corpus.id,
                        updated_at=now,
                    )
                )
            else:
                if state.active_corpus_version_id != corpus.id:
                    previous = await session.get(
                        CorpusVersion,
                        state.active_corpus_version_id,
                        with_for_update=True,
                    )
                    if previous is not None:
                        previous.status = "archived"
                state.active_corpus_version_id = corpus.id
                state.updated_at = now
            corpus.status = "active"
            corpus.activated_at = now
            await session.flush()


def _build_fingerprint(
    entries: list[ManifestEntry],
    content_hashes: dict[str, str],
    params: ChunkerParams,
    model_id: str,
    artifact_sha256: str,
) -> str:
    return _fingerprint(entries, content_hashes, params, model_id, artifact_sha256)


async def _build_locked(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    embedding_model: EmbeddingModel,
    params: ChunkerParams,
    *,
    validation_cases_path: Path,
    dagster_run_id: str | None,
    auto_publish: bool,
) -> CorpusBuildResult:
    errors: list[ValidationIssue] = []
    warnings: list[str] = []
    model_id, artifact_sha256, max_input_tokens = await _embedding_metadata(
        embedding_model,
        settings,
        errors,
    )
    effective_params = replace(params, embedding_max_input_tokens=max_input_tokens)
    entries: list[ManifestEntry] = []
    try:
        entries = await asyncio.to_thread(
            load_manifest,
            settings.sources_path,
            documents_dir=settings.documents_dir,
        )
    except ManifestError as exc:
        errors.append(ValidationIssue(code=exc.error_code, message=exc.message))
    files, content_hashes, read_errors = await _read_files(settings, entries)
    errors.extend(read_errors)
    fingerprint = _build_fingerprint(
        entries,
        content_hashes,
        effective_params,
        model_id,
        artifact_sha256,
    )
    if errors:
        return await _create_failed_snapshot(
            session_factory,
            params=effective_params,
            model_id=model_id,
            artifact_sha256=artifact_sha256,
            fingerprint=fingerprint,
            errors=errors,
            warnings=warnings,
            dagster_run_id=dagster_run_id,
        )

    async with session_factory() as session:
        active = await session.scalar(
            select(CorpusVersion)
            .join(CorpusState, CorpusState.active_corpus_version_id == CorpusVersion.id)
            .where(CorpusState.scope == "production")
        )
    if active is not None and active.fingerprint == fingerprint:
        mark_corpus_success()
        return CorpusBuildResult(
            corpus_version_id=active.id,
            status="unchanged",
            published=False,
            no_changes=True,
        )

    now = datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            label = await _next_version_label(session, now)
            corpus_version_id = uuid.uuid4()
            session.add(
                CorpusVersion(
                    id=corpus_version_id,
                    version_label=label,
                    status="building",
                    fingerprint=fingerprint,
                    embedding_model_id=model_id,
                    embedding_artifact_sha256=artifact_sha256,
                    chunker_version=effective_params.chunker_version,
                    chunk_target_tokens=effective_params.chunk_target_tokens,
                    chunk_max_tokens=effective_params.chunk_max_tokens,
                    chunk_overlap_tokens=effective_params.chunk_overlap_tokens,
                    validation_report=None,
                    dagster_run_id=dagster_run_id,
                    created_at=now,
                    activated_at=None,
                )
            )

    try:
        documents, clauses, chunks, embeddings = await _prepare_documents(
            files,
            params=effective_params,
            embedding_model=embedding_model,
            errors=errors,
            warnings=warnings,
        )
        await _persist_documents(
            session_factory,
            corpus_version_id,
            documents,
            clauses,
            chunks,
            embeddings,
        )
        outcome: ValidationOutcome = await validate_corpus_snapshot(
            session_factory,
            corpus_version_id,
            embedding_model=embedding_model,
            expected_model_id=model_id,
            expected_artifact_sha256=artifact_sha256,
            embedding_max_input_tokens=effective_params.embedding_max_input_tokens,
            validation_cases_path=validation_cases_path,
            extra_errors=errors,
            extra_warnings=warnings,
        )
    except Exception as exc:
        error_code = getattr(exc, "error_code", None)
        errors = [
            *errors,
            ValidationIssue(
                code=error_code if isinstance(error_code, str) else "BUILD_FAILED",
                message="Не удалось собрать снимок корпуса",
            ),
        ]
        report = _report_payload(errors, warnings)
        await _mark_snapshot_failed(session_factory, corpus_version_id, report)
        record_corpus_validation_failure()
        return CorpusBuildResult(
            corpus_version_id=corpus_version_id,
            status="failed",
            published=False,
            no_changes=False,
            validation_report=report,
        )
    if outcome.status == "failed":
        record_corpus_validation_failure()
        return CorpusBuildResult(
            corpus_version_id=corpus_version_id,
            status="failed",
            published=False,
            no_changes=False,
            validation_report=outcome.report,
        )
    published = False
    if auto_publish:
        try:
            await publish_corpus(session_factory, corpus_version_id)
        except PublicationError as exc:
            errors = [
                *outcome.errors,
                ValidationIssue(code=exc.error_code, message=str(exc)),
            ]
            report = {
                **outcome.report,
                "errors": [{"code": item.code, "message": item.message} for item in errors],
            }
            await _mark_snapshot_failed(session_factory, corpus_version_id, report)
            record_corpus_validation_failure()
            return CorpusBuildResult(
                corpus_version_id=corpus_version_id,
                status="failed",
                published=False,
                no_changes=False,
                validation_report=report,
            )
        published = True
        mark_corpus_success()
    return CorpusBuildResult(
        corpus_version_id=corpus_version_id,
        status="active" if published else "building",
        published=published,
        no_changes=False,
        validation_report=outcome.report,
    )


async def run_corpus_build(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    embedding_model: EmbeddingModel,
    *,
    params: ChunkerParams | None = None,
    validation_cases_path: Path | None = None,
    dagster_run_id: str | None = None,
    auto_publish: bool = True,
) -> CorpusBuildResult:
    """Выполнить полную сборку, валидацию и публикацию снимка под advisory lock."""

    chunker_params = params or ChunkerParams(
        chunker_version=CHUNKER_VERSION,
        embedding_max_input_tokens=settings.embedding_max_input_tokens,
    )
    engine = session_factory.kw.get("bind")
    if engine is None:
        raise CorpusBuildError("NO_DB_ENGINE", "Не найден движок БД")
    async with engine.connect() as lock_connection:
        acquired = await lock_connection.scalar(
            text("SELECT pg_try_advisory_lock(:key)"),
            {"key": CORPUS_BUILD_LOCK_KEY},
        )
        await lock_connection.commit()
        if not acquired:
            raise CorpusBuildError("CORPUS_LOCK_BUSY", "Другой запуск Dagster уже выполняется")
        try:
            return await _build_locked(
                session_factory,
                settings,
                embedding_model,
                chunker_params,
                validation_cases_path=validation_cases_path or settings.validation_cases_path,
                dagster_run_id=dagster_run_id,
                auto_publish=auto_publish,
            )
        finally:
            await lock_connection.execute(
                text("SELECT pg_advisory_unlock(:key)"),
                {"key": CORPUS_BUILD_LOCK_KEY},
            )
            await lock_connection.commit()


async def run_corpus_build_from_settings(
    settings: Settings,
    *,
    dagster_run_id: str | None = None,
) -> CorpusBuildResult:
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    embedding_model = OnnxEmbeddingModel(settings)
    try:
        return await run_corpus_build(
            session_factory,
            settings,
            embedding_model,
            dagster_run_id=dagster_run_id,
        )
    finally:
        await engine.dispose()
