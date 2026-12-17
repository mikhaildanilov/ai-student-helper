import asyncio
import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_student_helper.config import Settings
from ai_student_helper.corpus.parser import DocxParserError, parse_docx
from ai_student_helper.corpus.validation import (
    ValidationIssue,
    ValidationOutcome,
    validate_corpus_draft,
)
from ai_student_helper.db.models import (
    Clause,
    ClauseChunk,
    ClauseEmbedding,
    CorpusDocument,
    CorpusState,
    CorpusVersion,
    Document,
    DocumentSource,
    DocumentVersion,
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
CORPUS_PUBLICATION_LOCK_KEY = 829374616
PARSER_EXTRACTION_VERSION = 1


class CorpusBuildError(Exception):
    """Ошибка запуска сборки корпуса."""

    def __init__(self, error_code: str, message: str = "") -> None:
        super().__init__(message or error_code)
        self.error_code = error_code


class PublicationError(Exception):
    """Ошибка атомарной публикации или отката сборки."""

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
class _SourceInfo:
    source_id: uuid.UUID
    document_id: uuid.UUID
    document_key: str
    title: str
    source_location: str
    official_url: str | None
    revision_label: str | None
    approved_at: date | None
    effective_from: date | None
    effective_to: date | None


@dataclass(frozen=True)
class _FileSnapshot:
    source: _SourceInfo
    path: Path
    content_hash: str
    artifact_uri: str


@dataclass(frozen=True)
class _BaseDocumentVersion:
    document_id: uuid.UUID
    version_id: uuid.UUID
    is_current: bool
    effective_from: date | None


@dataclass(frozen=True)
class _ExistingVersionInfo:
    id: uuid.UUID
    document_id: uuid.UUID
    content_hash: str
    artifact_uri: str | None
    official_url: str | None
    revision_label: str | None
    approved_at: date | None
    effective_from: date | None
    effective_to: date | None
    extraction_status: str


@dataclass(frozen=True)
class _NewVersionRow:
    id: uuid.UUID
    document_id: uuid.UUID
    content_hash: str
    artifact_uri: str
    official_url: str | None
    revision_label: str | None
    approved_at: date | None
    effective_from: date | None
    effective_to: date | None
    extraction_status: str
    fetched_at: datetime


@dataclass(frozen=True)
class _NewClauseRow:
    id: uuid.UUID
    document_version_id: uuid.UUID
    clause_key: str
    clause_ref: str | None
    section_path: str | None
    ordinal: int
    text_exact: str
    text_for_search: str


@dataclass
class _NewChunkRow:
    id: uuid.UUID
    clause_id: uuid.UUID
    chunk_index: int
    char_start: int
    char_end: int
    token_count: int
    embedding_text: str
    input_hash: str
    embedding: list[float] | None = None


@dataclass(frozen=True)
class _ExtraEmbeddingRow:
    chunk_id: uuid.UUID
    input_hash: str
    embedding: list[float] | None


@dataclass(frozen=True)
class _ExistingClauseState:
    id: uuid.UUID
    clause_key: str
    clause_ref: str | None
    section_path: str | None
    ordinal: int
    text_exact: str


@dataclass(frozen=True)
class _ExistingChunkState:
    id: uuid.UUID
    clause_id: uuid.UUID
    chunk_index: int
    char_start: int
    char_end: int
    token_count: int
    embedding_text: str
    input_hash: str


async def _has_embedding_artifact_conflict(
    session_factory: async_sessionmaker[AsyncSession],
    model_id: str,
    artifact_sha256: str,
) -> bool:
    async with session_factory() as session:
        existing = await session.scalar(
            select(CorpusVersion.id)
            .where(
                CorpusVersion.embedding_model_id == model_id,
                CorpusVersion.embedding_artifact_sha256 != artifact_sha256,
            )
            .limit(1)
        )
    return existing is not None


def _metadata_diff(
    existing: _ExistingVersionInfo,
    source: _SourceInfo,
) -> dict[str, Any]:
    desired = {
        "revision_label": source.revision_label,
        "approved_at": source.approved_at,
        "effective_from": source.effective_from,
        "effective_to": source.effective_to,
        "official_url": source.official_url,
    }
    return {field: value for field, value in desired.items() if getattr(existing, field) != value}


def _copy_artifact(data: bytes, artifacts_dir: Path, content_hash: str) -> str:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    target = artifacts_dir / f"{content_hash}.docx"
    if not target.exists():
        temporary = artifacts_dir / f".{content_hash}.{uuid.uuid4().hex}.tmp"
        temporary.write_bytes(data)
        temporary.replace(target)
    return f"artifacts/{content_hash}.docx"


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


async def _build_chunks(
    *,
    clause_id: uuid.UUID,
    text_exact: str,
    document_title: str,
    section_path: str | None,
    clause_ref: str | None,
    params: ChunkerParams,
    embedding_model: EmbeddingModel,
    errors: list[ValidationIssue],
) -> list[_NewChunkRow]:
    try:
        drafts = await chunk_clause(
            text_exact=text_exact,
            document_title=document_title,
            section_path=section_path,
            clause_ref=clause_ref,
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
        return []
    except (ModelPermanentError, ModelTransientError) as exc:
        errors.append(
            ValidationIssue(
                code=exc.error_code,
                message="Ошибка токенизатора Qwen",
            )
        )
        return []
    return [
        _NewChunkRow(
            id=uuid.uuid4(),
            clause_id=clause_id,
            chunk_index=draft.chunk_index,
            char_start=draft.char_start,
            char_end=draft.char_end,
            token_count=draft.token_count,
            embedding_text=draft.embedding_text,
            input_hash=draft.input_hash,
        )
        for draft in drafts
    ]


async def _load_existing_version_state(
    session_factory: async_sessionmaker[AsyncSession],
    version_id: uuid.UUID,
    *,
    chunker_version: str,
    embedding_model_id: str,
) -> tuple[list[_ExistingClauseState], list[_ExistingChunkState], dict[uuid.UUID, str]]:
    async with session_factory() as session:
        clauses = list(
            (
                await session.scalars(
                    select(Clause)
                    .where(Clause.document_version_id == version_id)
                    .order_by(Clause.ordinal)
                )
            ).all()
        )
        clause_ids = [clause.id for clause in clauses]
        chunks: list[ClauseChunk] = []
        if clause_ids:
            chunks = list(
                (
                    await session.scalars(
                        select(ClauseChunk)
                        .where(
                            ClauseChunk.clause_id.in_(clause_ids),
                            ClauseChunk.chunker_version == chunker_version,
                        )
                        .order_by(ClauseChunk.clause_id, ClauseChunk.chunk_index)
                    )
                ).all()
            )
        embeddings: dict[uuid.UUID, str] = {}
        chunk_ids = [chunk.id for chunk in chunks]
        if chunk_ids:
            rows = (
                await session.execute(
                    select(ClauseEmbedding.chunk_id, ClauseEmbedding.input_hash).where(
                        ClauseEmbedding.chunk_id.in_(chunk_ids),
                        ClauseEmbedding.embedding_model_id == embedding_model_id,
                    )
                )
            ).all()
            embeddings = {chunk_id: input_hash for chunk_id, input_hash in rows}
    return (
        [
            _ExistingClauseState(
                id=clause.id,
                clause_key=clause.clause_key,
                clause_ref=clause.clause_ref,
                section_path=clause.section_path,
                ordinal=clause.ordinal,
                text_exact=clause.text_exact,
            )
            for clause in clauses
        ],
        [
            _ExistingChunkState(
                id=chunk.id,
                clause_id=chunk.clause_id,
                chunk_index=chunk.chunk_index,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                token_count=chunk.token_count,
                embedding_text=chunk.embedding_text,
                input_hash=chunk.input_hash,
            )
            for chunk in chunks
        ],
        embeddings,
    )


async def _read_state(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[
    list[_SourceInfo],
    CorpusVersion | None,
    list[_BaseDocumentVersion],
]:
    async with session_factory() as session:
        source_rows = (
            await session.execute(
                select(DocumentSource, Document)
                .join(Document, Document.source_id == DocumentSource.id)
                .where(
                    DocumentSource.enabled.is_(True),
                    DocumentSource.source_kind == "file",
                )
                .order_by(DocumentSource.document_key)
            )
        ).all()
        sources = [
            _SourceInfo(
                source_id=source.id,
                document_id=document.id,
                document_key=source.document_key,
                title=document.title,
                source_location=source.source_location,
                official_url=source.official_url,
                revision_label=source.revision_label,
                approved_at=source.approved_at,
                effective_from=source.effective_from,
                effective_to=source.effective_to,
            )
            for source, document in source_rows
        ]
        state = await session.scalar(
            select(CorpusState).where(CorpusState.scope == "production").with_for_update(read=True)
        )
        base_corpus = (
            await session.get(CorpusVersion, state.active_corpus_version_id)
            if state is not None
            else None
        )
        base_rows: list[_BaseDocumentVersion] = []
        if base_corpus is not None:
            rows = (
                await session.execute(
                    select(CorpusDocument, DocumentVersion)
                    .join(
                        DocumentVersion,
                        CorpusDocument.document_version_id == DocumentVersion.id,
                    )
                    .where(CorpusDocument.corpus_version_id == base_corpus.id)
                )
            ).all()
            base_rows = [
                _BaseDocumentVersion(
                    document_id=version.document_id,
                    version_id=version.id,
                    is_current=corpus_document.is_current,
                    effective_from=version.effective_from,
                )
                for corpus_document, version in rows
            ]
    return sources, base_corpus, base_rows


async def _read_files(
    settings: Settings,
    sources: list[_SourceInfo],
    errors: list[ValidationIssue],
) -> list[_FileSnapshot]:
    snapshots: list[_FileSnapshot] = []
    for source in sources:
        path = settings.documents_dir / source.source_location
        try:
            data = await asyncio.to_thread(path.read_bytes)
        except OSError:
            errors.append(
                ValidationIssue(
                    code="SOURCE_READ_ERROR",
                    message=f"Не удалось прочитать файл {source.document_key}",
                )
            )
            continue
        content_hash = hashlib.sha256(data).hexdigest()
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
                    message=f"Не удалось сохранить артефакт {source.document_key}",
                )
            )
            continue
        snapshots.append(
            _FileSnapshot(
                source=source,
                path=path,
                content_hash=content_hash,
                artifact_uri=artifact_uri,
            )
        )
    return snapshots


async def _load_existing_versions(
    session_factory: async_sessionmaker[AsyncSession],
    snapshots: list[_FileSnapshot],
) -> dict[tuple[uuid.UUID, str], _ExistingVersionInfo]:
    result: dict[tuple[uuid.UUID, str], _ExistingVersionInfo] = {}
    document_ids = {snapshot.source.document_id for snapshot in snapshots}
    if not document_ids:
        return result
    async with session_factory() as session:
        versions = list(
            (
                await session.scalars(
                    select(DocumentVersion)
                    .where(
                        DocumentVersion.document_id.in_(document_ids),
                        DocumentVersion.extraction_version == PARSER_EXTRACTION_VERSION,
                    )
                    .order_by(DocumentVersion.fetched_at.desc())
                )
            ).all()
        )
    for version in versions:
        key = (version.document_id, version.content_hash)
        if key not in result:
            result[key] = _ExistingVersionInfo(
                id=version.id,
                document_id=version.document_id,
                content_hash=version.content_hash,
                artifact_uri=version.artifact_uri,
                official_url=version.official_url,
                revision_label=version.revision_label,
                approved_at=version.approved_at,
                effective_from=version.effective_from,
                effective_to=version.effective_to,
                extraction_status=version.extraction_status,
            )
    return result


async def _build_corpus_draft(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    embedding_model: EmbeddingModel,
    params: ChunkerParams,
    *,
    dagster_run_id: str | None,
) -> tuple[
    uuid.UUID | None,
    list[ValidationIssue],
    list[str],
    str,
    str,
    int,
    dict[uuid.UUID, dict[str, Any]],
]:
    errors: list[ValidationIssue] = []
    warnings: list[str] = []
    model_id, artifact_sha256, max_input_tokens = await _embedding_metadata(
        embedding_model,
        settings,
        errors,
    )
    if await _has_embedding_artifact_conflict(session_factory, model_id, artifact_sha256):
        errors.append(
            ValidationIssue(
                code="EMBEDDING_MODEL_ID_REUSED",
                message=("embedding_model_id уже использован с другим embedding_artifact_sha256"),
            )
        )
        return (
            None,
            errors,
            warnings,
            model_id,
            artifact_sha256,
            max_input_tokens,
            {},
        )
    sources, base_corpus, base_rows = await _read_state(session_factory)
    snapshots = await _read_files(settings, sources, errors)
    snapshots_by_doc = {snapshot.source.document_id: snapshot for snapshot in snapshots}
    existing_versions = await _load_existing_versions(session_factory, snapshots)
    base_version_ids = {row.version_id for row in base_rows}
    base_by_document: dict[uuid.UUID, list[_BaseDocumentVersion]] = {}
    for row in base_rows:
        base_by_document.setdefault(row.document_id, []).append(row)
    base_compatible = bool(
        base_corpus is not None
        and base_corpus.embedding_model_id == model_id
        and base_corpus.embedding_artifact_sha256 == artifact_sha256
        and base_corpus.chunker_version == params.chunker_version
        and base_corpus.chunk_target_tokens == params.chunk_target_tokens
        and base_corpus.chunk_max_tokens == params.chunk_max_tokens
        and base_corpus.chunk_overlap_tokens == params.chunk_overlap_tokens
    )

    new_version_rows: list[_NewVersionRow] = []
    new_clause_rows: list[_NewClauseRow] = []
    new_chunk_rows: list[_NewChunkRow] = []
    pending_existing_embeddings: list[tuple[uuid.UUID, str, str]] = []
    pending_metadata_updates: dict[uuid.UUID, dict[str, Any]] = {}

    for source in sources:
        snapshot = snapshots_by_doc.get(source.document_id)
        if snapshot is None:
            continue
        existing = existing_versions.get((source.document_id, snapshot.content_hash))
        if existing is not None:
            metadata_diff = _metadata_diff(existing, source)
            if metadata_diff:
                pending_metadata_updates[existing.id] = metadata_diff
            if existing.extraction_status != "extracted":
                continue
            if base_compatible and existing.id in base_version_ids:
                continue
            clauses_state, chunks_state, embeddings_map = await _load_existing_version_state(
                session_factory,
                existing.id,
                chunker_version=params.chunker_version,
                embedding_model_id=model_id,
            )
            chunks_by_clause: dict[uuid.UUID, list[_ExistingChunkState]] = {}
            for chunk_state in chunks_state:
                chunks_by_clause.setdefault(chunk_state.clause_id, []).append(chunk_state)
            for clause_state in clauses_state:
                existing_chunks = chunks_by_clause.get(clause_state.id, [])
                if existing_chunks:
                    for chunk_state in existing_chunks:
                        stored_hash = embeddings_map.get(chunk_state.id)
                        if stored_hash is None:
                            pending_existing_embeddings.append(
                                (
                                    chunk_state.id,
                                    chunk_state.input_hash,
                                    chunk_state.embedding_text,
                                )
                            )
                    continue
                computed = await _build_chunks(
                    clause_id=clause_state.id,
                    text_exact=clause_state.text_exact,
                    document_title=source.title,
                    section_path=clause_state.section_path,
                    clause_ref=clause_state.clause_ref,
                    params=params,
                    embedding_model=embedding_model,
                    errors=errors,
                )
                new_chunk_rows.extend(computed)
            continue

        version_id = uuid.uuid4()
        now = datetime.now(UTC)
        try:
            parsed = parse_docx(snapshot.path)
        except DocxParserError:
            new_version_rows.append(
                _NewVersionRow(
                    id=version_id,
                    document_id=source.document_id,
                    content_hash=snapshot.content_hash,
                    artifact_uri=snapshot.artifact_uri,
                    official_url=source.official_url,
                    revision_label=source.revision_label,
                    approved_at=source.approved_at,
                    effective_from=source.effective_from,
                    effective_to=source.effective_to,
                    extraction_status="failed",
                    fetched_at=now,
                )
            )
            warnings.append(f"PARSER_ERROR:{source.document_key}")
            continue
        for warning in parsed.warnings:
            warnings.append(f"PARSER_WARNING:{source.document_key}:{warning}")
        new_version_rows.append(
            _NewVersionRow(
                id=version_id,
                document_id=source.document_id,
                content_hash=snapshot.content_hash,
                artifact_uri=snapshot.artifact_uri,
                official_url=source.official_url,
                revision_label=source.revision_label,
                approved_at=source.approved_at,
                effective_from=source.effective_from,
                effective_to=source.effective_to,
                extraction_status="extracted",
                fetched_at=now,
            )
        )
        for parsed_clause in parsed.clauses:
            clause_id = uuid.uuid4()
            new_clause_rows.append(
                _NewClauseRow(
                    id=clause_id,
                    document_version_id=version_id,
                    clause_key=parsed_clause.clause_key,
                    clause_ref=parsed_clause.clause_ref,
                    section_path=parsed_clause.section_path,
                    ordinal=parsed_clause.ordinal,
                    text_exact=parsed_clause.text_exact,
                    text_for_search=parsed_clause.text_for_search,
                )
            )
            computed = await _build_chunks(
                clause_id=clause_id,
                text_exact=parsed_clause.text_exact,
                document_title=source.title,
                section_path=parsed_clause.section_path,
                clause_ref=parsed_clause.clause_ref,
                params=params,
                embedding_model=embedding_model,
                errors=errors,
            )
            new_chunk_rows.extend(computed)

    chunk_texts = [chunk.embedding_text for chunk in new_chunk_rows] + [
        embedding[2] for embedding in pending_existing_embeddings
    ]
    vectors = await _embed_texts(embedding_model, chunk_texts, errors)
    for chunk, vector in zip(new_chunk_rows, vectors[: len(new_chunk_rows)], strict=True):
        chunk.embedding = vector
    extra_embeddings = [
        _ExtraEmbeddingRow(
            chunk_id=chunk_id,
            input_hash=input_hash,
            embedding=vector,
        )
        for (chunk_id, input_hash, _), vector in zip(
            pending_existing_embeddings,
            vectors[len(new_chunk_rows) :],
            strict=True,
        )
    ]

    desired_composition: list[tuple[uuid.UUID, bool]] = []
    for source in sources:
        snapshot = snapshots_by_doc.get(source.document_id)
        current_version_id: uuid.UUID | None = None
        if snapshot is not None:
            existing = existing_versions.get((source.document_id, snapshot.content_hash))
            if existing is not None:
                current_version_id = existing.id
            else:
                matching_new = [
                    row.id for row in new_version_rows if row.document_id == source.document_id
                ]
                if matching_new:
                    current_version_id = matching_new[-1]
        if current_version_id is None:
            current_version_id = next(
                (
                    row.version_id
                    for row in base_by_document.get(source.document_id, [])
                    if row.is_current
                ),
                None,
            )
        if current_version_id is not None:
            desired_composition.append((current_version_id, True))
        for base_version in base_by_document.get(source.document_id, []):
            if (
                base_version.version_id != current_version_id
                and base_version.effective_from is not None
            ):
                desired_composition.append((base_version.version_id, False))
    desired_set = sorted(set(desired_composition), key=lambda item: (str(item[0]), item[1]))
    base_set = sorted(
        {(row.version_id, row.is_current) for row in base_rows},
        key=lambda item: (str(item[0]), item[1]),
    )
    if (
        base_corpus is not None
        and base_compatible
        and not errors
        and not pending_metadata_updates
        and desired_set == base_set
    ):
        return (
            None,
            errors,
            warnings,
            model_id,
            artifact_sha256,
            max_input_tokens,
            pending_metadata_updates,
        )

    corpus_version_id = uuid.uuid4()
    now = datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            for row in new_version_rows:
                session.add(
                    DocumentVersion(
                        id=row.id,
                        document_id=row.document_id,
                        extraction_version=PARSER_EXTRACTION_VERSION,
                        revision_label=row.revision_label,
                        approved_at=row.approved_at,
                        effective_from=row.effective_from,
                        effective_to=row.effective_to,
                        fetched_at=row.fetched_at,
                        official_url=row.official_url,
                        artifact_uri=row.artifact_uri,
                        content_hash=row.content_hash,
                        extraction_status=row.extraction_status,
                    )
                )
            await session.flush()
            for row in new_clause_rows:
                session.add(
                    Clause(
                        id=row.id,
                        document_version_id=row.document_version_id,
                        clause_key=row.clause_key,
                        clause_ref=row.clause_ref,
                        section_path=row.section_path,
                        page_from=None,
                        page_to=None,
                        ordinal=row.ordinal,
                        text_exact=row.text_exact,
                        text_for_search=row.text_for_search,
                        anchor_url=None,
                    )
                )
            await session.flush()
            for chunk in new_chunk_rows:
                session.add(
                    ClauseChunk(
                        id=chunk.id,
                        clause_id=chunk.clause_id,
                        chunker_version=params.chunker_version,
                        chunk_index=chunk.chunk_index,
                        char_start=chunk.char_start,
                        char_end=chunk.char_end,
                        token_count=chunk.token_count,
                        embedding_text=chunk.embedding_text,
                        input_hash=chunk.input_hash,
                        created_at=now,
                    )
                )
            await session.flush()
            for chunk in new_chunk_rows:
                if chunk.embedding is not None:
                    session.add(
                        ClauseEmbedding(
                            chunk_id=chunk.id,
                            embedding_model_id=model_id,
                            embedding=chunk.embedding,
                            input_hash=chunk.input_hash,
                            created_at=now,
                        )
                    )
            for extra in extra_embeddings:
                if extra.embedding is not None:
                    session.add(
                        ClauseEmbedding(
                            chunk_id=extra.chunk_id,
                            embedding_model_id=model_id,
                            embedding=extra.embedding,
                            input_hash=extra.input_hash,
                            created_at=now,
                        )
                    )
            await session.flush()
            prefix = f"corpus-{now.date().isoformat()}."
            existing_labels = list(
                (
                    await session.scalars(
                        select(CorpusVersion.version_label).where(
                            CorpusVersion.version_label.like(f"{prefix}%")
                        )
                    )
                ).all()
            )
            next_suffix = 1
            for label in existing_labels:
                try:
                    next_suffix = max(next_suffix, int(label[len(prefix) :]) + 1)
                except ValueError:
                    continue
            version_label = f"{prefix}{next_suffix}"
            session.add(
                CorpusVersion(
                    id=corpus_version_id,
                    version_label=version_label,
                    status="draft",
                    embedding_model_id=model_id,
                    embedding_artifact_sha256=artifact_sha256,
                    chunker_version=params.chunker_version,
                    chunk_target_tokens=params.chunk_target_tokens,
                    chunk_max_tokens=params.chunk_max_tokens,
                    chunk_overlap_tokens=params.chunk_overlap_tokens,
                    base_corpus_version_id=base_corpus.id if base_corpus is not None else None,
                    validation_report=None,
                    dagster_run_id=dagster_run_id,
                    created_at=now,
                    validated_at=None,
                    published_at=None,
                )
            )
            await session.flush()
            for version_id, is_current in desired_set:
                session.add(
                    CorpusDocument(
                        corpus_version_id=corpus_version_id,
                        document_version_id=version_id,
                        is_current=is_current,
                    )
                )
            await session.flush()
    return (
        corpus_version_id,
        errors,
        warnings,
        model_id,
        artifact_sha256,
        max_input_tokens,
        pending_metadata_updates,
    )


async def publish_corpus(
    session_factory: async_sessionmaker[AsyncSession],
    corpus_version_id: uuid.UUID,
) -> None:
    """Атомарно опубликовать validated-сборку и переключить corpus_state."""

    now = datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            await session.execute(
                text("SELECT pg_advisory_xact_lock(:key)"),
                {"key": CORPUS_PUBLICATION_LOCK_KEY},
            )
            corpus = await session.scalar(
                select(CorpusVersion).where(CorpusVersion.id == corpus_version_id).with_for_update()
            )
            if corpus is None:
                raise PublicationError("CORPUS_NOT_FOUND", "Сборка не найдена")
            if corpus.status != "validated":
                raise PublicationError("CORPUS_NOT_VALIDATED", "Сборка не прошла валидацию")
            state = await session.scalar(
                select(CorpusState).where(CorpusState.scope == "production").with_for_update()
            )
            active_id = state.active_corpus_version_id if state is not None else None
            if corpus.base_corpus_version_id != active_id:
                raise PublicationError(
                    "CORPUS_BASE_CHANGED",
                    "Базовая сборка изменилась, требуется пересборка",
                )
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
                    "Сборка не совместима с активной конфигурацией RAG",
                )
            pending_updates = (corpus.validation_report or {}).get(
                "pending_metadata_updates",
                {},
            )
            for raw_version_id, fields in pending_updates.items():
                version = await session.get(
                    DocumentVersion,
                    uuid.UUID(raw_version_id),
                    with_for_update=True,
                )
                if version is None:
                    continue
                for field, value in fields.items():
                    if field in ("approved_at", "effective_from", "effective_to"):
                        value = date.fromisoformat(value) if value else None
                    setattr(version, field, value)
            corpus.status = "published"
            corpus.published_at = now
            if state is None:
                session.add(
                    CorpusState(
                        scope="production",
                        active_corpus_version_id=corpus.id,
                        updated_at=now,
                    )
                )
            else:
                state.active_corpus_version_id = corpus.id
                state.updated_at = now
            await session.flush()


async def rollback_corpus(
    session_factory: async_sessionmaker[AsyncSession],
    corpus_version_id: uuid.UUID,
) -> None:
    """Переключить active_corpus_version_id на ранее опубликованную сборку."""

    now = datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            await session.execute(
                text("SELECT pg_advisory_xact_lock(:key)"),
                {"key": CORPUS_PUBLICATION_LOCK_KEY},
            )
            state = await session.scalar(
                select(CorpusState).where(CorpusState.scope == "production").with_for_update()
            )
            if state is None:
                raise PublicationError("CORPUS_STATE_MISSING", "Нет активной сборки")
            target = await session.scalar(
                select(CorpusVersion).where(CorpusVersion.id == corpus_version_id).with_for_update()
            )
            if target is None:
                raise PublicationError("CORPUS_NOT_FOUND", "Сборка не найдена")
            if target.status != "published":
                raise PublicationError("CORPUS_NOT_PUBLISHED", "Сборка не была опубликована")
            rag_config = await session.scalar(
                select(RagConfig)
                .join(RagState, RagState.active_rag_config_id == RagConfig.id)
                .where(RagState.scope == "production")
            )
            if rag_config is not None and (
                rag_config.embedding_model_id != target.embedding_model_id
                or rag_config.embedding_artifact_sha256 != target.embedding_artifact_sha256
            ):
                raise PublicationError(
                    "INCOMPATIBLE_CORPUS",
                    "Сборка не совместима с активной конфигурацией RAG",
                )
            state.active_corpus_version_id = target.id
            state.updated_at = now
            await session.flush()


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
    """Выполнить полный цикл сборки корпуса под advisory lock."""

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
            (
                corpus_version_id,
                errors,
                warnings,
                model_id,
                artifact_sha256,
                max_input_tokens,
                pending_metadata_updates,
            ) = await _build_corpus_draft(
                session_factory,
                settings,
                embedding_model,
                chunker_params,
                dagster_run_id=dagster_run_id,
            )
            if corpus_version_id is None:
                if errors:
                    record_corpus_validation_failure()
                    report = {
                        "errors": [{"code": item.code, "message": item.message} for item in errors],
                        "warnings": warnings,
                        "validation_cases": {"present": False, "cases": []},
                        "pending_metadata_updates": {},
                        "checked_at": datetime.now(UTC).isoformat(),
                    }
                    return CorpusBuildResult(
                        corpus_version_id=None,
                        status="rejected",
                        published=False,
                        no_changes=False,
                        validation_report=report,
                    )
                mark_corpus_success()
                return CorpusBuildResult(
                    corpus_version_id=None,
                    status="unchanged",
                    published=False,
                    no_changes=True,
                )
            outcome: ValidationOutcome = await validate_corpus_draft(
                session_factory,
                corpus_version_id,
                embedding_model=embedding_model,
                expected_model_id=model_id,
                expected_artifact_sha256=artifact_sha256,
                embedding_max_input_tokens=max_input_tokens,
                validation_cases_path=validation_cases_path or settings.validation_cases_path,
                extra_errors=errors,
                extra_warnings=warnings,
                metadata_overrides=pending_metadata_updates,
            )
            published = False
            if auto_publish and outcome.status == "validated":
                await publish_corpus(session_factory, corpus_version_id)
                published = True
            if outcome.status == "validated":
                mark_corpus_success()
            elif outcome.status == "rejected":
                record_corpus_validation_failure()
            return CorpusBuildResult(
                corpus_version_id=corpus_version_id,
                status=outcome.status,
                published=published,
                no_changes=False,
                validation_report=outcome.report,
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
