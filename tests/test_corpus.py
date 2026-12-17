import uuid
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import yaml
from docx import Document as DocxDocument
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
from sqlalchemy import func, select, text

from ai_student_helper.config import Settings
from ai_student_helper.corpus.assets import (
    CORPUS_BUILD_LOCK_KEY,
    CorpusBuildError,
    CorpusBuildResult,
    PublicationError,
    publish_corpus,
    rollback_corpus,
    run_corpus_build,
)
from ai_student_helper.corpus.definitions import defs
from ai_student_helper.corpus.parser import DocxParserError, parse_docx
from ai_student_helper.corpus.sync import SyncSourcesError, sync_sources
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
)
from ai_student_helper.rag.chunking import ChunkerParams, chunk_clause
from tests.rag_helpers import FakeEmbeddingModel


def write_docx(path: Path, title: str, paragraphs: list[str]) -> None:
    document = DocxDocument()
    heading = document.add_paragraph()
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = heading.add_run(title)
    run.bold = True
    run.font.size = Pt(13)
    for paragraph_text in paragraphs:
        document.add_paragraph(paragraph_text)
    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(path)


def write_manifest(path: Path, entries: list[dict]) -> None:
    path.write_text(yaml.safe_dump(entries, allow_unicode=True), encoding="utf-8")


def make_settings(
    tmp_path: Path,
    *,
    documents_dir: Path | None = None,
    sources_path: Path | None = None,
    validation_cases_path: Path | None = None,
) -> Settings:
    documents = documents_dir or tmp_path / "data" / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    sources = sources_path or tmp_path / "data" / "sources.yaml"
    sources.parent.mkdir(parents=True, exist_ok=True)
    return Settings(
        _env_file=None,
        documents_dir=documents,
        sources_path=sources,
        artifacts_dir=tmp_path / "artifacts",
        validation_cases_path=validation_cases_path or tmp_path / "validation_cases.yaml",
    )


def manifest_entry(
    document_key: str,
    *,
    title: str,
    source_path: str,
    official_url: str | None = "https://example.edu/document",
    effective_from: date | None = date(2026, 1, 1),
    effective_to: date | None = None,
    revision_label: str = "ред. 1",
    enabled: bool = True,
) -> dict:
    return {
        "document_key": document_key,
        "title": title,
        "document_type": "regulation",
        "issuer": "Учебный отдел",
        "source_path": source_path,
        "official_url": official_url,
        "revision_label": revision_label,
        "approved_at": date(2025, 12, 1),
        "effective_from": effective_from,
        "effective_to": effective_to,
        "parser_key": "docx",
        "enabled": enabled,
    }


async def fetch_corpus_state(session_factory) -> CorpusState | None:
    async with session_factory() as session:
        return await session.scalar(select(CorpusState).where(CorpusState.scope == "production"))


async def fetch_corpus_versions(session_factory) -> list[CorpusVersion]:
    async with session_factory() as session:
        return list(
            (await session.scalars(select(CorpusVersion).order_by(CorpusVersion.created_at))).all()
        )


def test_parser_extracts_all_document_examples() -> None:
    root = Path(__file__).resolve().parent.parent / "document-examples"
    for path in sorted(root.glob("*.docx")):
        parsed = parse_docx(path)
        assert parsed.clauses, path.name
        keys = [clause.clause_key for clause in parsed.clauses]
        assert len(keys) == len(set(keys))
        assert all(clause.text_exact.strip() for clause in parsed.clauses)
        assert all(
            clause.text_for_search == clause.text_for_search.lower() for clause in parsed.clauses
        )
    first = parse_docx(root / "Приложение 1..docx")
    assert any(clause.clause_ref == "п. 2.1" for clause in first.clauses)
    assert any(
        "прокторинга" in clause.section_path.lower()
        for clause in first.clauses
        if clause.section_path
    )
    second = parse_docx(root / "Приложение 2..docx")
    assert any(clause.clause_ref == "п. 1.4" for clause in second.clauses)
    assert any(clause.clause_ref == "п. 2.1.3" for clause in second.clauses)
    third = parse_docx(root / "Приложение 3..docx")
    assert any("Обязуюсь в процессе экзамена" in clause.text_exact for clause in third.clauses)


def test_parser_rejects_non_docx_and_corrupted_file(tmp_path: Path) -> None:
    with pytest.raises(DocxParserError):
        parse_docx(tmp_path / "doc.pdf")
    broken = tmp_path / "broken.docx"
    broken.write_bytes(b"not a docx")
    with pytest.raises(DocxParserError):
        parse_docx(broken)


async def test_chunker_whole_clause_and_headers() -> None:
    async def count_tokens(texts: list[str]) -> list[int]:
        return [max(1, len(value.split())) for value in texts]

    chunks = await chunk_clause(
        text_exact="Пересдачу можно перенести при наличии справки.",
        document_title="Правила перевода",
        section_path="Раздел 1",
        clause_ref="п. 4.3",
        params=ChunkerParams(
            chunk_target_tokens=50,
            chunk_max_tokens=60,
            chunk_overlap_tokens=10,
            embedding_max_input_tokens=100,
        ),
        count_tokens=count_tokens,
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.char_start == 0
    assert chunk.char_end == len("Пересдачу можно перенести при наличии справки.")
    assert chunk.embedding_text.startswith("Правила перевода | Раздел 1 | п. 4.3\n")
    assert chunk.embedding_text.endswith("Пересдачу можно перенести при наличии справки.")
    assert chunk.token_count <= 60


async def test_chunker_splits_long_text_with_overlap_and_coverage() -> None:
    async def count_tokens(texts: list[str]) -> list[int]:
        return [max(1, len(value.split())) for value in texts]

    text_exact = " ".join(f"слово{i}" for i in range(40))
    params = ChunkerParams(
        chunk_target_tokens=12,
        chunk_max_tokens=16,
        chunk_overlap_tokens=4,
        embedding_max_input_tokens=40,
    )
    chunks = await chunk_clause(
        text_exact=text_exact,
        document_title="Документ",
        section_path="Раздел",
        clause_ref="п. 1",
        params=params,
        count_tokens=count_tokens,
    )

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.token_count <= params.chunk_max_tokens
        assert chunk.char_start < chunk.char_end
        assert text_exact[chunk.char_start : chunk.char_end].strip()
        assert chunk.embedding_text.startswith("Документ | Раздел | п. 1\n")
        assert chunk.input_hash
    assert any(
        left.char_end > right.char_start for left, right in zip(chunks, chunks[1:], strict=False)
    )
    significant = [index for index, char in enumerate(text_exact) if not char.isspace()]
    for index in significant:
        assert any(chunk.char_start <= index < chunk.char_end for chunk in chunks)


async def test_chunker_repeats_table_header_for_split_table() -> None:
    async def count_tokens(texts: list[str]) -> list[int]:
        return [max(1, len(value.split())) for value in texts]

    rows = [f"строка{i} | значение{i} | данные{i}" for i in range(15)]
    text_exact = "Колонка1 | Колонка2 | Колонка3\n" + "\n".join(rows)
    chunks = await chunk_clause(
        text_exact=text_exact,
        document_title="Таблица",
        section_path="Раздел",
        clause_ref=None,
        params=ChunkerParams(
            chunk_target_tokens=12,
            chunk_max_tokens=16,
            chunk_overlap_tokens=4,
            embedding_max_input_tokens=40,
        ),
        count_tokens=count_tokens,
    )

    assert len(chunks) > 1
    assert "Колонка1 | Колонка2 | Колонка3" in chunks[0].embedding_text
    for chunk in chunks[1:]:
        assert "Колонка1 | Колонка2 | Колонка3" in chunk.embedding_text
        assert chunk.char_start > 0
    assert all(chunk.token_count <= 16 for chunk in chunks)


async def test_sync_sources_creates_and_updates_registry(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    file_path = documents_dir / "transfer-rules" / "transfer-rules.docx"
    write_docx(file_path, "Правила перевода", ["1.1. Пересдачу можно перенести."])
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "transfer-rules",
                title="Порядок перевода студентов",
                source_path="transfer-rules/transfer-rules.docx",
            ),
            {
                **manifest_entry(
                    "disabled-doc",
                    title="Отключённый документ",
                    source_path="transfer-rules/transfer-rules.docx",
                    enabled=False,
                ),
                "document_key": "disabled-doc",
            },
        ],
    )

    result = await sync_sources(session_factory, settings)

    assert result.processed == 2
    assert result.created_sources == 2
    assert result.created_documents == 2
    async with session_factory() as session:
        sources = list((await session.scalars(select(DocumentSource))).all())
        documents = list((await session.scalars(select(Document))).all())
    assert {source.document_key for source in sources} == {
        "transfer-rules",
        "disabled-doc",
    }
    assert (
        next(source for source in sources if source.document_key == "disabled-doc").enabled is False
    )
    assert {document.document_key for document in documents} == {
        "transfer-rules",
        "disabled-doc",
    }

    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "transfer-rules",
                title="Новое название",
                source_path="transfer-rules/transfer-rules.docx",
                revision_label="ред. 2",
            )
        ],
    )
    updated = await sync_sources(session_factory, settings)
    assert updated.updated_sources == 1
    assert updated.updated_documents == 1
    async with session_factory() as session:
        source = await session.scalar(
            select(DocumentSource).where(DocumentSource.document_key == "transfer-rules")
        )
        document = await session.scalar(
            select(Document).where(Document.document_key == "transfer-rules")
        )
    assert source is not None and source.revision_label == "ред. 2"
    assert document is not None and document.title == "Новое название"


async def test_sync_sources_validation_errors(session_factory, tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    settings.sources_path.write_text("- document_key: broken\n", encoding="utf-8")
    with pytest.raises(SyncSourcesError) as error:
        await sync_sources(session_factory, settings)
    assert error.value.error_code == "INVALID_MANIFEST"

    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc.docx",
            )
        ],
    )
    with pytest.raises(SyncSourcesError) as missing:
        await sync_sources(session_factory, settings)
    assert missing.value.error_code == "SOURCE_FILE_MISSING"

    file_path = settings.documents_dir / "doc.docx"
    write_docx(file_path, "Документ", ["1.1. Текст."])
    write_manifest(
        settings.sources_path,
        [
            manifest_entry("doc", title="Документ", source_path="doc.docx"),
            manifest_entry("doc", title="Документ 2", source_path="doc.docx"),
        ],
    )
    with pytest.raises(SyncSourcesError) as duplicate:
        await sync_sources(session_factory, settings)
    assert duplicate.value.error_code == "DUPLICATE_DOCUMENT_KEY"


async def test_corpus_build_publish_no_changes_and_versioning(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    first_path = documents_dir / "transfer" / "transfer.docx"
    second_path = documents_dir / "exam" / "exam.docx"
    write_docx(
        first_path,
        "Правила перевода",
        ["1.1. Пересдачу можно перенести при наличии справки."],
    )
    write_docx(
        second_path,
        "Правила экзамена",
        ["1.1. Экзамен проводится в аудитории."],
    )
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "transfer",
                title="Правила перевода",
                source_path="transfer/transfer.docx",
                effective_from=date(2026, 1, 1),
                effective_to=date(2026, 6, 1),
                revision_label="ред. 1",
            ),
            manifest_entry(
                "exam",
                title="Правила экзамена",
                source_path="exam/exam.docx",
                effective_from=date(2026, 1, 1),
                effective_to=date(2026, 6, 1),
                revision_label="ред. 1",
            ),
        ],
    )
    await sync_sources(session_factory, settings)
    embedding = FakeEmbeddingModel()

    first = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
        dagster_run_id="run-1",
    )

    assert first.status == "validated"
    assert first.published is True
    assert first.corpus_version_id is not None
    state = await fetch_corpus_state(session_factory)
    assert state is not None
    assert state.active_corpus_version_id == first.corpus_version_id
    async with session_factory() as session:
        corpus = await session.get(CorpusVersion, first.corpus_version_id)
        clauses = list((await session.scalars(select(Clause))).all())
        chunks = list((await session.scalars(select(ClauseChunk))).all())
        embeddings_rows = list((await session.scalars(select(ClauseEmbedding))).all())
        corpus_documents = list(
            (
                await session.scalars(
                    select(CorpusDocument).where(
                        CorpusDocument.corpus_version_id == first.corpus_version_id
                    )
                )
            ).all()
        )
        versions = list((await session.scalars(select(DocumentVersion))).all())
    assert corpus is not None and corpus.status == "published"
    assert corpus.dagster_run_id == "run-1"
    assert corpus.embedding_model_id == embedding.model_id
    assert corpus.embedding_artifact_sha256 == embedding.artifact_sha256
    assert corpus.validation_report is not None
    assert "VALIDATION_CASES_MISSING" in corpus.validation_report["warnings"]
    assert len(corpus_documents) == 2
    assert all(row.is_current for row in corpus_documents)
    assert len(clauses) == 2
    assert len(chunks) == 2
    assert len(embeddings_rows) == 2
    assert len(versions) == 2
    for version in versions:
        assert version.artifact_uri == f"artifacts/{version.content_hash}.docx"
        assert (settings.artifacts_dir / f"{version.content_hash}.docx").is_file()

    second = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert second.no_changes is True
    assert second.published is False
    assert len(await fetch_corpus_versions(session_factory)) == 1

    write_docx(
        second_path,
        "Правила экзамена",
        ["1.1. Экзамен проводится в аудитории.", "1.2. Пересдача назначается деканатом."],
    )
    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "transfer",
                title="Правила перевода",
                source_path="transfer/transfer.docx",
                effective_from=date(2026, 1, 1),
                effective_to=date(2026, 6, 1),
                revision_label="ред. 1",
            ),
            manifest_entry(
                "exam",
                title="Правила экзамена",
                source_path="exam/exam.docx",
                effective_from=date(2026, 6, 1),
                effective_to=None,
                revision_label="ред. 2",
            ),
        ],
    )
    await sync_sources(session_factory, settings)
    third = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
        dagster_run_id="run-2",
    )

    assert third.status == "validated"
    assert third.published is True
    assert third.corpus_version_id != first.corpus_version_id
    state = await fetch_corpus_state(session_factory)
    assert state is not None
    assert state.active_corpus_version_id == third.corpus_version_id
    async with session_factory() as session:
        new_docs = list(
            (
                await session.scalars(
                    select(CorpusDocument).where(
                        CorpusDocument.corpus_version_id == third.corpus_version_id
                    )
                )
            ).all()
        )
        new_versions = list(
            (
                await session.scalars(select(DocumentVersion).order_by(DocumentVersion.fetched_at))
            ).all()
        )
        old_corpus = await session.get(CorpusVersion, first.corpus_version_id)
        old_docs = list(
            (
                await session.scalars(
                    select(CorpusDocument).where(
                        CorpusDocument.corpus_version_id == first.corpus_version_id
                    )
                )
            ).all()
        )
    assert old_corpus is not None and old_corpus.status == "published"
    assert len(old_docs) == 2
    assert len(new_docs) == 3
    exam_versions = [version for version in new_versions if version.revision_label == "ред. 2"]
    assert len(exam_versions) == 1
    transfer_versions = [version for version in new_versions if version.revision_label == "ред. 1"]
    assert len(transfer_versions) == 2
    current_rows = [row for row in new_docs if row.is_current]
    historical_rows = [row for row in new_docs if not row.is_current]
    assert len(current_rows) == 2
    assert len(historical_rows) == 1

    await rollback_corpus(session_factory, first.corpus_version_id)
    state = await fetch_corpus_state(session_factory)
    assert state is not None
    assert state.active_corpus_version_id == first.corpus_version_id
    async with session_factory() as session:
        rolled_old = await session.get(CorpusVersion, third.corpus_version_id)
        rolled_target = await session.get(CorpusVersion, first.corpus_version_id)
    assert rolled_old is not None and rolled_old.status == "published"
    assert rolled_target is not None and rolled_target.status == "published"


async def test_corpus_validation_rejects_missing_url_and_validation_case(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    file_path = documents_dir / "doc" / "doc.docx"
    write_docx(file_path, "Документ", ["1.1. Пересдачу можно перенести."])
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                official_url=None,
            )
        ],
    )
    await sync_sources(session_factory, settings)
    result = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert result.status == "rejected"
    assert result.published is False
    assert result.validation_report is not None
    assert any(
        error["code"] == "MISSING_OFFICIAL_URL" for error in result.validation_report["errors"]
    )
    state = await fetch_corpus_state(session_factory)
    assert state is None

    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                official_url="https://example.edu/doc",
            )
        ],
    )
    await sync_sources(session_factory, settings)
    cases_path = tmp_path / "validation_cases.yaml"
    cases_path.write_text(
        yaml.safe_dump(
            [
                {
                    "question": "Можно ли перенести пересдачу?",
                    "expected_clause_ref": "п. 1.1",
                    "document_key": "doc",
                }
            ],
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    embedding = FakeEmbeddingModel()
    passed = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=cases_path,
    )
    assert passed.status == "validated"
    assert passed.validation_report is not None
    assert passed.validation_report["validation_cases"]["cases"][0]["status"] == "passed"

    await rollback_corpus(session_factory, passed.corpus_version_id)
    bad_cases = tmp_path / "bad_validation_cases.yaml"
    bad_cases.write_text(
        yaml.safe_dump(
            [
                {
                    "question": "Вопрос",
                    "expected_clause_ref": "п. 999",
                    "document_key": "doc",
                }
            ],
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    write_docx(
        file_path,
        "Документ",
        ["1.1. Пересдачу можно перенести.", "1.2. Изменённый текст."],
    )
    await sync_sources(session_factory, settings)
    rejected = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=bad_cases,
    )
    assert rejected.status == "rejected"
    assert rejected.published is False
    assert any(
        error["code"] == "VALIDATION_CASE_TARGET_MISSING"
        for error in rejected.validation_report["errors"]
    )


async def test_corpus_build_rejected_on_read_error_keeps_active(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    file_path = documents_dir / "doc" / "doc.docx"
    write_docx(file_path, "Документ", ["1.1. Пересдачу можно перенести."])
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [manifest_entry("doc", title="Документ", source_path="doc/doc.docx")],
    )
    await sync_sources(session_factory, settings)
    embedding = FakeEmbeddingModel()
    published = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert published.published is True
    active_id = published.corpus_version_id

    file_path.unlink()
    rejected = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert rejected.status == "rejected"
    assert rejected.published is False
    assert any(
        error["code"] == "SOURCE_READ_ERROR" for error in rejected.validation_report["errors"]
    )
    state = await fetch_corpus_state(session_factory)
    assert state is not None
    assert state.active_corpus_version_id == active_id


async def test_corpus_chunker_version_change_creates_new_chunks(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    write_docx(
        documents_dir / "doc" / "doc.docx",
        "Документ",
        ["1.1. Пересдачу можно перенести при наличии справки."],
    )
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [manifest_entry("doc", title="Документ", source_path="doc/doc.docx")],
    )
    await sync_sources(session_factory, settings)
    embedding = FakeEmbeddingModel()
    first = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.published is True
    second = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        params=ChunkerParams(chunker_version="v2"),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert second.status == "validated"
    assert second.published is True
    async with session_factory() as session:
        versions = list(
            (await session.scalars(select(ClauseChunk.chunker_version).distinct())).all()
        )
        embeddings_count = await session.scalar(select(func.count()).select_from(ClauseEmbedding))
    assert set(versions) == {"v1", "v2"}
    assert embeddings_count == 2


async def test_publish_rejects_stale_base_and_lock_busy(
    session_factory,
    tmp_path: Path,
) -> None:
    engine = session_factory.kw["bind"]
    async with engine.connect() as lock_connection:
        await lock_connection.execute(
            text("SELECT pg_advisory_lock(:key)"),
            {"key": CORPUS_BUILD_LOCK_KEY},
        )
        try:
            with pytest.raises(CorpusBuildError) as busy:
                await run_corpus_build(
                    session_factory,
                    make_settings(tmp_path),
                    FakeEmbeddingModel(),
                )
            assert busy.value.error_code == "CORPUS_LOCK_BUSY"
        finally:
            await lock_connection.execute(
                text("SELECT pg_advisory_unlock(:key)"),
                {"key": CORPUS_BUILD_LOCK_KEY},
            )

    base_id = uuid.uuid4()
    stale_id = uuid.uuid4()
    async with session_factory() as session:
        async with session.begin():
            session.add(
                CorpusVersion(
                    id=base_id,
                    version_label="corpus-base",
                    status="published",
                    embedding_model_id="Qwen/Qwen3-Embedding-0.6B-int8-onnx",
                    embedding_artifact_sha256=(
                        "6d0ea863f78b4a84afa3c7fcba1ec341572b5e28121aef77b7092b1dfdf679c7"
                    ),
                    chunker_version="v1",
                    chunk_target_tokens=320,
                    chunk_max_tokens=448,
                    chunk_overlap_tokens=48,
                    base_corpus_version_id=None,
                )
            )
            await session.flush()
            session.add(
                CorpusVersion(
                    id=stale_id,
                    version_label="corpus-stale",
                    status="validated",
                    embedding_model_id="Qwen/Qwen3-Embedding-0.6B-int8-onnx",
                    embedding_artifact_sha256=(
                        "6d0ea863f78b4a84afa3c7fcba1ec341572b5e28121aef77b7092b1dfdf679c7"
                    ),
                    chunker_version="v1",
                    chunk_target_tokens=320,
                    chunk_max_tokens=448,
                    chunk_overlap_tokens=48,
                    base_corpus_version_id=None,
                )
            )
            session.add(
                CorpusState(
                    scope="production",
                    active_corpus_version_id=base_id,
                    updated_at=datetime.now(UTC),
                )
            )
    with pytest.raises(PublicationError) as stale:
        await publish_corpus(session_factory, stale_id)
    assert stale.value.error_code == "CORPUS_BASE_CHANGED"


def test_dagster_definitions_contains_corpus_asset() -> None:
    definitions = defs
    assert definitions is not None
    assert "corpus_build" in {asset.key.to_user_string() for asset in definitions.assets}


def test_dagster_asset_passes_context_run_id(monkeypatch, tmp_path: Path) -> None:
    import ai_student_helper.corpus.definitions as definitions_module

    captured: dict[str, str | None] = {}

    async def fake_run(settings: Settings, *, dagster_run_id: str | None = None):
        captured["dagster_run_id"] = dagster_run_id
        return CorpusBuildResult(
            corpus_version_id=None,
            status="unchanged",
            published=False,
            no_changes=True,
        )

    class FakeContext:
        run_id = "dagster-context-run"

        def __init__(self) -> None:
            self.metadata: dict[str, object] = {}

        def add_output_metadata(self, metadata: dict[str, object]) -> None:
            self.metadata = metadata

    monkeypatch.setattr(
        definitions_module,
        "run_corpus_build_from_settings",
        fake_run,
    )
    monkeypatch.setattr(definitions_module, "get_settings", lambda: make_settings(tmp_path))
    context = FakeContext()
    decorated = definitions_module.corpus_build_asset.op.compute_fn.decorated_fn
    decorated(context)
    assert captured["dagster_run_id"] == "dagster-context-run"
    assert context.metadata["status"] == "unchanged"


async def test_chunker_table_with_large_header_uses_same_text_for_limits() -> None:
    async def count_tokens(texts: list[str]) -> list[int]:
        return [max(1, len(value.split())) for value in texts]

    table_header = "Заголовок " + " ".join(f"поле{i}" for i in range(8))
    rows = [f"строка{i} | значение{i}" for i in range(8)]
    text_exact = f"{table_header}\n" + "\n".join(rows)
    chunks = await chunk_clause(
        text_exact=text_exact,
        document_title="Документ",
        section_path="Раздел",
        clause_ref=None,
        params=ChunkerParams(
            chunk_target_tokens=15,
            chunk_max_tokens=16,
            chunk_overlap_tokens=4,
            embedding_max_input_tokens=40,
        ),
        count_tokens=count_tokens,
    )

    assert len(chunks) > 1
    assert all(chunk.token_count <= 16 for chunk in chunks)
    assert all(table_header in chunk.embedding_text for chunk in chunks)


def test_parser_outline_lvl_9_and_bold_body_is_not_heading(tmp_path: Path) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    document = DocxDocument()
    paragraph = document.add_paragraph("1.1. Текст с обычным outline")
    p_pr = paragraph._p.get_or_add_pPr()
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), "9")
    p_pr.append(outline)
    bold = document.add_paragraph()
    run = bold.add_run("2.2. Жирный обычный пункт")
    run.bold = True
    path = tmp_path / "outline.docx"
    document.save(path)

    parsed = parse_docx(path)

    texts = [clause.text_exact for clause in parsed.clauses]
    assert any("Текст с обычным outline" in text for text in texts)
    assert any("Жирный обычный пункт" in text for text in texts)
    assert any(clause.clause_ref == "п. 1.1" for clause in parsed.clauses)


async def test_metadata_change_without_file_change_detected_and_safe_on_rejection(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    file_path = documents_dir / "doc" / "doc.docx"
    write_docx(file_path, "Документ", ["1.1. Пересдачу можно перенести."])
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                official_url="https://example.edu/doc",
                effective_from=date(2026, 1, 1),
            )
        ],
    )
    await sync_sources(session_factory, settings)
    embedding = FakeEmbeddingModel()
    first = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.published is True
    assert first.corpus_version_id is not None
    async with session_factory() as session:
        version = await session.scalar(select(DocumentVersion))
    assert version is not None
    original_version_id = version.id

    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                official_url=None,
                effective_from=date(2026, 1, 1),
            )
        ],
    )
    await sync_sources(session_factory, settings)
    rejected = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert rejected.no_changes is False
    assert rejected.status == "rejected"
    assert rejected.published is False
    assert rejected.validation_report is not None
    assert any(
        error["code"] == "MISSING_OFFICIAL_URL" for error in rejected.validation_report["errors"]
    )
    state = await fetch_corpus_state(session_factory)
    assert state is not None
    assert state.active_corpus_version_id == first.corpus_version_id
    async with session_factory() as session:
        stored = await session.get(DocumentVersion, original_version_id)
    assert stored is not None
    assert stored.official_url == "https://example.edu/doc"
    assert stored.effective_from == date(2026, 1, 1)

    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                official_url="https://example.edu/doc",
                effective_from=date(2026, 2, 1),
            )
        ],
    )
    await sync_sources(session_factory, settings)
    changed = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert changed.no_changes is False
    assert changed.status == "validated"
    assert changed.published is True
    async with session_factory() as session:
        stored = await session.get(DocumentVersion, original_version_id)
    assert stored is not None
    assert stored.effective_from == date(2026, 2, 1)


async def test_metadata_effective_date_overlap_rejected_without_mutating_active(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    file_path = documents_dir / "doc" / "doc.docx"
    write_docx(file_path, "Документ", ["1.1. Пересдачу можно перенести."])
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                effective_from=date(2026, 1, 1),
                effective_to=date(2026, 6, 1),
                revision_label="ред. 1",
            )
        ],
    )
    await sync_sources(session_factory, settings)
    embedding = FakeEmbeddingModel()
    first = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.published is True

    write_docx(file_path, "Документ", ["1.1. Пересдачу можно перенести.", "1.2. Новая редакция."])
    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                effective_from=date(2026, 6, 1),
                effective_to=None,
                revision_label="ред. 2",
            )
        ],
    )
    await sync_sources(session_factory, settings)
    second = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert second.published is True
    assert second.corpus_version_id is not None

    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                effective_from=date(2026, 5, 1),
                effective_to=None,
                revision_label="ред. 2",
            )
        ],
    )
    await sync_sources(session_factory, settings)
    rejected = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert rejected.no_changes is False
    assert rejected.status == "rejected"
    assert rejected.published is False
    assert rejected.validation_report is not None
    assert any(
        error["code"] == "OVERLAPPING_EFFECTIVE_INTERVALS"
        for error in rejected.validation_report["errors"]
    )
    state = await fetch_corpus_state(session_factory)
    assert state is not None
    assert state.active_corpus_version_id == second.corpus_version_id
    async with session_factory() as session:
        latest_version = await session.scalar(
            select(DocumentVersion).order_by(DocumentVersion.fetched_at.desc())
        )
    assert latest_version is not None
    assert latest_version.effective_from == date(2026, 6, 1)


async def test_embedding_artifact_sha_change_same_model_id_is_rejected(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    write_docx(
        documents_dir / "doc" / "doc.docx",
        "Документ",
        ["1.1. Пересдачу можно перенести."],
    )
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [manifest_entry("doc", title="Документ", source_path="doc/doc.docx")],
    )
    await sync_sources(session_factory, settings)
    embedding = FakeEmbeddingModel()
    first = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.published is True
    assert first.corpus_version_id is not None
    async with session_factory() as session:
        embeddings_before = list((await session.scalars(select(ClauseEmbedding))).all())
    conflict_embedding = FakeEmbeddingModel(artifact_sha256="different-sha")
    rejected = await run_corpus_build(
        session_factory,
        settings,
        conflict_embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert rejected.status == "rejected"
    assert rejected.published is False
    assert rejected.validation_report is not None
    assert any(
        error["code"] == "EMBEDDING_MODEL_ID_REUSED"
        for error in rejected.validation_report["errors"]
    )
    state = await fetch_corpus_state(session_factory)
    assert state is not None
    assert state.active_corpus_version_id == first.corpus_version_id
    async with session_factory() as session:
        embeddings_after = list((await session.scalars(select(ClauseEmbedding))).all())
        corpus_versions_after = list((await session.scalars(select(CorpusVersion))).all())
        document_versions_after = list((await session.scalars(select(DocumentVersion))).all())
        chunks_after = list((await session.scalars(select(ClauseChunk))).all())
    assert len(embeddings_after) == len(embeddings_before)
    assert len(corpus_versions_after) == 1
    assert len(document_versions_after) == 1
    assert len(chunks_after) == 1

    restored = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert restored.no_changes is True


async def test_run_corpus_build_from_settings_passes_dagster_run_id(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import ai_student_helper.corpus.assets as assets_module

    captured: dict[str, str | None] = {}

    class StubEmbeddingModel:
        def __init__(self, settings: Settings) -> None:
            self.settings = settings

    async def fake_run_corpus_build(
        session_factory,
        settings,
        embedding_model,
        **kwargs,
    ) -> CorpusBuildResult:
        captured["dagster_run_id"] = kwargs.get("dagster_run_id")
        return CorpusBuildResult(
            corpus_version_id=None,
            status="unchanged",
            published=False,
            no_changes=True,
        )

    monkeypatch.setattr(assets_module, "OnnxEmbeddingModel", StubEmbeddingModel)
    monkeypatch.setattr(assets_module, "run_corpus_build", fake_run_corpus_build)

    result = await assets_module.run_corpus_build_from_settings(
        make_settings(tmp_path),
        dagster_run_id="run-42",
    )

    assert result.no_changes is True
    assert captured["dagster_run_id"] == "run-42"


async def test_validation_cases_rejects_non_string_clause_ref(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    write_docx(
        documents_dir / "doc" / "doc.docx",
        "Документ",
        ["1.1. Пересдачу можно перенести."],
    )
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [manifest_entry("doc", title="Документ", source_path="doc/doc.docx")],
    )
    await sync_sources(session_factory, settings)
    cases_path = tmp_path / "validation_cases.yaml"
    cases_path.write_text(
        yaml.safe_dump(
            [{"question": "Вопрос", "expected_clause_ref": 123}],
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    result = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        validation_cases_path=cases_path,
    )
    assert result.status == "rejected"
    assert result.validation_report is not None
    assert any(
        error["code"] == "VALIDATION_CASES_INVALID" for error in result.validation_report["errors"]
    )


async def test_embedding_artifact_conflict_with_changed_file_does_not_write_rows(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    file_path = documents_dir / "doc" / "doc.docx"
    write_docx(file_path, "Документ", ["1.1. Пересдачу можно перенести."])
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                effective_from=date(2026, 1, 1),
                effective_to=date(2026, 6, 1),
            )
        ],
    )
    await sync_sources(session_factory, settings)
    embedding = FakeEmbeddingModel()
    first = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.published is True
    write_docx(
        file_path,
        "Документ",
        ["1.1. Пересдачу можно перенести.", "1.2. Новый пункт."],
    )
    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                effective_from=date(2026, 6, 1),
                effective_to=None,
            )
        ],
    )
    await sync_sources(session_factory, settings)
    async with session_factory() as session:
        counts_before = {
            "embeddings": len((await session.scalars(select(ClauseEmbedding))).all()),
            "chunks": len((await session.scalars(select(ClauseChunk))).all()),
            "versions": len((await session.scalars(select(DocumentVersion))).all()),
            "corpus": len((await session.scalars(select(CorpusVersion))).all()),
        }
    conflict = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(artifact_sha256="different-sha"),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert conflict.status == "rejected"
    assert conflict.published is False
    assert conflict.validation_report is not None
    assert any(
        error["code"] == "EMBEDDING_MODEL_ID_REUSED"
        for error in conflict.validation_report["errors"]
    )
    async with session_factory() as session:
        counts_after = {
            "embeddings": len((await session.scalars(select(ClauseEmbedding))).all()),
            "chunks": len((await session.scalars(select(ClauseChunk))).all()),
            "versions": len((await session.scalars(select(DocumentVersion))).all()),
            "corpus": len((await session.scalars(select(CorpusVersion))).all()),
        }
    assert counts_after == counts_before

    recovered = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert recovered.status == "validated"
    assert recovered.published is True
    assert recovered.corpus_version_id != first.corpus_version_id


async def test_validation_cases_use_overridden_effective_dates(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    file_path = documents_dir / "doc" / "doc.docx"
    write_docx(file_path, "Документ", ["1.1. Пересдачу можно перенести."])
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                effective_from=date(2026, 1, 1),
                effective_to=date(2026, 6, 1),
            )
        ],
    )
    await sync_sources(session_factory, settings)
    cases_path = tmp_path / "validation_cases.yaml"
    cases_path.write_text(
        yaml.safe_dump(
            [
                {
                    "question": "Можно ли перенести пересдачу?",
                    "expected_clause_ref": "п. 1.1",
                    "document_key": "doc",
                    "time_scope": "explicit_date",
                    "evaluation_date": date(2026, 3, 1),
                }
            ],
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    embedding = FakeEmbeddingModel()
    first = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=cases_path,
    )
    assert first.status == "validated"
    assert first.published is True
    async with session_factory() as session:
        version = await session.scalar(select(DocumentVersion))
    assert version is not None
    original_version_id = version.id

    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc/doc.docx",
                effective_from=date(2026, 4, 1),
                effective_to=date(2026, 6, 1),
            )
        ],
    )
    await sync_sources(session_factory, settings)
    rejected = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=cases_path,
    )
    assert rejected.status == "rejected"
    assert rejected.published is False
    assert rejected.validation_report is not None
    assert any(
        error["code"] == "VALIDATION_CASE_FAILED" for error in rejected.validation_report["errors"]
    )
    async with session_factory() as session:
        stored = await session.get(DocumentVersion, original_version_id)
    assert stored is not None
    assert stored.effective_from == date(2026, 1, 1)


async def test_validation_cases_invalid_utf8_is_reported_as_rejected(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    write_docx(
        documents_dir / "doc" / "doc.docx",
        "Документ",
        ["1.1. Пересдачу можно перенести."],
    )
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [manifest_entry("doc", title="Документ", source_path="doc/doc.docx")],
    )
    await sync_sources(session_factory, settings)
    cases_path = tmp_path / "validation_cases.yaml"
    cases_path.write_bytes(b"\xff\xfe\x00\x80")
    result = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        validation_cases_path=cases_path,
    )
    assert result.status == "rejected"
    assert result.published is False
    assert result.validation_report is not None
    assert any(
        error["code"] == "VALIDATION_CASES_INVALID" for error in result.validation_report["errors"]
    )
