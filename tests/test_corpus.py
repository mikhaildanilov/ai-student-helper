import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from docx import Document as DocxDocument
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
from sqlalchemy import select, text

from ai_student_helper.config import Settings
from ai_student_helper.corpus import assets as assets_module
from ai_student_helper.corpus.assets import (
    CORPUS_BUILD_LOCK_KEY,
    CorpusBuildError,
    CorpusBuildResult,
    PublicationError,
    publish_corpus,
    run_corpus_build,
)
from ai_student_helper.corpus.definitions import defs
from ai_student_helper.corpus.manifest import ManifestError, load_manifest
from ai_student_helper.corpus.parser import DocxParserError, parse_docx
from ai_student_helper.corpus.validation import validate_corpus_snapshot
from ai_student_helper.db.models import (
    Clause,
    ClauseChunk,
    ClauseEmbedding,
    CorpusDocument,
    CorpusSnapshot,
    CorpusState,
)
from ai_student_helper.rag.chunking import ChunkerParams, chunk_clause
from ai_student_helper.rag.client import ModelPermanentError
from tests.rag_helpers import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_SHA,
    ChunkSpec,
    ClauseSpec,
    DocumentSpec,
    FakeEmbeddingModel,
    add_document,
    set_rag_config,
)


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
    document_type: str | None = "regulation",
    issuer: str | None = "Учебный отдел",
) -> dict:
    return {
        "document_key": document_key,
        "title": title,
        "document_type": document_type,
        "issuer": issuer,
        "source_path": source_path,
        "official_url": official_url,
    }


async def fetch_corpus_state(session_factory) -> CorpusState | None:
    async with session_factory() as session:
        return await session.scalar(select(CorpusState).where(CorpusState.scope == "production"))


async def fetch_corpus_snapshots(session_factory) -> list[CorpusSnapshot]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(
                    select(CorpusSnapshot).order_by(CorpusSnapshot.created_at)
                )
            ).all()
        )


async def create_building_corpus(
    session_factory,
    *,
    chunk_max_tokens: int = 448,
) -> uuid.UUID:
    corpus_id = uuid.uuid4()
    async with session_factory() as session:
        async with session.begin():
            session.add(
                CorpusSnapshot(
                    id=corpus_id,
                    snapshot_label=f"building-{corpus_id.hex[:8]}",
                    status="building",
                    fingerprint="fp",
                    embedding_model_id=DEFAULT_EMBEDDING_MODEL,
                    embedding_artifact_sha256=DEFAULT_EMBEDDING_SHA,
                    chunker_version="v1",
                    chunk_target_tokens=320,
                    chunk_max_tokens=chunk_max_tokens,
                    chunk_overlap_tokens=48,
                    created_at=datetime.now(UTC),
                )
            )
    return corpus_id


def inject_invalid_numbering(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    entries["word/numbering.xml"] = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:abstractNum w:abstractNumId="1"><w:lvl w:ilvl="oops">'
        b'<w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/>'
        b"</w:lvl></w:abstractNum></w:numbering>"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)


def test_parser_extracts_all_document_examples() -> None:
    root = Path(__file__).resolve().parent.parent / "document-examples"
    for path in sorted(root.glob("*.docx")):
        parsed = parse_docx(path)
        assert parsed.clauses, path.name
        keys = [clause.clause_key for clause in parsed.clauses]
        assert len(keys) == len(set(keys))
        assert all(clause.text_exact.strip() for clause in parsed.clauses)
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


def test_parser_rejects_invalid_numbering_attributes(tmp_path: Path) -> None:
    path = tmp_path / "broken-numbering.docx"
    write_docx(path, "Документ", ["1.1. Текст."])
    inject_invalid_numbering(path)

    with pytest.raises(DocxParserError):
        parse_docx(path)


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


async def test_chunker_normalizes_embedding_text_without_changing_offsets() -> None:
    async def count_tokens(texts: list[str]) -> list[int]:
        return [max(1, len(value.split())) for value in texts]

    text_exact = "Пересдачу\u00a0можно   перенести.\n\nПри наличии справки."
    chunks = await chunk_clause(
        text_exact=text_exact,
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
    assert chunk.char_end == len(text_exact)
    assert "\u00a0" not in chunk.embedding_text
    assert "  " not in chunk.embedding_text
    assert "Пересдачу можно перенести. При наличии справки." in chunk.embedding_text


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


def test_manifest_validation_errors(tmp_path: Path) -> None:
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    path = tmp_path / "sources.yaml"
    path.write_text("- document_key: broken\n", encoding="utf-8")
    with pytest.raises(ManifestError) as error:
        load_manifest(path, documents_dir=documents_dir)
    assert error.value.error_code == "INVALID_MANIFEST"

    write_manifest(
        path,
        [manifest_entry("doc", title="Документ", source_path="doc.docx")],
    )
    with pytest.raises(ManifestError) as missing:
        load_manifest(path, documents_dir=documents_dir)
    assert missing.value.error_code == "SOURCE_FILE_MISSING"

    write_docx(documents_dir / "doc.docx", "Документ", ["1.1. Текст."])
    write_manifest(
        path,
        [
            manifest_entry("doc", title="Документ", source_path="doc.docx"),
            manifest_entry("doc", title="Документ 2", source_path="doc.docx"),
        ],
    )
    with pytest.raises(ManifestError) as duplicate:
        load_manifest(path, documents_dir=documents_dir)
    assert duplicate.value.error_code == "DUPLICATE_DOCUMENT_KEY"

    write_manifest(
        path,
        [
            manifest_entry(
                "doc",
                title="Документ",
                source_path="doc.docx",
                official_url="javascript:alert(1)",
            )
        ],
    )
    with pytest.raises(ManifestError) as invalid_url:
        load_manifest(path, documents_dir=documents_dir)
    assert invalid_url.value.error_code == "INVALID_URL"


async def test_corpus_build_publish_unchanged_and_archive(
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
            ),
            manifest_entry(
                "exam",
                title="Правила экзамена",
                source_path="exam/exam.docx",
            ),
        ],
    )
    embedding = FakeEmbeddingModel()
    first = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
        dagster_run_id="run-1",
    )

    assert first.status == "active"
    assert first.published is True
    assert first.corpus_snapshot_id is not None
    state = await fetch_corpus_state(session_factory)
    assert state is not None and state.active_corpus_snapshot_id == first.corpus_snapshot_id
    async with session_factory() as session:
        corpus = await session.get(CorpusSnapshot, first.corpus_snapshot_id)
        documents = list((await session.scalars(select(CorpusDocument))).all())
        clauses = list((await session.scalars(select(Clause))).all())
        chunks = list((await session.scalars(select(ClauseChunk))).all())
        embeddings = list((await session.scalars(select(ClauseEmbedding))).all())
    assert corpus is not None and corpus.status == "active"
    assert corpus.fingerprint
    assert corpus.dagster_run_id == "run-1"
    assert corpus.validation_report is not None
    assert "VALIDATION_CASES_MISSING" in corpus.validation_report["warnings"]
    assert len(documents) == 2
    assert {document.document_key for document in documents} == {"transfer", "exam"}
    assert all(document.title and document.official_url for document in documents)
    assert all(
        (settings.artifacts_dir / f"{document.content_hash}.docx").is_file()
        for document in documents
    )
    assert len(clauses) == 2
    assert len(chunks) == 2
    assert len(embeddings) == 2

    second = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert second.no_changes is True
    assert second.status == "unchanged"
    assert second.published is False
    assert second.corpus_snapshot_id == first.corpus_snapshot_id
    assert len(await fetch_corpus_snapshots(session_factory)) == 1

    write_docx(
        second_path,
        "Правила экзамена",
        ["1.1. Экзамен проводится в аудитории.", "1.2. Пересдача назначается деканатом."],
    )
    third = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
        dagster_run_id="run-2",
    )
    assert third.status == "active"
    assert third.published is True
    assert third.corpus_snapshot_id is not None
    assert third.corpus_snapshot_id != first.corpus_snapshot_id
    async with session_factory() as session:
        old_corpus = await session.get(CorpusSnapshot, first.corpus_snapshot_id)
        new_corpus = await session.get(CorpusSnapshot, third.corpus_snapshot_id)
        old_documents = list(
            (
                await session.scalars(
                    select(CorpusDocument).where(
                        CorpusDocument.corpus_snapshot_id == first.corpus_snapshot_id
                    )
                )
            ).all()
        )
        new_documents = list(
            (
                await session.scalars(
                    select(CorpusDocument).where(
                        CorpusDocument.corpus_snapshot_id == third.corpus_snapshot_id
                    )
                )
            ).all()
        )
    assert old_corpus is not None and old_corpus.status == "archived"
    assert new_corpus is not None and new_corpus.status == "active"
    assert len(old_documents) == 2
    assert len(new_documents) == 2
    old_exam = next(document for document in old_documents if document.document_key == "exam")
    new_exam = next(document for document in new_documents if document.document_key == "exam")
    assert old_exam.content_hash != new_exam.content_hash

    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "transfer",
                title="Правила перевода",
                source_path="transfer/transfer.docx",
            )
        ],
    )
    transfer_removed = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert transfer_removed.status == "active"
    async with session_factory() as session:
        removed_documents = list(
            (
                await session.scalars(
                    select(CorpusDocument).where(
                        CorpusDocument.corpus_snapshot_id == transfer_removed.corpus_snapshot_id
                    )
                )
            ).all()
        )
    assert [document.document_key for document in removed_documents] == ["transfer"]
    async with session_factory() as session:
        archived_snapshot = await session.get(
            CorpusSnapshot,
            third.corpus_snapshot_id,
        )
        archived_documents = list(
            (
                await session.scalars(
                    select(CorpusDocument).where(
                        CorpusDocument.corpus_snapshot_id == third.corpus_snapshot_id
                    )
                )
            ).all()
        )
    assert archived_snapshot is not None and archived_snapshot.status == "archived"
    assert {document.document_key for document in archived_documents} == {
        "transfer",
        "exam",
    }


async def test_corpus_build_adds_new_document_and_publishes_snapshot(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    first_path = documents_dir / "first" / "first.docx"
    second_path = documents_dir / "second" / "second.docx"
    write_docx(first_path, "Первый документ", ["1.1. Первый пункт."])
    write_docx(second_path, "Второй документ", ["1.1. Второй пункт."])
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [manifest_entry("first", title="Первый документ", source_path="first/first.docx")],
    )
    embedding = FakeEmbeddingModel()
    first = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.status == "active"

    write_manifest(
        settings.sources_path,
        [
            manifest_entry("first", title="Первый документ", source_path="first/first.docx"),
            manifest_entry(
                "second",
                title="Второй документ",
                source_path="second/second.docx",
            ),
        ],
    )
    second = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert second.status == "active"
    assert second.corpus_snapshot_id != first.corpus_snapshot_id
    async with session_factory() as session:
        documents = list(
            (
                await session.scalars(
                    select(CorpusDocument).where(
                        CorpusDocument.corpus_snapshot_id == second.corpus_snapshot_id
                    )
                )
            ).all()
        )
        old_snapshot = await session.get(CorpusSnapshot, first.corpus_snapshot_id)
    assert {document.document_key for document in documents} == {"first", "second"}
    assert old_snapshot is not None and old_snapshot.status == "archived"


async def test_corpus_build_embedding_limit_change_archives_previous(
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
    first = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(max_input_tokens=32768),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.status == "active"
    second = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(max_input_tokens=16384),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert second.status == "active"
    assert second.corpus_snapshot_id != first.corpus_snapshot_id
    versions = {item.id: item for item in await fetch_corpus_snapshots(session_factory)}
    first_snapshot = versions[first.corpus_snapshot_id]
    second_snapshot = versions[second.corpus_snapshot_id]
    assert first_snapshot.status == "archived"
    assert second_snapshot.status == "active"
    assert first_snapshot.fingerprint != second_snapshot.fingerprint


async def test_corpus_build_corrupted_numbering_marks_snapshot_failed(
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
    embedding = FakeEmbeddingModel()
    published = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert published.status == "active"
    active_id = published.corpus_snapshot_id

    inject_invalid_numbering(file_path)
    failed = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )

    assert failed.status == "failed"
    assert failed.validation_report is not None
    error_codes = {error["code"] for error in failed.validation_report["errors"]}
    assert "EXTRACTION_FAILED" in error_codes
    state = await fetch_corpus_state(session_factory)
    assert state is not None and state.active_corpus_snapshot_id == active_id
    async with session_factory() as session:
        snapshot = await session.get(CorpusSnapshot, failed.corpus_snapshot_id)
    assert snapshot is not None
    assert snapshot.status == "failed"
    assert snapshot.validation_report is not None


async def test_corpus_build_unexpected_error_marks_snapshot_failed(
    monkeypatch,
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    write_docx(documents_dir / "doc" / "doc.docx", "Документ", ["1.1. Текст."])
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [manifest_entry("doc", title="Документ", source_path="doc/doc.docx")],
    )

    async def broken_prepare(*args, **kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(assets_module, "_prepare_documents", broken_prepare)
    failed = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        validation_cases_path=tmp_path / "missing.yaml",
    )

    assert failed.status == "failed"
    assert failed.validation_report is not None
    assert failed.validation_report["errors"][0]["code"] == "BUILD_FAILED"
    async with session_factory() as session:
        snapshot = await session.get(CorpusSnapshot, failed.corpus_snapshot_id)
    assert snapshot is not None
    assert snapshot.status == "failed"
    assert snapshot.validation_report == failed.validation_report


async def test_validation_rejects_invalid_urls(session_factory, tmp_path: Path) -> None:
    corpus_id = await create_building_corpus(session_factory)
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        spec=DocumentSpec(
            clauses=[
                ClauseSpec(
                    text="Текст",
                    chunks=[ChunkSpec(0, 5, token_count=1)],
                )
            ],
            official_url="javascript:alert(1)",
        ),
    )
    outcome = await validate_corpus_snapshot(
        session_factory,
        corpus_id,
        embedding_model=FakeEmbeddingModel(token_counter=lambda _: 1),
        expected_model_id=DEFAULT_EMBEDDING_MODEL,
        expected_artifact_sha256=DEFAULT_EMBEDDING_SHA,
        embedding_max_input_tokens=32768,
        validation_cases_path=tmp_path / "missing.yaml",
        extra_errors=[],
        extra_warnings=[],
    )

    assert outcome.status == "failed"
    assert [error.code for error in outcome.errors].count("INVALID_URL") == 1


async def test_validation_uses_actual_chunk_token_counts(
    session_factory,
    tmp_path: Path,
) -> None:
    chunk_max_corpus = await create_building_corpus(session_factory)
    await add_document(
        session_factory,
        corpus_snapshot_id=chunk_max_corpus,
        clauses=[
            ClauseSpec(
                text="Текст",
                chunks=[ChunkSpec(0, 5, token_count=1)],
            )
        ],
    )
    chunk_max_outcome = await validate_corpus_snapshot(
        session_factory,
        chunk_max_corpus,
        embedding_model=FakeEmbeddingModel(token_counter=lambda _: 450),
        expected_model_id=DEFAULT_EMBEDDING_MODEL,
        expected_artifact_sha256=DEFAULT_EMBEDDING_SHA,
        embedding_max_input_tokens=32768,
        validation_cases_path=tmp_path / "missing.yaml",
        extra_errors=[],
        extra_warnings=[],
    )
    assert chunk_max_outcome.status == "failed"
    assert any(error.code == "CHUNK_TOO_LONG" for error in chunk_max_outcome.errors)

    model_limit_corpus = await create_building_corpus(session_factory)
    await add_document(
        session_factory,
        corpus_snapshot_id=model_limit_corpus,
        clauses=[
            ClauseSpec(
                text="Текст",
                chunks=[ChunkSpec(0, 5, token_count=1)],
            )
        ],
    )
    model_limit_outcome = await validate_corpus_snapshot(
        session_factory,
        model_limit_corpus,
        embedding_model=FakeEmbeddingModel(token_counter=lambda _: 10),
        expected_model_id=DEFAULT_EMBEDDING_MODEL,
        expected_artifact_sha256=DEFAULT_EMBEDDING_SHA,
        embedding_max_input_tokens=5,
        validation_cases_path=tmp_path / "missing.yaml",
        extra_errors=[],
        extra_warnings=[],
    )
    assert model_limit_outcome.status == "failed"
    assert any(error.code == "CHUNK_TOO_LONG" for error in model_limit_outcome.errors)


async def test_validation_reports_tokenizer_failure(session_factory, tmp_path: Path) -> None:
    corpus_id = await create_building_corpus(session_factory)
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[
            ClauseSpec(
                text="Текст",
                chunks=[ChunkSpec(0, 5, token_count=1)],
            )
        ],
    )

    def fail_tokens(_: str) -> int:
        raise ModelPermanentError("EMBEDDING_MODEL_UNAVAILABLE")

    outcome = await validate_corpus_snapshot(
        session_factory,
        corpus_id,
        embedding_model=FakeEmbeddingModel(token_counter=fail_tokens),
        expected_model_id=DEFAULT_EMBEDDING_MODEL,
        expected_artifact_sha256=DEFAULT_EMBEDDING_SHA,
        embedding_max_input_tokens=32768,
        validation_cases_path=tmp_path / "missing.yaml",
        extra_errors=[],
        extra_warnings=[],
    )

    assert outcome.status == "failed"
    assert any(error.code == "EMBEDDING_MODEL_UNAVAILABLE" for error in outcome.errors)


async def test_corpus_build_chunker_and_embedding_changes_archive_previous(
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
    first = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.status == "active"
    second = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        params=ChunkerParams(chunker_version="v2"),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert second.status == "active"
    assert second.corpus_snapshot_id != first.corpus_snapshot_id
    async with session_factory() as session:
        versions = set(
            (await session.scalars(select(ClauseChunk.chunker_version).distinct())).all()
        )
        first_corpus = await session.get(CorpusSnapshot, first.corpus_snapshot_id)
        second_corpus = await session.get(CorpusSnapshot, second.corpus_snapshot_id)
    assert versions == {"v1", "v2"}
    assert first_corpus is not None and first_corpus.status == "archived"
    assert second_corpus is not None and second_corpus.status == "active"

    new_model_id = "Qwen/Qwen3-Embedding-0.6B-int8-onnx-v2"
    new_artifact_sha = "f" * 64
    await set_rag_config(
        session_factory,
        embedding_model_id=new_model_id,
        embedding_artifact_sha256=new_artifact_sha,
    )
    third = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(model_id=new_model_id, artifact_sha256=new_artifact_sha),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert third.status == "active"
    async with session_factory() as session:
        embedding_models = set(
            (await session.scalars(select(ClauseEmbedding.embedding_model_id).distinct())).all()
        )
        second_corpus = await session.get(CorpusSnapshot, second.corpus_snapshot_id)
        third_corpus = await session.get(CorpusSnapshot, third.corpus_snapshot_id)
    assert embedding_models == {FakeEmbeddingModel().model_id, new_model_id}
    assert second_corpus is not None and second_corpus.status == "archived"
    assert third_corpus is not None and third_corpus.status == "active"
    assert third_corpus.embedding_model_id == new_model_id


async def test_corpus_validation_failure_marks_snapshot_failed(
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
    embedding = FakeEmbeddingModel()
    published = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert published.status == "active"
    active_id = published.corpus_snapshot_id

    file_path.write_bytes(b"not a docx")
    failed = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert failed.status == "failed"
    assert failed.published is False
    assert failed.validation_report is not None
    error_codes = {error["code"] for error in failed.validation_report["errors"]}
    assert "EXTRACTION_FAILED" in error_codes
    state = await fetch_corpus_state(session_factory)
    assert state is not None and state.active_corpus_snapshot_id == active_id
    async with session_factory() as session:
        failed_snapshot = await session.get(CorpusSnapshot, failed.corpus_snapshot_id)
    assert failed_snapshot is not None and failed_snapshot.status == "failed"

    file_path.unlink()
    missing = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert missing.status == "failed"
    assert missing.validation_report is not None
    assert any(
        error["code"] == "SOURCE_FILE_MISSING" for error in missing.validation_report["errors"]
    )
    state = await fetch_corpus_state(session_factory)
    assert state is not None and state.active_corpus_snapshot_id == active_id


async def test_corpus_validation_cases_pass_and_fail(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    file_path = documents_dir / "doc" / "doc.docx"
    write_docx(file_path, "Документ", ["1.1. Пересдачу можно перенести при наличии справки."])
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [manifest_entry("doc", title="Документ", source_path="doc/doc.docx")],
    )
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
    assert passed.status == "active"
    assert passed.validation_report is not None
    assert passed.validation_report["validation_cases"]["cases"][0]["status"] == "passed"
    passed_active_id = passed.corpus_snapshot_id

    write_docx(
        file_path,
        "Документ",
        ["1.1. Пересдачу можно перенести при наличии справки.", "1.2. Новый пункт."],
    )
    cases_path.write_text(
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
    failed = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=cases_path,
    )
    assert failed.status == "failed"
    assert failed.validation_report is not None
    assert any(
        error["code"] == "VALIDATION_CASE_TARGET_MISSING"
        for error in failed.validation_report["errors"]
    )
    state = await fetch_corpus_state(session_factory)
    assert state is not None and state.active_corpus_snapshot_id == passed_active_id

    cases_path.write_bytes(b"\xff\xfe\x00\x80")
    write_docx(file_path, "Документ", ["1.1. Ещё одна редакция."])
    invalid_utf8 = await run_corpus_build(
        session_factory,
        settings,
        embedding,
        validation_cases_path=cases_path,
    )
    assert invalid_utf8.status == "failed"
    assert invalid_utf8.validation_report is not None
    assert any(
        error["code"] == "VALIDATION_CASES_INVALID"
        for error in invalid_utf8.validation_report["errors"]
    )


async def test_validation_case_question_is_normalized(
    session_factory,
    tmp_path: Path,
) -> None:
    corpus_id = await create_building_corpus(session_factory)
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[
            ClauseSpec(
                text="Текст",
                clause_ref="п. 1",
                chunks=[ChunkSpec(0, 5, token_count=1)],
            )
        ],
    )
    cases_path = tmp_path / "validation_cases.yaml"
    cases_path.write_text(
        yaml.safe_dump(
            [
                {
                    "question": "Вопрос\u00a0  с пробелами",
                    "expected_clause_ref": "п. 1",
                }
            ],
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    embedding = FakeEmbeddingModel(token_counter=lambda _: 1)

    outcome = await validate_corpus_snapshot(
        session_factory,
        corpus_id,
        embedding_model=embedding,
        expected_model_id=DEFAULT_EMBEDDING_MODEL,
        expected_artifact_sha256=DEFAULT_EMBEDDING_SHA,
        embedding_max_input_tokens=32768,
        validation_cases_path=cases_path,
        extra_errors=[],
        extra_warnings=[],
    )

    assert outcome.status == "building"
    assert embedding.embed_calls == [["Вопрос с пробелами"]]


async def test_publish_rejects_configuration_mismatch(
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    write_docx(documents_dir / "doc" / "doc.docx", "Документ", ["1.1. Текст."])
    settings = make_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [manifest_entry("doc", title="Документ", source_path="doc/doc.docx")],
    )
    first = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.status == "active"
    active_id = first.corpus_snapshot_id
    mismatch = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(model_id="OtherEmbeddings"),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert mismatch.status == "failed"
    assert mismatch.validation_report is not None
    assert any(
        error["code"] == "CONFIGURATION_MISMATCH" for error in mismatch.validation_report["errors"]
    )
    state = await fetch_corpus_state(session_factory)
    assert state is not None and state.active_corpus_snapshot_id == active_id


async def test_publish_rejects_non_building_snapshot(
    session_factory,
    tmp_path: Path,
) -> None:
    corpus_id = uuid.uuid4()
    async with session_factory() as session:
        async with session.begin():
            session.add(
                CorpusSnapshot(
                    id=corpus_id,
                    snapshot_label=f"corpus-{uuid.uuid4().hex[:8]}",
                    status="failed",
                    fingerprint="fp",
                    embedding_model_id="Qwen/Qwen3-Embedding-0.6B-int8-onnx",
                    embedding_artifact_sha256="sha",
                    chunker_version="v1",
                )
            )
    with pytest.raises(PublicationError) as error:
        await publish_corpus(session_factory, corpus_id)
    assert error.value.error_code == "CORPUS_NOT_BUILDING"


async def test_corpus_build_lock_busy(session_factory, tmp_path: Path) -> None:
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
            await lock_connection.commit()


def test_dagster_definitions_contains_corpus_job() -> None:
    definitions = defs
    assert definitions is not None
    assert not definitions.assets
    assert [job.name for job in definitions.jobs] == ["corpus_build"]
    assert [schedule.name for schedule in definitions.schedules] == ["corpus_build_schedule"]


def test_dagster_job_passes_context_run_id(monkeypatch, tmp_path: Path) -> None:
    import ai_student_helper.corpus.jobs as jobs_module

    captured: dict[str, str | None] = {}

    async def fake_run(settings: Settings, *, dagster_run_id: str | None = None):
        captured["dagster_run_id"] = dagster_run_id
        return CorpusBuildResult(
            corpus_snapshot_id=None,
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
        jobs_module,
        "run_corpus_build_from_settings",
        fake_run,
    )
    monkeypatch.setattr(jobs_module, "get_settings", lambda: make_settings(tmp_path))
    context = FakeContext()
    decorated = jobs_module.build_corpus_snapshot.compute_fn.decorated_fn
    decorated(context)
    assert captured["dagster_run_id"] == "dagster-context-run"
    assert context.metadata["status"] == "unchanged"
