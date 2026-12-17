import asyncio
import json
import os
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from ai_student_helper.config import Settings
from ai_student_helper.corpus import assets as assets_module
from ai_student_helper.corpus import definitions as definitions_module
from ai_student_helper.corpus.assets import run_corpus_build
from ai_student_helper.corpus.sync import sync_sources
from ai_student_helper.db.models import (
    Answer,
    AnswerCitation,
    Clause,
    ClauseChunk,
    ClauseEmbedding,
    CorpusDocument,
    CorpusState,
    CorpusVersion,
    Query,
    QueryAttempt,
    RetrievalCandidate,
    RetrievalRun,
)
from ai_student_helper.rag.chunking import ChunkerParams
from ai_student_helper.rag.pipeline import PipelineSuccess, RagPipelineImpl
from ai_student_helper.worker.app import WorkerService, handle_message
from tests.api_helpers import BOT_HEADERS
from tests.rag_helpers import (
    ChunkSpec,
    ClauseSpec,
    FakeEmbeddingModel,
    FakeGigaChatClient,
    add_document,
    answer_json,
    chat_user_payload,
    create_ready_inline_query,
    create_ready_private_query,
    ensure_corpus_version,
    interpretation_json,
    make_vector,
    set_rag_config,
)
from tests.test_corpus import make_settings as make_corpus_settings
from tests.test_corpus import (
    manifest_entry,
    write_docx,
    write_manifest,
)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def pipeline_settings() -> Settings:
    return Settings(_env_file=None, prompts_dir=PROMPTS_DIR)


def settings_for_database(tmp_path: Path, session_factory) -> Settings:
    url = session_factory.kw["bind"].url.render_as_string(hide_password=False)
    settings = make_corpus_settings(tmp_path)
    return settings.model_copy(update={"database_url": url})


async def run_pipeline_query(
    session_factory,
    query_id: uuid.UUID,
    fake_client: FakeGigaChatClient,
    embedding_model: FakeEmbeddingModel | None = None,
) -> str:
    pipeline = RagPipelineImpl(
        pipeline_settings(),
        session_factory,
        fake_client,
        embedding_model if embedding_model is not None else FakeEmbeddingModel(),
    )
    service = WorkerService(session_factory, pipeline, worker_id="worker-acceptance")
    return await service.process_query(query_id)


async def fetch_answer(session_factory, query_id: uuid.UUID) -> Answer | None:
    async with session_factory() as session:
        return await session.scalar(select(Answer).where(Answer.query_id == query_id))


async def fetch_citations(session_factory, answer_id: uuid.UUID) -> list[AnswerCitation]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(
                    select(AnswerCitation)
                    .where(AnswerCitation.answer_id == answer_id)
                    .order_by(AnswerCitation.position)
                )
            ).all()
        )


async def fetch_run(session_factory, query_id: uuid.UUID) -> RetrievalRun | None:
    async with session_factory() as session:
        return await session.scalar(
            select(RetrievalRun)
            .join(QueryAttempt, RetrievalRun.query_attempt_id == QueryAttempt.id)
            .where(QueryAttempt.query_id == query_id)
            .order_by(QueryAttempt.attempt_no.desc())
        )


async def fetch_clause_chunk(
    session_factory,
    chunk_id: uuid.UUID | None,
) -> ClauseChunk | None:
    if chunk_id is None:
        return None
    async with session_factory() as session:
        return await session.get(ClauseChunk, chunk_id)


async def fetch_candidate_chunker_versions(
    session_factory,
    run_id: uuid.UUID,
) -> set[str]:
    async with session_factory() as session:
        rows = (
            await session.execute(
                select(ClauseChunk.chunker_version)
                .join(RetrievalCandidate, RetrievalCandidate.chunk_id == ClauseChunk.id)
                .where(RetrievalCandidate.retrieval_run_id == run_id)
            )
        ).scalars()
        return set(rows.all())


async def test_corpus_snapshot_and_old_chunker_remain_available(
    client,
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    old_path = documents_dir / "old" / "old.docx"
    new_path = documents_dir / "new" / "new.docx"
    old_body = "Пересдачу можно перенести при наличии справки."
    new_body = "Пересдачу можно перенести только по заявлению деканата."
    write_docx(old_path, "Старый документ", [f"1.1. {old_body}"])
    write_docx(new_path, "Новый документ", [f"1.1. {new_body}"])
    settings = make_corpus_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "old",
                title="Старый документ",
                source_path="old/old.docx",
                effective_from=date(2026, 1, 1),
                effective_to=None,
                revision_label="ред. 1",
            )
        ],
    )
    await sync_sources(session_factory, settings)
    first = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.published is True
    assert first.corpus_version_id is not None
    old_corpus_id = first.corpus_version_id

    old_query = await create_ready_private_query(
        client,
        text="Вопрос по старой сборке",
        chat_id=100,
        source_message_id=1,
    )

    write_manifest(
        settings.sources_path,
        [
            manifest_entry(
                "old",
                title="Старый документ",
                source_path="old/old.docx",
                effective_from=date(2026, 1, 1),
                effective_to=None,
                revision_label="ред. 1",
                enabled=False,
            ),
            manifest_entry(
                "new",
                title="Новый документ",
                source_path="new/new.docx",
                effective_from=date(2026, 6, 1),
                effective_to=None,
                revision_label="ред. 2",
            ),
        ],
    )
    await sync_sources(session_factory, settings)
    second = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert second.published is True, second.validation_report["errors"]
    assert second.corpus_version_id is not None
    assert second.corpus_version_id != old_corpus_id

    old_fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(search_query="перенос пересдачи"),
            answer_json(
                claims=[
                    {
                        "text": old_body,
                        "citations": [{"label": "C1", "quote": old_body}],
                    }
                ]
            ),
        ]
    )
    assert await run_pipeline_query(session_factory, old_query, old_fake) == "completed"
    old_answer = await fetch_answer(session_factory, old_query)
    assert old_answer is not None
    old_citations = await fetch_citations(session_factory, old_answer.id)
    assert old_citations[0].quote == old_body
    old_run = await fetch_run(session_factory, old_query)
    assert old_run is not None and old_run.chunker_version == "v1"
    assert old_run.applied_filters["corpus_version_id"] == str(old_corpus_id)

    new_query = await create_ready_private_query(
        client,
        text="Вопрос по новой сборке",
        chat_id=101,
        source_message_id=1,
    )
    new_fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(search_query="перенос пересдачи"),
            answer_json(
                claims=[
                    {
                        "text": new_body,
                        "citations": [{"label": "C1", "quote": new_body}],
                    }
                ]
            ),
        ]
    )
    assert await run_pipeline_query(session_factory, new_query, new_fake) == "completed"
    new_answer = await fetch_answer(session_factory, new_query)
    assert new_answer is not None
    new_citations = await fetch_citations(session_factory, new_answer.id)
    assert new_citations[0].quote == new_body
    new_run = await fetch_run(session_factory, new_query)
    assert new_run is not None and new_run.chunker_version == "v1"
    assert new_run.applied_filters["corpus_version_id"] == str(second.corpus_version_id)

    async with session_factory() as session:
        old_corpus = await session.get(CorpusVersion, old_corpus_id)
        new_corpus = await session.get(CorpusVersion, second.corpus_version_id)
        state = await session.scalar(select(CorpusState).where(CorpusState.scope == "production"))
        old_query_row = await session.get(Query, old_query)
        new_query_row = await session.get(Query, new_query)
        old_corpus_docs = list(
            (
                await session.scalars(
                    select(CorpusDocument).where(CorpusDocument.corpus_version_id == old_corpus_id)
                )
            ).all()
        )
        new_corpus_docs = list(
            (
                await session.scalars(
                    select(CorpusDocument).where(
                        CorpusDocument.corpus_version_id == second.corpus_version_id
                    )
                )
            ).all()
        )
        old_cited_clause = await session.get(Clause, old_citations[0].clause_id)
        new_cited_clause = await session.get(Clause, new_citations[0].clause_id)
    assert old_corpus is not None and old_corpus.status == "published"
    assert new_corpus is not None and new_corpus.status == "published"
    assert state is not None and state.active_corpus_version_id == second.corpus_version_id
    assert old_query_row is not None and old_query_row.corpus_version_id == old_corpus_id
    assert new_query_row is not None
    assert new_query_row.corpus_version_id == second.corpus_version_id
    assert len(old_corpus_docs) == 1 and old_corpus_docs[0].is_current is True
    assert len(new_corpus_docs) == 1 and new_corpus_docs[0].is_current is True
    assert old_cited_clause is not None and new_cited_clause is not None
    assert old_cited_clause.document_version_id == old_corpus_docs[0].document_version_id
    assert new_cited_clause.document_version_id == new_corpus_docs[0].document_version_id
    assert old_cited_clause.document_version_id != new_cited_clause.document_version_id


async def test_chunker_version_change_keeps_old_corpus_searchable(
    client,
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    body = "Пересдачу можно перенести при наличии справки."
    write_docx(documents_dir / "doc" / "doc.docx", "Документ", [f"1.1. {body}"])
    settings = make_corpus_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [manifest_entry("doc", title="Документ", source_path="doc/doc.docx")],
    )
    await sync_sources(session_factory, settings)
    first = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.published is True
    old_query = await create_ready_private_query(
        client,
        text="Вопрос по старой версии chunker",
        chat_id=100,
        source_message_id=1,
    )
    second = await run_corpus_build(
        session_factory,
        settings,
        FakeEmbeddingModel(),
        params=ChunkerParams(chunker_version="v2"),
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert second.published is True, second.validation_report["errors"]

    old_fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(search_query="перенос пересдачи"),
            answer_json(
                claims=[
                    {
                        "text": body,
                        "citations": [{"label": "C1", "quote": body}],
                    }
                ]
            ),
        ]
    )
    assert await run_pipeline_query(session_factory, old_query, old_fake) == "completed"
    old_run = await fetch_run(session_factory, old_query)
    assert old_run is not None and old_run.chunker_version == "v1"
    old_answer = await fetch_answer(session_factory, old_query)
    assert old_answer is not None
    old_citations = await fetch_citations(session_factory, old_answer.id)
    old_chunk = await fetch_clause_chunk(session_factory, old_citations[0].chunk_id)
    assert old_chunk is not None and old_chunk.chunker_version == "v1"
    old_candidate_versions = await fetch_candidate_chunker_versions(session_factory, old_run.id)
    assert old_candidate_versions == {"v1"}

    new_query = await create_ready_private_query(
        client,
        text="Вопрос по новой версии chunker",
        chat_id=101,
        source_message_id=1,
    )
    new_fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(search_query="перенос пересдачи"),
            answer_json(
                claims=[
                    {
                        "text": body,
                        "citations": [{"label": "C1", "quote": body}],
                    }
                ]
            ),
        ]
    )
    assert await run_pipeline_query(session_factory, new_query, new_fake) == "completed"
    new_run = await fetch_run(session_factory, new_query)
    assert new_run is not None and new_run.chunker_version == "v2"
    new_answer = await fetch_answer(session_factory, new_query)
    assert new_answer is not None
    new_citations = await fetch_citations(session_factory, new_answer.id)
    new_chunk = await fetch_clause_chunk(session_factory, new_citations[0].chunk_id)
    assert new_chunk is not None and new_chunk.chunker_version == "v2"
    new_candidate_versions = await fetch_candidate_chunker_versions(session_factory, new_run.id)
    assert new_candidate_versions == {"v2"}
    async with session_factory() as session:
        chunker_versions = set(
            (await session.scalars(select(ClauseChunk.chunker_version).distinct())).all()
        )
        embeddings_count = await session.scalar(select(func.count()).select_from(ClauseEmbedding))
    assert chunker_versions == {"v1", "v2"}
    assert embeddings_count == 2


async def test_embedding_model_change_rebuilds_and_preserves_old_answer(
    client,
    session_factory,
    tmp_path: Path,
) -> None:
    documents_dir = tmp_path / "data" / "documents"
    file_path = documents_dir / "doc" / "doc.docx"
    body = "Пересдачу можно перенести при наличии справки."
    write_docx(file_path, "Документ", [f"1.1. {body}"])
    settings = make_corpus_settings(tmp_path, documents_dir=documents_dir)
    write_manifest(
        settings.sources_path,
        [manifest_entry("doc", title="Документ", source_path="doc/doc.docx")],
    )
    await sync_sources(session_factory, settings)
    old_embedding = FakeEmbeddingModel()
    first = await run_corpus_build(
        session_factory,
        settings,
        old_embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert first.published is True
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(),
            answer_json(
                claims=[
                    {
                        "text": body,
                        "citations": [{"label": "C1", "quote": body}],
                    }
                ]
            ),
        ]
    )
    assert await run_pipeline_query(session_factory, query_id, fake) == "completed"
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    citations = await fetch_citations(session_factory, answer.id)
    old_clause_id = citations[0].clause_id

    new_model_id = "Qwen/Qwen3-Embedding-0.6B-int8-onnx-v2"
    new_artifact_sha = "f" * 64
    await set_rag_config(
        session_factory,
        embedding_model_id=new_model_id,
        embedding_artifact_sha256=new_artifact_sha,
    )
    new_embedding = FakeEmbeddingModel(
        model_id=new_model_id,
        artifact_sha256=new_artifact_sha,
    )
    second = await run_corpus_build(
        session_factory,
        settings,
        new_embedding,
        validation_cases_path=tmp_path / "missing.yaml",
    )
    assert second.published is True
    assert second.corpus_version_id is not None

    async with session_factory() as session:
        old_corpus = await session.get(CorpusVersion, first.corpus_version_id)
        new_corpus = await session.get(CorpusVersion, second.corpus_version_id)
        state = await session.scalar(select(CorpusState).where(CorpusState.scope == "production"))
        stored_answer = await session.get(Answer, answer.id)
        stored_citation = await session.get(AnswerCitation, citations[0].id)
        embedding_models = set(
            (await session.scalars(select(ClauseEmbedding.embedding_model_id).distinct())).all()
        )
    assert old_corpus is not None and old_corpus.status == "published"
    assert old_corpus.embedding_model_id == old_embedding.model_id
    assert new_corpus is not None and new_corpus.embedding_model_id == new_model_id
    assert state is not None and state.active_corpus_version_id == second.corpus_version_id
    assert stored_answer is not None
    assert stored_citation is not None and stored_citation.clause_id == old_clause_id
    assert embedding_models == {old_embedding.model_id, new_model_id}


async def test_dagster_asset_builds_corpus_without_gigachat_env(
    session_factory,
    tmp_path: Path,
    monkeypatch,
) -> None:
    for key in list(os.environ):
        if key.startswith("GIGACHAT_"):
            monkeypatch.delenv(key, raising=False)

    documents_dir = tmp_path / "data" / "documents"
    write_docx(
        documents_dir / "doc" / "doc.docx",
        "Документ",
        ["1.1. Пересдачу можно перенести при наличии справки."],
    )
    settings = settings_for_database(tmp_path, session_factory)
    write_manifest(
        settings.sources_path,
        [manifest_entry("doc", title="Документ", source_path="doc/doc.docx")],
    )
    await sync_sources(session_factory, settings)

    class StubEmbeddingModel(FakeEmbeddingModel):
        def __init__(self, _settings: Settings) -> None:
            super().__init__()

    class FakeContext:
        run_id = "dagster-run-no-gigachat"

        def __init__(self) -> None:
            self.metadata: dict[str, Any] = {}

        def add_output_metadata(self, metadata: dict[str, Any]) -> None:
            self.metadata = metadata

    monkeypatch.setattr(assets_module, "OnnxEmbeddingModel", StubEmbeddingModel)
    monkeypatch.setattr(definitions_module, "get_settings", lambda: settings)
    context = FakeContext()
    decorated = definitions_module.corpus_build_asset.op.compute_fn.decorated_fn

    await asyncio.to_thread(decorated, context)

    assert context.metadata["status"] == "validated"
    assert context.metadata["published"] is True
    assert [key for key in os.environ if key.startswith("GIGACHAT_")] == []
    async with session_factory() as session:
        corpus = await session.scalar(select(CorpusVersion))
        state = await session.scalar(select(CorpusState).where(CorpusState.scope == "production"))
    assert corpus is not None and corpus.status == "published"
    assert corpus.dagster_run_id == "dagster-run-no-gigachat"
    assert state is not None and state.active_corpus_version_id == corpus.id


async def test_worker_redelivery_after_save_before_ack_does_not_duplicate_answer(
    client,
    session_factory,
) -> None:
    await ensure_corpus_version(session_factory)
    query_id = await create_ready_private_query(client)
    calls: list[uuid.UUID] = []

    class CountingPipeline:
        async def run(self, context) -> PipelineSuccess:
            calls.append(context.query_id)

            async def persist(session, query, attempt) -> None:
                session.add(
                    Answer(
                        id=uuid.uuid4(),
                        query_id=query.id,
                        outcome="answered",
                        answer_text="Единственный ответ",
                        created_at=datetime.now(UTC),
                    )
                )

            return PipelineSuccess(timings_ms={"prepare": 1.0}, persist=persist)

    class FakeMessage:
        def __init__(self, body: bytes) -> None:
            self.body = body
            self.ack_count = 0
            self.nack_count = 0
            self.reject_count = 0

        async def ack(self, multiple: bool = False) -> None:
            self.ack_count += 1

        async def nack(self, multiple: bool = False, requeue: bool = True) -> None:
            self.nack_count += 1

        async def reject(self, requeue: bool = False) -> None:
            self.reject_count += 1

    service = WorkerService(session_factory, CountingPipeline(), worker_id="worker-crash")
    assert await service.process_query(query_id) == "completed"
    assert len(calls) == 1

    redelivered = FakeMessage(
        json.dumps({"schema_version": 1, "query_id": str(query_id)}).encode("utf-8")
    )
    await handle_message(redelivered, service)

    assert redelivered.ack_count == 1
    assert redelivered.nack_count == 0
    assert len(calls) == 1
    async with session_factory() as session:
        answers_count = await session.scalar(
            select(func.count()).select_from(Answer).where(Answer.query_id == query_id)
        )
        attempts_count = await session.scalar(
            select(func.count()).select_from(QueryAttempt).where(QueryAttempt.query_id == query_id)
        )
    assert answers_count == 1
    assert attempts_count == 1


async def test_same_clarification_uses_private_history_only(
    client,
    session_factory,
) -> None:
    await ensure_corpus_version(session_factory)
    first_query = await create_ready_private_query(
        client,
        text="Первый вопрос",
        chat_id=200,
        source_message_id=1,
    )
    first_fake = FakeGigaChatClient(
        chat_responses=[interpretation_json(clarification_question="Какой предмет?")]
    )
    assert await run_pipeline_query(session_factory, first_query, first_fake) == "completed"
    claim = await client.post(
        "/v1/deliveries/claim",
        json={"limit": 10},
        headers=BOT_HEADERS,
    )
    item = claim.json()["deliveries"][0]
    report = await client.post(
        f"/v1/deliveries/{item['delivery_id']}/report",
        json={"lease_token": item["lease_token"], "status": "delivered"},
        headers=BOT_HEADERS,
    )
    assert report.status_code == 200

    second_query = await create_ready_private_query(
        client,
        text="Уточнение",
        chat_id=200,
        source_message_id=2,
    )
    second_fake = FakeGigaChatClient(
        chat_responses=[interpretation_json(clarification_question="Уточните дату?")]
    )
    assert await run_pipeline_query(session_factory, second_query, second_fake) == "completed"
    private_payload = chat_user_payload(second_fake.chat_calls[0][1])
    assert private_payload["question"] == "Уточнение"
    assert [(item["role"], item["text"]) for item in private_payload["history"]] == [
        ("user", "Первый вопрос"),
        ("assistant", "Какой предмет?"),
    ]
    private_answer = await fetch_answer(session_factory, second_query)
    assert private_answer is not None
    assert private_answer.outcome == "needs_clarification"
    assert private_answer.clarification_question == "Уточните дату?"

    inline_query = await create_ready_inline_query(
        client,
        text="Уточнение",
        inline_message_id="inline-clarification",
    )
    inline_fake = FakeGigaChatClient(
        chat_responses=[interpretation_json(clarification_question="Уточните дату?")]
    )
    assert await run_pipeline_query(session_factory, inline_query, inline_fake) == "completed"
    inline_payload = chat_user_payload(inline_fake.chat_calls[0][1])
    assert inline_payload["question"] == "Уточнение"
    assert inline_payload["history"] == []
    inline_answer = await fetch_answer(session_factory, inline_query)
    assert inline_answer is not None
    assert inline_answer.outcome == "needs_clarification"
    assert await fetch_run(session_factory, inline_query) is None


async def test_middle_chunk_is_retrieved_and_cited_by_full_clause(
    client,
    session_factory,
) -> None:
    corpus_id = await ensure_corpus_version(session_factory)
    first_part = "Первая часть содержит общие правила."
    middle_part = "Пересдачу можно перенести при наличии заявления."
    last_part = "Последняя часть описывает сроки."
    clause_text = f"{first_part} {middle_part} {last_part}"
    middle_start = len(first_part) + 1
    middle_end = middle_start + len(middle_part)
    last_start = middle_end + 1
    await add_document(
        session_factory,
        corpus_version_id=corpus_id,
        clauses=[
            ClauseSpec(
                text=clause_text,
                clause_ref="п. 7",
                chunks=[
                    ChunkSpec(0, len(first_part), vector=make_vector(0.8, 0.6)),
                    ChunkSpec(middle_start, middle_end, vector=make_vector()),
                    ChunkSpec(last_start, len(clause_text), vector=make_vector(0.6, 0.8)),
                ],
            )
        ],
    )
    await set_rag_config(session_factory, context_budget_tokens=24)
    query_id = await create_ready_private_query(
        client,
        text="Можно ли перенести пересдачу?",
    )
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(search_query="перенос пересдачи"),
            answer_json(
                claims=[
                    {
                        "text": middle_part,
                        "citations": [{"label": "C1", "quote": middle_part}],
                    }
                ]
            ),
        ]
    )

    assert (
        await run_pipeline_query(
            session_factory,
            query_id,
            fake,
            FakeEmbeddingModel(embedding_responses=[[make_vector()]]),
        )
        == "completed"
    )

    generation_payload = chat_user_payload(fake.chat_calls[1][1])
    fragments_text = " ".join(fragment["text"] for fragment in generation_payload["fragments"])
    assert middle_part in fragments_text
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    citations = await fetch_citations(session_factory, answer.id)
    assert citations[0].quote == middle_part
    async with session_factory() as session:
        clause = await session.scalar(select(Clause))
        run = await session.scalar(
            select(RetrievalRun)
            .join(QueryAttempt, RetrievalRun.query_attempt_id == QueryAttempt.id)
            .where(QueryAttempt.query_id == query_id)
        )
        assert clause is not None
        assert citations[0].clause_id == clause.id
        assert run is not None
        top_candidate = await session.scalar(
            select(RetrievalCandidate)
            .where(RetrievalCandidate.retrieval_run_id == run.id)
            .order_by(RetrievalCandidate.rank)
            .limit(1)
        )
        top_chunk = await session.get(ClauseChunk, top_candidate.chunk_id)
    assert top_candidate is not None
    assert top_chunk is not None
    assert top_candidate.rank == 1
    assert top_chunk.chunk_index == 1
