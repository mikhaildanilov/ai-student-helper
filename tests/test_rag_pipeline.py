import uuid
from pathlib import Path

import pytest
from sqlalchemy import select

from ai_student_helper.config import Settings
from ai_student_helper.db.models import (
    Answer,
    AnswerCitation,
    AnswerClaim,
    CorpusSnapshot,
    Delivery,
    Query,
    QueryAttempt,
    RetrievalCandidate,
    RetrievalRun,
)
from ai_student_helper.rag.client import ModelPermanentError, ModelTransientError
from ai_student_helper.rag.embeddings import OnnxEmbeddingModel
from ai_student_helper.rag.pipeline import RagPipelineImpl
from ai_student_helper.rag.retrieval import ClauseData, _references_in_text
from ai_student_helper.worker.app import WorkerService
from tests.api_helpers import BOT_HEADERS
from tests.rag_helpers import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_SHA,
    DEFAULT_GENERATION_MODEL,
    ChunkSpec,
    ClauseSpec,
    DocumentSpec,
    FakeEmbeddingModel,
    FakeGigaChatClient,
    add_document,
    answer_json,
    chat_system_prompt,
    chat_user_payload,
    create_ready_inline_query,
    create_ready_private_query,
    ensure_corpus_snapshot,
    interpretation_json,
    make_vector,
    set_rag_config,
)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


@pytest.fixture
async def corpus_id(session_factory):
    return await ensure_corpus_snapshot(session_factory)


def make_settings() -> Settings:
    return Settings(_env_file=None, prompts_dir=PROMPTS_DIR)


async def run_query(
    session_factory,
    query_id: uuid.UUID,
    fake_client: FakeGigaChatClient,
    embedding_model: FakeEmbeddingModel | None = None,
) -> str:
    pipeline = RagPipelineImpl(
        make_settings(),
        session_factory,
        fake_client,
        embedding_model if embedding_model is not None else FakeEmbeddingModel(),
    )
    service = WorkerService(session_factory, pipeline, worker_id="worker-rag")
    return await service.process_query(query_id)


async def fetch_answer(session_factory, query_id: uuid.UUID) -> Answer | None:
    async with session_factory() as session:
        return await session.scalar(select(Answer).where(Answer.query_id == query_id))


async def fetch_claims(session_factory, answer_id: uuid.UUID) -> list[AnswerClaim]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(
                    select(AnswerClaim)
                    .where(AnswerClaim.answer_id == answer_id)
                    .order_by(AnswerClaim.position)
                )
            ).all()
        )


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


async def fetch_attempts(session_factory, query_id: uuid.UUID) -> list[QueryAttempt]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(
                    select(QueryAttempt)
                    .where(QueryAttempt.query_id == query_id)
                    .order_by(QueryAttempt.attempt_no)
                )
            ).all()
        )


async def fetch_run(session_factory, attempt_id: uuid.UUID) -> RetrievalRun | None:
    async with session_factory() as session:
        return await session.scalar(
            select(RetrievalRun).where(RetrievalRun.query_attempt_id == attempt_id)
        )


async def fetch_candidates(
    session_factory,
    run_id: uuid.UUID,
) -> list[RetrievalCandidate]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(
                    select(RetrievalCandidate)
                    .where(RetrievalCandidate.retrieval_run_id == run_id)
                    .order_by(RetrievalCandidate.rank)
                )
            ).all()
        )


async def fetch_query_and_delivery(session_factory, query_id: uuid.UUID):
    async with session_factory() as session:
        query = await session.get(Query, query_id)
        delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query_id))
        return query, delivery


async def test_answered_pipeline_persists_answer_citations_and_trace(
    client,
    session_factory,
    corpus_id,
) -> None:
    clause_text = "Пересдачу можно перенести при наличии справки."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text=clause_text, clause_ref="п. 4.3")],
    )
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(search_query="перенос пересдачи"),
            answer_json(
                claims=[
                    {
                        "text": clause_text,
                        "citations": [{"label": "C1", "quote": clause_text}],
                    }
                ]
            ),
        ]
    )
    embedding = FakeEmbeddingModel()

    result = await run_query(session_factory, query_id, fake, embedding)

    assert result == "completed"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "completed"
    assert query.original_text == "Можно ли перенести пересдачу?"
    assert delivery is not None
    assert delivery.status == "ready"
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    assert answer.outcome == "answered"
    assert answer.answer_text == clause_text
    assert answer.reason_code is None
    assert answer.clarification_question is None
    claims = await fetch_claims(session_factory, answer.id)
    assert len(claims) == 1
    assert claims[0].text == clause_text
    citations = await fetch_citations(session_factory, answer.id)
    assert len(citations) == 1
    assert citations[0].quote == clause_text
    assert citations[0].clause_id is not None
    assert citations[0].chunk_id is not None
    attempts = await fetch_attempts(session_factory, query_id)
    assert len(attempts) == 1
    assert attempts[0].status == "completed"
    assert attempts[0].prompt_version == "v1"
    assert attempts[0].generation_model_id == DEFAULT_GENERATION_MODEL
    assert attempts[0].embedding_model_id == DEFAULT_EMBEDDING_MODEL
    assert set(attempts[0].timings_ms or {}) >= {
        "prepare",
        "embedding",
        "retrieval",
        "generation",
        "validation",
        "persist",
    }
    run = await fetch_run(session_factory, attempts[0].id)
    assert run is not None
    assert run.search_text == "перенос пересдачи"
    assert run.strategy == "chunk_cosine"
    assert run.chunk_top_k == 20
    assert run.top_k == 5
    assert run.chunker_version == "v1"
    assert run.embedding_model_id == DEFAULT_EMBEDDING_MODEL
    assert len(run.model_input_hash) == 64
    assert run.applied_filters["embedding_artifact_sha256"] == DEFAULT_EMBEDDING_SHA
    candidates = await fetch_candidates(session_factory, run.id)
    assert len(candidates) == 1
    assert candidates[0].rank == 1
    assert candidates[0].clause_rank == 1
    assert candidates[0].distance == pytest.approx(0.0, abs=1e-6)
    assert candidates[0].included_in_prompt is True
    assert candidates[0].cited_in_answer is True
    assert candidates[0].reject_reason is None
    assert len(fake.chat_calls) == 2
    assert all(call_model == DEFAULT_GENERATION_MODEL for call_model, _ in fake.chat_calls)
    assert "интерпретации" in chat_system_prompt(fake.chat_calls[0][1])
    interpretation_payload = chat_user_payload(fake.chat_calls[0][1])
    assert interpretation_payload["question"] == "Можно ли перенести пересдачу?"
    assert interpretation_payload["history"] == []
    assert interpretation_payload["attempt_id"] == str(attempts[0].id)
    generation_payload = chat_user_payload(fake.chat_calls[1][1])
    assert generation_payload["max_answer_chars"] == 3000
    assert generation_payload["attempt_id"] == str(attempts[0].id)
    forbidden = {"chat_id", "inline_message_id", "telegram_user_id"}
    assert forbidden.isdisjoint(interpretation_payload)
    assert forbidden.isdisjoint(generation_payload)
    fragment = generation_payload["fragments"][0]
    assert fragment["label"] == "C1"
    assert fragment["full_clause"] is True
    assert fragment["text"] == clause_text
    assert embedding.embed_calls == [["перенос пересдачи"]]


async def test_search_query_is_normalized_like_documents(
    client,
    session_factory,
    corpus_id,
) -> None:
    clause_text = "Пересдачу можно перенести при наличии справки."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text=clause_text)],
    )
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(search_query="перенос\u00a0пересдачи   срочно"),
            answer_json(
                claims=[
                    {
                        "text": clause_text,
                        "citations": [{"label": "C1", "quote": clause_text}],
                    }
                ]
            ),
        ]
    )
    embedding = FakeEmbeddingModel()

    assert await run_query(session_factory, query_id, fake, embedding) == "completed"
    attempts = await fetch_attempts(session_factory, query_id)
    run = await fetch_run(session_factory, attempts[0].id)
    assert run is not None
    assert run.search_text == "перенос пересдачи срочно"
    assert embedding.embed_calls == [["перенос пересдачи срочно"]]


async def test_partial_outcome_contains_unsupported_parts(
    client,
    session_factory,
    corpus_id,
) -> None:
    clause_text = "Пересдачу можно перенести при наличии справки."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text=clause_text)],
    )
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(),
            answer_json(
                claims=[
                    {
                        "text": "Пересдачу можно перенести.",
                        "citations": [{"label": "C1", "quote": clause_text}],
                    }
                ],
                unsupported_parts=["Сроки переноса"],
            ),
        ]
    )

    assert await run_query(session_factory, query_id, fake) == "completed"
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    assert answer.outcome == "partial"
    assert "Сроки переноса" in answer.answer_text
    assert "Что не подтверждено" in answer.answer_text
    assert answer.reason_code is None


async def test_insufficient_evidence_no_relevant_clause(
    client,
    session_factory,
    corpus_id,
) -> None:
    clause_text = "Пересдачу можно перенести при наличии справки."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text=clause_text)],
    )
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(),
            answer_json(claims=[], unsupported_parts=["Нет подтверждения"]),
        ]
    )

    assert await run_query(session_factory, query_id, fake) == "completed"
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    assert answer.outcome == "insufficient_evidence"
    assert answer.reason_code == "NO_RELEVANT_CLAUSE"
    assert "Нет подтверждения" in answer.answer_text
    claims = await fetch_claims(session_factory, answer.id)
    assert claims == []
    attempts = await fetch_attempts(session_factory, query_id)
    run = await fetch_run(session_factory, attempts[0].id)
    assert run is not None
    candidates = await fetch_candidates(session_factory, run.id)
    assert len(candidates) == 1
    assert candidates[0].included_in_prompt is True
    assert candidates[0].cited_in_answer is False
    assert candidates[0].reject_reason == "NOT_CITED"


async def test_needs_clarification_before_search(
    client,
    session_factory,
    corpus_id,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести при наличии справки.")],
    )
    query_id = await create_ready_private_query(client, text="А можно перенести?")
    question = "Уточните, о какой пересдаче идёт речь?"
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(clarification_question=question),
        ]
    )
    embedding = FakeEmbeddingModel()

    assert await run_query(session_factory, query_id, fake, embedding) == "completed"
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    assert answer.outcome == "needs_clarification"
    assert answer.answer_text == question
    assert answer.clarification_question == question
    assert answer.reason_code is None
    assert embedding.embed_calls == []
    assert len(fake.chat_calls) == 1
    attempts = await fetch_attempts(session_factory, query_id)
    assert await fetch_run(session_factory, attempts[0].id) is None
    assert await fetch_claims(session_factory, answer.id) == []


async def test_conflicting_sources_requires_two_clauses(
    client,
    session_factory,
    corpus_id,
) -> None:
    first_text = "Пересдачу можно перенести по справке."
    second_text = "Пересдачу нельзя перенести."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        spec=DocumentSpec(
            title="Правила перевода",
            clauses=[
                ClauseSpec(
                    text=first_text,
                    clause_ref="п. 1",
                    chunks=[ChunkSpec(0, len(first_text), vector=make_vector())],
                )
            ],
        ),
    )
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        spec=DocumentSpec(
            title="Правила пересдачи",
            clauses=[
                ClauseSpec(
                    text=second_text,
                    clause_ref="п. 2",
                    chunks=[
                        ChunkSpec(
                            0,
                            len(second_text),
                            vector=make_vector(0.8, 0.6),
                        )
                    ],
                )
            ],
        ),
    )
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(),
            answer_json(
                claims=[
                    {
                        "text": "В документах есть противоречие.",
                        "citations": [
                            {"label": "C1", "quote": first_text},
                            {"label": "C2", "quote": second_text},
                        ],
                    }
                ],
                conflicting=True,
            ),
        ]
    )

    assert await run_query(session_factory, query_id, fake) == "completed"
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    assert answer.outcome == "conflicting_sources"
    assert "противоречащие" in answer.answer_text
    citations = await fetch_citations(session_factory, answer.id)
    assert len(citations) == 2
    assert citations[0].clause_id != citations[1].clause_id


async def test_historical_question_returns_unavailable_without_search(
    client,
    session_factory,
    corpus_id,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести при наличии справки.")],
    )
    query_id = await create_ready_private_query(
        client,
        text="Можно ли было перенести пересдачу в 2025 году?",
    )
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(
                search_query="перенос пересдачи 2025",
                requires_historical_data=True,
            )
        ]
    )
    embedding = FakeEmbeddingModel()

    assert await run_query(session_factory, query_id, fake, embedding) == "completed"
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    assert answer.outcome == "insufficient_evidence"
    assert answer.reason_code == "HISTORICAL_DATA_UNAVAILABLE"
    assert "исторических" in answer.answer_text
    assert len(fake.chat_calls) == 1
    assert embedding.embed_calls == []
    attempts = await fetch_attempts(session_factory, query_id)
    assert await fetch_run(session_factory, attempts[0].id) is None


async def test_historical_question_answer_too_long_fails_permanently(
    client,
    session_factory,
    corpus_id,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести при наличии справки.")],
    )
    await set_rag_config(session_factory, max_answer_chars=10)
    query_id = await create_ready_private_query(
        client,
        text="Можно ли было перенести пересдачу в 2025 году?",
    )
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(
                search_query="перенос пересдачи 2025",
                requires_historical_data=True,
            )
        ]
    )
    embedding = FakeEmbeddingModel()

    assert await run_query(session_factory, query_id, fake, embedding) == "permanent_error"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "ANSWER_TOO_LONG"
    assert delivery is not None
    assert delivery.status == "ready"
    assert await fetch_answer(session_factory, query_id) is None
    assert embedding.embed_calls == []


async def test_invalid_citation_repaired_successfully(
    client,
    session_factory,
    corpus_id,
) -> None:
    clause_text = "Пересдачу можно перенести при наличии справки."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text=clause_text)],
    )
    query_id = await create_ready_private_query(client)
    invalid = answer_json(
        claims=[
            {
                "text": "Пересдачу можно перенести.",
                "citations": [{"label": "C1", "quote": "Неверная цитата"}],
            }
        ]
    )
    repaired = answer_json(
        claims=[
            {
                "text": "Пересдачу можно перенести.",
                "citations": [{"label": "C1", "quote": clause_text}],
            }
        ]
    )
    fake = FakeGigaChatClient(chat_responses=[interpretation_json(), invalid, repaired])

    assert await run_query(session_factory, query_id, fake) == "completed"
    assert len(fake.chat_calls) == 3
    assert "исправляешь" in chat_system_prompt(fake.chat_calls[2][1])
    attempts = await fetch_attempts(session_factory, query_id)
    payloads = [chat_user_payload(call[1]) for call in fake.chat_calls]
    assert all(payload["attempt_id"] == str(attempts[0].id) for payload in payloads)
    assert all(
        {"chat_id", "inline_message_id", "telegram_user_id"}.isdisjoint(payload)
        for payload in payloads
    )
    repair_payload = payloads[2]
    assert repair_payload["previous_output"] == invalid
    assert repair_payload["errors"]
    assert repair_payload["fragments"] == payloads[1]["fragments"]
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    assert answer.outcome == "answered"


async def test_invalid_citation_after_repair_fails_permanently(
    client,
    session_factory,
    corpus_id,
) -> None:
    clause_text = "Пересдачу можно перенести при наличии справки."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text=clause_text)],
    )
    query_id = await create_ready_private_query(client)
    invalid = answer_json(
        claims=[
            {
                "text": "Тезис",
                "citations": [{"label": "C1", "quote": "Нет такой фразы"}],
            }
        ]
    )
    fake = FakeGigaChatClient(chat_responses=[interpretation_json(), invalid, invalid])

    assert await run_query(session_factory, query_id, fake) == "permanent_error"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "INVALID_MODEL_OUTPUT"
    assert delivery is not None
    assert delivery.status == "ready"
    assert await fetch_answer(session_factory, query_id) is None
    attempts = await fetch_attempts(session_factory, query_id)
    assert attempts[0].status == "failed"
    assert attempts[0].error_code == "INVALID_MODEL_OUTPUT"
    assert await fetch_run(session_factory, attempts[0].id) is None


async def test_answer_length_repair_success_and_failure(
    client,
    session_factory,
    corpus_id,
) -> None:
    clause_text = "Справка нужна для переноса."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text=clause_text)],
    )
    await set_rag_config(session_factory, max_answer_chars=40)
    query_id = await create_ready_private_query(client)
    long_claim = "Очень длинный текст ответа, который точно превышает лимит символов"
    short_claim = "Нужна справка."
    long_response = answer_json(
        claims=[
            {
                "text": long_claim,
                "citations": [{"label": "C1", "quote": clause_text}],
            }
        ]
    )
    short_response = answer_json(
        claims=[
            {
                "text": short_claim,
                "citations": [{"label": "C1", "quote": clause_text}],
            }
        ]
    )
    fake = FakeGigaChatClient(chat_responses=[interpretation_json(), long_response, short_response])

    assert await run_query(session_factory, query_id, fake) == "completed"
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    assert answer.answer_text == short_claim
    assert len(answer.answer_text) <= 40

    second_query = await create_ready_private_query(
        client,
        chat_id=200,
        source_message_id=1,
    )
    fake_failure = FakeGigaChatClient(
        chat_responses=[interpretation_json(), long_response, long_response]
    )
    assert await run_query(session_factory, second_query, fake_failure) == "permanent_error"
    query, delivery = await fetch_query_and_delivery(session_factory, second_query)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "ANSWER_TOO_LONG"
    assert delivery is not None
    assert delivery.status == "ready"
    assert await fetch_answer(session_factory, second_query) is None


async def test_long_search_query_fails_without_embedding_or_generation(
    client,
    session_factory,
    corpus_id,
) -> None:
    clause_text = "Пересдачу можно перенести при наличии справки."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text=clause_text)],
    )
    await set_rag_config(session_factory, embedding_max_input_tokens=10)
    query_id = await create_ready_private_query(client, text="Длинный вопрос студента")
    long_query = " ".join(["слово"] * 20)
    fake = FakeGigaChatClient(
        chat_responses=[interpretation_json(search_query=long_query)]
    )
    embedding = FakeEmbeddingModel(max_input_tokens=10)

    assert await run_query(session_factory, query_id, fake, embedding) == "permanent_error"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "QUERY_TOO_LONG"
    assert delivery is not None
    assert delivery.status == "ready"
    assert len(fake.chat_calls) == 1
    assert embedding.embed_calls == []
    assert await fetch_answer(session_factory, query_id) is None
    attempts = await fetch_attempts(session_factory, query_id)
    assert attempts[0].status == "failed"
    assert attempts[0].error_code == "QUERY_TOO_LONG"
    assert await fetch_run(session_factory, attempts[0].id) is None


async def test_long_clause_uses_chunks_when_full_text_does_not_fit_budget(
    client,
    session_factory,
    corpus_id,
) -> None:
    first_part = "Справка нужна для переноса пересдачи студенту."
    second_part = "Сроки переноса определяет учебный отдел университета."
    clause_text = f"{first_part} {second_part}"
    split = len(first_part)
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[
            ClauseSpec(
                text=clause_text,
                clause_ref="п. 6",
                chunks=[
                    ChunkSpec(
                        0,
                        split,
                        vector=make_vector(),
                    ),
                    ChunkSpec(
                        split + 1,
                        len(clause_text),
                        vector=make_vector(0.8, 0.6),
                    ),
                ],
            )
        ],
    )
    await set_rag_config(session_factory, context_budget_tokens=24)
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(),
            answer_json(
                claims=[
                    {
                        "text": "Нужна справка для переноса.",
                        "citations": [{"label": "C1", "quote": first_part}],
                    }
                ]
            ),
        ]
    )

    assert await run_query(session_factory, query_id, fake) == "completed"
    generation_payload = chat_user_payload(fake.chat_calls[1][1])
    fragment = generation_payload["fragments"][0]
    assert fragment["full_clause"] is False
    assert fragment["chunk_range"] == [0, 0]
    assert second_part not in fragment["text"]
    assert first_part in fragment["text"]
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    citations = await fetch_citations(session_factory, answer.id)
    assert len(citations) == 1
    assert citations[0].clause_id is not None
    assert citations[0].chunk_id is not None
    attempts = await fetch_attempts(session_factory, query_id)
    run = await fetch_run(session_factory, attempts[0].id)
    assert run is not None
    candidates = await fetch_candidates(session_factory, run.id)
    assert len(candidates) == 2
    included = [item for item in candidates if item.included_in_prompt]
    excluded = [item for item in candidates if not item.included_in_prompt]
    assert len(included) == 1
    assert included[0].cited_in_answer is True
    assert len(excluded) == 1
    assert excluded[0].reject_reason == "CONTEXT_BUDGET"


async def test_neighbor_chunks_loaded_when_full_clause_does_not_fit_budget(
    client,
    session_factory,
    corpus_id,
) -> None:
    first_text = "Первая часть содержит общие правила и условия."
    middle_text = "Пересдачу можно перенести при наличии заявления."
    last_text = "Последняя часть описывает сроки и порядок."
    clause_text = f"{first_text} {middle_text} {last_text}"
    middle_start = len(first_text) + 1
    middle_end = middle_start + len(middle_text)
    last_start = middle_end + 1
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[
            ClauseSpec(
                text=clause_text,
                clause_ref="п. 7",
                chunks=[
                    ChunkSpec(0, len(first_text), vector=make_vector(0.8, 0.6)),
                    ChunkSpec(middle_start, middle_end, vector=make_vector()),
                    ChunkSpec(last_start, len(clause_text), vector=make_vector(0.6, 0.8)),
                ],
            )
        ],
    )
    await set_rag_config(
        session_factory,
        chunk_top_k=1,
        context_budget_tokens=30,
    )
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(),
            answer_json(
                claims=[
                    {
                        "text": middle_text,
                        "citations": [{"label": "C1", "quote": middle_text}],
                    }
                ]
            ),
        ]
    )

    assert await run_query(session_factory, query_id, fake) == "completed"
    generation_payload = chat_user_payload(fake.chat_calls[1][1])
    fragment = generation_payload["fragments"][0]
    assert fragment["full_clause"] is False
    assert fragment["chunk_range"] == [0, 1]
    assert first_text in fragment["text"]
    assert middle_text in fragment["text"]
    assert last_text not in fragment["text"]
    attempts = await fetch_attempts(session_factory, query_id)
    run = await fetch_run(session_factory, attempts[0].id)
    assert run is not None
    candidates = await fetch_candidates(session_factory, run.id)
    assert len(candidates) == 1
    assert candidates[0].included_in_prompt is True
    assert candidates[0].cited_in_answer is True


def test_reference_pattern_supports_clause_ref_forms() -> None:
    def clause(clause_ref: str) -> ClauseData:
        return ClauseData(
            id=uuid.uuid4(),
            corpus_document_id=uuid.uuid4(),
            clause_key=f"clause-{clause_ref}",
            clause_ref=clause_ref,
            section_path=None,
            ordinal=0,
            text_exact="Текст",
        )

    for clause_ref in ("пункт 2.1", "п. 2.1", "2.1"):
        assert _references_in_text("регулируется пунктом 2.1.", clause(clause_ref)) is not None
        assert _references_in_text("порядок из 2.1", clause(clause_ref)) is not None
    assert _references_in_text("порядок из 2.1.3", clause("п. 2.1")) is None
    assert _references_in_text("см. Приложение 1 к правилам", clause("Приложение 1")) is not None
    assert _references_in_text("Порядок перевода студентов", clause("Порядок перевода")) is not None


async def test_context_expansion_by_clause_ref(
    client,
    session_factory,
    corpus_id,
) -> None:
    referencing = "Порядок перевода регулируется пунктом 2.1."
    referenced = "Пересдачу можно перенести при наличии справки."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[
            ClauseSpec(
                text=referencing,
                clause_ref="п. 1.1",
                chunks=[ChunkSpec(0, len(referencing), vector=make_vector())],
            ),
            ClauseSpec(
                text=referenced,
                clause_ref="п. 2.1",
                chunks=[
                    ChunkSpec(
                        0,
                        len(referenced),
                        vector=make_vector(0.8, 0.6),
                    )
                ],
            ),
        ],
    )
    await set_rag_config(session_factory, top_k=1)
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(),
            answer_json(
                claims=[
                    {
                        "text": referenced,
                        "citations": [{"label": "C2", "quote": referenced}],
                    }
                ]
            ),
        ]
    )

    assert await run_query(session_factory, query_id, fake) == "completed"
    generation_payload = chat_user_payload(fake.chat_calls[1][1])
    assert [fragment["label"] for fragment in generation_payload["fragments"]] == [
        "C1",
        "C2",
    ]
    assert generation_payload["fragments"][1]["text"] == referenced
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    citations = await fetch_citations(session_factory, answer.id)
    assert len(citations) == 1
    attempts = await fetch_attempts(session_factory, query_id)
    run = await fetch_run(session_factory, attempts[0].id)
    assert run is not None
    candidates = await fetch_candidates(session_factory, run.id)
    assert len(candidates) == 2
    cited = [item for item in candidates if item.cited_in_answer]
    assert len(cited) == 1
    assert cited[0].included_in_prompt is True
    assert cited[0].clause_id == citations[0].clause_id
    excluded = [item for item in candidates if not item.cited_in_answer]
    assert excluded[0].included_in_prompt is True
    assert excluded[0].reject_reason == "NOT_CITED"
    assert {item.clause_rank for item in candidates} == {1, 2}


async def test_quote_validation_normalizes_unicode_and_whitespace(
    client,
    session_factory,
    corpus_id,
) -> None:
    clause_text = "Пересдачу\u00a0можно  перенести\nпри наличии справки."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text=clause_text)],
    )
    query_id = await create_ready_private_query(client)
    model_quote = "Пересдачу можно перенести при наличии справки."
    fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(),
            answer_json(
                claims=[
                    {
                        "text": "Пересдачу можно перенести.",
                        "citations": [{"label": "C1", "quote": model_quote}],
                    }
                ]
            ),
        ]
    )

    assert await run_query(session_factory, query_id, fake) == "completed"
    answer = await fetch_answer(session_factory, query_id)
    assert answer is not None
    citations = await fetch_citations(session_factory, answer.id)
    assert citations[0].quote == model_quote


async def test_private_history_uses_delivered_assistant_messages_and_inline_has_none(
    client,
    session_factory,
    corpus_id,
) -> None:
    clause_text = "Пересдачу можно перенести при наличии справки."
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text=clause_text)],
    )
    first_query = await create_ready_private_query(client, text="Первый вопрос")
    first_fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(),
            answer_json(
                claims=[
                    {
                        "text": "Первый ответ.",
                        "citations": [{"label": "C1", "quote": clause_text}],
                    }
                ]
            ),
        ]
    )
    assert await run_query(session_factory, first_query, first_fake) == "completed"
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
        text="Второй вопрос",
        source_message_id=2,
    )
    second_fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(),
            answer_json(
                claims=[
                    {
                        "text": "Второй ответ.",
                        "citations": [{"label": "C1", "quote": clause_text}],
                    }
                ]
            ),
        ]
    )
    assert await run_query(session_factory, second_query, second_fake) == "completed"
    payload = chat_user_payload(second_fake.chat_calls[0][1])
    assert payload["question"] == "Второй вопрос"
    assert [(item["role"], item["text"]) for item in payload["history"]] == [
        ("user", "Первый вопрос"),
        ("assistant", "Первый ответ."),
    ]

    inline_query = await create_ready_inline_query(client, text="Вопрос inline")
    inline_fake = FakeGigaChatClient(
        chat_responses=[
            interpretation_json(),
            answer_json(
                claims=[
                    {
                        "text": "Inline ответ.",
                        "citations": [{"label": "C1", "quote": clause_text}],
                    }
                ]
            ),
        ]
    )
    assert await run_query(session_factory, inline_query, inline_fake) == "completed"
    inline_payload = chat_user_payload(inline_fake.chat_calls[0][1])
    assert inline_payload["history"] == []


async def test_missing_prompt_version_fails_permanently(
    client,
    session_factory,
    corpus_id,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести.")],
    )
    await set_rag_config(session_factory, prompt_version="v999")
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient()

    assert await run_query(session_factory, query_id, fake) == "permanent_error"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "PROMPT_NOT_FOUND"
    assert delivery is not None
    assert delivery.status == "ready"
    assert fake.chat_calls == []


async def test_transient_model_error_returns_to_accepted(
    client,
    session_factory,
    corpus_id,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести.")],
    )
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(chat_responses=[ModelTransientError("MODEL_UNAVAILABLE")])

    assert await run_query(session_factory, query_id, fake) == "transient_error"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "accepted"
    assert query.attempt_count == 1
    assert delivery is not None
    assert delivery.status == "pending"
    attempts = await fetch_attempts(session_factory, query_id)
    assert attempts[0].status == "failed"
    assert attempts[0].error_code == "MODEL_UNAVAILABLE"


async def test_embedding_dimension_mismatch_is_permanent(
    client,
    session_factory,
    corpus_id,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести.")],
    )
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(chat_responses=[interpretation_json()])
    embedding = FakeEmbeddingModel(embedding_responses=[[make_vector()[:512]]])

    assert await run_query(session_factory, query_id, fake, embedding) == "permanent_error"
    query, _ = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "EMBEDDING_DIMENSION_MISMATCH"
    assert await fetch_answer(session_factory, query_id) is None


async def test_embedding_transient_error_from_model_returns_to_accepted(
    client,
    session_factory,
    corpus_id,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести.")],
    )
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(chat_responses=[interpretation_json()])
    embedding = FakeEmbeddingModel(embed_error=ModelTransientError("EMBEDDING_INFERENCE_FAILED"))

    assert await run_query(session_factory, query_id, fake, embedding) == "transient_error"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "accepted"
    assert query.attempt_count == 1
    assert delivery is not None
    assert delivery.status == "pending"
    attempts = await fetch_attempts(session_factory, query_id)
    assert attempts[0].status == "failed"
    assert attempts[0].error_code == "EMBEDDING_INFERENCE_FAILED"


async def test_embedding_permanent_error_from_model_fails_query(
    client,
    session_factory,
    corpus_id,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести.")],
    )
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient(chat_responses=[interpretation_json()])
    embedding = FakeEmbeddingModel(embed_error=ModelPermanentError("EMBEDDING_MODEL_UNAVAILABLE"))

    assert await run_query(session_factory, query_id, fake, embedding) == "permanent_error"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "EMBEDDING_MODEL_UNAVAILABLE"
    assert delivery is not None
    assert delivery.status == "ready"
    attempts = await fetch_attempts(session_factory, query_id)
    assert attempts[0].status == "failed"
    assert attempts[0].error_code == "EMBEDDING_MODEL_UNAVAILABLE"
    assert await fetch_answer(session_factory, query_id) is None


async def test_pipeline_embedding_metadata_failure_is_permanent(
    client,
    session_factory,
    corpus_id,
    tmp_path: Path,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести.")],
    )
    query_id = await create_ready_private_query(client)
    settings = Settings(
        _env_file=None,
        prompts_dir=PROMPTS_DIR,
        embedding_onnx_model_path=tmp_path / "missing.onnx",
        embedding_tokenizer_path=tmp_path / "missing-tokenizer",
    )
    fake_chat = FakeGigaChatClient()
    pipeline = RagPipelineImpl(
        settings,
        session_factory,
        fake_chat,
        OnnxEmbeddingModel(settings),
    )
    service = WorkerService(session_factory, pipeline, worker_id="worker-rag")

    result = await service.process_query(query_id)

    assert result == "permanent_error"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "EMBEDDING_MODEL_UNAVAILABLE"
    assert delivery is not None
    assert delivery.status == "ready"
    assert fake_chat.chat_calls == []


async def test_pipeline_rejects_corpus_artifact_mismatch(
    client,
    session_factory,
    corpus_id,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести.")],
    )
    query_id = await create_ready_private_query(client)
    async with session_factory() as session:
        async with session.begin():
            corpus = await session.get(CorpusSnapshot, corpus_id)
            assert corpus is not None
            corpus.embedding_artifact_sha256 = "other-sha"
    fake = FakeGigaChatClient()
    embedding = FakeEmbeddingModel()

    assert await run_query(session_factory, query_id, fake, embedding) == "permanent_error"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "CONFIGURATION_MISMATCH"
    assert delivery is not None
    assert delivery.status == "ready"
    assert fake.chat_calls == []
    assert embedding.embed_calls == []


@pytest.mark.parametrize(
    "embedding_kwargs",
    [
        {"model_id": "OtherModel"},
        {"artifact_sha256": "other-sha"},
    ],
)
async def test_pipeline_rejects_loaded_embedding_model_mismatch(
    client,
    session_factory,
    corpus_id,
    embedding_kwargs,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести.")],
    )
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient()
    embedding = FakeEmbeddingModel(**embedding_kwargs)

    assert await run_query(session_factory, query_id, fake, embedding) == "permanent_error"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "CONFIGURATION_MISMATCH"
    assert delivery is not None
    assert delivery.status == "ready"
    assert fake.chat_calls == []


async def test_pipeline_rejects_config_limit_above_model_limit(
    client,
    session_factory,
    corpus_id,
) -> None:
    await add_document(
        session_factory,
        corpus_snapshot_id=corpus_id,
        clauses=[ClauseSpec(text="Пересдачу можно перенести.")],
    )
    await set_rag_config(session_factory, embedding_max_input_tokens=100)
    query_id = await create_ready_private_query(client)
    fake = FakeGigaChatClient()
    embedding = FakeEmbeddingModel(max_input_tokens=50)

    assert await run_query(session_factory, query_id, fake, embedding) == "permanent_error"
    query, delivery = await fetch_query_and_delivery(session_factory, query_id)
    assert query is not None
    assert query.status == "failed"
    assert query.error_code == "CONFIGURATION_MISMATCH"
    assert delivery is not None
    assert delivery.status == "ready"
    assert fake.chat_calls == []
