import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from ai_student_helper.db.models import (
    Answer,
    AnswerCitation,
    AnswerClaim,
    Clause,
    ClauseChunk,
    CorpusState,
    CorpusStatus,
    CorpusVersion,
    Delivery,
    DeliveryStatus,
    Document,
    DocumentSource,
    DocumentVersion,
    Query,
    QueryStatus,
)

BOT_HEADERS = {"Authorization": "Bearer bot-token"}
OPERATOR_HEADERS = {"Authorization": "Bearer operator-token"}


def private_payload(
    *,
    user_id: int = 100,
    chat_id: int = 100,
    source_message_id: int = 1,
    text: str = "Можно ли перенести пересдачу?",
) -> dict[str, Any]:
    return {
        "mode": "private",
        "text": text,
        "telegram": {
            "user_id": user_id,
            "chat_id": chat_id,
            "source_message_id": source_message_id,
        },
    }


def private_key(chat_id: int = 100, source_message_id: int = 1) -> str:
    return f"telegram:private:{chat_id}:{source_message_id}"


def inline_payload(
    *,
    user_id: int = 100,
    result_id: str = "result-1",
    inline_message_id: str = "inline-msg-1",
    text: str = "Можно ли перенести пересдачу?",
) -> dict[str, Any]:
    return {
        "mode": "inline",
        "text": text,
        "telegram": {
            "user_id": user_id,
            "result_id": result_id,
            "inline_message_id": inline_message_id,
        },
    }


def inline_key(inline_message_id: str = "inline-msg-1") -> str:
    return f"telegram:inline:{inline_message_id}"


DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B-int8-onnx"
DEFAULT_EMBEDDING_SHA = "6d0ea863f78b4a84afa3c7fcba1ec341572b5e28121aef77b7092b1dfdf679c7"


async def seed_corpus(
    session_factory: async_sessionmaker,
    *,
    version_label: str = "corpus-2026-12-15.1",
    embedding_model_id: str = DEFAULT_EMBEDDING_MODEL,
    embedding_artifact_sha256: str = DEFAULT_EMBEDDING_SHA,
    status: str = CorpusStatus.PUBLISHED.value,
) -> uuid.UUID:
    async with session_factory() as session:
        async with session.begin():
            corpus = CorpusVersion(
                id=uuid.uuid4(),
                version_label=version_label,
                status=status,
                embedding_model_id=embedding_model_id,
                embedding_artifact_sha256=embedding_artifact_sha256,
                chunker_version="v1",
                chunk_target_tokens=320,
                chunk_max_tokens=448,
                chunk_overlap_tokens=48,
                created_at=datetime.now(UTC),
            )
            session.add(corpus)
            await session.flush()
            session.add(
                CorpusState(
                    scope="production",
                    active_corpus_version_id=corpus.id,
                    updated_at=datetime.now(UTC),
                )
            )
            await session.flush()
            return corpus.id


async def create_answer(
    session_factory: async_sessionmaker,
    query_id: uuid.UUID,
    *,
    outcome: str = "answered",
    text: str = "Ответ по положению",
    reason_code: str | None = None,
    quote: str = "Текст положения",
    clause_ref: str = "п. 4.3",
    document_title: str = "Правила перевода",
    revision_label: str = "ред. от 01.09.2026",
    official_url: str = "https://example.edu/document",
    anchor_url: str | None = None,
) -> dict[str, uuid.UUID]:
    now = datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            source = DocumentSource(
                id=uuid.uuid4(),
                document_key=f"doc-{uuid.uuid4().hex}",
                name=document_title,
                source_kind="file",
                source_location="doc.docx",
                official_url=official_url,
                parser_key="docx",
                enabled=True,
            )
            session.add(source)
            await session.flush()
            document = Document(
                id=uuid.uuid4(),
                source_id=source.id,
                document_key=source.document_key,
                title=document_title,
                document_type="regulation",
                issuer="Учебный отдел",
            )
            session.add(document)
            await session.flush()
            version = DocumentVersion(
                id=uuid.uuid4(),
                document_id=document.id,
                extraction_version=1,
                revision_label=revision_label,
                fetched_at=now,
                official_url=official_url,
                artifact_uri=f"artifacts/{uuid.uuid4().hex}.docx",
                content_hash=uuid.uuid4().hex,
                extraction_status="extracted",
            )
            session.add(version)
            await session.flush()
            clause = Clause(
                id=uuid.uuid4(),
                document_version_id=version.id,
                clause_key=f"clause-{uuid.uuid4().hex}",
                clause_ref=clause_ref,
                section_path="Раздел 1",
                ordinal=0,
                text_exact=quote,
                text_for_search=quote.lower(),
                anchor_url=anchor_url,
            )
            session.add(clause)
            await session.flush()
            chunk = ClauseChunk(
                id=uuid.uuid4(),
                clause_id=clause.id,
                chunker_version="v1",
                chunk_index=0,
                char_start=0,
                char_end=len(quote),
                token_count=2,
                embedding_text=quote,
                input_hash=uuid.uuid4().hex,
                created_at=now,
            )
            session.add(chunk)
            await session.flush()
            answer = Answer(
                id=uuid.uuid4(),
                query_id=query_id,
                outcome=outcome,
                answer_text=text,
                reason_code=reason_code,
                clarification_question=None,
                created_at=now,
            )
            session.add(answer)
            await session.flush()
            claim = AnswerClaim(
                id=uuid.uuid4(),
                answer_id=answer.id,
                position=0,
                text="Тезис",
            )
            session.add(claim)
            await session.flush()
            session.add(
                AnswerCitation(
                    id=uuid.uuid4(),
                    answer_id=answer.id,
                    claim_id=claim.id,
                    position=0,
                    clause_id=clause.id,
                    chunk_id=chunk.id,
                    quote=quote,
                )
            )
            await session.flush()
            return {
                "answer_id": answer.id,
                "clause_id": clause.id,
                "chunk_id": chunk.id,
            }


async def mark_query_completed(
    session_factory: async_sessionmaker,
    query_id: uuid.UUID,
    *,
    outcome: str = "answered",
    text: str = "Ответ по положению",
    reason_code: str | None = None,
) -> dict[str, uuid.UUID]:
    data = await create_answer(
        session_factory,
        query_id,
        outcome=outcome,
        text=text,
        reason_code=reason_code,
    )
    now = datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            query = await session.get(Query, query_id)
            assert query is not None
            query.status = QueryStatus.COMPLETED.value
            query.finished_at = now
            delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query_id))
            if delivery is not None:
                delivery.status = DeliveryStatus.READY.value
                delivery.updated_at = now
    return data


async def mark_query_failed(
    session_factory: async_sessionmaker,
    query_id: uuid.UUID,
    *,
    error_code: str = "MODEL_ERROR",
) -> None:
    now = datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            query = await session.get(Query, query_id)
            assert query is not None
            query.status = QueryStatus.FAILED.value
            query.error_code = error_code
            query.finished_at = now
            delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query_id))
            if delivery is not None:
                delivery.status = DeliveryStatus.READY.value
                delivery.updated_at = now


async def get_delivery(
    session_factory: async_sessionmaker,
    query_id: uuid.UUID,
) -> Delivery | None:
    async with session_factory() as session:
        return await session.scalar(select(Delivery).where(Delivery.query_id == query_id))


async def get_query(
    session_factory: async_sessionmaker,
    query_id: uuid.UUID,
) -> Query | None:
    async with session_factory() as session:
        return await session.get(Query, query_id)
