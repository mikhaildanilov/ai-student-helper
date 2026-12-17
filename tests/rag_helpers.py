import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from ai_student_helper.db.models import (
    Clause,
    ClauseChunk,
    ClauseEmbedding,
    CorpusDocument,
    CorpusVersion,
    Document,
    DocumentSource,
    DocumentVersion,
    RagConfig,
    RagState,
    RetrievalRun,
)
from ai_student_helper.rag.client import ChatMessage

DEFAULT_GENERATION_MODEL = "GigaChat-2"
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B-int8-onnx"
DEFAULT_EMBEDDING_SHA = "6d0ea863f78b4a84afa3c7fcba1ec341572b5e28121aef77b7092b1dfdf679c7"
DEFAULT_MAX_INPUT_TOKENS = 32768


def make_vector(main: float = 1.0, second: float = 0.0) -> list[float]:
    vector = [0.0] * 1024
    vector[0] = main
    vector[1] = second
    return vector


@dataclass
class ChunkSpec:
    char_start: int
    char_end: int
    vector: list[float] | None = None
    embedding_text: str | None = None
    token_count: int = 10


@dataclass
class ClauseSpec:
    text: str
    clause_ref: str | None = None
    section_path: str | None = "Раздел 1"
    anchor_url: str | None = None
    page_from: int | None = None
    chunks: list[ChunkSpec] = field(default_factory=list)


@dataclass
class DocumentSpec:
    clauses: list[ClauseSpec]
    title: str = "Правила перевода"
    revision_label: str = "ред. от 01.09.2026"
    official_url: str = "https://example.edu/document"
    effective_from: date | None = None
    effective_to: date | None = None
    is_current: bool = True
    embedding_model_id: str = DEFAULT_EMBEDDING_MODEL
    chunker_version: str = "v1"


def interpretation_json(
    *,
    search_query: str = "перенос пересдачи",
    time_scope: str = "current",
    evaluation_date: str | None = None,
    clarification_question: str | None = None,
) -> str:
    return json.dumps(
        {
            "search_query": search_query,
            "time_scope": time_scope,
            "evaluation_date": evaluation_date,
            "clarification_question": clarification_question,
        },
        ensure_ascii=False,
    )


def answer_json(
    *,
    claims: list[dict[str, Any]] | None = None,
    unsupported_parts: list[str] | None = None,
    clarification_question: str | None = None,
    conflicting: bool = False,
) -> str:
    return json.dumps(
        {
            "claims": claims or [],
            "unsupported_parts": unsupported_parts or [],
            "clarification_question": clarification_question,
            "conflicting": conflicting,
        },
        ensure_ascii=False,
    )


class FakeGigaChatClient:
    def __init__(
        self,
        *,
        chat_responses: list[str | Exception] | None = None,
    ) -> None:
        self.chat_responses = list(chat_responses or [])
        self.chat_calls: list[tuple[str, list[ChatMessage]]] = []

    async def chat(self, *, model: str, messages: list[ChatMessage]) -> str:
        self.chat_calls.append((model, messages))
        if not self.chat_responses:
            raise AssertionError("Не задан ответ fake GigaChat для chat")
        response = self.chat_responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeEmbeddingModel:
    def __init__(
        self,
        *,
        embedding_responses: list[list[list[float]] | Exception] | None = None,
        token_counter: Any = None,
        model_id: str = DEFAULT_EMBEDDING_MODEL,
        artifact_sha256: str = DEFAULT_EMBEDDING_SHA,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        embed_error: Exception | None = None,
    ) -> None:
        self.embedding_responses = list(embedding_responses or [])
        self.token_counter = token_counter
        self.model_id = model_id
        self.artifact_sha256 = artifact_sha256
        self.max_input_tokens = max_input_tokens
        self.embed_error = embed_error
        self.embed_calls: list[list[str]] = []
        self.token_calls: list[list[str]] = []

    async def count_tokens(self, texts: list[str]) -> list[int]:
        self.token_calls.append(texts)
        counter = self.token_counter
        if counter is None:
            return [max(1, len(text.split())) for text in texts]
        if callable(counter):
            return [counter(text) for text in texts]
        if isinstance(counter, dict):
            return [counter.get(text, max(1, len(text.split()))) for text in texts]
        raise TypeError("Неподдерживаемый token_counter")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls.append(texts)
        if self.embed_error is not None:
            raise self.embed_error
        if self.embedding_responses:
            response = self.embedding_responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        return [make_vector() for _ in texts]


async def set_rag_config(
    session_factory: async_sessionmaker,
    **overrides: Any,
) -> uuid.UUID:
    async with session_factory() as session:
        async with session.begin():
            seed = await session.get(RagConfig, uuid.UUID("8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11"))
            assert seed is not None
            values = {
                "prompt_version": seed.prompt_version,
                "generation_model_id": seed.generation_model_id,
                "embedding_model_id": seed.embedding_model_id,
                "embedding_artifact_sha256": seed.embedding_artifact_sha256,
                "embedding_max_input_tokens": seed.embedding_max_input_tokens,
                "retrieval_strategy": seed.retrieval_strategy,
                "chunk_top_k": seed.chunk_top_k,
                "top_k": seed.top_k,
                "context_budget_tokens": seed.context_budget_tokens,
                "max_answer_chars": seed.max_answer_chars,
                "history_max_messages": seed.history_max_messages,
                "max_reference_expansions": seed.max_reference_expansions,
                "max_answer_repairs": seed.max_answer_repairs,
            }
            values.update(overrides)
            config_id = uuid.uuid4()
            session.add(
                RagConfig(
                    id=config_id,
                    created_at=datetime.now(UTC),
                    **values,
                )
            )
            await session.flush()
            state = await session.get(RagState, "production")
            assert state is not None
            state.active_rag_config_id = config_id
            state.updated_at = datetime.now(UTC)
            await session.flush()
            return config_id


async def add_document(
    session_factory: async_sessionmaker,
    *,
    corpus_version_id: uuid.UUID,
    spec: DocumentSpec | None = None,
    clauses: list[ClauseSpec] | None = None,
    **kwargs: Any,
) -> uuid.UUID:
    if spec is None:
        spec = DocumentSpec(clauses=clauses or [], **kwargs)
    now = datetime.now(UTC)
    async with session_factory() as session:
        async with session.begin():
            document_key = f"doc-{uuid.uuid4().hex}"
            source = DocumentSource(
                id=uuid.uuid4(),
                document_key=document_key,
                name=spec.title,
                source_kind="file",
                source_location=f"{document_key}.docx",
                official_url=spec.official_url,
                revision_label=spec.revision_label,
                parser_key="docx",
                enabled=True,
            )
            session.add(source)
            await session.flush()
            document = Document(
                id=uuid.uuid4(),
                source_id=source.id,
                document_key=document_key,
                title=spec.title,
                document_type="regulation",
                issuer="Учебный отдел",
            )
            session.add(document)
            await session.flush()
            version = DocumentVersion(
                id=uuid.uuid4(),
                document_id=document.id,
                extraction_version=1,
                revision_label=spec.revision_label,
                effective_from=spec.effective_from,
                effective_to=spec.effective_to,
                fetched_at=now,
                official_url=spec.official_url,
                artifact_uri=f"artifacts/{document_key}.docx",
                content_hash=uuid.uuid4().hex,
                extraction_status="extracted",
            )
            session.add(version)
            await session.flush()
            session.add(
                CorpusDocument(
                    corpus_version_id=corpus_version_id,
                    document_version_id=version.id,
                    is_current=spec.is_current,
                )
            )
            await session.flush()
            for ordinal, clause_spec in enumerate(spec.clauses):
                clause = Clause(
                    id=uuid.uuid4(),
                    document_version_id=version.id,
                    clause_key=f"clause-{ordinal}-{uuid.uuid4().hex[:8]}",
                    clause_ref=clause_spec.clause_ref,
                    section_path=clause_spec.section_path,
                    page_from=clause_spec.page_from,
                    page_to=None,
                    ordinal=ordinal,
                    text_exact=clause_spec.text,
                    text_for_search=clause_spec.text.lower(),
                    anchor_url=clause_spec.anchor_url,
                )
                session.add(clause)
                await session.flush()
                chunks = clause_spec.chunks or [
                    ChunkSpec(char_start=0, char_end=len(clause_spec.text))
                ]
                for chunk_index, chunk_spec in enumerate(chunks):
                    fragment = clause_spec.text[chunk_spec.char_start : chunk_spec.char_end]
                    embedding_text = chunk_spec.embedding_text or fragment
                    input_hash = hashlib.sha256(embedding_text.encode("utf-8")).hexdigest()
                    chunk = ClauseChunk(
                        id=uuid.uuid4(),
                        clause_id=clause.id,
                        chunker_version=spec.chunker_version,
                        chunk_index=chunk_index,
                        char_start=chunk_spec.char_start,
                        char_end=chunk_spec.char_end,
                        token_count=chunk_spec.token_count,
                        embedding_text=embedding_text,
                        input_hash=input_hash,
                        created_at=now,
                    )
                    session.add(chunk)
                    await session.flush()
                    session.add(
                        ClauseEmbedding(
                            chunk_id=chunk.id,
                            embedding_model_id=spec.embedding_model_id,
                            embedding=chunk_spec.vector or make_vector(),
                            input_hash=input_hash,
                            created_at=now,
                        )
                    )
                    await session.flush()
            return version.id


async def fetch_retrieval_run(
    session_factory: async_sessionmaker,
    attempt_id: uuid.UUID,
) -> RetrievalRun | None:
    async with session_factory() as session:
        return await session.scalar(
            select(RetrievalRun).where(RetrievalRun.query_attempt_id == attempt_id)
        )


def chat_user_payload(messages: list[ChatMessage]) -> dict[str, Any]:
    user_messages = [message for message in messages if message.role == "user"]
    return json.loads(user_messages[-1].content)


def chat_system_prompt(messages: list[ChatMessage]) -> str:
    return next(message.content for message in messages if message.role == "system")


async def create_ready_private_query(
    client,
    *,
    text: str = "Можно ли перенести пересдачу?",
    chat_id: int = 100,
    source_message_id: int = 1,
) -> uuid.UUID:
    created = await client.post(
        "/v1/queries",
        json={
            "mode": "private",
            "text": text,
            "telegram": {
                "user_id": chat_id,
                "chat_id": chat_id,
                "source_message_id": source_message_id,
            },
        },
        headers={
            "Authorization": "Bearer bot-token",
            "Idempotency-Key": f"telegram:private:{chat_id}:{source_message_id}",
        },
    )
    assert created.status_code == 202, created.text
    query_id = uuid.UUID(created.json()["query_id"])
    ready = await client.post(
        f"/v1/queries/{query_id}/ready",
        json={"placeholder_message_id": 100 + source_message_id},
        headers={"Authorization": "Bearer bot-token"},
    )
    assert ready.status_code == 200, ready.text
    return query_id


async def create_ready_inline_query(
    client,
    *,
    text: str = "Можно ли перенести пересдачу?",
    inline_message_id: str = "inline-msg-1",
) -> uuid.UUID:
    created = await client.post(
        "/v1/queries",
        json={
            "mode": "inline",
            "text": text,
            "telegram": {
                "user_id": 100,
                "result_id": "result-1",
                "inline_message_id": inline_message_id,
            },
        },
        headers={
            "Authorization": "Bearer bot-token",
            "Idempotency-Key": f"telegram:inline:{inline_message_id}",
        },
    )
    assert created.status_code == 202, created.text
    query_id = uuid.UUID(created.json()["query_id"])
    ready = await client.post(
        f"/v1/queries/{query_id}/ready",
        headers={"Authorization": "Bearer bot-token"},
    )
    assert ready.status_code == 200, ready.text
    return query_id


async def ensure_corpus_version(
    session_factory: async_sessionmaker,
    *,
    version_label: str = "corpus-rag",
) -> uuid.UUID:
    from ai_student_helper.db.models import CorpusState

    async with session_factory() as session:
        async with session.begin():
            corpus = CorpusVersion(
                id=uuid.uuid4(),
                version_label=version_label,
                status="published",
                embedding_model_id=DEFAULT_EMBEDDING_MODEL,
                embedding_artifact_sha256=DEFAULT_EMBEDDING_SHA,
                chunker_version="v1",
                chunk_target_tokens=320,
                chunk_max_tokens=448,
                chunk_overlap_tokens=48,
                created_at=datetime.now(UTC),
            )
            session.add(corpus)
            await session.flush()
            state = await session.get(CorpusState, "production")
            if state is None:
                session.add(
                    CorpusState(
                        scope="production",
                        active_corpus_version_id=corpus.id,
                        updated_at=datetime.now(UTC),
                    )
                )
            else:
                state.active_corpus_version_id = corpus.id
                state.updated_at = datetime.now(UTC)
            await session.flush()
            return corpus.id
