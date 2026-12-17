import asyncio
import hashlib
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from time import perf_counter
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_student_helper.config import Settings
from ai_student_helper.db.models import (
    Answer,
    AnswerCitation,
    AnswerClaim,
    Clause,
    CorpusVersion,
    Message,
    Outcome,
    Query,
    QueryAttempt,
    RagConfig,
    RetrievalCandidate,
    RetrievalRun,
)
from ai_student_helper.rag.client import (
    ChatClient,
    ChatMessage,
    GigaChatClient,
    ModelPermanentError,
    ModelTransientError,
)
from ai_student_helper.rag.embeddings import EmbeddingModel, OnnxEmbeddingModel
from ai_student_helper.rag.generation import (
    GenerationFailure,
    generate_validated_answer,
    rephrase_search_query,
    run_interpretation,
)
from ai_student_helper.rag.prompts import PromptConfigurationError, PromptSet, load_prompts
from ai_student_helper.rag.retrieval import (
    EMBEDDING_DIMENSION,
    ClauseCandidate,
    ClauseData,
    ContextResult,
    HistoryMessage,
    build_context,
    context_label_map,
    group_candidates,
    has_applicable_clauses,
    search_chunks,
)
from ai_student_helper.rag.validation import ValidatedAnswer


class PipelineTransientError(Exception):
    """Временная ошибка обработки запроса, допускающая повтор попытки."""

    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


class PipelinePermanentError(Exception):
    """Постоянная ошибка обработки запроса без повторов."""

    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


@dataclass(frozen=True)
class AttemptContext:
    """Параметры захваченной попытки для запуска RAG-конвейера."""

    query_id: uuid.UUID
    attempt_id: uuid.UUID
    attempt_no: int
    worker_id: str
    rag_config_id: uuid.UUID
    corpus_version_id: uuid.UUID
    prompt_version: str
    generation_model_id: str
    embedding_model_id: str
    embedding_artifact_sha256: str


@dataclass(frozen=True)
class PipelineSuccess:
    """Успешный результат конвейера с данными для финальной транзакции."""

    timings_ms: dict[str, Any] | None = None
    persist: Callable[[AsyncSession, Query, QueryAttempt], Awaitable[None]] | None = None


class RagPipeline(Protocol):
    async def run(self, context: AttemptContext) -> PipelineSuccess: ...


@dataclass(frozen=True)
class PipelineConfig:
    prompt_version: str
    generation_model_id: str
    embedding_model_id: str
    embedding_artifact_sha256: str
    embedding_max_input_tokens: int
    retrieval_strategy: str
    chunk_top_k: int
    top_k: int
    context_budget_tokens: int
    max_answer_chars: int
    history_max_messages: int
    max_reference_expansions: int
    max_answer_repairs: int


@dataclass(frozen=True)
class QueryData:
    query_id: uuid.UUID
    original_text: str
    mode: str
    as_of_date: date
    corpus_version_id: uuid.UUID
    corpus_embedding_model_id: str
    chunker_version: str
    config: PipelineConfig
    history_raw: tuple[HistoryMessage, ...]


@dataclass(frozen=True)
class SearchTrace:
    search_text: str
    original_search_text: str
    rephrased: bool
    search_token_count: int
    evaluation_date: date
    time_scope: str
    embedding_model_id: str
    model_input_hash: str
    applied_filters: dict[str, Any]


def _clause_from_orm(clause: Clause) -> ClauseData:
    return ClauseData(
        id=clause.id,
        document_version_id=clause.document_version_id,
        clause_key=clause.clause_key,
        clause_ref=clause.clause_ref,
        section_path=clause.section_path,
        page_from=clause.page_from,
        page_to=clause.page_to,
        ordinal=clause.ordinal,
        text_exact=clause.text_exact,
        anchor_url=clause.anchor_url,
    )


def _model_input_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RagPipelineImpl:
    """RAG-конвейер: интерпретация, поиск, контекст, генерация и проверка."""

    def __init__(
        self,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        chat_client: ChatClient,
        embedding_model: EmbeddingModel,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._chat_client = chat_client
        self._embedding_model = embedding_model

    async def _chat(self, *, model: str, messages: list[ChatMessage]) -> str:
        try:
            return await self._chat_client.chat(model=model, messages=messages)
        except ModelTransientError as exc:
            raise PipelineTransientError(exc.error_code) from exc
        except ModelPermanentError as exc:
            raise PipelinePermanentError(exc.error_code) from exc

    async def _embeddings(self, texts: list[str]) -> list[list[float]]:
        try:
            return await self._embedding_model.embed(texts)
        except ModelTransientError as exc:
            raise PipelineTransientError(exc.error_code) from exc
        except ModelPermanentError as exc:
            raise PipelinePermanentError(exc.error_code) from exc

    async def _count_tokens(self, texts: list[str]) -> list[int]:
        try:
            return await self._embedding_model.count_tokens(texts)
        except ModelTransientError as exc:
            raise PipelineTransientError(exc.error_code) from exc
        except ModelPermanentError as exc:
            raise PipelinePermanentError(exc.error_code) from exc

    def _embedding_metadata_sync(self) -> tuple[str, str, int]:
        return (
            self._embedding_model.model_id,
            self._embedding_model.artifact_sha256,
            self._embedding_model.max_input_tokens,
        )

    async def _embedding_metadata(self) -> tuple[str, str, int]:
        try:
            return await asyncio.to_thread(self._embedding_metadata_sync)
        except ModelTransientError as exc:
            raise PipelineTransientError(exc.error_code) from exc
        except ModelPermanentError as exc:
            raise PipelinePermanentError(exc.error_code) from exc

    async def _load_query_data(self, context: AttemptContext) -> QueryData:
        (
            loaded_model_id,
            loaded_artifact_sha256,
            loaded_max_input_tokens,
        ) = await self._embedding_metadata()
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(Query, RagConfig, CorpusVersion)
                    .join(RagConfig, Query.rag_config_id == RagConfig.id)
                    .join(CorpusVersion, Query.corpus_version_id == CorpusVersion.id)
                    .where(Query.id == context.query_id)
                )
            ).first()
            if row is None:
                raise PipelinePermanentError("QUERY_NOT_FOUND")
            query, rag_config, corpus = row
            if (
                corpus.embedding_model_id != rag_config.embedding_model_id
                or corpus.embedding_artifact_sha256 != rag_config.embedding_artifact_sha256
                or rag_config.embedding_model_id != context.embedding_model_id
                or rag_config.embedding_artifact_sha256 != context.embedding_artifact_sha256
            ):
                raise PipelinePermanentError("CONFIGURATION_MISMATCH")
            if (
                loaded_model_id != rag_config.embedding_model_id
                or loaded_artifact_sha256 != rag_config.embedding_artifact_sha256
                or rag_config.embedding_max_input_tokens > loaded_max_input_tokens
            ):
                raise PipelinePermanentError("CONFIGURATION_MISMATCH")
            history_raw: list[HistoryMessage] = []
            if (
                query.mode == "private"
                and query.dialog_id is not None
                and query.context_before_seq is not None
                and rag_config.history_max_messages > 0
            ):
                messages = (
                    await session.scalars(
                        select(Message)
                        .where(
                            Message.dialog_id == query.dialog_id,
                            Message.seq_no < query.context_before_seq,
                        )
                        .order_by(Message.seq_no.desc())
                        .limit(rag_config.history_max_messages)
                    )
                ).all()
                history_raw = [
                    HistoryMessage(role=message.role, text=message.text) for message in messages
                ]
            config = PipelineConfig(
                prompt_version=rag_config.prompt_version,
                generation_model_id=context.generation_model_id,
                embedding_model_id=context.embedding_model_id,
                embedding_artifact_sha256=context.embedding_artifact_sha256,
                embedding_max_input_tokens=rag_config.embedding_max_input_tokens,
                retrieval_strategy=rag_config.retrieval_strategy,
                chunk_top_k=rag_config.chunk_top_k,
                top_k=rag_config.top_k,
                context_budget_tokens=rag_config.context_budget_tokens,
                max_answer_chars=rag_config.max_answer_chars,
                history_max_messages=rag_config.history_max_messages,
                max_reference_expansions=rag_config.max_reference_expansions,
                max_answer_repairs=rag_config.max_answer_repairs,
            )
            return QueryData(
                query_id=query.id,
                original_text=query.original_text,
                mode=query.mode,
                as_of_date=query.as_of_date,
                corpus_version_id=query.corpus_version_id,
                corpus_embedding_model_id=corpus.embedding_model_id,
                chunker_version=corpus.chunker_version,
                config=config,
                history_raw=tuple(history_raw),
            )

    async def _select_history(
        self,
        data: QueryData,
    ) -> list[HistoryMessage]:
        if not data.history_raw:
            return []
        counts = await self._count_tokens([message.text for message in data.history_raw])
        budget = data.config.context_budget_tokens
        used = 0
        selected: list[HistoryMessage] = []
        for message, count in zip(data.history_raw, counts, strict=True):
            if used + count > budget:
                break
            selected.append(message)
            used += count
        return list(reversed(selected))

    def _trace(
        self,
        *,
        search_text: str,
        original_search_text: str,
        rephrased: bool,
        search_token_count: int,
        evaluation_date: date,
        time_scope: str,
        embedding_model_id: str,
        data: QueryData,
    ) -> SearchTrace:
        return SearchTrace(
            search_text=search_text,
            original_search_text=original_search_text,
            rephrased=rephrased,
            search_token_count=search_token_count,
            evaluation_date=evaluation_date,
            time_scope=time_scope,
            embedding_model_id=embedding_model_id,
            model_input_hash=_model_input_hash(search_text),
            applied_filters={
                "corpus_version_id": str(data.corpus_version_id),
                "chunker_version": data.chunker_version,
                "embedding_artifact_sha256": data.config.embedding_artifact_sha256,
                "time_scope": time_scope,
                "evaluation_date": evaluation_date.isoformat(),
                "top_k": data.config.top_k,
                "chunk_top_k": data.config.chunk_top_k,
            },
        )

    def _persist_retrieval_run(
        self,
        session: AsyncSession,
        *,
        attempt_id: uuid.UUID,
        data: QueryData,
        trace: SearchTrace,
        timings: dict[str, float],
        now: datetime,
    ) -> uuid.UUID:
        run_id = uuid.uuid4()
        session.add(
            RetrievalRun(
                id=run_id,
                query_attempt_id=attempt_id,
                search_text=trace.search_text,
                original_search_text=trace.original_search_text,
                rephrased=trace.rephrased,
                search_token_count=trace.search_token_count,
                evaluation_date=trace.evaluation_date,
                time_scope=trace.time_scope,
                strategy=data.config.retrieval_strategy,
                chunk_top_k=data.config.chunk_top_k,
                top_k=data.config.top_k,
                chunker_version=data.chunker_version,
                applied_filters=trace.applied_filters,
                embedding_model_id=trace.embedding_model_id,
                model_input_hash=trace.model_input_hash,
                timings_ms=dict(timings),
                created_at=now,
            )
        )
        return run_id

    def _persist_candidates(
        self,
        session: AsyncSession,
        *,
        run_id: uuid.UUID,
        context_result: ContextResult,
        cited_chunk_ids: set[uuid.UUID],
    ) -> None:
        for record in context_result.candidates:
            cited = record.chunk_id in cited_chunk_ids
            reject_reason = record.reject_reason
            if cited:
                reject_reason = None
            elif record.included_in_prompt:
                reject_reason = "NOT_CITED"
            session.add(
                RetrievalCandidate(
                    retrieval_run_id=run_id,
                    chunk_id=record.chunk_id,
                    clause_id=record.clause_id,
                    rank=record.rank,
                    distance=record.distance,
                    clause_rank=record.clause_rank,
                    included_in_prompt=record.included_in_prompt,
                    cited_in_answer=cited,
                    reject_reason=reject_reason,
                )
            )

    async def _persist_answer(
        self,
        session: AsyncSession,
        *,
        query_id: uuid.UUID,
        outcome: str,
        answer_text: str,
        reason_code: str | None,
        clarification_question: str | None,
        validated: ValidatedAnswer | None,
        now: datetime,
    ) -> None:
        answer_id = uuid.uuid4()
        session.add(
            Answer(
                id=answer_id,
                query_id=query_id,
                outcome=outcome,
                answer_text=answer_text,
                reason_code=reason_code,
                clarification_question=clarification_question,
                created_at=now,
            )
        )
        await session.flush()
        if validated is None:
            return
        claim_ids: list[uuid.UUID] = []
        for claim_position, claim in enumerate(validated.claims):
            claim_id = uuid.uuid4()
            claim_ids.append(claim_id)
            session.add(
                AnswerClaim(
                    id=claim_id,
                    answer_id=answer_id,
                    position=claim_position,
                    text=claim.text,
                )
            )
        await session.flush()
        citation_position = 0
        for claim, claim_id in zip(validated.claims, claim_ids, strict=True):
            for citation in claim.citations:
                session.add(
                    AnswerCitation(
                        id=uuid.uuid4(),
                        answer_id=answer_id,
                        claim_id=claim_id,
                        position=citation_position,
                        clause_id=citation.clause_id,
                        chunk_id=citation.chunk_id,
                        quote=citation.quote,
                    )
                )
                citation_position += 1
        await session.flush()

    def _persist_callback(
        self,
        *,
        data: QueryData,
        trace: SearchTrace | None,
        timings: dict[str, float],
        outcome: str,
        answer_text: str,
        reason_code: str | None,
        clarification_question: str | None,
        validated: ValidatedAnswer | None,
        context_result: ContextResult | None,
    ) -> Callable[[AsyncSession, Query, QueryAttempt], Awaitable[None]]:
        async def persist(
            session: AsyncSession,
            query: Query,
            attempt: QueryAttempt,
        ) -> None:
            started = perf_counter()
            now = datetime.now(UTC)
            if trace is not None:
                run_id = self._persist_retrieval_run(
                    session,
                    attempt_id=attempt.id,
                    data=data,
                    trace=trace,
                    timings=timings,
                    now=now,
                )
                await session.flush()
                cited_chunk_ids: set[uuid.UUID] = set()
                if validated is not None:
                    cited_chunk_ids = {
                        citation.chunk_id
                        for claim in validated.claims
                        for citation in claim.citations
                        if citation.chunk_id is not None
                    }
                if context_result is not None:
                    self._persist_candidates(
                        session,
                        run_id=run_id,
                        context_result=context_result,
                        cited_chunk_ids=cited_chunk_ids,
                    )
                    await session.flush()
            await self._persist_answer(
                session,
                query_id=query.id,
                outcome=outcome,
                answer_text=answer_text,
                reason_code=reason_code,
                clarification_question=clarification_question,
                validated=validated,
                now=now,
            )
            timings["persist"] = timings.get("persist", 0.0) + (perf_counter() - started) * 1000

        return persist

    async def run(self, context: AttemptContext) -> PipelineSuccess:
        timings: dict[str, float] = {
            "prepare": 0.0,
            "embedding": 0.0,
            "retrieval": 0.0,
            "generation": 0.0,
            "validation": 0.0,
            "persist": 0.0,
        }
        prepare_started = perf_counter()
        try:
            prompts: PromptSet = load_prompts(
                self._settings.prompts_dir,
                context.prompt_version,
            )
        except PromptConfigurationError as exc:
            raise PipelinePermanentError("PROMPT_NOT_FOUND") from exc
        data = await self._load_query_data(context)
        history = await self._select_history(data)
        try:
            interpretation = await run_interpretation(
                self._chat,
                prompt=prompts.query_interpret,
                model=context.generation_model_id,
                question=data.original_text,
                history=history,
                as_of_date=data.as_of_date.isoformat(),
            )
        except GenerationFailure as exc:
            raise PipelinePermanentError(exc.error_code) from exc
        timings["prepare"] = (perf_counter() - prepare_started) * 1000

        if interpretation.clarification_question is not None:
            answer_text = interpretation.clarification_question
            if len(answer_text) > data.config.max_answer_chars:
                raise PipelinePermanentError("ANSWER_TOO_LONG")
            persist = self._persist_callback(
                data=data,
                trace=None,
                timings=timings,
                outcome=Outcome.NEEDS_CLARIFICATION.value,
                answer_text=answer_text,
                reason_code=None,
                clarification_question=interpretation.clarification_question,
                validated=None,
                context_result=None,
            )
            return PipelineSuccess(timings_ms=timings, persist=persist)

        embedding_started = perf_counter()
        embedding_model = data.config.embedding_model_id
        token_counts = await self._count_tokens([interpretation.search_query])
        query_token_count = token_counts[0]
        original_search_text = interpretation.search_query
        if query_token_count <= data.config.embedding_max_input_tokens:
            search_text = interpretation.search_query
            search_token_count = query_token_count
            rephrased = False
        else:
            try:
                search_text, search_token_count = await rephrase_search_query(
                    self._chat,
                    self._count_tokens,
                    prompt=prompts.query_rephrase,
                    model=context.generation_model_id,
                    search_query=interpretation.search_query,
                    token_count=query_token_count,
                    max_tokens=data.config.embedding_max_input_tokens,
                )
            except GenerationFailure as exc:
                raise PipelinePermanentError(exc.error_code) from exc
            rephrased = True
        vectors = await self._embeddings([search_text])
        if len(vectors) != 1 or len(vectors[0]) != EMBEDDING_DIMENSION:
            raise PipelinePermanentError("EMBEDDING_DIMENSION_MISMATCH")
        timings["embedding"] = (perf_counter() - embedding_started) * 1000

        if interpretation.time_scope == "explicit_date":
            evaluation_date = interpretation.evaluation_date
            if evaluation_date is None:
                raise PipelinePermanentError("INVALID_MODEL_OUTPUT")
        else:
            evaluation_date = data.as_of_date
        time_scope = interpretation.time_scope
        trace = self._trace(
            search_text=search_text,
            original_search_text=original_search_text,
            rephrased=rephrased,
            search_token_count=search_token_count,
            evaluation_date=evaluation_date,
            time_scope=time_scope,
            embedding_model_id=embedding_model,
            data=data,
        )

        retrieval_started = perf_counter()
        async with self._session_factory() as session:
            applicable = await has_applicable_clauses(
                session,
                corpus_version_id=data.corpus_version_id,
                evaluation_date=evaluation_date,
                time_scope=time_scope,
            )
            retrieved = []
            clause_candidates: list[ClauseCandidate] = []
            reference_clauses: list[ClauseData] = []
            if applicable:
                retrieved = await search_chunks(
                    session,
                    corpus_version_id=data.corpus_version_id,
                    chunker_version=data.chunker_version,
                    evaluation_date=evaluation_date,
                    time_scope=time_scope,
                    embedding_vector=vectors[0],
                    embedding_model_id=embedding_model,
                    chunk_top_k=data.config.chunk_top_k,
                )
                clause_candidates = group_candidates(
                    retrieved,
                    top_k=data.config.top_k,
                )
                if clause_candidates:
                    version_ids = {
                        candidate.clause.document_version_id for candidate in clause_candidates
                    }
                    reference_rows = (
                        await session.scalars(
                            select(Clause).where(Clause.document_version_id.in_(version_ids))
                        )
                    ).all()
                    reference_clauses = [_clause_from_orm(clause) for clause in reference_rows]

        if not applicable:
            reason_code = "NO_APPLICABLE_REVISION"
            answer_text = "На указанную дату не найдено применимой редакции официального документа."
            timings["retrieval"] = (perf_counter() - retrieval_started) * 1000
            persist = self._persist_callback(
                data=data,
                trace=trace,
                timings=timings,
                outcome=Outcome.INSUFFICIENT_EVIDENCE.value,
                answer_text=answer_text,
                reason_code=reason_code,
                clarification_question=None,
                validated=None,
                context_result=None,
            )
            return PipelineSuccess(timings_ms=timings, persist=persist)

        async def count_context_tokens(texts: list[str]) -> list[int]:
            return await self._count_tokens(texts)

        context_result = await build_context(
            retrieved=retrieved,
            clause_candidates=clause_candidates,
            reference_clauses=reference_clauses,
            context_budget_tokens=data.config.context_budget_tokens,
            top_k=data.config.top_k,
            max_reference_expansions=data.config.max_reference_expansions,
            count_tokens=count_context_tokens,
        )
        timings["retrieval"] = (perf_counter() - retrieval_started) * 1000

        context_map = context_label_map(context_result.elements)
        try:
            validated = await generate_validated_answer(
                self._chat,
                prompt_generate=prompts.answer_generate,
                prompt_repair=prompts.answer_repair,
                model=context.generation_model_id,
                question=data.original_text,
                context=context_map,
                max_answer_chars=data.config.max_answer_chars,
                max_answer_repairs=data.config.max_answer_repairs,
                timings_ms=timings,
            )
        except GenerationFailure as exc:
            raise PipelinePermanentError(exc.error_code) from exc

        persist = self._persist_callback(
            data=data,
            trace=trace,
            timings=timings,
            outcome=validated.outcome,
            answer_text=validated.answer_text,
            reason_code=validated.reason_code,
            clarification_question=validated.clarification_question,
            validated=validated,
            context_result=context_result,
        )
        return PipelineSuccess(timings_ms=timings, persist=persist)


def build_pipeline(
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    chat_client: ChatClient | None = None,
    embedding_model: EmbeddingModel | None = None,
) -> RagPipeline:
    """Собрать рабочий RAG-конвейер с GigaChat и локальной ONNX-моделью Qwen."""

    return RagPipelineImpl(
        settings,
        session_factory,
        chat_client if chat_client is not None else GigaChatClient(settings),
        embedding_model if embedding_model is not None else OnnxEmbeddingModel(settings),
    )
