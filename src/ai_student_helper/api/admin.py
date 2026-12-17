import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_student_helper.api.dependencies import Role, get_session, require_role
from ai_student_helper.api.errors import ApiError
from ai_student_helper.db.models import (
    Answer,
    AnswerCitation,
    AnswerClaim,
    Clause,
    ClauseChunk,
    CorpusDocument,
    CorpusState,
    CorpusVersion,
    Delivery,
    Outcome,
    QueryAttempt,
    QueryMode,
    QueryStatus,
    RagConfig,
    RetrievalCandidate,
    RetrievalRun,
)
from ai_student_helper.db.models import Query as QueryModel

router = APIRouter(prefix="/v1/admin", tags=["admin"])


def _mask_identifier(value: int | None) -> str | None:
    if value is None:
        return None
    text = str(value)
    if len(text) <= 4:
        return "***"
    return f"{text[:2]}***{text[-2:]}"


def _extract_unsupported_parts(answer_text: str) -> list[str]:
    marker = "Что не подтверждено:\n"
    if marker not in answer_text:
        return []
    section = answer_text.split(marker, 1)[1].split("\n\n", 1)[0]
    return [
        line[2:].strip()
        for line in section.splitlines()
        if line.startswith("- ") and line[2:].strip()
    ]


def _query_admin_payload(
    query: QueryModel,
    *,
    reveal_personal_data: bool,
) -> dict[str, Any]:
    return {
        "query_id": str(query.id),
        "mode": query.mode,
        "status": query.status,
        "original_text": query.original_text if reveal_personal_data else None,
        "original_text_hidden": not reveal_personal_data,
        "telegram_user_id": (
            str(query.telegram_user_id)
            if reveal_personal_data
            else _mask_identifier(query.telegram_user_id)
        ),
        "context_before_seq": query.context_before_seq,
        "corpus_version_id": str(query.corpus_version_id),
        "rag_config_id": str(query.rag_config_id),
        "attempt_count": query.attempt_count,
        "max_attempts": query.max_attempts,
        "error_code": query.error_code,
        "created_at": query.created_at,
        "started_at": query.started_at,
        "finished_at": query.finished_at,
    }


@router.get("/queries")
async def list_queries(
    _role: Annotated[Role, Depends(require_role(Role.OPERATOR_READ))],
    session: Annotated[AsyncSession, Depends(get_session)],
    created_from: datetime | None = None,
    created_to: datetime | None = None,
    mode: QueryMode | None = None,
    status: QueryStatus | None = None,
    outcome: Outcome | None = None,
    corpus_version_id: uuid.UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    reveal_personal_data: bool = False,
) -> dict[str, Any]:
    """Выбрать запросы с фильтрами по времени, режиму, статусу, исходу и сборке."""

    statement = (
        select(QueryModel, CorpusVersion, Answer, Delivery)
        .join(CorpusVersion, QueryModel.corpus_version_id == CorpusVersion.id)
        .outerjoin(Answer, Answer.query_id == QueryModel.id)
        .outerjoin(Delivery, Delivery.query_id == QueryModel.id)
    )
    if created_from is not None:
        statement = statement.where(QueryModel.created_at >= created_from)
    if created_to is not None:
        statement = statement.where(QueryModel.created_at <= created_to)
    if mode is not None:
        statement = statement.where(QueryModel.mode == mode.value)
    if status is not None:
        statement = statement.where(QueryModel.status == status.value)
    if outcome is not None:
        statement = statement.where(Answer.outcome == outcome.value)
    if corpus_version_id is not None:
        statement = statement.where(QueryModel.corpus_version_id == corpus_version_id)
    total = await session.scalar(
        select(func.count()).select_from(statement.order_by(None).subquery())
    )
    rows = (
        await session.execute(
            statement.order_by(QueryModel.created_at.desc(), QueryModel.id.desc())
            .offset(offset)
            .limit(limit)
        )
    ).all()
    items: list[dict[str, Any]] = []
    for query, corpus, answer, delivery in rows:
        item = _query_admin_payload(
            query,
            reveal_personal_data=reveal_personal_data,
        )
        item.update(
            {
                "outcome": answer.outcome if answer is not None else None,
                "reason_code": answer.reason_code if answer is not None else None,
                "corpus_version": corpus.version_label,
                "delivery_status": delivery.status if delivery is not None else None,
                "delivery_channel": delivery.channel if delivery is not None else None,
                "delivery_attempt_count": (
                    delivery.attempt_count if delivery is not None else None
                ),
                "delivery_last_error_code": (
                    delivery.last_error_code if delivery is not None else None
                ),
                "delivered_at": delivery.delivered_at if delivery is not None else None,
            }
        )
        items.append(item)
    return {
        "queries": items,
        "total": int(total or 0),
        "limit": limit,
        "offset": offset,
    }


@router.get("/queries/{query_id}/trace")
async def get_query_trace(
    query_id: uuid.UUID,
    _role: Annotated[Role, Depends(require_role(Role.OPERATOR_READ))],
    session: Annotated[AsyncSession, Depends(get_session)],
    reveal_personal_data: bool = False,
) -> dict[str, Any]:
    """Вернуть попытки, поиск, кандидатов, ответ, цитаты и доставку запроса."""

    query = await session.get(QueryModel, query_id)
    if query is None:
        raise ApiError(404, "query_not_found", "Запрос не найден")
    corpus = await session.get(CorpusVersion, query.corpus_version_id)
    rag_config = await session.get(RagConfig, query.rag_config_id)
    query_payload = _query_admin_payload(
        query,
        reveal_personal_data=reveal_personal_data,
    )
    query_payload["corpus_version"] = corpus.version_label if corpus is not None else None
    attempts = list(
        (
            await session.scalars(
                select(QueryAttempt)
                .where(QueryAttempt.query_id == query.id)
                .order_by(QueryAttempt.attempt_no)
            )
        ).all()
    )
    attempts_payload = [
        {
            "attempt_id": str(attempt.id),
            "attempt_no": attempt.attempt_no,
            "worker_id": attempt.worker_id,
            "status": attempt.status,
            "error_code": attempt.error_code,
            "timings_ms": attempt.timings_ms,
            "generation_model_id": attempt.generation_model_id,
            "embedding_model_id": attempt.embedding_model_id,
            "prompt_version": attempt.prompt_version,
            "started_at": attempt.started_at,
            "finished_at": attempt.finished_at,
        }
        for attempt in attempts
    ]
    attempt_ids = [attempt.id for attempt in attempts]
    runs: list[RetrievalRun] = []
    if attempt_ids:
        runs = list(
            (
                await session.scalars(
                    select(RetrievalRun)
                    .where(RetrievalRun.query_attempt_id.in_(attempt_ids))
                    .order_by(RetrievalRun.created_at)
                )
            ).all()
        )
    runs_payload: list[dict[str, Any]] = []
    for run in runs:
        candidate_rows = (
            await session.execute(
                select(
                    RetrievalCandidate,
                    ClauseChunk,
                    Clause,
                    CorpusDocument,
                )
                .join(ClauseChunk, RetrievalCandidate.chunk_id == ClauseChunk.id)
                .join(Clause, RetrievalCandidate.clause_id == Clause.id)
                .join(CorpusDocument, Clause.corpus_document_id == CorpusDocument.id)
                .where(RetrievalCandidate.retrieval_run_id == run.id)
                .order_by(RetrievalCandidate.rank)
            )
        ).all()
        candidates = [
            {
                "chunk_id": str(candidate.chunk_id),
                "clause_id": str(candidate.clause_id),
                "clause_ref": clause.clause_ref,
                "section_path": clause.section_path,
                "document_title": document.title,
                "chunk_index": chunk.chunk_index,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "rank": candidate.rank,
                "distance": candidate.distance,
                "clause_rank": candidate.clause_rank,
                "included_in_prompt": candidate.included_in_prompt,
                "cited_in_answer": candidate.cited_in_answer,
                "reject_reason": candidate.reject_reason,
                "text_fragment": clause.text_exact[chunk.char_start : chunk.char_end],
            }
            for candidate, chunk, clause, document in candidate_rows
        ]
        runs_payload.append(
            {
                "retrieval_run_id": str(run.id),
                "query_attempt_id": str(run.query_attempt_id),
                "search_text": run.search_text,
                "original_search_text": run.original_search_text,
                "rephrased": run.rephrased,
                "search_token_count": run.search_token_count,
                "strategy": run.strategy,
                "chunk_top_k": run.chunk_top_k,
                "top_k": run.top_k,
                "chunker_version": run.chunker_version,
                "applied_filters": run.applied_filters,
                "embedding_model_id": run.embedding_model_id,
                "model_input_hash": run.model_input_hash,
                "timings_ms": run.timings_ms,
                "created_at": run.created_at,
                "candidates": candidates,
            }
        )
    answer = await session.scalar(select(Answer).where(Answer.query_id == query.id))
    answer_payload: dict[str, Any] | None = None
    if answer is not None:
        claim_rows = list(
            (
                await session.scalars(
                    select(AnswerClaim)
                    .where(AnswerClaim.answer_id == answer.id)
                    .order_by(AnswerClaim.position)
                )
            ).all()
        )
        citation_rows = (
            await session.execute(
                select(
                    AnswerCitation,
                    AnswerClaim.position,
                    Clause,
                    CorpusDocument,
                )
                .join(AnswerClaim, AnswerCitation.claim_id == AnswerClaim.id)
                .join(Clause, AnswerCitation.clause_id == Clause.id)
                .join(CorpusDocument, Clause.corpus_document_id == CorpusDocument.id)
                .where(AnswerCitation.answer_id == answer.id)
                .order_by(AnswerClaim.position, AnswerCitation.position)
            )
        ).all()
        citations_by_claim: dict[uuid.UUID, list[dict[str, Any]]] = {}
        for citation, claim_position, clause, document in citation_rows:
            citations_by_claim.setdefault(citation.claim_id, []).append(
                {
                    "citation_id": str(citation.id),
                    "claim_id": str(citation.claim_id),
                    "claim_position": claim_position,
                    "position": citation.position,
                    "clause_id": str(citation.clause_id),
                    "chunk_id": str(citation.chunk_id) if citation.chunk_id else None,
                    "quote": citation.quote,
                    "document_title": document.title,
                    "clause_ref": clause.clause_ref,
                    "page_from": clause.page_from,
                    "official_url": document.official_url,
                    "anchor_url": clause.anchor_url,
                }
            )
        answer_payload = {
            "answer_id": str(answer.id),
            "outcome": answer.outcome,
            "answer_text": answer.answer_text,
            "reason_code": answer.reason_code,
            "clarification_question": answer.clarification_question,
            "unsupported_parts": _extract_unsupported_parts(answer.answer_text),
            "created_at": answer.created_at,
            "claims": [
                {
                    "claim_id": str(claim.id),
                    "position": claim.position,
                    "text": claim.text,
                    "citations": citations_by_claim.get(claim.id, []),
                }
                for claim in claim_rows
            ],
        }
    delivery = await session.scalar(select(Delivery).where(Delivery.query_id == query.id))
    delivery_payload: dict[str, Any] | None = None
    if delivery is not None:
        delivery_payload = {
            "delivery_id": str(delivery.id),
            "channel": delivery.channel,
            "status": delivery.status,
            "attempt_count": delivery.attempt_count,
            "max_attempts": delivery.max_attempts,
            "last_error_code": delivery.last_error_code,
            "next_attempt_at": delivery.next_attempt_at,
            "created_at": delivery.created_at,
            "updated_at": delivery.updated_at,
            "delivered_at": delivery.delivered_at,
        }
    rag_config_payload = None
    if rag_config is not None:
        rag_config_payload = {
            "id": str(rag_config.id),
            "prompt_version": rag_config.prompt_version,
            "generation_model_id": rag_config.generation_model_id,
            "embedding_model_id": rag_config.embedding_model_id,
            "embedding_artifact_sha256": rag_config.embedding_artifact_sha256,
            "embedding_max_input_tokens": rag_config.embedding_max_input_tokens,
            "retrieval_strategy": rag_config.retrieval_strategy,
            "chunk_top_k": rag_config.chunk_top_k,
            "top_k": rag_config.top_k,
            "context_budget_tokens": rag_config.context_budget_tokens,
            "max_answer_chars": rag_config.max_answer_chars,
            "history_max_messages": rag_config.history_max_messages,
            "max_reference_expansions": rag_config.max_reference_expansions,
            "max_answer_repairs": rag_config.max_answer_repairs,
            "created_at": rag_config.created_at,
        }
    return {
        "query": query_payload,
        "rag_config": rag_config_payload,
        "attempts": attempts_payload,
        "retrieval_runs": runs_payload,
        "answer": answer_payload,
        "delivery": delivery_payload,
    }


@router.get("/corpora")
async def list_corpora(
    _role: Annotated[Role, Depends(require_role(Role.OPERATOR_READ))],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> dict[str, Any]:
    """Вернуть снимки корпуса, состав документов и отчёты валидации."""

    corpora = list(
        (
            await session.scalars(select(CorpusVersion).order_by(CorpusVersion.created_at.desc()))
        ).all()
    )
    active_state = await session.scalar(
        select(CorpusState).where(CorpusState.scope == "production")
    )
    document_rows = list(
        (
            await session.scalars(
                select(CorpusDocument).order_by(
                    CorpusDocument.corpus_version_id,
                    CorpusDocument.document_key,
                )
            )
        ).all()
    )
    documents_by_corpus: dict[uuid.UUID, list[dict[str, Any]]] = {}
    for document in document_rows:
        documents_by_corpus.setdefault(document.corpus_version_id, []).append(
            {
                "id": str(document.id),
                "document_key": document.document_key,
                "title": document.title,
                "document_type": document.document_type,
                "issuer": document.issuer,
                "source_location": document.source_location,
                "official_url": document.official_url,
                "content_hash": document.content_hash,
                "artifact_uri": document.artifact_uri,
                "extraction_status": document.extraction_status,
            }
        )
    items = [
        {
            "corpus_version_id": str(corpus.id),
            "version_label": corpus.version_label,
            "status": corpus.status,
            "fingerprint": corpus.fingerprint,
            "embedding_model_id": corpus.embedding_model_id,
            "embedding_artifact_sha256": corpus.embedding_artifact_sha256,
            "chunker_version": corpus.chunker_version,
            "chunk_target_tokens": corpus.chunk_target_tokens,
            "chunk_max_tokens": corpus.chunk_max_tokens,
            "chunk_overlap_tokens": corpus.chunk_overlap_tokens,
            "validation_report": corpus.validation_report,
            "dagster_run_id": corpus.dagster_run_id,
            "created_at": corpus.created_at,
            "activated_at": corpus.activated_at,
            "is_active": (
                active_state is not None and active_state.active_corpus_version_id == corpus.id
            ),
            "documents": documents_by_corpus.get(corpus.id, []),
        }
        for corpus in corpora
    ]
    return {
        "corpora": items,
        "active_corpus_version_id": (
            str(active_state.active_corpus_version_id) if active_state is not None else None
        ),
    }
