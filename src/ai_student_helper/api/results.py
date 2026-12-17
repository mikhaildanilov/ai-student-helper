import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_student_helper.db.models import (
    Answer,
    AnswerCitation,
    AnswerClaim,
    Clause,
    Document,
    DocumentVersion,
    Query,
)


async def load_public_citations(
    session: AsyncSession,
    answer_id: uuid.UUID,
) -> list[dict[str, Any]]:
    """Собрать публичные цитаты в порядке первого упоминания положений."""

    statement = (
        select(
            AnswerCitation,
            AnswerClaim.position,
            Clause,
            DocumentVersion,
            Document,
        )
        .join(AnswerClaim, AnswerCitation.claim_id == AnswerClaim.id)
        .join(Clause, AnswerCitation.clause_id == Clause.id)
        .join(DocumentVersion, Clause.document_version_id == DocumentVersion.id)
        .join(Document, DocumentVersion.document_id == Document.id)
        .where(AnswerCitation.answer_id == answer_id)
        .order_by(AnswerClaim.position, AnswerCitation.position)
    )
    rows = (await session.execute(statement)).all()
    seen_clauses: set[uuid.UUID] = set()
    citations: list[dict[str, Any]] = []
    for citation, claim_position, clause, version, document in rows:
        if clause.id in seen_clauses:
            continue
        seen_clauses.add(clause.id)
        citations.append(
            {
                "marker": len(citations) + 1,
                "claim_position": claim_position,
                "document_title": document.title,
                "revision_label": version.revision_label,
                "clause_ref": clause.clause_ref,
                "page_from": clause.page_from,
                "quote": citation.quote,
                "official_url": version.official_url,
                "anchor_url": clause.anchor_url,
            }
        )
    return citations


async def load_answer(session: AsyncSession, query_id: uuid.UUID) -> Answer | None:
    """Вернуть сохранённый ответ для запроса."""

    return await session.scalar(select(Answer).where(Answer.query_id == query_id))


async def build_completed_result(
    session: AsyncSession,
    query: Query,
    *,
    include_reason_code: bool,
) -> dict[str, Any]:
    """Собрать публичный результат завершённого запроса."""

    answer = await load_answer(session, query.id)
    if answer is None:
        raise RuntimeError("completed query has no answer")
    citations = await load_public_citations(session, answer.id)
    result: dict[str, Any] = {
        "outcome": answer.outcome,
        "text": answer.answer_text,
    }
    if include_reason_code:
        result["reason_code"] = answer.reason_code
    result["citations"] = citations
    return result
