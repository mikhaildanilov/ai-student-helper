import re
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import date

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from ai_student_helper.db.models import (
    Clause,
    ClauseChunk,
    ClauseEmbedding,
    CorpusDocument,
    DocumentVersion,
)

EMBEDDING_DIMENSION = 1024


@dataclass(frozen=True)
class HistoryMessage:
    role: str
    text: str


@dataclass(frozen=True)
class ChunkData:
    id: uuid.UUID
    clause_id: uuid.UUID
    chunk_index: int
    char_start: int
    char_end: int
    token_count: int
    embedding_text: str
    input_hash: str


@dataclass(frozen=True)
class ClauseData:
    id: uuid.UUID
    document_version_id: uuid.UUID
    clause_key: str
    clause_ref: str | None
    section_path: str | None
    page_from: int | None
    page_to: int | None
    ordinal: int
    text_exact: str
    anchor_url: str | None


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: ChunkData
    clause: ClauseData
    rank: int
    distance: float


@dataclass(frozen=True)
class ClauseCandidate:
    clause: ClauseData
    clause_rank: int
    chunks: tuple[RetrievedChunk, ...]
    best: RetrievedChunk


@dataclass(frozen=True)
class ContextChunkRef:
    chunk_id: uuid.UUID
    chunk_index: int
    char_start: int
    char_end: int


@dataclass(frozen=True)
class ContextElement:
    label: str
    clause_id: uuid.UUID
    clause_ref: str | None
    section_path: str | None
    text_exact: str
    context_text: str
    chunk_refs: tuple[ContextChunkRef, ...]
    chunk_range: tuple[int, int] | None
    full_clause: bool
    prompt_text: str


@dataclass(frozen=True)
class CandidateRecord:
    chunk_id: uuid.UUID
    clause_id: uuid.UUID
    rank: int
    distance: float
    clause_rank: int
    included_in_prompt: bool
    reject_reason: str | None


@dataclass(frozen=True)
class ContextResult:
    elements: tuple[ContextElement, ...]
    candidates: tuple[CandidateRecord, ...]
    included_chunk_ids: frozenset[uuid.UUID]


def time_filter_condition(
    evaluation_date: date,
    time_scope: str,
    *,
    date_overrides: Mapping[uuid.UUID, tuple[date | None, date | None, bool]] | None = None,
) -> ColumnElement[bool]:
    """Собрать SQL-условие применимости редакции по дате и режиму времени."""

    interval_match = and_(
        DocumentVersion.effective_from.is_not(None),
        DocumentVersion.effective_from <= evaluation_date,
        or_(
            DocumentVersion.effective_to.is_(None),
            evaluation_date < DocumentVersion.effective_to,
        ),
    )
    if time_scope == "explicit_date":
        condition: ColumnElement[bool] = interval_match
    else:
        condition = or_(
            interval_match,
            and_(
                CorpusDocument.is_current.is_(True),
                DocumentVersion.effective_from.is_(None),
                or_(
                    DocumentVersion.effective_to.is_(None),
                    evaluation_date < DocumentVersion.effective_to,
                ),
            ),
        )
    if not date_overrides:
        return condition
    override_ids = list(date_overrides)
    matching_ids: list[uuid.UUID] = []
    for version_id, (start, end, is_current) in date_overrides.items():
        interval = (
            start is not None
            and start <= evaluation_date
            and (end is None or evaluation_date < end)
        )
        if time_scope == "explicit_date":
            matches = interval
        else:
            matches = interval or (
                is_current and start is None and (end is None or evaluation_date < end)
            )
        if matches:
            matching_ids.append(version_id)
    filtered = and_(condition, DocumentVersion.id.notin_(override_ids))
    if matching_ids:
        return or_(filtered, DocumentVersion.id.in_(matching_ids))
    return filtered


async def has_applicable_clauses(
    session: AsyncSession,
    *,
    corpus_version_id: uuid.UUID,
    evaluation_date: date,
    time_scope: str,
    date_overrides: Mapping[uuid.UUID, tuple[date | None, date | None, bool]] | None = None,
) -> bool:
    """Проверить наличие допустимых по времени положений в сборке."""

    statement = (
        select(Clause.id)
        .join(DocumentVersion, Clause.document_version_id == DocumentVersion.id)
        .join(
            CorpusDocument,
            CorpusDocument.document_version_id == DocumentVersion.id,
        )
        .where(
            CorpusDocument.corpus_version_id == corpus_version_id,
            time_filter_condition(
                evaluation_date,
                time_scope,
                date_overrides=date_overrides,
            ),
        )
        .limit(1)
    )
    return await session.scalar(statement) is not None


async def search_chunks(
    session: AsyncSession,
    *,
    corpus_version_id: uuid.UUID,
    chunker_version: str,
    evaluation_date: date,
    time_scope: str,
    embedding_vector: list[float],
    embedding_model_id: str,
    chunk_top_k: int,
    date_overrides: Mapping[uuid.UUID, tuple[date | None, date | None, bool]] | None = None,
) -> list[RetrievedChunk]:
    """Найти лучшие chunks зафиксированной сборки по косинусной дистанции."""

    distance = ClauseEmbedding.embedding.cosine_distance(embedding_vector).label("distance")
    statement = (
        select(ClauseChunk, Clause, distance)
        .join(Clause, ClauseChunk.clause_id == Clause.id)
        .join(DocumentVersion, Clause.document_version_id == DocumentVersion.id)
        .join(
            CorpusDocument,
            CorpusDocument.document_version_id == DocumentVersion.id,
        )
        .join(
            ClauseEmbedding,
            and_(
                ClauseEmbedding.chunk_id == ClauseChunk.id,
                ClauseEmbedding.embedding_model_id == embedding_model_id,
                ClauseEmbedding.input_hash == ClauseChunk.input_hash,
            ),
        )
        .where(
            CorpusDocument.corpus_version_id == corpus_version_id,
            ClauseChunk.chunker_version == chunker_version,
            time_filter_condition(
                evaluation_date,
                time_scope,
                date_overrides=date_overrides,
            ),
        )
        .order_by(distance, ClauseChunk.id)
        .limit(chunk_top_k)
    )
    rows = (await session.execute(statement)).all()
    results: list[RetrievedChunk] = []
    for rank, (chunk, clause, value) in enumerate(rows, start=1):
        results.append(
            RetrievedChunk(
                chunk=ChunkData(
                    id=chunk.id,
                    clause_id=chunk.clause_id,
                    chunk_index=chunk.chunk_index,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    token_count=chunk.token_count,
                    embedding_text=chunk.embedding_text,
                    input_hash=chunk.input_hash,
                ),
                clause=ClauseData(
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
                ),
                rank=rank,
                distance=float(value),
            )
        )
    return results


def group_candidates(
    retrieved: list[RetrievedChunk],
    *,
    top_k: int,
) -> list[ClauseCandidate]:
    """Сгруппировать chunks по положениям и упорядочить положения по лучшему chunk."""

    grouped: dict[uuid.UUID, list[RetrievedChunk]] = {}
    for item in retrieved:
        grouped.setdefault(item.clause.id, []).append(item)
    ordered: list[tuple[float, int, uuid.UUID, list[RetrievedChunk]]] = []
    for clause_id, chunks in grouped.items():
        best = min(chunks, key=lambda item: item.rank)
        ordered.append((best.distance, best.rank, clause_id, chunks))
    ordered.sort(key=lambda item: (item[0], item[1]))
    results: list[ClauseCandidate] = []
    for rank, (_, _, _, chunks) in enumerate(ordered[:top_k], start=1):
        best = min(chunks, key=lambda item: item.rank)
        sorted_chunks = tuple(sorted(chunks, key=lambda item: item.chunk.chunk_index))
        results.append(
            ClauseCandidate(
                clause=best.clause,
                clause_rank=rank,
                chunks=sorted_chunks,
                best=best,
            )
        )
    return results


def all_clause_ranks(retrieved: list[RetrievedChunk], top_k: int) -> dict[uuid.UUID, int]:
    """Проставить ранг положения после группировки всем найденным chunks."""

    best: dict[uuid.UUID, tuple[float, int]] = {}
    for item in retrieved:
        key = (item.distance, item.rank)
        if item.clause.id not in best or key < best[item.clause.id]:
            best[item.clause.id] = key
    ordered = sorted(best, key=lambda clause_id: best[clause_id])
    return {clause_id: index + 1 for index, clause_id in enumerate(ordered)}


def _merge_intervals(chunks: list[RetrievedChunk]) -> list[tuple[int, int]]:
    intervals = sorted((item.chunk.char_start, item.chunk.char_end) for item in chunks)
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _fragment_text(text_exact: str, chunks: list[RetrievedChunk]) -> str:
    return "\n".join(text_exact[start:end] for start, end in _merge_intervals(chunks))


def _chunk_refs(chunks: list[RetrievedChunk]) -> tuple[ContextChunkRef, ...]:
    return tuple(
        ContextChunkRef(
            chunk_id=item.chunk.id,
            chunk_index=item.chunk.chunk_index,
            char_start=item.chunk.char_start,
            char_end=item.chunk.char_end,
        )
        for item in sorted(chunks, key=lambda item: item.chunk.chunk_index)
    )


def _prompt_text(
    label: str,
    clause: ClauseData,
    context_text: str,
    chunk_range: tuple[int, int] | None,
    full_clause: bool,
) -> str:
    lines = [f"Метка: {label}", f"clause_id: {clause.id}"]
    if clause.section_path:
        lines.append(f"Раздел: {clause.section_path}")
    if clause.clause_ref:
        lines.append(f"Пункт: {clause.clause_ref}")
    if full_clause:
        lines.append("Фрагмент: полный текст положения")
    elif chunk_range is not None:
        lines.append(f"Фрагмент: chunks {chunk_range[0]}-{chunk_range[1]}")
    lines.append("Текст:")
    lines.append(context_text)
    return "\n".join(lines)


def _reference_pattern(clause_ref: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<![\w.]){re.escape(clause_ref)}(?![\w]|\.\d)",
        flags=re.IGNORECASE,
    )


def _references_in_text(text: str, ref_clause: ClauseData) -> int | None:
    if not ref_clause.clause_ref:
        return None
    match = _reference_pattern(ref_clause.clause_ref).search(text)
    return match.start() if match else None


async def build_context(
    *,
    retrieved: list[RetrievedChunk],
    clause_candidates: list[ClauseCandidate],
    reference_clauses: list[ClauseData],
    context_budget_tokens: int,
    top_k: int,
    max_reference_expansions: int,
    count_tokens: Callable[[list[str]], Awaitable[list[int]]],
) -> ContextResult:
    """Собрать бюджетный контекст с метками C1…Cn, chunks и ссылками."""

    async def count(text: str) -> int:
        values = await count_tokens([text])
        return values[0]

    ranks = all_clause_ranks(retrieved, top_k)
    state: dict[uuid.UUID, dict[str, object]] = {}
    for item in retrieved:
        state[item.chunk.id] = {
            "included": False,
            "reject_reason": "TOP_K_LIMIT" if ranks[item.clause.id] > top_k else None,
        }
    elements: list[ContextElement] = []
    included_clauses: set[uuid.UUID] = set()
    remaining = context_budget_tokens

    for candidate in clause_candidates:
        clause = candidate.clause
        clause_chunks = sorted(
            candidate.chunks,
            key=lambda item: item.chunk.chunk_index,
        )
        best_chunk = candidate.best
        label = f"C{len(elements) + 1}"
        full_prompt = _prompt_text(
            label,
            clause,
            clause.text_exact,
            None,
            True,
        )
        full_tokens = await count(full_prompt)
        if full_tokens <= remaining:
            refs = tuple(_chunk_refs(clause_chunks))
            elements.append(
                ContextElement(
                    label=label,
                    clause_id=clause.id,
                    clause_ref=clause.clause_ref,
                    section_path=clause.section_path,
                    text_exact=clause.text_exact,
                    context_text=clause.text_exact,
                    chunk_refs=refs,
                    chunk_range=None,
                    full_clause=True,
                    prompt_text=full_prompt,
                )
            )
            included_clauses.add(clause.id)
            for item in clause_chunks:
                state[item.chunk.id]["included"] = True
            remaining -= full_tokens
            continue

        ordered_chunks = [best_chunk] + sorted(
            [item for item in clause_chunks if item.chunk.id != best_chunk.chunk.id],
            key=lambda item: (
                abs(item.chunk.chunk_index - best_chunk.chunk.chunk_index),
                item.chunk.chunk_index,
            ),
        )
        selected: list[RetrievedChunk] = []
        selected_tokens = 0
        selected_prompt = ""
        for item in ordered_chunks:
            tentative = sorted(
                [*selected, item],
                key=lambda value: value.chunk.chunk_index,
            )
            fragment = _fragment_text(clause.text_exact, tentative)
            chunk_range = (
                min(value.chunk.chunk_index for value in tentative),
                max(value.chunk.chunk_index for value in tentative),
            )
            prompt = _prompt_text(
                label,
                clause,
                fragment,
                chunk_range,
                False,
            )
            tokens = await count(prompt)
            if tokens <= remaining:
                selected = tentative
                selected_tokens = tokens
                selected_prompt = prompt
            elif not selected:
                break
        if selected:
            fragment = _fragment_text(clause.text_exact, selected)
            chunk_range = (
                min(value.chunk.chunk_index for value in selected),
                max(value.chunk.chunk_index for value in selected),
            )
            elements.append(
                ContextElement(
                    label=label,
                    clause_id=clause.id,
                    clause_ref=clause.clause_ref,
                    section_path=clause.section_path,
                    text_exact=clause.text_exact,
                    context_text=fragment,
                    chunk_refs=_chunk_refs(selected),
                    chunk_range=chunk_range,
                    full_clause=False,
                    prompt_text=selected_prompt,
                )
            )
            included_clauses.add(clause.id)
            selected_ids = {value.chunk.id for value in selected}
            for item in selected:
                state[item.chunk.id]["included"] = True
            for item in clause_chunks:
                if item.chunk.id not in selected_ids:
                    state[item.chunk.id]["reject_reason"] = "CONTEXT_BUDGET"
            remaining -= selected_tokens
        else:
            for item in clause_chunks:
                state[item.chunk.id]["reject_reason"] = "CONTEXT_BUDGET"

    if max_reference_expansions > 0 and remaining > 0:
        coverage_elements = list(elements)
        expansions = 0
        for element in coverage_elements:
            if expansions >= max_reference_expansions or remaining <= 0:
                break
            source_clause = next(
                (
                    candidate.clause
                    for candidate in clause_candidates
                    if candidate.clause.id == element.clause_id
                ),
                None,
            )
            if source_clause is None:
                continue
            referenced: list[tuple[int, ClauseData]] = []
            for ref_clause in reference_clauses:
                if (
                    ref_clause.document_version_id != source_clause.document_version_id
                    or ref_clause.id == source_clause.id
                    or ref_clause.id in included_clauses
                ):
                    continue
                position = _references_in_text(source_clause.text_exact, ref_clause)
                if position is not None:
                    referenced.append((position, ref_clause))
            referenced.sort(key=lambda item: (item[0], str(item[1].id)))
            for _, ref_clause in referenced:
                if expansions >= max_reference_expansions or remaining <= 0:
                    break
                if ref_clause.id in included_clauses:
                    continue
                label = f"C{len(elements) + 1}"
                prompt = _prompt_text(
                    label,
                    ref_clause,
                    ref_clause.text_exact,
                    None,
                    True,
                )
                tokens = await count(prompt)
                if tokens > remaining:
                    continue
                ref_chunks = [item for item in retrieved if item.clause.id == ref_clause.id]
                elements.append(
                    ContextElement(
                        label=label,
                        clause_id=ref_clause.id,
                        clause_ref=ref_clause.clause_ref,
                        section_path=ref_clause.section_path,
                        text_exact=ref_clause.text_exact,
                        context_text=ref_clause.text_exact,
                        chunk_refs=_chunk_refs(ref_chunks),
                        chunk_range=None,
                        full_clause=True,
                        prompt_text=prompt,
                    )
                )
                included_clauses.add(ref_clause.id)
                for item in ref_chunks:
                    state[item.chunk.id]["included"] = True
                expansions += 1
                remaining -= tokens

    candidate_records: list[CandidateRecord] = []
    included_chunk_ids: set[uuid.UUID] = set()
    for item in retrieved:
        info = state[item.chunk.id]
        included = bool(info["included"])
        reject_reason = info["reject_reason"]
        if included:
            included_chunk_ids.add(item.chunk.id)
            reject_reason = None
        elif reject_reason is None:
            reject_reason = "CONTEXT_BUDGET"
        candidate_records.append(
            CandidateRecord(
                chunk_id=item.chunk.id,
                clause_id=item.clause.id,
                rank=item.rank,
                distance=item.distance,
                clause_rank=ranks[item.clause.id],
                included_in_prompt=included,
                reject_reason=str(reject_reason) if reject_reason is not None else None,
            )
        )
    return ContextResult(
        elements=tuple(elements),
        candidates=tuple(candidate_records),
        included_chunk_ids=frozenset(included_chunk_ids),
    )


def context_label_map(elements: tuple[ContextElement, ...]) -> Mapping[str, ContextElement]:
    """Построить отображение меток контекста на элементы."""

    return {element.label: element for element in elements}
