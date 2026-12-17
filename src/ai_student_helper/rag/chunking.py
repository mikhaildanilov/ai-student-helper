import hashlib
import re
import unicodedata
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

CHUNKER_VERSION = "v1"
DEFAULT_CHUNK_TARGET_TOKENS = 320
DEFAULT_CHUNK_MAX_TOKENS = 448
DEFAULT_CHUNK_OVERLAP_TOKENS = 48

TokenCounter = Callable[[list[str]], Awaitable[list[int]]]


class ChunkingError(Exception):
    """Невозможно разбить положение на допустимые chunks."""

    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


@dataclass(frozen=True)
class ChunkerParams:
    chunker_version: str = CHUNKER_VERSION
    chunk_target_tokens: int = DEFAULT_CHUNK_TARGET_TOKENS
    chunk_max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    embedding_max_input_tokens: int = 32768


@dataclass(frozen=True)
class ChunkDraft:
    chunk_index: int
    char_start: int
    char_end: int
    token_count: int
    embedding_text: str
    input_hash: str


@dataclass(frozen=True)
class _Unit:
    start: int
    end: int
    group: int


class _CachedCounter:
    def __init__(self, count_tokens: TokenCounter) -> None:
        self._count_tokens = count_tokens
        self._cache: dict[str, int] = {}

    async def counts(self, texts: list[str]) -> list[int]:
        missing = [text for text in dict.fromkeys(texts) if text not in self._cache]
        if missing:
            values = await self._count_tokens(missing)
            for text, value in zip(missing, values, strict=True):
                self._cache[text] = value
        return [self._cache[text] for text in texts]

    async def count(self, text: str) -> int:
        return (await self.counts([text]))[0]


def normalize_text(text: str) -> str:
    """Привести текст к единому виду для эмбеддингов и подсчёта токенов."""

    return " ".join(unicodedata.normalize("NFC", text).split())


def context_header(
    *,
    document_title: str,
    section_path: str | None,
    clause_ref: str | None,
) -> str:
    """Собрать контекстный заголовок chunk по правилам раздела 7.2."""

    parts = [normalize_text(document_title)]
    if section_path and section_path.strip():
        parts.append(normalize_text(section_path))
    if clause_ref and clause_ref.strip():
        parts.append(normalize_text(clause_ref))
    return " | ".join(part for part in parts if part)


def _embedding_text(header: str, fragment: str) -> str:
    normalized = normalize_text(fragment)
    return f"{header}\n{normalized}" if header else normalized


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def _line_spans(text: str) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    position = 0
    length = len(text)
    while position < length:
        newline = text.find("\n", position)
        end = length if newline == -1 else newline
        span = _trim_span(text, position, end)
        if span is not None:
            result.append(span)
        position = length if newline == -1 else newline + 1
    return result


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    segment_start = start
    index = start
    while index < end:
        if text[index] in ".!?…":
            finish = index + 1
            while finish < end and text[finish] in ".!?…":
                finish += 1
            span = _trim_span(text, segment_start, finish)
            if span is not None:
                result.append(span)
            next_index = finish
            while next_index < end and text[next_index].isspace():
                next_index += 1
            segment_start = next_index
            index = next_index
        else:
            index += 1
    if segment_start < end:
        span = _trim_span(text, segment_start, end)
        if span is not None:
            result.append(span)
    return result or [(start, end)]


def _word_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    return [
        (start + match.start(), start + match.end())
        for match in re.finditer(r"\S+", text[start:end])
    ]


async def _split_to_units(
    text: str,
    start: int,
    end: int,
    *,
    group: int,
    builder: Callable[[str], str],
    counter: _CachedCounter,
    limit: int,
) -> list[_Unit]:
    if await counter.count(builder(text[start:end])) <= limit:
        return [_Unit(start=start, end=end, group=group)]
    sentences = _sentence_spans(text, start, end)
    if len(sentences) > 1 or (sentences and sentences[0] != (start, end)):
        units: list[_Unit] = []
        for sentence_start, sentence_end in sentences:
            units.extend(
                await _split_to_units(
                    text,
                    sentence_start,
                    sentence_end,
                    group=group,
                    builder=builder,
                    counter=counter,
                    limit=limit,
                )
            )
        return units
    words = _word_spans(text, start, end)
    if len(words) <= 1:
        raise ChunkingError("CHUNK_TOO_LONG")
    units = []
    for word_start, word_end in words:
        if await counter.count(builder(text[word_start:word_end])) > limit:
            raise ChunkingError("CHUNK_TOO_LONG")
        units.append(_Unit(start=word_start, end=word_end, group=group))
    return units


async def _pack_units(
    text: str,
    units: list[_Unit],
    *,
    header: str,
    params: ChunkerParams,
    counter: _CachedCounter,
    limit: int,
) -> list[ChunkDraft]:
    chunks: list[ChunkDraft] = []
    index = 0
    chunk_index = 0
    while index < len(units):
        start = units[index].start
        end_index = index
        while True:
            candidate_end = units[end_index].end
            embedding = _embedding_text(header, text[start:candidate_end])
            tokens = await counter.count(embedding)
            if tokens > limit or (end_index > index and tokens > params.chunk_target_tokens):
                break
            if end_index + 1 >= len(units):
                break
            next_end = units[end_index + 1].end
            next_tokens = await counter.count(_embedding_text(header, text[start:next_end]))
            if next_tokens > limit or next_tokens > params.chunk_target_tokens:
                break
            end_index += 1
        char_start = units[index].start
        char_end = units[end_index].end
        fragment = text[char_start:char_end]
        embedding = _embedding_text(header, fragment)
        token_count = await counter.count(embedding)
        if token_count > limit or token_count > params.chunk_max_tokens:
            raise ChunkingError("CHUNK_TOO_LONG")
        chunks.append(
            ChunkDraft(
                chunk_index=chunk_index,
                char_start=char_start,
                char_end=char_end,
                token_count=token_count,
                embedding_text=embedding,
                input_hash=_hash_text(embedding),
            )
        )
        chunk_index += 1
        if end_index + 1 >= len(units):
            break
        next_index = end_index + 1
        if (
            params.chunk_overlap_tokens > 0
            and units[index].group == units[end_index].group
            and units[end_index].group == units[next_index].group
            and end_index > index
        ):
            overlap_start = None
            for candidate in range(end_index, index, -1):
                overlap_text = text[units[candidate].start : units[end_index].end]
                overlap_tokens = await counter.count(overlap_text)
                if overlap_tokens > params.chunk_overlap_tokens:
                    break
                overlap_start = candidate
            if overlap_start is not None:
                candidate_start = units[overlap_start].start
                candidate_text = text[candidate_start : units[next_index].end]
                candidate_tokens = await counter.count(_embedding_text(header, candidate_text))
                if candidate_tokens <= limit and candidate_tokens <= params.chunk_target_tokens:
                    next_index = overlap_start
        index = next_index
    return chunks


def _looks_like_table(text: str, line_spans: list[tuple[int, int]]) -> bool:
    if len(line_spans) < 2:
        return False
    data_lines = [text[start:end] for start, end in line_spans[1:]]
    return all(" | " in line for line in data_lines)


async def _chunk_table(
    text: str,
    line_spans: list[tuple[int, int]],
    *,
    header: str,
    params: ChunkerParams,
    counter: _CachedCounter,
    limit: int,
) -> list[ChunkDraft]:
    table_header = text[line_spans[0][0] : line_spans[0][1]]
    data_spans = line_spans[1:]

    def table_builder(fragment: str) -> str:
        return _embedding_text(header, f"{table_header}\n{fragment}")

    row_units: list[_Unit] = []
    for row_index, (row_start, row_end) in enumerate(data_spans, start=1):
        row_units.extend(
            await _split_to_units(
                text,
                row_start,
                row_end,
                group=row_index,
                builder=table_builder,
                counter=counter,
                limit=limit,
            )
        )

    def chunk_embedding(start_unit: int, char_end: int) -> str:
        row_fragment = text[row_units[start_unit].start : char_end]
        return table_builder(row_fragment)

    chunks: list[ChunkDraft] = []
    index = 0
    chunk_index = 0
    while index < len(row_units):
        chunk_start = 0 if index == 0 else row_units[index].start
        end_index = index
        while True:
            char_end = row_units[end_index].end
            tokens = await counter.count(chunk_embedding(index, char_end))
            if tokens > limit or (end_index > index and tokens > params.chunk_target_tokens):
                break
            if end_index + 1 >= len(row_units):
                break
            next_end = row_units[end_index + 1].end
            next_tokens = await counter.count(chunk_embedding(index, next_end))
            if next_tokens > limit or next_tokens > params.chunk_target_tokens:
                break
            end_index += 1
        char_end = row_units[end_index].end
        embedding = chunk_embedding(index, char_end)
        token_count = await counter.count(embedding)
        if token_count > limit or token_count > params.chunk_max_tokens:
            raise ChunkingError("CHUNK_TOO_LONG")
        chunks.append(
            ChunkDraft(
                chunk_index=chunk_index,
                char_start=chunk_start,
                char_end=char_end,
                token_count=token_count,
                embedding_text=embedding,
                input_hash=_hash_text(embedding),
            )
        )
        chunk_index += 1
        if end_index + 1 >= len(row_units):
            break
        index = end_index + 1
    return chunks


async def chunk_clause(
    *,
    text_exact: str,
    document_title: str,
    section_path: str | None,
    clause_ref: str | None,
    params: ChunkerParams,
    count_tokens: TokenCounter,
) -> list[ChunkDraft]:
    """Разбить положение на chunks по структуре с Qwen-токенизацией."""

    if not text_exact.strip():
        return []
    header = context_header(
        document_title=document_title,
        section_path=section_path,
        clause_ref=clause_ref,
    )
    counter = _CachedCounter(count_tokens)
    limit = min(params.chunk_max_tokens, params.embedding_max_input_tokens)
    whole_embedding = _embedding_text(header, text_exact)
    whole_tokens = await counter.count(whole_embedding)
    if whole_tokens <= limit:
        return [
            ChunkDraft(
                chunk_index=0,
                char_start=0,
                char_end=len(text_exact),
                token_count=whole_tokens,
                embedding_text=whole_embedding,
                input_hash=_hash_text(whole_embedding),
            )
        ]
    line_spans = _line_spans(text_exact)
    if _looks_like_table(text_exact, line_spans):
        return await _chunk_table(
            text_exact,
            line_spans,
            header=header,
            params=params,
            counter=counter,
            limit=limit,
        )

    def builder(fragment: str) -> str:
        return _embedding_text(header, fragment)

    units: list[_Unit] = []
    for group_index, (line_start, line_end) in enumerate(line_spans):
        units.extend(
            await _split_to_units(
                text_exact,
                line_start,
                line_end,
                group=group_index,
                builder=builder,
                counter=counter,
                limit=limit,
            )
        )
    if not units:
        raise ChunkingError("EMPTY_CHUNKS")
    return await _pack_units(
        text_exact,
        units,
        header=header,
        params=params,
        counter=counter,
        limit=limit,
    )
