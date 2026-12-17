import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from docx.document import Document as DocumentType
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml import etree

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"

DOTTED_NUMBER_RE = re.compile(
    r"^\s*(?P<prefix>п\.\s*)?(?P<num>\d+(?:\.\d+)+)\.?\s*(?P<rest>\S.*)$",
    re.DOTALL,
)
SINGLE_NUMBER_RE = re.compile(
    r"^\s*(?P<prefix>п\.\s*)?(?P<num>\d+)[.)]\s*(?P<rest>\S.*)$",
    re.DOTALL,
)


class DocxParserError(Exception):
    """Ошибка чтения или разбора документа DOCX."""

    def __init__(self, error_code: str, message: str = "") -> None:
        super().__init__(message or error_code)
        self.error_code = error_code


@dataclass(frozen=True)
class ParsedClause:
    clause_key: str
    clause_ref: str | None
    section_path: str | None
    text_exact: str
    text_for_search: str
    ordinal: int


@dataclass(frozen=True)
class ParsedDocument:
    clauses: tuple[ParsedClause, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _NumberingLevel:
    start: int
    num_fmt: str
    lvl_text: str


def _format_number(value: int, num_fmt: str) -> str | None:
    if num_fmt == "decimal":
        return str(value)
    if num_fmt == "lowerLetter":
        return _to_letters(value).lower()
    if num_fmt == "upperLetter":
        return _to_letters(value).upper()
    if num_fmt == "lowerRoman":
        return _to_roman(value).lower()
    if num_fmt == "upperRoman":
        return _to_roman(value).upper()
    return None


def _to_letters(value: int) -> str:
    result = ""
    current = value
    while current > 0:
        current -= 1
        result = chr(ord("a") + current % 26) + result
        current //= 26
    return result


def _to_roman(value: int) -> str:
    pairs = (
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    )
    result = []
    current = value
    for number, symbol in pairs:
        while current >= number:
            result.append(symbol)
            current -= number
    return "".join(result)


class _NumberingResolver:
    def __init__(self, document_path: Path) -> None:
        self._abstract_levels: dict[str, dict[int, _NumberingLevel]] = {}
        self._num_to_abstract: dict[str, str] = {}
        self._start_overrides: dict[str, dict[int, int]] = {}
        self._counters: dict[str, dict[int, int]] = {}
        self.warnings: list[str] = []
        self._load(document_path)

    def _load(self, document_path: Path) -> None:
        try:
            with zipfile.ZipFile(document_path) as archive:
                if "word/numbering.xml" not in archive.namelist():
                    return
                root = etree.fromstring(archive.read("word/numbering.xml"))
        except (OSError, zipfile.BadZipFile, etree.XMLSyntaxError) as exc:
            raise DocxParserError("PARSE_ERROR", "Не удалось прочитать numbering.xml") from exc
        for abstract in root.findall(f"{W}abstractNum"):
            abstract_id = abstract.get(f"{W}abstractNumId")
            if abstract_id is None:
                continue
            levels: dict[int, _NumberingLevel] = {}
            for lvl in abstract.findall(f"{W}lvl"):
                ilvl_value = lvl.get(f"{W}ilvl")
                if ilvl_value is None:
                    continue
                start_node = lvl.find(f"{W}start")
                fmt_node = lvl.find(f"{W}numFmt")
                text_node = lvl.find(f"{W}lvlText")
                start = int(start_node.get(f"{W}val", "1")) if start_node is not None else 1
                num_fmt = fmt_node.get(f"{W}val", "decimal") if fmt_node is not None else "decimal"
                lvl_text = text_node.get(f"{W}val", "") if text_node is not None else ""
                levels[int(ilvl_value)] = _NumberingLevel(
                    start=start,
                    num_fmt=num_fmt,
                    lvl_text=lvl_text,
                )
            self._abstract_levels[abstract_id] = levels
        for num in root.findall(f"{W}num"):
            num_id = num.get(f"{W}numId")
            abstract_node = num.find(f"{W}abstractNumId")
            if num_id is None or abstract_node is None:
                continue
            abstract_id = abstract_node.get(f"{W}val")
            if abstract_id is None:
                continue
            self._num_to_abstract[num_id] = abstract_id
            overrides: dict[int, int] = {}
            for override in num.findall(f"{W}lvlOverride"):
                ilvl_value = override.get(f"{W}ilvl")
                start_node = override.find(f"{W}startOverride")
                if ilvl_value is not None and start_node is not None:
                    value = start_node.get(f"{W}val")
                    if value is not None:
                        overrides[int(ilvl_value)] = int(value)
            self._start_overrides[num_id] = overrides

    def is_bullet(self, num_id: str | None, ilvl: int | None) -> bool:
        if num_id is None or ilvl is None:
            return False
        abstract_id = self._num_to_abstract.get(num_id)
        if abstract_id is None:
            return False
        level = self._abstract_levels.get(abstract_id, {}).get(ilvl)
        return level is not None and level.num_fmt == "bullet"

    def next_number(self, num_id: str | None, ilvl: int | None) -> str | None:
        if num_id is None or ilvl is None:
            return None
        abstract_id = self._num_to_abstract.get(num_id)
        if abstract_id is None:
            self.warnings.append(f"UNRESOLVED_NUMBERING:numId={num_id}")
            return None
        levels = self._abstract_levels.get(abstract_id, {})
        level = levels.get(ilvl)
        if level is None or not level.lvl_text:
            self.warnings.append(f"UNRESOLVED_NUMBERING:numId={num_id}:ilvl={ilvl}")
            return None
        if level.num_fmt in ("bullet", "none"):
            return None
        counters = self._counters.setdefault(num_id, {})
        for deeper in list(counters):
            if deeper > ilvl:
                counters.pop(deeper, None)
        for upper in range(ilvl):
            if upper not in counters:
                upper_level = levels.get(upper)
                counters[upper] = upper_level.start if upper_level is not None else 1
        if ilvl in counters:
            counters[ilvl] += 1
        else:
            start = self._start_overrides.get(num_id, {}).get(ilvl, level.start)
            counters[ilvl] = start
        formatted = level.lvl_text
        for match in re.finditer(r"%([1-9])", level.lvl_text):
            index = int(match.group(1)) - 1
            ref_level = levels.get(index)
            num_fmt = ref_level.num_fmt if ref_level is not None else "decimal"
            value = counters.get(index, ref_level.start if ref_level is not None else 1)
            text_value = _format_number(value, num_fmt)
            if text_value is None:
                self.warnings.append(f"UNRESOLVED_NUMBERING:numId={num_id}:ilvl={ilvl}")
                return None
            formatted = formatted.replace(match.group(0), text_value)
        formatted = formatted.strip().rstrip(".").strip()
        return formatted or None


def normalize_search_text(text: str) -> str:
    """Нормализовать точный текст положения для поиска и chunks."""

    normalized = unicodedata.normalize("NFC", text).lower()
    return " ".join(normalized.split())


def _normalize_clause_ref(raw: str) -> str:
    value = raw.strip().rstrip(".").strip()
    if value.startswith("п."):
        return value
    if re.fullmatch(r"\d+(?:\.\d+)*", value):
        return f"п. {value}"
    return value


def _split_manual_number(text: str) -> tuple[str, str] | None:
    for pattern in (DOTTED_NUMBER_RE, SINGLE_NUMBER_RE):
        match = pattern.match(text)
        if match:
            number = match.group("num")
            rest = match.group("rest").strip()
            if rest:
                return number, rest
    return None


def _paragraph_numbering(paragraph: Paragraph) -> tuple[str | None, int | None]:
    p_pr = paragraph._p.pPr
    if p_pr is None or p_pr.numPr is None:
        return None, None
    num_pr = p_pr.numPr
    num_id = num_pr.numId.val if num_pr.numId is not None else None
    ilvl = num_pr.ilvl.val if num_pr.ilvl is not None else 0
    return (str(num_id) if num_id is not None else None), int(ilvl)


def _style_heading_level(paragraph: Paragraph) -> int | None:
    p_pr = paragraph._p.pPr
    if p_pr is not None and p_pr.outlineLvl is not None:
        value = p_pr.outlineLvl.val
        if value is not None and 0 <= int(value) <= 8:
            return int(value) + 1
    style_name = (paragraph.style.name if paragraph.style is not None else "").lower()
    if "heading" in style_name or "заголовок" in style_name:
        match = re.search(r"(\d+)", style_name)
        return int(match.group(1)) if match else 1
    if style_name == "title":
        return 1
    return None


def _is_bold_paragraph(paragraph: Paragraph) -> bool:
    runs = [run for run in paragraph.runs if run.text and run.text.strip()]
    if not runs:
        return False
    style_bold = paragraph.style.font.bold if paragraph.style is not None else None
    for run in runs:
        bold = run.bold
        if bold is None:
            bold = style_bold
        if not bold:
            return False
    return True


def _is_centered(paragraph: Paragraph) -> bool:
    return paragraph.alignment == WD_ALIGN_PARAGRAPH.CENTER


def _table_lines(table: Table) -> list[str]:
    lines: list[str] = []
    for row in table.rows:
        seen_cells: set[int] = set()
        cells: list[str] = []
        for cell in row.cells:
            cell_key = id(cell._tc)
            if cell_key in seen_cells:
                continue
            seen_cells.add(cell_key)
            text = " ".join(cell.text.split())
            if text:
                cells.append(text)
        if cells:
            lines.append(" | ".join(cells))
    return lines


def parse_docx(path: Path) -> ParsedDocument:
    """Разобрать DOCX в положения с нумерацией, заголовками и таблицами."""

    if path.suffix.lower() != ".docx":
        raise DocxParserError("UNSUPPORTED_FORMAT", "Поддерживаются только .docx")
    try:
        document: DocumentType = Document(path)
    except Exception as exc:
        raise DocxParserError("PARSE_ERROR", "Не удалось открыть DOCX") from exc
    try:
        resolver = _NumberingResolver(path)
    except DocxParserError:
        raise
    except (TypeError, ValueError) as exc:
        raise DocxParserError("PARSE_ERROR", "Некорректные атрибуты numbering.xml") from exc
    warnings: list[str] = []
    clauses: list[ParsedClause] = []
    heading_stack: list[tuple[int, str]] = []
    heading_counters: dict[int, int] = {}
    ordinal = 0

    def current_section_path() -> str | None:
        if not heading_stack:
            return None
        return " / ".join(title for _, title in heading_stack)

    def current_section_key() -> str:
        active_levels = {level for level, _ in heading_stack}
        parts = [
            str(heading_counters[level])
            for level in sorted(heading_counters)
            if level in active_levels
        ]
        return ".".join(parts) if parts else "root"

    def add_clause(
        clause_ref: str | None,
        text_exact: str,
        *,
        kind: str,
    ) -> None:
        nonlocal ordinal
        cleaned = text_exact.strip()
        if not cleaned:
            warnings.append("EMPTY_CLAUSE_SKIPPED")
            return
        section_path = current_section_path()
        section_key = current_section_key()
        clauses.append(
            ParsedClause(
                clause_key=f"{section_key}/{kind}{ordinal}",
                clause_ref=clause_ref,
                section_path=section_path,
                text_exact=cleaned,
                text_for_search=normalize_search_text(cleaned),
                ordinal=ordinal,
            )
        )
        ordinal += 1

    for child in document.element.body.iterchildren():
        if child.tag == f"{W}p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            num_id, ilvl = _paragraph_numbering(paragraph)
            number = resolver.next_number(num_id, ilvl) if num_id is not None else None
            if not text:
                continue
            style_level = _style_heading_level(paragraph)
            bold = _is_bold_paragraph(paragraph)
            centered = _is_centered(paragraph)
            heading_level = style_level
            if heading_level is None and bold and centered:
                heading_level = 1
            if heading_level is not None:
                heading_text = f"{number} {text}".strip() if number else text
                heading_counters[heading_level] = heading_counters.get(heading_level, 0) + 1
                for level in list(heading_counters):
                    if level > heading_level:
                        heading_counters.pop(level, None)
                while heading_stack and heading_stack[-1][0] >= heading_level:
                    heading_stack.pop()
                heading_stack.append((heading_level, heading_text))
                continue
            manual = _split_manual_number(text)
            if manual is not None:
                number_value, rest = manual
                add_clause(_normalize_clause_ref(number_value), rest, kind="p")
                continue
            if num_id is not None and number is None and not resolver.is_bullet(num_id, ilvl):
                warnings.append(f"UNRESOLVED_CLAUSE_NUMBER:numId={num_id}:ilvl={ilvl}")
            clause_ref = _normalize_clause_ref(number) if number else None
            add_clause(clause_ref, text, kind="p")
        elif child.tag == f"{W}tbl":
            table = Table(child, document)
            lines = _table_lines(table)
            if lines:
                add_clause(None, "\n".join(lines), kind="t")

    warnings.extend(resolver.warnings)
    return ParsedDocument(clauses=tuple(clauses), warnings=tuple(warnings))
