import html
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlsplit

MAX_TITLE_LENGTH = 120
MAX_MESSAGE_LENGTH = 4096
TECHNICAL_FAILURE_TEXT = (
    "Не удалось получить ответ по техническим причинам. Попробуйте задать вопрос позже."
)


class _VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def visible_text_length(html_text: str) -> int:
    """Посчитать длину видимого текста HTML-сообщения Telegram."""

    parser = _VisibleTextParser()
    parser.feed(html_text)
    parser.close()
    return len("".join(parser.parts))


def truncate_title(title: str, limit: int = MAX_TITLE_LENGTH) -> str:
    """Ограничить название документа заданным числом символов."""

    if len(title) <= limit:
        return title
    return title[: limit - 1] + "…"


def _choose_source_url(citation: dict[str, Any]) -> str:
    url = citation.get("anchor_url") or citation.get("official_url")
    if not isinstance(url, str) or not url:
        raise ValueError("Источник без URL")
    split = urlsplit(url)
    if split.scheme not in ("http", "https") or not split.netloc:
        raise ValueError("Некорректный URL источника")
    return url


def _source_caption(citation: dict[str, Any]) -> str:
    parts: list[str] = []
    title = citation.get("document_title")
    if isinstance(title, str) and title.strip():
        parts.append(truncate_title(title))
    revision_label = citation.get("revision_label")
    if isinstance(revision_label, str) and revision_label.strip():
        parts.append(revision_label)
    clause_ref = citation.get("clause_ref")
    if isinstance(clause_ref, str) and clause_ref.strip():
        parts.append(clause_ref)
    page_from = citation.get("page_from")
    if page_from is not None:
        page_to = citation.get("page_to")
        if page_to is not None and page_to != page_from:
            parts.append(f"стр. {page_from}–{page_to}")
        else:
            parts.append(f"стр. {page_from}")
    return ", ".join(parts)


def render_answer(result: dict[str, Any]) -> str:
    """Собрать HTML финального ответа с экранированием и блоком источников."""

    text = result.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("В результате доставки нет текста ответа")
    sections = [f"<b>Ответ</b>\n{html.escape(text, quote=False)}"]
    citations = result.get("citations") or []
    if citations:
        lines = ["<b>Источники</b>"]
        for index, citation in enumerate(citations, start=1):
            url = _choose_source_url(citation)
            caption = _source_caption(citation)
            lines.append(
                f'{index}. <a href="{html.escape(url, quote=True)}">'
                f"{html.escape(caption, quote=False)}</a>"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def render_technical_failure() -> str:
    """Вернуть безопасный текст технической ошибки без кодов и диагностики."""

    return html.escape(TECHNICAL_FAILURE_TEXT, quote=False)
