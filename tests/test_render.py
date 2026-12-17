import pytest

from ai_student_helper.bot.render import (
    MAX_MESSAGE_LENGTH,
    MAX_TITLE_LENGTH,
    TECHNICAL_FAILURE_TEXT,
    render_answer,
    render_technical_failure,
    truncate_title,
    visible_text_length,
)


def test_render_answer_escapes_html_and_uses_anchor_url() -> None:
    result = {
        "text": "Нужна справка <обязательно> & срочно",
        "citations": [
            {
                "marker": 1,
                "claim_position": 0,
                "document_title": "Правила <перевода> & приёма",
                "revision_label": "ред. от 01.09.2026",
                "clause_ref": "п. 4.3",
                "page_from": None,
                "quote": "Цитата",
                "official_url": "https://example.edu/document?x=1&y=2",
                "anchor_url": "https://example.edu/document#p-4?x=1&y=2",
            },
            {
                "marker": 2,
                "claim_position": 1,
                "document_title": "Второй документ",
                "revision_label": None,
                "clause_ref": None,
                "page_from": 7,
                "quote": "Цитата",
                "official_url": "https://example.edu/second",
                "anchor_url": None,
            },
        ],
    }

    rendered = render_answer(result)

    assert "<b>Ответ</b>" in rendered
    assert "Нужна справка &lt;обязательно&gt; &amp; срочно" in rendered
    assert "<b>Источники</b>" in rendered
    assert (
        '1. <a href="https://example.edu/document#p-4?x=1&amp;y=2">'
        "Правила &lt;перевода&gt; &amp; приёма, ред. от 01.09.2026, п. 4.3</a>"
    ) in rendered
    assert ('2. <a href="https://example.edu/second">Второй документ, стр. 7</a>') in rendered
    assert "<обязательно>" not in rendered


def test_render_answer_without_citations_has_no_sources_block() -> None:
    rendered = render_answer({"text": "Короткий ответ", "citations": []})

    assert rendered == "<b>Ответ</b>\nКороткий ответ"
    assert "Источники" not in rendered


def test_render_answer_rejects_invalid_source_url() -> None:
    result = {
        "text": "Ответ",
        "citations": [
            {
                "document_title": "Документ",
                "official_url": "javascript:alert(1)",
                "anchor_url": None,
            }
        ],
    }

    with pytest.raises(ValueError):
        render_answer(result)


def test_title_is_limited_to_120_characters() -> None:
    long_title = "А" * 200

    truncated = truncate_title(long_title)

    assert len(truncated) == MAX_TITLE_LENGTH
    assert truncated.endswith("…")
    assert truncate_title("Короткое") == "Короткое"


def test_visible_text_length_ignores_tags_and_link_urls() -> None:
    rendered = (
        "<b>Ответ</b>\nТекст &amp; ещё\n\n"
        '<a href="https://example.edu/very/long/url?x=1">Источник</a>'
    )

    length = visible_text_length(rendered)

    assert length == len("Ответ\nТекст & ещё\n\nИсточник")
    assert length < len(rendered)
    assert length < MAX_MESSAGE_LENGTH


def test_visible_text_over_telegram_limit_can_be_detected() -> None:
    rendered = render_answer({"text": "А" * (MAX_MESSAGE_LENGTH + 10), "citations": []})

    assert visible_text_length(rendered) > MAX_MESSAGE_LENGTH


def test_render_technical_failure_contains_no_error_code() -> None:
    rendered = render_technical_failure()

    assert rendered == TECHNICAL_FAILURE_TEXT
    assert "MODEL_ERROR" not in rendered
