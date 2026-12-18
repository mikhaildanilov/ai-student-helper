import os
from pathlib import Path

import pytest

from ai_student_helper.config import Settings
from ai_student_helper.rag.client import ChatMessage, GigaChatClient

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_GIGACHAT_SMOKE") != "1",
    reason="Реальный smoke-тест GigaChat запускается только с RUN_GIGACHAT_SMOKE=1",
)


async def test_gigachat_real_smoke() -> None:
    settings = Settings(
        _env_file=ROOT / ".env",
        gigachat_ca_bundle_file=ROOT / "docker" / "certs" / "russian_trusted_root_ca.cer",
    )
    assert settings.resolved_gigachat_credentials

    client = GigaChatClient(settings)
    try:
        answer = await client.chat(
            model="GigaChat-2",
            messages=[ChatMessage(role="user", content="Ответь одним словом: ок")],
        )
        assert answer.strip()
    finally:
        await client.close()
