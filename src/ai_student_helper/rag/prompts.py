from dataclasses import dataclass
from pathlib import Path


class PromptConfigurationError(Exception):
    """Ошибка загрузки или конфигурации версии промптов."""


@dataclass(frozen=True)
class PromptSet:
    query_interpret: str
    query_rephrase: str
    answer_generate: str
    answer_repair: str


def load_prompts(prompts_dir: Path, version: str) -> PromptSet:
    """Загрузить неизменяемый набор промптов указанной версии из каталога."""

    files = {
        "query_interpret": f"query_interpret.{version}.md",
        "query_rephrase": f"query_rephrase.{version}.md",
        "answer_generate": f"answer_generate.{version}.md",
        "answer_repair": f"answer_repair.{version}.md",
    }
    loaded: dict[str, str] = {}
    for field_name, filename in files.items():
        path = prompts_dir / filename
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise PromptConfigurationError(f"Не найден файл промпта {path}") from exc
        if not content.strip():
            raise PromptConfigurationError(f"Файл промпта {path} пуст")
        loaded[field_name] = content
    return PromptSet(**loaded)
