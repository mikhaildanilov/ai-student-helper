from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml


class ManifestError(Exception):
    """Ошибка чтения или проверки манифеста документов."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


@dataclass(frozen=True)
class ManifestEntry:
    document_key: str
    title: str
    document_type: str | None
    issuer: str | None
    source_location: str
    official_url: str
    parser_key: str


def _optional_text(raw: dict[str, Any], field: str) -> str | None:
    value = raw.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ManifestError("INVALID_MANIFEST", f"Поле {field} должно быть строкой")
    stripped = value.strip()
    return stripped or None


def _validate_url(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError("INVALID_URL", "Не задан official_url")
    url = value.strip()
    split = urlsplit(url)
    if split.scheme not in ("http", "https") or not split.netloc:
        raise ManifestError("INVALID_URL", "Некорректный official_url")
    return url


def _manifest_entry(raw: Any, *, documents_dir: Path) -> ManifestEntry:
    if not isinstance(raw, dict):
        raise ManifestError("INVALID_MANIFEST", "Запись манифеста должна быть объектом")
    document_key = raw.get("document_key")
    if not isinstance(document_key, str) or not document_key.strip():
        raise ManifestError("INVALID_MANIFEST", "Не задан document_key")
    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ManifestError("INVALID_MANIFEST", "Не задан title")
    source_path = raw.get("source_path")
    if not isinstance(source_path, str) or not source_path.strip():
        raise ManifestError("INVALID_MANIFEST", "Не задан source_path")
    relative_path = Path(source_path.strip())
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ManifestError("INVALID_SOURCE_PATH", "Некорректный source_path")
    if relative_path.suffix.lower() != ".docx":
        raise ManifestError("UNSUPPORTED_FORMAT", "Источник должен быть .docx")
    root = documents_dir.resolve()
    resolved = (documents_dir / relative_path).resolve()
    if root not in resolved.parents and resolved != root:
        raise ManifestError("INVALID_SOURCE_PATH", "Некорректный source_path")
    if not resolved.is_file():
        raise ManifestError("SOURCE_FILE_MISSING", "Файл источника не найден")
    parser_key = raw.get("parser_key", "docx")
    if parser_key != "docx":
        raise ManifestError("UNSUPPORTED_PARSER", "Поддерживается только parser_key=docx")
    return ManifestEntry(
        document_key=document_key.strip(),
        title=title.strip(),
        document_type=_optional_text(raw, "document_type"),
        issuer=_optional_text(raw, "issuer"),
        source_location=relative_path.as_posix(),
        official_url=_validate_url(raw.get("official_url")),
        parser_key=parser_key,
    )


def load_manifest(path: Path, *, documents_dir: Path) -> list[ManifestEntry]:
    """Прочитать и проверить полный текущий набор документов."""

    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ManifestError("SOURCES_FILE_MISSING", "Файл манифеста не найден") from exc
    try:
        raw_data = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise ManifestError("INVALID_MANIFEST", "Некорректный YAML манифеста") from exc
    if raw_data is None:
        return []
    if not isinstance(raw_data, list):
        raise ManifestError("INVALID_MANIFEST", "Манифест должен быть списком")
    entries: list[ManifestEntry] = []
    seen: set[str] = set()
    for raw in raw_data:
        entry = _manifest_entry(raw, documents_dir=documents_dir)
        if entry.document_key in seen:
            raise ManifestError("DUPLICATE_DOCUMENT_KEY", "Повторный document_key")
        seen.add(entry.document_key)
        entries.append(entry)
    return entries
