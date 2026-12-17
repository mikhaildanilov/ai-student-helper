import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_student_helper.config import Settings
from ai_student_helper.db.models import Document, DocumentSource


class SyncSourcesError(Exception):
    """Ошибка проверки или применения манифеста источников."""

    def __init__(self, error_code: str, message: str = "") -> None:
        super().__init__(message or error_code)
        self.error_code = error_code


@dataclass(frozen=True)
class SyncResult:
    processed: int
    created_sources: int
    updated_sources: int
    created_documents: int
    updated_documents: int


@dataclass(frozen=True)
class _ManifestEntry:
    document_key: str
    title: str
    document_type: str | None
    issuer: str | None
    source_location: str
    official_url: str | None
    revision_label: str | None
    approved_at: date | None
    effective_from: date | None
    effective_to: date | None
    parser_key: str
    enabled: bool


def _parse_date(value: Any, field: str) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise SyncSourcesError(
                "INVALID_DATE",
                f"Некорректная дата в поле {field}",
            ) from exc
    raise SyncSourcesError("INVALID_DATE", f"Некорректная дата в поле {field}")


def _optional_text(entry: dict[str, Any], field: str) -> str | None:
    value = entry.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise SyncSourcesError("INVALID_MANIFEST", f"Поле {field} должно быть строкой")
    stripped = value.strip()
    return stripped or None


def _validate_url(url: str | None) -> None:
    if url is None:
        return
    split = urlsplit(url)
    if split.scheme not in ("http", "https") or not split.netloc:
        raise SyncSourcesError("INVALID_URL", "Некорректный official_url")


def _manifest_entry(
    raw: Any,
    *,
    documents_dir: Path,
) -> _ManifestEntry:
    if not isinstance(raw, dict):
        raise SyncSourcesError("INVALID_MANIFEST", "Запись манифеста должна быть объектом")
    document_key = raw.get("document_key")
    if not isinstance(document_key, str) or not document_key.strip():
        raise SyncSourcesError("INVALID_MANIFEST", "Не задан document_key")
    document_key = document_key.strip()
    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        raise SyncSourcesError("INVALID_MANIFEST", "Не задан title")
    source_path = raw.get("source_path")
    if not isinstance(source_path, str) or not source_path.strip():
        raise SyncSourcesError("INVALID_MANIFEST", "Не задан source_path")
    relative_path = Path(source_path.strip())
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise SyncSourcesError("INVALID_SOURCE_PATH", "Некорректный source_path")
    if relative_path.suffix.lower() != ".docx":
        raise SyncSourcesError("UNSUPPORTED_FORMAT", "Источник должен быть .docx")
    resolved = (documents_dir / relative_path).resolve()
    root = documents_dir.resolve()
    if root not in resolved.parents and resolved != root:
        raise SyncSourcesError("INVALID_SOURCE_PATH", "Некорректный source_path")
    if not resolved.is_file():
        raise SyncSourcesError("SOURCE_FILE_MISSING", "Файл источника не найден")
    parser_key = raw.get("parser_key", "docx")
    if parser_key != "docx":
        raise SyncSourcesError("UNSUPPORTED_PARSER", "Поддерживается только parser_key=docx")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise SyncSourcesError("INVALID_MANIFEST", "Поле enabled должно быть bool")
    approved_at = _parse_date(raw.get("approved_at"), "approved_at")
    effective_from = _parse_date(raw.get("effective_from"), "effective_from")
    effective_to = _parse_date(raw.get("effective_to"), "effective_to")
    if effective_from is not None and effective_to is not None and effective_to <= effective_from:
        raise SyncSourcesError(
            "INVALID_DATE_RANGE", "effective_to должен быть позже effective_from"
        )
    official_url = _optional_text(raw, "official_url")
    _validate_url(official_url)
    document_type = _optional_text(raw, "document_type")
    issuer = _optional_text(raw, "issuer")
    revision_label = _optional_text(raw, "revision_label")
    return _ManifestEntry(
        document_key=document_key,
        title=title.strip(),
        document_type=document_type,
        issuer=issuer,
        source_location=relative_path.as_posix(),
        official_url=official_url,
        revision_label=revision_label,
        approved_at=approved_at,
        effective_from=effective_from,
        effective_to=effective_to,
        parser_key=parser_key,
        enabled=enabled,
    )


def load_manifest(path: Path, *, documents_dir: Path) -> list[_ManifestEntry]:
    """Прочитать и проверить манифест sources.yaml."""

    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SyncSourcesError("SOURCES_FILE_MISSING", "Файл манифеста не найден") from exc
    try:
        raw_data = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise SyncSourcesError("INVALID_MANIFEST", "Некорректный YAML манифеста") from exc
    if raw_data is None:
        return []
    if not isinstance(raw_data, list):
        raise SyncSourcesError("INVALID_MANIFEST", "Манифест должен быть списком")
    entries: list[_ManifestEntry] = []
    seen: set[str] = set()
    for raw in raw_data:
        entry = _manifest_entry(raw, documents_dir=documents_dir)
        if entry.document_key in seen:
            raise SyncSourcesError("DUPLICATE_DOCUMENT_KEY", "Повторный document_key")
        seen.add(entry.document_key)
        entries.append(entry)
    return entries


async def sync_sources(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
) -> SyncResult:
    """Синхронизировать манифест источников с document_sources и documents."""

    entries = load_manifest(settings.sources_path, documents_dir=settings.documents_dir)
    now = datetime.now(UTC)
    created_sources = 0
    updated_sources = 0
    created_documents = 0
    updated_documents = 0
    async with session_factory() as session:
        async with session.begin():
            for entry in entries:
                source = await session.scalar(
                    select(DocumentSource).where(DocumentSource.document_key == entry.document_key)
                )
                if source is None:
                    source = DocumentSource(
                        id=uuid.uuid4(),
                        document_key=entry.document_key,
                        name=entry.title,
                        source_kind="file",
                        source_location=entry.source_location,
                        official_url=entry.official_url,
                        revision_label=entry.revision_label,
                        approved_at=entry.approved_at,
                        effective_from=entry.effective_from,
                        effective_to=entry.effective_to,
                        parser_key=entry.parser_key,
                        enabled=entry.enabled,
                        last_checked_at=now,
                        last_error_code=None,
                    )
                    session.add(source)
                    created_sources += 1
                else:
                    source.name = entry.title
                    source.source_kind = "file"
                    source.source_location = entry.source_location
                    source.official_url = entry.official_url
                    source.revision_label = entry.revision_label
                    source.approved_at = entry.approved_at
                    source.effective_from = entry.effective_from
                    source.effective_to = entry.effective_to
                    source.parser_key = entry.parser_key
                    source.enabled = entry.enabled
                    source.last_checked_at = now
                    source.last_error_code = None
                    updated_sources += 1
                await session.flush()
                document = await session.scalar(
                    select(Document).where(Document.document_key == entry.document_key)
                )
                if document is None:
                    session.add(
                        Document(
                            id=uuid.uuid4(),
                            source_id=source.id,
                            document_key=entry.document_key,
                            title=entry.title,
                            document_type=entry.document_type,
                            issuer=entry.issuer,
                        )
                    )
                    created_documents += 1
                else:
                    document.source_id = source.id
                    document.title = entry.title
                    document.document_type = entry.document_type
                    document.issuer = entry.issuer
                    updated_documents += 1
    return SyncResult(
        processed=len(entries),
        created_sources=created_sources,
        updated_sources=updated_sources,
        created_documents=created_documents,
        updated_documents=updated_documents,
    )
