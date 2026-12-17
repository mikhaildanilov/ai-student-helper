import asyncio
import logging

from ai_student_helper.config import get_settings
from ai_student_helper.corpus.sync import SyncSourcesError, sync_sources
from ai_student_helper.db.session import create_engine, create_session_factory
from ai_student_helper.logging import configure_logging, log_event


async def _run_sync_sources() -> None:
    settings = get_settings()
    configure_logging("sync-sources", settings.log_level)
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        await sync_sources(session_factory, settings)
        log_event("sync_sources.completed")
    finally:
        await engine.dispose()


def main() -> None:
    """Синхронизировать реестр источников из data/sources.yaml."""

    try:
        asyncio.run(_run_sync_sources())
    except SyncSourcesError as exc:
        configure_logging("sync-sources")
        log_event(
            "sync_sources.failed",
            level=logging.ERROR,
            error_code=exc.error_code,
        )
        raise SystemExit(1) from exc
