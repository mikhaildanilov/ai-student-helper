import asyncio
import logging
from pathlib import Path

from alembic import command
from alembic.config import Config

from ai_student_helper.config import Settings, get_settings
from ai_student_helper.db.roles import (
    RoleProvisioningError,
    configure_roles,
    role_passwords_from_settings,
)
from ai_student_helper.logging import configure_logging, log_event


class BootstrapError(Exception):
    """Ошибка начальной подготовки схемы и ролей."""

    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


def _alembic_config(database_url: str) -> Config:
    root = Path(__file__).resolve().parents[3]
    config = Config(str(root / "alembic.ini"))
    config.set_main_option("script_location", str(root / "alembic"))
    config.set_main_option("sqlalchemy.url", database_url)
    return config


def _run_migrations(database_url: str) -> None:
    command.upgrade(_alembic_config(database_url), "head")


async def bootstrap_database(settings: Settings) -> None:
    """Применить миграции и создать роли PostgreSQL."""

    passwords = role_passwords_from_settings(settings)
    await asyncio.to_thread(_run_migrations, settings.database_url)
    log_event("bootstrap.migrations_completed")
    await configure_roles(settings.database_url, passwords)
    log_event("roles.configured")


async def _run() -> None:
    settings = get_settings()
    configure_logging("db-bootstrap", settings.log_level)
    await bootstrap_database(settings)


def main() -> None:
    """Единая точка входа одноразового job миграций и начальной настройки."""

    try:
        asyncio.run(_run())
    except (BootstrapError, RoleProvisioningError) as exc:
        configure_logging("db-bootstrap")
        log_event(
            "bootstrap.failed",
            level=logging.ERROR,
            error_code=exc.error_code,
        )
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
