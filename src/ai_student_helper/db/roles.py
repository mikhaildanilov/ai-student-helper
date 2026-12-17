import asyncio
import logging
from collections.abc import Mapping

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncConnection

from ai_student_helper.config import Settings, get_settings
from ai_student_helper.db.session import create_engine
from ai_student_helper.logging import configure_logging, log_event

ROLE_NAMES = (
    "api",
    "publisher",
    "worker",
    "dagster",
    "grafana_read",
)

PASSWORD_SETTINGS = {
    "api": "api_db_password",
    "publisher": "publisher_db_password",
    "worker": "worker_db_password",
    "dagster": "dagster_db_password",
    "grafana_read": "grafana_db_password",
}

ROLE_TABLE_PRIVILEGES: dict[str, dict[str, tuple[str, ...]]] = {
    "api": {
        "dialogs": ("SELECT", "INSERT", "UPDATE"),
        "messages": ("SELECT", "INSERT"),
        "queries": ("SELECT", "INSERT", "UPDATE"),
        "query_attempts": ("SELECT",),
        "deliveries": ("SELECT", "INSERT", "UPDATE"),
        "outbox_events": ("INSERT",),
        "corpus_state": ("SELECT",),
        "corpus_versions": ("SELECT",),
        "corpus_documents": ("SELECT",),
        "documents": ("SELECT",),
        "document_versions": ("SELECT",),
        "document_sources": ("SELECT",),
        "clauses": ("SELECT",),
        "clause_chunks": ("SELECT",),
        "rag_state": ("SELECT",),
        "rag_configs": ("SELECT",),
        "answers": ("SELECT",),
        "answer_claims": ("SELECT",),
        "answer_citations": ("SELECT",),
        "retrieval_runs": ("SELECT",),
        "retrieval_candidates": ("SELECT",),
    },
    "publisher": {
        "outbox_events": ("SELECT", "UPDATE"),
    },
    "worker": {
        "queries": ("SELECT", "UPDATE"),
        "query_attempts": ("SELECT", "INSERT", "UPDATE"),
        "messages": ("SELECT",),
        "deliveries": ("SELECT", "UPDATE"),
        "outbox_events": ("SELECT", "INSERT"),
        "rag_state": ("SELECT",),
        "rag_configs": ("SELECT",),
        "corpus_versions": ("SELECT",),
        "corpus_documents": ("SELECT",),
        "documents": ("SELECT",),
        "document_versions": ("SELECT",),
        "clauses": ("SELECT",),
        "clause_chunks": ("SELECT",),
        "clause_embeddings": ("SELECT",),
        "answers": ("SELECT", "INSERT"),
        "answer_claims": ("INSERT",),
        "answer_citations": ("INSERT",),
        "retrieval_runs": ("INSERT",),
        "retrieval_candidates": ("INSERT",),
    },
    "dagster": {
        "document_sources": ("SELECT", "INSERT", "UPDATE"),
        "documents": ("SELECT", "INSERT", "UPDATE"),
        "document_versions": ("SELECT", "INSERT", "UPDATE"),
        "clauses": ("SELECT", "INSERT"),
        "clause_chunks": ("SELECT", "INSERT"),
        "clause_embeddings": ("SELECT", "INSERT"),
        "corpus_versions": ("SELECT", "INSERT", "UPDATE"),
        "corpus_documents": ("SELECT", "INSERT"),
        "corpus_state": ("SELECT", "INSERT", "UPDATE"),
        "rag_state": ("SELECT",),
        "rag_configs": ("SELECT",),
    },
    "grafana_read": {},
}


class RoleProvisioningError(Exception):
    """Ошибка настройки ролей и прав PostgreSQL."""

    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def role_passwords_from_settings(settings: Settings) -> dict[str, str]:
    """Собрать пароли ролей из настроек и проверить обязательные значения."""

    passwords: dict[str, str] = {}
    for role, field_name in PASSWORD_SETTINGS.items():
        value = str(getattr(settings, field_name))
        if not value:
            raise RoleProvisioningError("ROLE_PASSWORD_MISSING")
        passwords[role] = value
    return passwords


async def _ensure_role(connection: AsyncConnection, role: str, password: str) -> None:
    exists = await connection.scalar(
        text("SELECT 1 FROM pg_roles WHERE rolname = :role"),
        {"role": role},
    )
    if exists is None:
        await connection.execute(text(f"CREATE ROLE {_quote_identifier(role)} LOGIN"))
    quoted_password = await connection.scalar(
        text("SELECT quote_literal(:password)"),
        {"password": password},
    )
    await connection.execute(
        text(f"ALTER ROLE {_quote_identifier(role)} WITH LOGIN PASSWORD {quoted_password}")
    )


async def _grant_role_privileges(
    connection: AsyncConnection,
    database_name: str,
    role: str,
) -> None:
    role_ident = _quote_identifier(role)
    database_ident = _quote_identifier(database_name)
    await connection.execute(
        text(f"REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA public FROM {role_ident}")
    )
    await connection.execute(
        text(f"REVOKE ALL PRIVILEGES ON DATABASE {database_ident} FROM {role_ident}")
    )
    await connection.execute(text(f"GRANT CONNECT ON DATABASE {database_ident} TO {role_ident}"))
    await connection.execute(text(f"GRANT USAGE ON SCHEMA public TO {role_ident}"))
    for table, privileges in ROLE_TABLE_PRIVILEGES[role].items():
        privilege_sql = ", ".join(privileges)
        await connection.execute(
            text(
                f"GRANT {privilege_sql} ON TABLE public.{_quote_identifier(table)} TO {role_ident}"
            )
        )


async def configure_roles(
    admin_database_url: str,
    role_passwords: Mapping[str, str],
) -> None:
    """Идемпотентно создать роли приложения и выдать права из README."""

    missing = [role for role in ROLE_NAMES if not role_passwords.get(role)]
    if missing:
        raise RoleProvisioningError("ROLE_PASSWORD_MISSING")
    database_name = make_url(admin_database_url).database
    if not database_name:
        raise RoleProvisioningError("DATABASE_NAME_MISSING")
    engine = create_engine(admin_database_url)
    try:
        async with engine.begin() as connection:
            for role in ROLE_NAMES:
                await _ensure_role(connection, role, role_passwords[role])
            for role in ROLE_NAMES:
                await _grant_role_privileges(connection, database_name, role)
    finally:
        await engine.dispose()


async def _run() -> None:
    settings = get_settings()
    configure_logging("db-roles", settings.log_level)
    passwords = role_passwords_from_settings(settings)
    await configure_roles(settings.database_url, passwords)
    log_event("roles.configured")


def main() -> None:
    """Настроить роли PostgreSQL по переменным окружения."""

    try:
        asyncio.run(_run())
    except RoleProvisioningError as exc:
        configure_logging("db-roles")
        log_event(
            "roles.failed",
            level=logging.ERROR,
            error_code=exc.error_code,
        )
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
