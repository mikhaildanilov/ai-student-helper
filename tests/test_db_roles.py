import io
import json
import logging
import uuid
from pathlib import Path

import asyncpg
import pytest
from sqlalchemy.engine import make_url

from ai_student_helper.config import Settings
from ai_student_helper.db.bootstrap import bootstrap_database
from ai_student_helper.db.roles import (
    ROLE_NAMES,
    ROLE_TABLE_PRIVILEGES,
    configure_roles,
)
from ai_student_helper.logging import configure_logging
from tests.db_helpers import (
    asyncpg_dsn,
    create_database,
    database_url_for_name,
    drop_database,
    execute,
    fetch_value,
    get_test_database_url,
    run_async,
)


def test_role_privilege_matrix_matches_README() -> None:
    assert set(ROLE_TABLE_PRIVILEGES) == set(ROLE_NAMES)
    assert ROLE_TABLE_PRIVILEGES["api"]["outbox_events"] == ("INSERT",)
    assert "dialogs" not in ROLE_TABLE_PRIVILEGES["dagster"]
    assert "messages" not in ROLE_TABLE_PRIVILEGES["dagster"]
    assert ROLE_TABLE_PRIVILEGES["publisher"] == {"outbox_events": ("SELECT", "UPDATE")}
    assert ROLE_TABLE_PRIVILEGES["grafana_read"] == {}


async def _has_table_privilege(
    database_url: str,
    role: str,
    table: str,
    privilege: str,
) -> bool:
    value = await fetch_value(
        database_url,
        "SELECT has_table_privilege($1, $2, $3)",
        role,
        f"public.{table}",
        privilege,
    )
    return bool(value)


async def _role_connection_checks(
    database_url: str,
    passwords: dict[str, str],
) -> None:
    api_url = make_url(database_url).set(username="api", password=passwords["api"])
    api_connection = await asyncpg.connect(
        dsn=asyncpg_dsn(api_url.render_as_string(hide_password=False))
    )
    try:
        count = await api_connection.fetchval("SELECT count(*) FROM clauses")
    finally:
        await api_connection.close()
    assert count == 0
    dagster_url = make_url(database_url).set(
        username="dagster",
        password=passwords["dagster"],
    )
    dagster_connection = await asyncpg.connect(
        dsn=asyncpg_dsn(dagster_url.render_as_string(hide_password=False))
    )
    try:
        with pytest.raises(asyncpg.PostgresError):
            await dagster_connection.fetchval("SELECT count(*) FROM messages")
    finally:
        await dagster_connection.close()


def test_configure_roles_grants_minimal_privileges(tmp_path: Path) -> None:
    base_url = get_test_database_url()
    existing = run_async(
        fetch_value(
            base_url,
            "SELECT count(*) FROM pg_roles WHERE rolname IN "
            "('api', 'publisher', 'worker', 'dagster', 'grafana_read')",
        )
    )
    if existing:
        pytest.skip("Роли приложения уже существуют в тестовом кластере PostgreSQL")
    name = f"ash_roles_{uuid.uuid4().hex[:12]}"
    database_url = database_url_for_name(base_url, name)
    passwords = {role: f"pw-{uuid.uuid4().hex}" for role in ROLE_NAMES}
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    sources_path = tmp_path / "sources.yaml"
    sources_path.write_text("[]\n", encoding="utf-8")
    dagster_url = make_url(database_url).set(
        username="dagster",
        password=passwords["dagster"],
    )
    settings = Settings(
        _env_file=None,
        database_url=database_url,
        dagster_database_url=dagster_url.render_as_string(hide_password=False),
        api_db_password=passwords["api"],
        publisher_db_password=passwords["publisher"],
        worker_db_password=passwords["worker"],
        dagster_db_password=passwords["dagster"],
        grafana_db_password=passwords["grafana_read"],
        documents_dir=documents_dir,
        sources_path=sources_path,
    )
    try:
        run_async(create_database(base_url, name))
        stream = io.StringIO()
        root = logging.getLogger()
        handlers = list(root.handlers)
        level = root.level
        configure_logging("db-bootstrap", stream=stream)
        try:
            run_async(bootstrap_database(settings))
        finally:
            root.handlers.clear()
            root.handlers.extend(handlers)
            root.setLevel(level)
        log_lines = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
        assert all({"timestamp", "level", "service", "event"} <= set(line) for line in log_lines)
        assert all(line["service"] == "db-bootstrap" for line in log_lines)
        events = {line["event"] for line in log_lines}
        assert {
            "bootstrap.migrations_completed",
            "roles.configured",
            "bootstrap.sources_synced",
        } <= events
        run_async(configure_roles(database_url, passwords))

        allowed = [
            ("api", "messages", "SELECT"),
            ("api", "messages", "INSERT"),
            ("api", "outbox_events", "INSERT"),
            ("api", "answers", "SELECT"),
            ("publisher", "outbox_events", "SELECT"),
            ("publisher", "outbox_events", "UPDATE"),
            ("worker", "query_attempts", "INSERT"),
            ("worker", "queries", "UPDATE"),
            ("worker", "outbox_events", "INSERT"),
            ("dagster", "document_sources", "INSERT"),
            ("dagster", "document_versions", "UPDATE"),
            ("dagster", "corpus_documents", "INSERT"),
            ("dagster", "corpus_state", "UPDATE"),
        ]
        for role, table, privilege in allowed:
            assert run_async(_has_table_privilege(database_url, role, table, privilege)) is True, (
                role,
                table,
                privilege,
            )

        denied = [
            ("api", "messages", "UPDATE"),
            ("api", "clause_embeddings", "SELECT"),
            ("publisher", "queries", "SELECT"),
            ("worker", "dialogs", "SELECT"),
            ("worker", "answers", "UPDATE"),
            ("dagster", "dialogs", "SELECT"),
            ("dagster", "messages", "SELECT"),
            ("dagster", "queries", "SELECT"),
            ("dagster", "answers", "SELECT"),
            ("grafana_read", "messages", "SELECT"),
            ("grafana_read", "queries", "SELECT"),
        ]
        for role, table, privilege in denied:
            assert run_async(_has_table_privilege(database_url, role, table, privilege)) is False, (
                role,
                table,
                privilege,
            )

        run_async(_role_connection_checks(database_url, passwords))
    finally:
        run_async(drop_database(base_url, name))
        for role in ROLE_NAMES:
            run_async(execute(base_url, f'DROP ROLE IF EXISTS "{role}"'))
