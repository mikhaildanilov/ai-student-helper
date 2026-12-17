import asyncio
import os
import uuid
from collections.abc import Awaitable
from pathlib import Path

import asyncpg
from alembic import command
from alembic.config import Config
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST_DATABASE_URL = (
    "postgresql+asyncpg://postgres:postgres@localhost:5432/ai_student_helper_test"
)


def get_test_database_url() -> str:
    return os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL)


def asyncpg_dsn(database_url: str, database: str | None = None) -> str:
    url = make_url(database_url)
    if database is not None:
        url = url.set(database=database)
    return url.set(drivername="postgresql").render_as_string(hide_password=False)


async def create_database(database_url: str, name: str) -> None:
    connection = await asyncpg.connect(dsn=asyncpg_dsn(database_url, "postgres"))
    try:
        await connection.execute(f'CREATE DATABASE "{name}"')
    finally:
        await connection.close()


async def drop_database(database_url: str, name: str) -> None:
    connection = await asyncpg.connect(dsn=asyncpg_dsn(database_url, "postgres"))
    try:
        await connection.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = $1 AND pid <> pg_backend_pid()",
            name,
        )
        await connection.execute(f'DROP DATABASE IF EXISTS "{name}"')
    finally:
        await connection.close()


def run_async[T](coro: Awaitable[T]) -> T:
    return asyncio.run(coro)


def alembic_config(database_url: str) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", database_url)
    return config


def upgrade_database_to(database_url: str, revision: str) -> None:
    command.upgrade(alembic_config(database_url), revision)


def upgrade_database(database_url: str) -> None:
    upgrade_database_to(database_url, "head")


def downgrade_database(database_url: str) -> None:
    command.downgrade(alembic_config(database_url), "base")


def database_url_for_name(base_url: str, name: str) -> str:
    return make_url(base_url).set(database=name).render_as_string(hide_password=False)


async def fetch_value(database_url: str, query: str, *args: object) -> object:
    connection = await asyncpg.connect(dsn=asyncpg_dsn(database_url))
    try:
        return await connection.fetchval(query, *args)
    finally:
        await connection.close()


async def execute(database_url: str, query: str, *args: object) -> None:
    connection = await asyncpg.connect(dsn=asyncpg_dsn(database_url))
    try:
        await connection.execute(query, *args)
    finally:
        await connection.close()


async def insert_query(
    database_url: str,
    corpus_snapshot_id: uuid.UUID,
    *,
    idempotency_key: str | None = None,
    mode: str = "private",
) -> uuid.UUID:
    key = idempotency_key or f"key-{uuid.uuid4()}"
    connection = await asyncpg.connect(dsn=asyncpg_dsn(database_url))
    try:
        value = await connection.fetchval(
            """
            INSERT INTO queries (
                mode, original_text, telegram_user_id, idempotency_key,
                request_hash, corpus_snapshot_id, rag_config_id
            ) VALUES ($1, 'Вопрос', 100, $2, 'hash', $3,
                      '8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11')
            RETURNING id
            """,
            mode,
            key,
            corpus_snapshot_id,
        )
        return value
    finally:
        await connection.close()
