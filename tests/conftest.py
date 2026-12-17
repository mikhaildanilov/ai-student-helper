from types import SimpleNamespace

import asyncpg
import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.engine import make_url

from ai_student_helper.api.app import create_app
from ai_student_helper.bot.api_client import BotApiClient
from ai_student_helper.bot.handlers import BotService
from ai_student_helper.config import Settings
from ai_student_helper.db.session import create_engine
from tests.bot_helpers import FakeTelegramGateway
from tests.db_helpers import (
    asyncpg_dsn,
    get_test_database_url,
    run_async,
    upgrade_database,
)

TRUNCATE_SQL = text(
    """
    TRUNCATE TABLE
        dialogs,
        messages,
        queries,
        query_attempts,
        outbox_events,
        deliveries,
        answers,
        answer_claims,
        answer_citations,
        retrieval_runs,
        retrieval_candidates,
        document_sources,
        documents,
        document_versions,
        clauses,
        clause_chunks,
        clause_embeddings,
        corpus_versions,
        corpus_documents,
        corpus_state
    CASCADE
    """
)


@pytest.fixture(scope="session", autouse=True)
def ensure_test_database():
    base_url = get_test_database_url()
    database_name = make_url(base_url).database or "postgres"

    async def ensure() -> None:
        connection = await asyncpg.connect(dsn=asyncpg_dsn(base_url, "postgres"))
        try:
            exists = await connection.fetchval(
                "SELECT 1 FROM pg_database WHERE datname = $1",
                database_name,
            )
            if not exists:
                await connection.execute(f'CREATE DATABASE "{database_name}"')
        finally:
            await connection.close()

    run_async(ensure())


@pytest.fixture(scope="session")
def migrated_database_url(ensure_test_database):
    url = get_test_database_url()
    upgrade_database(url)
    return url


@pytest.fixture
async def clean_database(migrated_database_url):
    engine = create_engine(migrated_database_url)
    async with engine.begin() as connection:
        await connection.execute(TRUNCATE_SQL)
        await connection.execute(
            text(
                "UPDATE rag_state SET active_rag_config_id = "
                "'8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11', updated_at = now() "
                "WHERE scope = 'production'"
            )
        )
        await connection.execute(
            text("DELETE FROM rag_configs WHERE id <> '8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11'")
        )
    await engine.dispose()
    return migrated_database_url


@pytest.fixture
async def api_app(clean_database):
    settings = Settings(
        _env_file=None,
        database_url=clean_database,
        bot_api_token="bot-token",
        operator_api_token="operator-token",
    )
    app = create_app(settings)
    yield app
    await app.state.engine.dispose()


@pytest.fixture
async def client(api_app):
    transport = ASGITransport(app=api_app)
    async with AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client


@pytest.fixture
def session_factory(api_app):
    return api_app.state.session_factory


@pytest.fixture
async def bot_env(api_app, session_factory, client):
    from tests.rag_helpers import ensure_corpus_version

    await ensure_corpus_version(session_factory)
    api_http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api_app),
        base_url="http://test",
    )
    api_client = BotApiClient(
        "http://test",
        "bot-token",
        http_client=api_http,
    )
    gateway = FakeTelegramGateway()
    service = BotService(
        api_client,
        gateway,
        claim_limit=10,
        poll_interval=0.01,
    )
    yield SimpleNamespace(
        service=service,
        gateway=gateway,
        api_client=api_client,
        session_factory=session_factory,
        client=client,
    )
    await api_http.aclose()
