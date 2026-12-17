import uuid

import asyncpg
import pytest

from tests.db_helpers import (
    create_database,
    database_url_for_name,
    downgrade_database,
    drop_database,
    execute,
    fetch_value,
    get_test_database_url,
    insert_query,
    run_async,
    upgrade_database,
    upgrade_database_to,
)

TABLES = {
    "dialogs",
    "messages",
    "queries",
    "query_attempts",
    "outbox_events",
    "deliveries",
    "answers",
    "answer_claims",
    "answer_citations",
    "retrieval_runs",
    "retrieval_candidates",
    "rag_configs",
    "rag_state",
    "clauses",
    "clause_chunks",
    "clause_embeddings",
    "corpus_snapshots",
    "corpus_documents",
    "corpus_state",
}


@pytest.fixture
def empty_database_url():
    base_url = get_test_database_url()
    name = f"ash_migration_{uuid.uuid4().hex[:12]}"
    url = database_url_for_name(base_url, name)
    run_async(create_database(base_url, name))
    yield url
    run_async(drop_database(base_url, name))


@pytest.fixture
def migrated_database_url(empty_database_url):
    upgrade_database(empty_database_url)
    return empty_database_url


def insert_corpus_version(
    url: str,
    label: str = "c1",
    *,
    status: str = "active",
    fingerprint: str = "fingerprint",
) -> uuid.UUID:
    return run_async(
        fetch_value(
            url,
            "INSERT INTO corpus_snapshots (snapshot_label, status, fingerprint, "
            "embedding_model_id, embedding_artifact_sha256, chunker_version) "
            "VALUES ($1, $2, $3, 'Qwen/Qwen3-Embedding-0.6B-int8-onnx', 'sha', 'v1') "
            "RETURNING id",
            label,
            status,
            fingerprint,
        )
    )


def insert_corpus_document(
    url: str,
    corpus_snapshot_id: uuid.UUID,
    *,
    document_key: str = "doc",
) -> uuid.UUID:
    return run_async(
        fetch_value(
            url,
            "INSERT INTO corpus_documents (corpus_snapshot_id, document_key, title, "
            "source_location, official_url, content_hash, artifact_uri) "
            "VALUES ($1, $2, 'Документ', 'doc.docx', 'https://example.edu/doc', 'hash', "
            "'artifacts/hash.docx') RETURNING id",
            corpus_snapshot_id,
            document_key,
        )
    )


def test_migration_upgrade_and_rollback(empty_database_url) -> None:
    upgrade_database(empty_database_url)

    tables = run_async(
        fetch_value(
            empty_database_url,
            "SELECT array_agg(tablename) FROM pg_tables WHERE schemaname = 'public'",
        )
    )
    assert set(tables) - {"alembic_version"} == TABLES
    assert (
        run_async(
            fetch_value(
                empty_database_url,
                "SELECT count(*) FROM pg_extension WHERE extname = 'vector'",
            )
        )
        == 1
    )
    clause_columns = run_async(
        fetch_value(
            empty_database_url,
            "SELECT array_agg(column_name) FROM information_schema.columns "
            "WHERE table_name = 'clauses'",
        )
    )
    assert set(clause_columns) == {
        "id",
        "corpus_document_id",
        "clause_key",
        "clause_ref",
        "section_path",
        "ordinal",
        "text_exact",
    }
    query_columns = run_async(
        fetch_value(
            empty_database_url,
            "SELECT array_agg(column_name) FROM information_schema.columns "
            "WHERE table_name = 'queries'",
        )
    )
    assert "corpus_snapshot_id" in query_columns
    snapshot_columns = run_async(
        fetch_value(
            empty_database_url,
            "SELECT array_agg(column_name) FROM information_schema.columns "
            "WHERE table_name = 'corpus_snapshots'",
        )
    )
    assert "snapshot_label" in snapshot_columns
    run_columns = run_async(
        fetch_value(
            empty_database_url,
            "SELECT array_agg(column_name) FROM information_schema.columns "
            "WHERE table_name = 'retrieval_runs'",
        )
    )
    assert {
        "original_search_text",
        "rephrased",
        "search_token_count",
        "evaluation_date",
        "time_scope",
    }.isdisjoint(run_columns)

    downgrade_database(empty_database_url)

    assert (
        run_async(fetch_value(empty_database_url, "SELECT to_regclass('public.queries')")) is None
    )
    assert (
        run_async(
            fetch_value(
                empty_database_url,
                "SELECT count(*) FROM pg_extension WHERE extname = 'vector'",
            )
        )
        == 0
    )


def test_migration_resets_active_pointer_of_empty_snapshot(empty_database_url) -> None:
    upgrade_database_to(empty_database_url, "0003_local_qwen_embeddings")
    snapshot_id = run_async(
        fetch_value(
            empty_database_url,
            "INSERT INTO corpus_versions (version_label, status, embedding_model_id, "
            "embedding_artifact_sha256, chunker_version) "
            "VALUES ('legacy', 'published', 'Qwen/Qwen3-Embedding-0.6B-int8-onnx', 'sha', 'v1') "
            "RETURNING id",
        )
    )
    run_async(
        execute(
            empty_database_url,
            "INSERT INTO corpus_state (scope, active_corpus_version_id) VALUES ('production', $1)",
            snapshot_id,
        )
    )

    upgrade_database(empty_database_url)

    status = run_async(
        fetch_value(
            empty_database_url,
            "SELECT status FROM corpus_snapshots WHERE id = $1",
            snapshot_id,
        )
    )
    active_count = run_async(fetch_value(empty_database_url, "SELECT count(*) FROM corpus_state"))
    assert status == "archived"
    assert active_count == 0


def test_seed_rag_config_v1_and_state(migrated_database_url) -> None:
    config = run_async(
        fetch_value(
            migrated_database_url,
            "SELECT prompt_version FROM rag_configs WHERE id = "
            "'8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11'",
        )
    )
    model_info = run_async(
        fetch_value(
            migrated_database_url,
            "SELECT concat_ws('|', generation_model_id, embedding_model_id, "
            "embedding_artifact_sha256, embedding_max_input_tokens) FROM rag_configs "
            "WHERE id = '8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11'",
        )
    )
    active_id = run_async(
        fetch_value(
            migrated_database_url,
            "SELECT active_rag_config_id::text FROM rag_state WHERE scope = 'production'",
        )
    )
    assert config == "v1"
    assert model_info == (
        "GigaChat-2|Qwen/Qwen3-Embedding-0.6B-int8-onnx|"
        "6d0ea863f78b4a84afa3c7fcba1ec341572b5e28121aef77b7092b1dfdf679c7|32768"
    )
    assert active_id == "8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11"


def test_idempotency_key_is_unique(migrated_database_url) -> None:
    corpus_snapshot_id = insert_corpus_version(migrated_database_url)
    run_async(insert_query(migrated_database_url, corpus_snapshot_id, idempotency_key="same"))

    with pytest.raises(asyncpg.UniqueViolationError):
        run_async(insert_query(migrated_database_url, corpus_snapshot_id, idempotency_key="same"))


def test_queries_check_constraints(migrated_database_url) -> None:
    corpus_snapshot_id = insert_corpus_version(migrated_database_url)

    with pytest.raises(asyncpg.CheckViolationError):
        run_async(
            execute(
                migrated_database_url,
                """
                INSERT INTO queries (
                    mode, original_text, telegram_user_id, status, idempotency_key,
                    request_hash, corpus_snapshot_id, rag_config_id
                ) VALUES (
                    'private', 'q', 1, 'accepted', 'key-1', 'h', $1,
                    '8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11'
                )
                """,
                corpus_snapshot_id,
            )
        )

    with pytest.raises(asyncpg.CheckViolationError):
        run_async(
            execute(
                migrated_database_url,
                """
                INSERT INTO queries (
                    mode, original_text, telegram_user_id, idempotency_key, request_hash,
                    corpus_snapshot_id, rag_config_id, max_attempts
                ) VALUES (
                    'inline', 'q', 1, 'key-2', 'h', $1,
                    '8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11', 0
                )
                """,
                corpus_snapshot_id,
            )
        )


def test_messages_uniqueness_and_assistant_history(migrated_database_url) -> None:
    corpus_snapshot_id = insert_corpus_version(migrated_database_url)
    dialog_id = run_async(
        fetch_value(
            migrated_database_url,
            "INSERT INTO dialogs (telegram_user_id, telegram_chat_id) "
            "VALUES (100, 200) RETURNING id",
        )
    )
    query_id = run_async(insert_query(migrated_database_url, corpus_snapshot_id))

    run_async(
        execute(
            migrated_database_url,
            "INSERT INTO messages (dialog_id, seq_no, role, text, query_id) "
            "VALUES ($1, 1, 'user', 'q', $2)",
            dialog_id,
            query_id,
        )
    )

    with pytest.raises(asyncpg.UniqueViolationError):
        run_async(
            execute(
                migrated_database_url,
                "INSERT INTO messages (dialog_id, seq_no, role, text) "
                "VALUES ($1, 1, 'assistant', 'a')",
                dialog_id,
            )
        )

    with pytest.raises(asyncpg.UniqueViolationError):
        run_async(
            execute(
                migrated_database_url,
                "INSERT INTO messages (dialog_id, seq_no, role, text, query_id) "
                "VALUES ($1, 2, 'user', 'q2', $2)",
                dialog_id,
                query_id,
            )
        )


def test_delivery_address_rules_and_uniqueness(migrated_database_url) -> None:
    corpus_snapshot_id = insert_corpus_version(migrated_database_url)
    first_query = run_async(insert_query(migrated_database_url, corpus_snapshot_id))
    second_query = run_async(insert_query(migrated_database_url, corpus_snapshot_id))
    third_query = run_async(insert_query(migrated_database_url, corpus_snapshot_id))

    with pytest.raises(asyncpg.CheckViolationError):
        run_async(
            execute(
                migrated_database_url,
                "INSERT INTO deliveries (query_id, channel, status) "
                "VALUES ($1, 'telegram_private', 'pending')",
                first_query,
            )
        )

    with pytest.raises(asyncpg.CheckViolationError):
        run_async(
            execute(
                migrated_database_url,
                "INSERT INTO deliveries (query_id, channel, chat_id, placeholder_message_id, "
                "inline_message_id, status) "
                "VALUES ($1, 'telegram_inline', 10, 20, 'inline', 'pending')",
                first_query,
            )
        )

    run_async(
        execute(
            migrated_database_url,
            "INSERT INTO deliveries (query_id, channel, chat_id, placeholder_message_id, status) "
            "VALUES ($1, 'telegram_private', 10, 20, 'pending')",
            first_query,
        )
    )

    with pytest.raises(asyncpg.UniqueViolationError):
        run_async(
            execute(
                migrated_database_url,
                "INSERT INTO deliveries (query_id, channel, chat_id, placeholder_message_id, "
                "status) VALUES ($1, 'telegram_private', 10, 20, 'pending')",
                second_query,
            )
        )

    run_async(
        execute(
            migrated_database_url,
            "INSERT INTO deliveries (query_id, channel, inline_message_id, status) "
            "VALUES ($1, 'telegram_inline', 'inline-1', 'pending')",
            second_query,
        )
    )

    with pytest.raises(asyncpg.UniqueViolationError):
        run_async(
            execute(
                migrated_database_url,
                "INSERT INTO deliveries (query_id, channel, inline_message_id, status) "
                "VALUES ($1, 'telegram_inline', 'inline-1', 'pending')",
                third_query,
            )
        )


def test_chunks_uniqueness_and_vector_dimension(migrated_database_url) -> None:
    corpus_snapshot_id = insert_corpus_version(migrated_database_url)
    corpus_document_id = insert_corpus_document(
        migrated_database_url,
        corpus_snapshot_id,
    )
    clause_id = run_async(
        fetch_value(
            migrated_database_url,
            "INSERT INTO clauses (corpus_document_id, clause_key, ordinal, text_exact) "
            "VALUES ($1, '1', 0, 'Текст') RETURNING id",
            corpus_document_id,
        )
    )
    chunk_id = run_async(
        fetch_value(
            migrated_database_url,
            "INSERT INTO clause_chunks (clause_id, chunker_version, chunk_index, char_start, "
            "char_end, token_count, embedding_text, input_hash) "
            "VALUES ($1, 'v1', 0, 0, 5, 1, 'Текст', 'hash') RETURNING id",
            clause_id,
        )
    )

    with pytest.raises(asyncpg.UniqueViolationError):
        run_async(
            execute(
                migrated_database_url,
                "INSERT INTO clause_chunks (clause_id, chunker_version, chunk_index, char_start, "
                "char_end, token_count, embedding_text, input_hash) "
                "VALUES ($1, 'v1', 0, 0, 5, 1, 'Текст', 'hash')",
                clause_id,
            )
        )

    vector_1024 = "[" + ",".join(["0.1"] * 1024) + "]"
    run_async(
        execute(
            migrated_database_url,
            "INSERT INTO clause_embeddings "
            "(chunk_id, embedding_model_id, embedding, input_hash) "
            "VALUES ($1, 'Qwen/Qwen3-Embedding-0.6B-int8-onnx', $2::vector, 'hash')",
            chunk_id,
            vector_1024,
        )
    )

    vector_1023 = "[" + ",".join(["0.1"] * 1023) + "]"
    with pytest.raises(asyncpg.DataError):
        run_async(
            execute(
                migrated_database_url,
                "INSERT INTO clause_embeddings "
                "(chunk_id, embedding_model_id, embedding, input_hash) "
                "VALUES ($1, 'Other', $2::vector, 'hash')",
                chunk_id,
                vector_1023,
            )
        )


def test_corpus_documents_uniqueness_and_snapshot_status(migrated_database_url) -> None:
    corpus_snapshot_id = insert_corpus_version(
        migrated_database_url,
        status="building",
        fingerprint="fp",
    )
    insert_corpus_document(migrated_database_url, corpus_snapshot_id, document_key="doc")
    with pytest.raises(asyncpg.UniqueViolationError):
        insert_corpus_document(migrated_database_url, corpus_snapshot_id, document_key="doc")

    with pytest.raises(asyncpg.CheckViolationError):
        insert_corpus_version(
            migrated_database_url,
            label="bad-status",
            status="published",
        )


def test_answer_outcome_constraint(migrated_database_url) -> None:
    corpus_snapshot_id = insert_corpus_version(migrated_database_url)
    query_id = run_async(insert_query(migrated_database_url, corpus_snapshot_id))

    with pytest.raises(asyncpg.CheckViolationError):
        run_async(
            execute(
                migrated_database_url,
                "INSERT INTO answers (query_id, outcome, answer_text) "
                "VALUES ($1, 'unknown', 'text')",
                query_id,
            )
        )

    run_async(
        execute(
            migrated_database_url,
            "INSERT INTO answers (query_id, outcome, answer_text) VALUES ($1, 'answered', 'text')",
            query_id,
        )
    )
    with pytest.raises(asyncpg.UniqueViolationError):
        run_async(
            execute(
                migrated_database_url,
                "INSERT INTO answers (query_id, outcome, answer_text) "
                "VALUES ($1, 'answered', 'text')",
                query_id,
            )
        )
