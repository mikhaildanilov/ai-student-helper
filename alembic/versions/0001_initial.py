"""Начальная схема БД

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-16 00:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "rag_configs",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("prompt_version", sa.Text(), nullable=False, server_default=sa.text("'v1'")),
        sa.Column(
            "generation_model_id",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'GigaChat-2-Lite'"),
        ),
        sa.Column(
            "embedding_model_id",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'Embeddings'"),
        ),
        sa.Column(
            "embedding_max_input_tokens",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("512"),
        ),
        sa.Column("retrieval_strategy", sa.Text(), nullable=False),
        sa.Column("chunk_top_k", sa.Integer(), nullable=False, server_default=sa.text("20")),
        sa.Column("top_k", sa.Integer(), nullable=False, server_default=sa.text("5")),
        sa.Column(
            "context_budget_tokens",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("6000"),
        ),
        sa.Column(
            "max_answer_chars",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("3000"),
        ),
        sa.Column(
            "history_max_messages",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("10"),
        ),
        sa.Column(
            "max_reference_expansions",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("2"),
        ),
        sa.Column(
            "max_answer_repairs",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_rag_configs"),
        sa.CheckConstraint(
            "embedding_max_input_tokens > 0",
            name="ck_rag_configs_embedding_max_input_tokens",
        ),
        sa.CheckConstraint("chunk_top_k > 0", name="ck_rag_configs_chunk_top_k"),
        sa.CheckConstraint("top_k > 0", name="ck_rag_configs_top_k"),
        sa.CheckConstraint("context_budget_tokens > 0", name="ck_rag_configs_context_budget"),
        sa.CheckConstraint("max_answer_chars > 0", name="ck_rag_configs_max_answer_chars"),
        sa.CheckConstraint("history_max_messages >= 0", name="ck_rag_configs_history"),
        sa.CheckConstraint(
            "max_reference_expansions >= 0",
            name="ck_rag_configs_reference_expansions",
        ),
        sa.CheckConstraint("max_answer_repairs >= 0", name="ck_rag_configs_answer_repairs"),
    )

    op.create_table(
        "rag_state",
        sa.Column(
            "scope",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'production'"),
        ),
        sa.Column("active_rag_config_id", sa.Uuid(), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("scope", name="pk_rag_state"),
        sa.ForeignKeyConstraint(
            ["active_rag_config_id"],
            ["rag_configs.id"],
            name="fk_rag_state_active_rag_config_id",
        ),
        sa.CheckConstraint("scope = 'production'", name="ck_rag_state_scope"),
    )

    op.create_table(
        "document_sources",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("document_key", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column(
            "source_kind",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'file'"),
        ),
        sa.Column("source_location", sa.Text(), nullable=False),
        sa.Column("official_url", sa.Text(), nullable=True),
        sa.Column("revision_label", sa.Text(), nullable=True),
        sa.Column("approved_at", sa.Date(), nullable=True),
        sa.Column("effective_from", sa.Date(), nullable=True),
        sa.Column("effective_to", sa.Date(), nullable=True),
        sa.Column(
            "parser_key",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'docx'"),
        ),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("last_checked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error_code", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_document_sources"),
        sa.UniqueConstraint("document_key", name="uq_document_sources_document_key"),
        sa.CheckConstraint("source_kind = 'file'", name="ck_document_sources_source_kind"),
        sa.CheckConstraint("parser_key = 'docx'", name="ck_document_sources_parser_key"),
        sa.CheckConstraint(
            "effective_to IS NULL OR effective_from IS NULL OR effective_to > effective_from",
            name="ck_document_sources_effective_period",
        ),
    )

    op.create_table(
        "documents",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("source_id", sa.Uuid(), nullable=False),
        sa.Column("document_key", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("document_type", sa.Text(), nullable=True),
        sa.Column("issuer", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_documents"),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["document_sources.id"],
            name="fk_documents_source_id",
        ),
        sa.UniqueConstraint("document_key", name="uq_documents_document_key"),
    )

    op.create_table(
        "document_versions",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column(
            "extraction_version",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        sa.Column("revision_label", sa.Text(), nullable=True),
        sa.Column("approved_at", sa.Date(), nullable=True),
        sa.Column("effective_from", sa.Date(), nullable=True),
        sa.Column("effective_to", sa.Date(), nullable=True),
        sa.Column(
            "fetched_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("official_url", sa.Text(), nullable=True),
        sa.Column("artifact_uri", sa.Text(), nullable=True),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column(
            "extraction_status",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'extracted'"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_document_versions"),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name="fk_document_versions_document_id",
        ),
        sa.UniqueConstraint(
            "document_id",
            "content_hash",
            "extraction_version",
            name="uq_document_versions_content_hash_extraction",
        ),
        sa.CheckConstraint("extraction_version > 0", name="ck_document_versions_extraction"),
        sa.CheckConstraint(
            "effective_to IS NULL OR effective_from IS NULL OR effective_to > effective_from",
            name="ck_document_versions_effective_period",
        ),
    )

    op.create_table(
        "clauses",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("document_version_id", sa.Uuid(), nullable=False),
        sa.Column("clause_key", sa.Text(), nullable=False),
        sa.Column("clause_ref", sa.Text(), nullable=True),
        sa.Column("section_path", sa.Text(), nullable=True),
        sa.Column("page_from", sa.Integer(), nullable=True),
        sa.Column("page_to", sa.Integer(), nullable=True),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("text_exact", sa.Text(), nullable=False),
        sa.Column("text_for_search", sa.Text(), nullable=False),
        sa.Column("anchor_url", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_clauses"),
        sa.ForeignKeyConstraint(
            ["document_version_id"],
            ["document_versions.id"],
            name="fk_clauses_document_version_id",
        ),
        sa.UniqueConstraint(
            "document_version_id",
            "clause_key",
            name="uq_clauses_version_clause_key",
        ),
    )
    op.create_index(
        "ix_clauses_version_clause_ref",
        "clauses",
        ["document_version_id", "clause_ref"],
    )

    op.create_table(
        "clause_chunks",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("clause_id", sa.Uuid(), nullable=False),
        sa.Column("chunker_version", sa.Text(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("embedding_text", sa.Text(), nullable=False),
        sa.Column("input_hash", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_clause_chunks"),
        sa.ForeignKeyConstraint(
            ["clause_id"],
            ["clauses.id"],
            name="fk_clause_chunks_clause_id",
        ),
        sa.UniqueConstraint(
            "clause_id",
            "chunker_version",
            "chunk_index",
            name="uq_clause_chunks_clause_version_index",
        ),
        sa.CheckConstraint("char_start >= 0", name="ck_clause_chunks_char_start"),
        sa.CheckConstraint("char_end > char_start", name="ck_clause_chunks_char_range"),
        sa.CheckConstraint("token_count > 0", name="ck_clause_chunks_token_count"),
        sa.CheckConstraint("embedding_text <> ''", name="ck_clause_chunks_embedding_text"),
    )
    op.create_index("ix_clause_chunks_chunker_version", "clause_chunks", ["chunker_version"])

    op.create_table(
        "clause_embeddings",
        sa.Column("chunk_id", sa.Uuid(), nullable=False),
        sa.Column("embedding_model_id", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(1024), nullable=False),
        sa.Column("input_hash", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("chunk_id", "embedding_model_id", name="pk_clause_embeddings"),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["clause_chunks.id"],
            name="fk_clause_embeddings_chunk_id",
        ),
    )

    op.create_table(
        "corpus_versions",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("version_label", sa.Text(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default=sa.text("'draft'")),
        sa.Column("embedding_model_id", sa.Text(), nullable=False),
        sa.Column("chunker_version", sa.Text(), nullable=False),
        sa.Column(
            "chunk_target_tokens",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("320"),
        ),
        sa.Column(
            "chunk_max_tokens",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("448"),
        ),
        sa.Column(
            "chunk_overlap_tokens",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("48"),
        ),
        sa.Column("base_corpus_version_id", sa.Uuid(), nullable=True),
        sa.Column("validation_report", postgresql.JSONB(), nullable=True),
        sa.Column("dagster_run_id", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("validated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_corpus_versions"),
        sa.ForeignKeyConstraint(
            ["base_corpus_version_id"],
            ["corpus_versions.id"],
            name="fk_corpus_versions_base",
        ),
        sa.UniqueConstraint("version_label", name="uq_corpus_versions_version_label"),
        sa.CheckConstraint(
            "status IN ('draft', 'validated', 'rejected', 'published')",
            name="ck_corpus_versions_status",
        ),
        sa.CheckConstraint("chunk_target_tokens > 0", name="ck_corpus_versions_target_tokens"),
        sa.CheckConstraint("chunk_max_tokens > 0", name="ck_corpus_versions_max_tokens"),
        sa.CheckConstraint("chunk_overlap_tokens >= 0", name="ck_corpus_versions_overlap_tokens"),
        sa.CheckConstraint(
            "chunk_overlap_tokens < chunk_target_tokens",
            name="ck_corpus_versions_overlap_target",
        ),
        sa.CheckConstraint(
            "chunk_target_tokens <= chunk_max_tokens",
            name="ck_corpus_versions_target_max",
        ),
    )

    op.create_table(
        "corpus_documents",
        sa.Column("corpus_version_id", sa.Uuid(), nullable=False),
        sa.Column("document_version_id", sa.Uuid(), nullable=False),
        sa.Column("is_current", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint(
            "corpus_version_id",
            "document_version_id",
            name="pk_corpus_documents",
        ),
        sa.ForeignKeyConstraint(
            ["corpus_version_id"],
            ["corpus_versions.id"],
            name="fk_corpus_documents_corpus_version_id",
        ),
        sa.ForeignKeyConstraint(
            ["document_version_id"],
            ["document_versions.id"],
            name="fk_corpus_documents_document_version_id",
        ),
    )

    op.create_table(
        "corpus_state",
        sa.Column(
            "scope",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'production'"),
        ),
        sa.Column("active_corpus_version_id", sa.Uuid(), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("scope", name="pk_corpus_state"),
        sa.ForeignKeyConstraint(
            ["active_corpus_version_id"],
            ["corpus_versions.id"],
            name="fk_corpus_state_active_corpus_version_id",
        ),
        sa.CheckConstraint("scope = 'production'", name="ck_corpus_state_scope"),
    )

    op.create_table(
        "dialogs",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("telegram_user_id", sa.BigInteger(), nullable=False),
        sa.Column("telegram_chat_id", sa.BigInteger(), nullable=False),
        sa.Column("last_seq_no", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_dialogs"),
    )
    op.create_index(
        "uq_dialogs_active_chat",
        "dialogs",
        ["telegram_chat_id"],
        unique=True,
        postgresql_where=sa.text("closed_at IS NULL"),
    )

    op.create_table(
        "queries",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("mode", sa.String(16), nullable=False),
        sa.Column("original_text", sa.Text(), nullable=False),
        sa.Column("telegram_user_id", sa.BigInteger(), nullable=False),
        sa.Column(
            "status",
            sa.String(16),
            nullable=False,
            server_default=sa.text("'preparing'"),
        ),
        sa.Column("dialog_id", sa.Uuid(), nullable=True),
        sa.Column("user_message_id", sa.Uuid(), nullable=True),
        sa.Column("context_before_seq", sa.Integer(), nullable=True),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("request_hash", sa.Text(), nullable=False),
        sa.Column("corpus_version_id", sa.Uuid(), nullable=False),
        sa.Column("rag_config_id", sa.Uuid(), nullable=False),
        sa.Column("as_of_date", sa.Date(), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default=sa.text("3")),
        sa.Column("current_attempt_id", sa.Uuid(), nullable=True),
        sa.Column("lease_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "next_attempt_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "prepare_expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now() + interval '2 minutes'"),
        ),
        sa.Column("error_code", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_queries"),
        sa.ForeignKeyConstraint(
            ["dialog_id"],
            ["dialogs.id"],
            name="fk_queries_dialog_id",
        ),
        sa.ForeignKeyConstraint(
            ["corpus_version_id"],
            ["corpus_versions.id"],
            name="fk_queries_corpus_version_id",
        ),
        sa.ForeignKeyConstraint(
            ["rag_config_id"],
            ["rag_configs.id"],
            name="fk_queries_rag_config_id",
        ),
        sa.UniqueConstraint("idempotency_key", name="uq_queries_idempotency_key"),
        sa.CheckConstraint(
            "mode IN ('private', 'inline')",
            name="ck_queries_mode",
        ),
        sa.CheckConstraint(
            "status IN ('preparing', 'accepted', 'processing', 'completed', 'failed')",
            name="ck_queries_status",
        ),
        sa.CheckConstraint("max_attempts > 0", name="ck_queries_max_attempts_positive"),
        sa.CheckConstraint(
            "("
            "mode = 'private' AND ("
            "status = 'preparing' OR ("
            "dialog_id IS NOT NULL AND user_message_id IS NOT NULL "
            "AND context_before_seq IS NOT NULL"
            ")"
            ")"
            ") OR ("
            "mode = 'inline' AND dialog_id IS NULL AND user_message_id IS NULL "
            "AND context_before_seq IS NULL"
            ")",
            name="ck_queries_mode_fields",
        ),
    )
    op.create_index("ix_queries_dialog_status", "queries", ["dialog_id", "status"])
    op.create_index("ix_queries_status_lease_until", "queries", ["status", "lease_until"])

    op.create_table(
        "messages",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("dialog_id", sa.Uuid(), nullable=False),
        sa.Column("seq_no", sa.Integer(), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("telegram_message_id", sa.BigInteger(), nullable=True),
        sa.Column("query_id", sa.Uuid(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_messages"),
        sa.ForeignKeyConstraint(
            ["dialog_id"],
            ["dialogs.id"],
            name="fk_messages_dialog_id",
        ),
        sa.ForeignKeyConstraint(
            ["query_id"],
            ["queries.id"],
            name="fk_messages_query_id",
        ),
        sa.UniqueConstraint("dialog_id", "seq_no", name="uq_messages_dialog_seq"),
        sa.CheckConstraint("role IN ('user', 'assistant')", name="ck_messages_role"),
    )
    op.create_index(
        "uq_messages_query_role",
        "messages",
        ["query_id", "role"],
        unique=True,
        postgresql_where=sa.text("query_id IS NOT NULL"),
    )

    op.create_table(
        "query_attempts",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("query_id", sa.Uuid(), nullable=False),
        sa.Column("attempt_no", sa.Integer(), nullable=False),
        sa.Column("worker_id", sa.Text(), nullable=False),
        sa.Column(
            "status",
            sa.String(16),
            nullable=False,
            server_default=sa.text("'processing'"),
        ),
        sa.Column("error_code", sa.Text(), nullable=True),
        sa.Column("timings_ms", postgresql.JSONB(), nullable=True),
        sa.Column("generation_model_id", sa.Text(), nullable=False),
        sa.Column("embedding_model_id", sa.Text(), nullable=False),
        sa.Column("prompt_version", sa.Text(), nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_query_attempts"),
        sa.ForeignKeyConstraint(
            ["query_id"],
            ["queries.id"],
            name="fk_query_attempts_query_id",
        ),
        sa.UniqueConstraint(
            "query_id",
            "attempt_no",
            name="uq_query_attempts_query_attempt_no",
        ),
        sa.CheckConstraint("attempt_no > 0", name="ck_query_attempts_attempt_no_positive"),
        sa.CheckConstraint(
            "status IN ('processing', 'completed', 'failed')",
            name="ck_query_attempts_status",
        ),
    )

    op.create_foreign_key(
        "fk_queries_user_message_id",
        "queries",
        "messages",
        ["user_message_id"],
        ["id"],
    )
    op.create_foreign_key(
        "fk_queries_current_attempt_id",
        "queries",
        "query_attempts",
        ["current_attempt_id"],
        ["id"],
    )

    op.create_table(
        "outbox_events",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("query_id", sa.Uuid(), nullable=False),
        sa.Column(
            "event_type",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'rag.query.requested'"),
        ),
        sa.Column("schema_version", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "next_publish_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("publish_attempts", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("claim_token", sa.Text(), nullable=True),
        sa.Column("lease_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error_code", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_outbox_events"),
        sa.ForeignKeyConstraint(
            ["query_id"],
            ["queries.id"],
            name="fk_outbox_events_query_id",
        ),
        sa.CheckConstraint(
            "event_type = 'rag.query.requested'",
            name="ck_outbox_events_event_type",
        ),
        sa.CheckConstraint("publish_attempts >= 0", name="ck_outbox_events_publish_attempts"),
    )
    op.create_index(
        "ix_outbox_events_unpublished",
        "outbox_events",
        ["published_at", "next_publish_at"],
        postgresql_where=sa.text("published_at IS NULL"),
    )

    op.create_table(
        "deliveries",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("query_id", sa.Uuid(), nullable=False),
        sa.Column("channel", sa.String(32), nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=True),
        sa.Column("placeholder_message_id", sa.BigInteger(), nullable=True),
        sa.Column("inline_message_id", sa.Text(), nullable=True),
        sa.Column(
            "status",
            sa.String(16),
            nullable=False,
            server_default=sa.text("'pending'"),
        ),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default=sa.text("5")),
        sa.Column("lease_token", sa.Text(), nullable=True),
        sa.Column("lease_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "next_attempt_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("last_error_code", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_deliveries"),
        sa.ForeignKeyConstraint(
            ["query_id"],
            ["queries.id"],
            name="fk_deliveries_query_id",
        ),
        sa.UniqueConstraint("query_id", name="uq_deliveries_query_id"),
        sa.UniqueConstraint(
            "chat_id",
            "placeholder_message_id",
            name="uq_deliveries_chat_placeholder",
        ),
        sa.CheckConstraint(
            "channel IN ('telegram_private', 'telegram_inline')",
            name="ck_deliveries_channel",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'ready', 'claimed', 'delivered', 'failed')",
            name="ck_deliveries_status",
        ),
        sa.CheckConstraint("max_attempts > 0", name="ck_deliveries_max_attempts_positive"),
        sa.CheckConstraint(
            "("
            "channel = 'telegram_private' AND chat_id IS NOT NULL "
            "AND placeholder_message_id IS NOT NULL AND inline_message_id IS NULL"
            ") OR ("
            "channel = 'telegram_inline' AND inline_message_id IS NOT NULL "
            "AND chat_id IS NULL AND placeholder_message_id IS NULL"
            ")",
            name="ck_deliveries_address",
        ),
    )
    op.create_index(
        "uq_deliveries_inline_message_id",
        "deliveries",
        ["inline_message_id"],
        unique=True,
        postgresql_where=sa.text("inline_message_id IS NOT NULL"),
    )
    op.create_index(
        "ix_deliveries_status_next_attempt_lease",
        "deliveries",
        ["status", "next_attempt_at", "lease_until"],
    )

    op.create_table(
        "answers",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("query_id", sa.Uuid(), nullable=False),
        sa.Column("outcome", sa.String(32), nullable=False),
        sa.Column("answer_text", sa.Text(), nullable=False),
        sa.Column("reason_code", sa.Text(), nullable=True),
        sa.Column("clarification_question", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_answers"),
        sa.ForeignKeyConstraint(
            ["query_id"],
            ["queries.id"],
            name="fk_answers_query_id",
        ),
        sa.UniqueConstraint("query_id", name="uq_answers_query_id"),
        sa.CheckConstraint(
            "outcome IN ("
            "'answered', 'partial', 'insufficient_evidence', "
            "'needs_clarification', 'conflicting_sources'"
            ")",
            name="ck_answers_outcome",
        ),
    )

    op.create_table(
        "answer_claims",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("answer_id", sa.Uuid(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_answer_claims"),
        sa.ForeignKeyConstraint(
            ["answer_id"],
            ["answers.id"],
            name="fk_answer_claims_answer_id",
        ),
        sa.UniqueConstraint(
            "answer_id",
            "position",
            name="uq_answer_claims_answer_position",
        ),
    )

    op.create_table(
        "answer_citations",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("answer_id", sa.Uuid(), nullable=False),
        sa.Column("claim_id", sa.Uuid(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("clause_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_id", sa.Uuid(), nullable=True),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_answer_citations"),
        sa.ForeignKeyConstraint(
            ["answer_id"],
            ["answers.id"],
            name="fk_answer_citations_answer_id",
        ),
        sa.ForeignKeyConstraint(
            ["claim_id"],
            ["answer_claims.id"],
            name="fk_answer_citations_claim_id",
        ),
        sa.ForeignKeyConstraint(
            ["clause_id"],
            ["clauses.id"],
            name="fk_answer_citations_clause_id",
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["clause_chunks.id"],
            name="fk_answer_citations_chunk_id",
        ),
        sa.UniqueConstraint(
            "answer_id",
            "position",
            name="uq_answer_citations_answer_position",
        ),
    )

    op.create_table(
        "retrieval_runs",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("query_attempt_id", sa.Uuid(), nullable=False),
        sa.Column("search_text", sa.Text(), nullable=False),
        sa.Column("original_search_text", sa.Text(), nullable=False),
        sa.Column("rephrased", sa.Boolean(), nullable=False),
        sa.Column("search_token_count", sa.Integer(), nullable=False),
        sa.Column("evaluation_date", sa.Date(), nullable=False),
        sa.Column("time_scope", sa.String(16), nullable=False),
        sa.Column("strategy", sa.Text(), nullable=False),
        sa.Column("chunk_top_k", sa.Integer(), nullable=False),
        sa.Column("top_k", sa.Integer(), nullable=False),
        sa.Column("chunker_version", sa.Text(), nullable=False),
        sa.Column(
            "applied_filters",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("embedding_model_id", sa.Text(), nullable=False),
        sa.Column("model_input_hash", sa.Text(), nullable=False),
        sa.Column("timings_ms", postgresql.JSONB(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_retrieval_runs"),
        sa.ForeignKeyConstraint(
            ["query_attempt_id"],
            ["query_attempts.id"],
            name="fk_retrieval_runs_query_attempt_id",
        ),
        sa.UniqueConstraint(
            "query_attempt_id",
            name="uq_retrieval_runs_query_attempt_id",
        ),
        sa.CheckConstraint(
            "time_scope IN ('current', 'explicit_date')",
            name="ck_retrieval_runs_time_scope",
        ),
        sa.CheckConstraint(
            "search_token_count >= 0",
            name="ck_retrieval_runs_token_count",
        ),
        sa.CheckConstraint("chunk_top_k > 0", name="ck_retrieval_runs_chunk_top_k"),
        sa.CheckConstraint("top_k > 0", name="ck_retrieval_runs_top_k"),
    )

    op.create_table(
        "retrieval_candidates",
        sa.Column("retrieval_run_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_id", sa.Uuid(), nullable=False),
        sa.Column("clause_id", sa.Uuid(), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("distance", sa.Float(), nullable=False),
        sa.Column("clause_rank", sa.Integer(), nullable=False),
        sa.Column(
            "included_in_prompt",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "cited_in_answer",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("reject_reason", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint(
            "retrieval_run_id",
            "chunk_id",
            name="pk_retrieval_candidates",
        ),
        sa.ForeignKeyConstraint(
            ["retrieval_run_id"],
            ["retrieval_runs.id"],
            name="fk_retrieval_candidates_run_id",
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["clause_chunks.id"],
            name="fk_retrieval_candidates_chunk_id",
        ),
        sa.ForeignKeyConstraint(
            ["clause_id"],
            ["clauses.id"],
            name="fk_retrieval_candidates_clause_id",
        ),
    )

    op.execute(
        """
        INSERT INTO rag_configs (
            id, prompt_version, generation_model_id, embedding_model_id,
            embedding_max_input_tokens, retrieval_strategy, chunk_top_k, top_k,
            context_budget_tokens, max_answer_chars, history_max_messages,
            max_reference_expansions, max_answer_repairs
        ) VALUES (
            '8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11', 'v1', 'GigaChat-2-Lite', 'Embeddings',
            512, 'chunk_cosine', 20, 5, 6000, 3000, 10, 2, 1
        )
        """
    )
    op.execute(
        """
        INSERT INTO rag_state (scope, active_rag_config_id)
        VALUES ('production', '8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11')
        """
    )


def downgrade() -> None:
    op.drop_constraint("fk_queries_current_attempt_id", "queries", type_="foreignkey")
    op.drop_constraint("fk_queries_user_message_id", "queries", type_="foreignkey")

    op.drop_table("retrieval_candidates")
    op.drop_table("retrieval_runs")
    op.drop_table("answer_citations")
    op.drop_table("answer_claims")
    op.drop_table("answers")
    op.drop_table("deliveries")
    op.drop_index("ix_outbox_events_unpublished", table_name="outbox_events")
    op.drop_table("outbox_events")
    op.drop_table("query_attempts")
    op.drop_index("uq_messages_query_role", table_name="messages")
    op.drop_table("messages")
    op.drop_index("ix_queries_dialog_status", table_name="queries")
    op.drop_index("ix_queries_status_lease_until", table_name="queries")
    op.drop_table("queries")
    op.drop_index("uq_dialogs_active_chat", table_name="dialogs")
    op.drop_table("dialogs")
    op.drop_table("corpus_state")
    op.drop_table("corpus_documents")
    op.drop_table("corpus_versions")
    op.drop_table("clause_embeddings")
    op.drop_index("ix_clause_chunks_chunker_version", table_name="clause_chunks")
    op.drop_table("clause_chunks")
    op.drop_index("ix_clauses_version_clause_ref", table_name="clauses")
    op.drop_table("clauses")
    op.drop_table("document_versions")
    op.drop_table("documents")
    op.drop_table("document_sources")
    op.drop_table("rag_state")
    op.drop_table("rag_configs")
    op.execute("DROP EXTENSION IF EXISTS vector")
