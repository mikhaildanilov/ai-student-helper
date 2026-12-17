from __future__ import annotations

import uuid
from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class QueryStatus(StrEnum):
    PREPARING = "preparing"
    ACCEPTED = "accepted"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class QueryMode(StrEnum):
    PRIVATE = "private"
    INLINE = "inline"


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class AttemptStatus(StrEnum):
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DeliveryChannel(StrEnum):
    TELEGRAM_PRIVATE = "telegram_private"
    TELEGRAM_INLINE = "telegram_inline"


class DeliveryStatus(StrEnum):
    PENDING = "pending"
    READY = "ready"
    CLAIMED = "claimed"
    DELIVERED = "delivered"
    FAILED = "failed"


class Outcome(StrEnum):
    ANSWERED = "answered"
    PARTIAL = "partial"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NEEDS_CLARIFICATION = "needs_clarification"
    CONFLICTING_SOURCES = "conflicting_sources"


class TimeScope(StrEnum):
    CURRENT = "current"
    EXPLICIT_DATE = "explicit_date"


class CorpusStatus(StrEnum):
    DRAFT = "draft"
    VALIDATED = "validated"
    REJECTED = "rejected"
    PUBLISHED = "published"


class ExtractionStatus(StrEnum):
    EXTRACTED = "extracted"
    FAILED = "failed"


def enum_values(enum_type: type[StrEnum]) -> str:
    return ", ".join(f"'{item.value}'" for item in enum_type)


class Base(DeclarativeBase):
    pass


def uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )


def created_at_column() -> Mapped[datetime]:
    return mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )


class Dialog(Base):
    __tablename__ = "dialogs"
    __table_args__ = (
        Index(
            "uq_dialogs_active_chat",
            "telegram_chat_id",
            unique=True,
            postgresql_where=text("closed_at IS NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    telegram_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    telegram_chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    last_seq_no: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    created_at: Mapped[datetime] = created_at_column()
    updated_at: Mapped[datetime] = created_at_column()
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Query(Base):
    __tablename__ = "queries"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_queries_idempotency_key"),
        CheckConstraint("max_attempts > 0", name="ck_queries_max_attempts_positive"),
        CheckConstraint(
            f"mode IN ({enum_values(QueryMode)})",
            name="ck_queries_mode",
        ),
        CheckConstraint(
            f"status IN ({enum_values(QueryStatus)})",
            name="ck_queries_status",
        ),
        CheckConstraint(
            "("
            "mode = 'private' AND ("
            "status = 'preparing' OR ("
            "status <> 'preparing' AND ("
            "(dialog_id IS NOT NULL AND user_message_id IS NOT NULL "
            "AND context_before_seq IS NOT NULL) OR ("
            "status = 'failed' AND error_code = 'PREPARE_TIMEOUT' "
            "AND dialog_id IS NOT NULL AND user_message_id IS NULL "
            "AND context_before_seq IS NULL"
            ")"
            ")"
            ")"
            ")"
            ") OR ("
            "mode = 'inline' AND dialog_id IS NULL AND user_message_id IS NULL "
            "AND context_before_seq IS NULL"
            ")",
            name="ck_queries_mode_fields",
        ),
        Index("ix_queries_dialog_status", "dialog_id", "status"),
        Index("ix_queries_status_lease_until", "status", "lease_until"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    mode: Mapped[str] = mapped_column(String(16), nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    telegram_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        server_default=text("'preparing'"),
    )
    dialog_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("dialogs.id", name="fk_queries_dialog_id"),
    )
    user_message_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "messages.id",
            name="fk_queries_user_message_id",
            use_alter=True,
        ),
    )
    context_before_seq: Mapped[int | None] = mapped_column(Integer)
    idempotency_key: Mapped[str] = mapped_column(Text, nullable=False)
    request_hash: Mapped[str] = mapped_column(Text, nullable=False)
    corpus_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("corpus_versions.id", name="fk_queries_corpus_version_id"),
        nullable=False,
    )
    rag_config_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("rag_configs.id", name="fk_queries_rag_config_id"),
        nullable=False,
    )
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("3"))
    current_attempt_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "query_attempts.id",
            name="fk_queries_current_attempt_id",
            use_alter=True,
        ),
    )
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )
    prepare_expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now() + interval '2 minutes'"),
    )
    error_code: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_column()
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        UniqueConstraint("dialog_id", "seq_no", name="uq_messages_dialog_seq"),
        CheckConstraint(f"role IN ({enum_values(MessageRole)})", name="ck_messages_role"),
        Index(
            "uq_messages_query_role",
            "query_id",
            "role",
            unique=True,
            postgresql_where=text("query_id IS NOT NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    dialog_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("dialogs.id", name="fk_messages_dialog_id"),
        nullable=False,
    )
    seq_no: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    telegram_message_id: Mapped[int | None] = mapped_column(BigInteger)
    query_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("queries.id", name="fk_messages_query_id"),
    )
    created_at: Mapped[datetime] = created_at_column()


class QueryAttempt(Base):
    __tablename__ = "query_attempts"
    __table_args__ = (
        UniqueConstraint("query_id", "attempt_no", name="uq_query_attempts_query_attempt_no"),
        CheckConstraint("attempt_no > 0", name="ck_query_attempts_attempt_no_positive"),
        CheckConstraint(
            f"status IN ({enum_values(AttemptStatus)})",
            name="ck_query_attempts_status",
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    query_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("queries.id", name="fk_query_attempts_query_id"),
        nullable=False,
    )
    attempt_no: Mapped[int] = mapped_column(Integer, nullable=False)
    worker_id: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        server_default=text("'processing'"),
    )
    error_code: Mapped[str | None] = mapped_column(Text)
    timings_ms: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    generation_model_id: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_model_id: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_version: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[datetime] = created_at_column()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class OutboxEvent(Base):
    __tablename__ = "outbox_events"
    __table_args__ = (
        CheckConstraint(
            "event_type = 'rag.query.requested'",
            name="ck_outbox_events_event_type",
        ),
        CheckConstraint("publish_attempts >= 0", name="ck_outbox_events_publish_attempts"),
        Index(
            "ix_outbox_events_unpublished",
            "published_at",
            "next_publish_at",
            postgresql_where=text("published_at IS NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    query_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("queries.id", name="fk_outbox_events_query_id"),
        nullable=False,
    )
    event_type: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("'rag.query.requested'"),
    )
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))
    created_at: Mapped[datetime] = created_at_column()
    next_publish_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )
    publish_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("0"),
    )
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    claim_token: Mapped[str | None] = mapped_column(Text)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error_code: Mapped[str | None] = mapped_column(Text)


class Delivery(Base):
    __tablename__ = "deliveries"
    __table_args__ = (
        UniqueConstraint("query_id", name="uq_deliveries_query_id"),
        UniqueConstraint(
            "chat_id",
            "placeholder_message_id",
            name="uq_deliveries_chat_placeholder",
        ),
        CheckConstraint(
            f"channel IN ({enum_values(DeliveryChannel)})",
            name="ck_deliveries_channel",
        ),
        CheckConstraint(
            f"status IN ({enum_values(DeliveryStatus)})",
            name="ck_deliveries_status",
        ),
        CheckConstraint("max_attempts > 0", name="ck_deliveries_max_attempts_positive"),
        CheckConstraint(
            "("
            "channel = 'telegram_private' AND chat_id IS NOT NULL "
            "AND placeholder_message_id IS NOT NULL AND inline_message_id IS NULL"
            ") OR ("
            "channel = 'telegram_inline' AND inline_message_id IS NOT NULL "
            "AND chat_id IS NULL AND placeholder_message_id IS NULL"
            ")",
            name="ck_deliveries_address",
        ),
        Index(
            "uq_deliveries_inline_message_id",
            "inline_message_id",
            unique=True,
            postgresql_where=text("inline_message_id IS NOT NULL"),
        ),
        Index(
            "ix_deliveries_status_next_attempt_lease",
            "status",
            "next_attempt_at",
            "lease_until",
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    query_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("queries.id", name="fk_deliveries_query_id"),
        nullable=False,
    )
    channel: Mapped[str] = mapped_column(String(32), nullable=False)
    chat_id: Mapped[int | None] = mapped_column(BigInteger)
    placeholder_message_id: Mapped[int | None] = mapped_column(BigInteger)
    inline_message_id: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        server_default=text("'pending'"),
    )
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("5"))
    lease_token: Mapped[str | None] = mapped_column(Text)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )
    last_error_code: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_column()
    updated_at: Mapped[datetime] = created_at_column()
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Answer(Base):
    __tablename__ = "answers"
    __table_args__ = (
        UniqueConstraint("query_id", name="uq_answers_query_id"),
        CheckConstraint(f"outcome IN ({enum_values(Outcome)})", name="ck_answers_outcome"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    query_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("queries.id", name="fk_answers_query_id"),
        nullable=False,
    )
    outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    answer_text: Mapped[str] = mapped_column(Text, nullable=False)
    reason_code: Mapped[str | None] = mapped_column(Text)
    clarification_question: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_column()


class AnswerClaim(Base):
    __tablename__ = "answer_claims"
    __table_args__ = (
        UniqueConstraint("answer_id", "position", name="uq_answer_claims_answer_position"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    answer_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("answers.id", name="fk_answer_claims_answer_id"),
        nullable=False,
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)


class AnswerCitation(Base):
    __tablename__ = "answer_citations"
    __table_args__ = (
        UniqueConstraint("answer_id", "position", name="uq_answer_citations_answer_position"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    answer_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("answers.id", name="fk_answer_citations_answer_id"),
        nullable=False,
    )
    claim_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("answer_claims.id", name="fk_answer_citations_claim_id"),
        nullable=False,
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    clause_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("clauses.id", name="fk_answer_citations_clause_id"),
        nullable=False,
    )
    chunk_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("clause_chunks.id", name="fk_answer_citations_chunk_id"),
    )
    quote: Mapped[str] = mapped_column(Text, nullable=False)


class RetrievalRun(Base):
    __tablename__ = "retrieval_runs"
    __table_args__ = (
        UniqueConstraint("query_attempt_id", name="uq_retrieval_runs_query_attempt_id"),
        CheckConstraint(
            f"time_scope IN ({enum_values(TimeScope)})",
            name="ck_retrieval_runs_time_scope",
        ),
        CheckConstraint("search_token_count >= 0", name="ck_retrieval_runs_token_count"),
        CheckConstraint("chunk_top_k > 0", name="ck_retrieval_runs_chunk_top_k"),
        CheckConstraint("top_k > 0", name="ck_retrieval_runs_top_k"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    query_attempt_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("query_attempts.id", name="fk_retrieval_runs_query_attempt_id"),
        nullable=False,
    )
    search_text: Mapped[str] = mapped_column(Text, nullable=False)
    original_search_text: Mapped[str] = mapped_column(Text, nullable=False)
    rephrased: Mapped[bool] = mapped_column(Boolean, nullable=False)
    search_token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    evaluation_date: Mapped[date] = mapped_column(Date, nullable=False)
    time_scope: Mapped[str] = mapped_column(String(16), nullable=False)
    strategy: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    chunker_version: Mapped[str] = mapped_column(Text, nullable=False)
    applied_filters: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        server_default=text("'{}'::jsonb"),
    )
    embedding_model_id: Mapped[str] = mapped_column(Text, nullable=False)
    model_input_hash: Mapped[str] = mapped_column(Text, nullable=False)
    timings_ms: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = created_at_column()


class RetrievalCandidate(Base):
    __tablename__ = "retrieval_candidates"
    __table_args__ = (
        ForeignKeyConstraint(
            ["retrieval_run_id"],
            ["retrieval_runs.id"],
            name="fk_retrieval_candidates_run_id",
        ),
        ForeignKeyConstraint(
            ["chunk_id"],
            ["clause_chunks.id"],
            name="fk_retrieval_candidates_chunk_id",
        ),
        ForeignKeyConstraint(
            ["clause_id"],
            ["clauses.id"],
            name="fk_retrieval_candidates_clause_id",
        ),
    )

    retrieval_run_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    chunk_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    clause_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    distance: Mapped[float] = mapped_column(Float, nullable=False)
    clause_rank: Mapped[int] = mapped_column(Integer, nullable=False)
    included_in_prompt: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=text("false"),
    )
    cited_in_answer: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=text("false"),
    )
    reject_reason: Mapped[str | None] = mapped_column(Text)


class RagConfig(Base):
    __tablename__ = "rag_configs"
    __table_args__ = (
        CheckConstraint(
            "embedding_max_input_tokens > 0",
            name="ck_rag_configs_embedding_max_input_tokens",
        ),
        CheckConstraint("chunk_top_k > 0", name="ck_rag_configs_chunk_top_k"),
        CheckConstraint("top_k > 0", name="ck_rag_configs_top_k"),
        CheckConstraint("context_budget_tokens > 0", name="ck_rag_configs_context_budget"),
        CheckConstraint("max_answer_chars > 0", name="ck_rag_configs_max_answer_chars"),
        CheckConstraint("history_max_messages >= 0", name="ck_rag_configs_history"),
        CheckConstraint(
            "max_reference_expansions >= 0",
            name="ck_rag_configs_reference_expansions",
        ),
        CheckConstraint("max_answer_repairs >= 0", name="ck_rag_configs_answer_repairs"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    prompt_version: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("'v1'"),
    )
    generation_model_id: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("'GigaChat-2'"),
    )
    embedding_model_id: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("'Qwen/Qwen3-Embedding-0.6B-int8-onnx'"),
    )
    embedding_artifact_sha256: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_max_input_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("32768"),
    )
    retrieval_strategy: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_top_k: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("20"))
    top_k: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("5"))
    context_budget_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("6000"),
    )
    max_answer_chars: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("3000"),
    )
    history_max_messages: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("10"),
    )
    max_reference_expansions: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("2"),
    )
    max_answer_repairs: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("1"),
    )
    created_at: Mapped[datetime] = created_at_column()


class RagState(Base):
    __tablename__ = "rag_state"
    __table_args__ = (CheckConstraint("scope = 'production'", name="ck_rag_state_scope"),)

    scope: Mapped[str] = mapped_column(Text, primary_key=True, server_default=text("'production'"))
    active_rag_config_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("rag_configs.id", name="fk_rag_state_active_rag_config_id"),
        nullable=False,
    )
    updated_at: Mapped[datetime] = created_at_column()


class DocumentSource(Base):
    __tablename__ = "document_sources"
    __table_args__ = (
        UniqueConstraint("document_key", name="uq_document_sources_document_key"),
        CheckConstraint("source_kind = 'file'", name="ck_document_sources_source_kind"),
        CheckConstraint("parser_key = 'docx'", name="ck_document_sources_parser_key"),
        CheckConstraint(
            "effective_to IS NULL OR effective_from IS NULL OR effective_to > effective_from",
            name="ck_document_sources_effective_period",
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    document_key: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    source_kind: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'file'"))
    source_location: Mapped[str] = mapped_column(Text, nullable=False)
    official_url: Mapped[str | None] = mapped_column(Text)
    revision_label: Mapped[str | None] = mapped_column(Text)
    approved_at: Mapped[date | None] = mapped_column(Date)
    effective_from: Mapped[date | None] = mapped_column(Date)
    effective_to: Mapped[date | None] = mapped_column(Date)
    parser_key: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'docx'"))
    enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=text("true"),
    )
    last_checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error_code: Mapped[str | None] = mapped_column(Text)


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("document_key", name="uq_documents_document_key"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    source_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("document_sources.id", name="fk_documents_source_id"),
        nullable=False,
    )
    document_key: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    document_type: Mapped[str | None] = mapped_column(Text)
    issuer: Mapped[str | None] = mapped_column(Text)


class DocumentVersion(Base):
    __tablename__ = "document_versions"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "content_hash",
            "extraction_version",
            name="uq_document_versions_content_hash_extraction",
        ),
        CheckConstraint("extraction_version > 0", name="ck_document_versions_extraction"),
        CheckConstraint(
            "effective_to IS NULL OR effective_from IS NULL OR effective_to > effective_from",
            name="ck_document_versions_effective_period",
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.id", name="fk_document_versions_document_id"),
        nullable=False,
    )
    extraction_version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("1"),
    )
    revision_label: Mapped[str | None] = mapped_column(Text)
    approved_at: Mapped[date | None] = mapped_column(Date)
    effective_from: Mapped[date | None] = mapped_column(Date)
    effective_to: Mapped[date | None] = mapped_column(Date)
    fetched_at: Mapped[datetime] = created_at_column()
    official_url: Mapped[str | None] = mapped_column(Text)
    artifact_uri: Mapped[str | None] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    extraction_status: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("'extracted'"),
    )


class Clause(Base):
    __tablename__ = "clauses"
    __table_args__ = (
        UniqueConstraint("document_version_id", "clause_key", name="uq_clauses_version_clause_key"),
        Index("ix_clauses_version_clause_ref", "document_version_id", "clause_ref"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    document_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("document_versions.id", name="fk_clauses_document_version_id"),
        nullable=False,
    )
    clause_key: Mapped[str] = mapped_column(Text, nullable=False)
    clause_ref: Mapped[str | None] = mapped_column(Text)
    section_path: Mapped[str | None] = mapped_column(Text)
    page_from: Mapped[int | None] = mapped_column(Integer)
    page_to: Mapped[int | None] = mapped_column(Integer)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    text_exact: Mapped[str] = mapped_column(Text, nullable=False)
    text_for_search: Mapped[str] = mapped_column(Text, nullable=False)
    anchor_url: Mapped[str | None] = mapped_column(Text)


class ClauseChunk(Base):
    __tablename__ = "clause_chunks"
    __table_args__ = (
        UniqueConstraint(
            "clause_id",
            "chunker_version",
            "chunk_index",
            name="uq_clause_chunks_clause_version_index",
        ),
        CheckConstraint("char_start >= 0", name="ck_clause_chunks_char_start"),
        CheckConstraint("char_end > char_start", name="ck_clause_chunks_char_range"),
        CheckConstraint("token_count > 0", name="ck_clause_chunks_token_count"),
        CheckConstraint("embedding_text <> ''", name="ck_clause_chunks_embedding_text"),
        Index("ix_clause_chunks_chunker_version", "chunker_version"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    clause_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("clauses.id", name="fk_clause_chunks_clause_id"),
        nullable=False,
    )
    chunker_version: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding_text: Mapped[str] = mapped_column(Text, nullable=False)
    input_hash: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = created_at_column()


class ClauseEmbedding(Base):
    __tablename__ = "clause_embeddings"
    __table_args__ = (
        ForeignKeyConstraint(
            ["chunk_id"],
            ["clause_chunks.id"],
            name="fk_clause_embeddings_chunk_id",
        ),
    )

    chunk_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    embedding_model_id: Mapped[str] = mapped_column(
        Text,
        primary_key=True,
        server_default=text("'Qwen/Qwen3-Embedding-0.6B-int8-onnx'"),
    )
    embedding: Mapped[list[float]] = mapped_column(Vector(1024), nullable=False)
    input_hash: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = created_at_column()


class CorpusVersion(Base):
    __tablename__ = "corpus_versions"
    __table_args__ = (
        UniqueConstraint("version_label", name="uq_corpus_versions_version_label"),
        CheckConstraint(
            f"status IN ({enum_values(CorpusStatus)})",
            name="ck_corpus_versions_status",
        ),
        CheckConstraint("chunk_target_tokens > 0", name="ck_corpus_versions_target_tokens"),
        CheckConstraint("chunk_max_tokens > 0", name="ck_corpus_versions_max_tokens"),
        CheckConstraint("chunk_overlap_tokens >= 0", name="ck_corpus_versions_overlap_tokens"),
        CheckConstraint(
            "chunk_overlap_tokens < chunk_target_tokens",
            name="ck_corpus_versions_overlap_target",
        ),
        CheckConstraint(
            "chunk_target_tokens <= chunk_max_tokens",
            name="ck_corpus_versions_target_max",
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    version_label: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        server_default=text("'draft'"),
    )
    embedding_model_id: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("'Qwen/Qwen3-Embedding-0.6B-int8-onnx'"),
    )
    embedding_artifact_sha256: Mapped[str] = mapped_column(Text, nullable=False)
    chunker_version: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_target_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("320"),
    )
    chunk_max_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("448"),
    )
    chunk_overlap_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("48"),
    )
    base_corpus_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("corpus_versions.id", name="fk_corpus_versions_base"),
    )
    validation_report: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    dagster_run_id: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_column()
    validated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class CorpusDocument(Base):
    __tablename__ = "corpus_documents"
    __table_args__ = (
        ForeignKeyConstraint(
            ["corpus_version_id"],
            ["corpus_versions.id"],
            name="fk_corpus_documents_corpus_version_id",
        ),
        ForeignKeyConstraint(
            ["document_version_id"],
            ["document_versions.id"],
            name="fk_corpus_documents_document_version_id",
        ),
    )

    corpus_version_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    document_version_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False)


class CorpusState(Base):
    __tablename__ = "corpus_state"
    __table_args__ = (CheckConstraint("scope = 'production'", name="ck_corpus_state_scope"),)

    scope: Mapped[str] = mapped_column(Text, primary_key=True, server_default=text("'production'"))
    active_corpus_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("corpus_versions.id", name="fk_corpus_state_active_corpus_version_id"),
        nullable=False,
    )
    updated_at: Mapped[datetime] = created_at_column()
