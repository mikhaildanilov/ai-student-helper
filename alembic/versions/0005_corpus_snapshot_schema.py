"""Схема снимков корпуса без версионирования документов

Переименовывает таблицу снимков, убирает поля страниц, anchor_url и
text_for_search, а также диагностику перефразирования поискового запроса.

Revision ID: 0005_corpus_snapshot_schema
Revises: 0004_corpus_snapshots
Create Date: 2026-12-18 00:00:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0005_corpus_snapshot_schema"
down_revision: str | None = "0004_corpus_snapshots"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        DROP TABLE IF EXISTS
            retrieval_candidates,
            answer_citations,
            clause_embeddings,
            clause_chunks,
            clauses,
            corpus_documents
        CASCADE
        """
    )
    op.execute("ALTER TABLE corpus_versions RENAME TO corpus_snapshots")
    op.execute("ALTER TABLE corpus_snapshots RENAME COLUMN version_label TO snapshot_label")
    op.execute(
        "ALTER TABLE corpus_snapshots RENAME CONSTRAINT "
        "pk_corpus_versions TO pk_corpus_snapshots"
    )
    op.execute(
        "ALTER TABLE corpus_snapshots RENAME CONSTRAINT "
        "uq_corpus_versions_version_label TO uq_corpus_snapshots_snapshot_label"
    )
    op.execute(
        "ALTER TABLE corpus_snapshots RENAME CONSTRAINT "
        "ck_corpus_versions_status TO ck_corpus_snapshots_status"
    )
    op.execute(
        "ALTER TABLE corpus_snapshots RENAME CONSTRAINT "
        "ck_corpus_versions_target_tokens TO ck_corpus_snapshots_target_tokens"
    )
    op.execute(
        "ALTER TABLE corpus_snapshots RENAME CONSTRAINT "
        "ck_corpus_versions_max_tokens TO ck_corpus_snapshots_max_tokens"
    )
    op.execute(
        "ALTER TABLE corpus_snapshots RENAME CONSTRAINT "
        "ck_corpus_versions_overlap_tokens TO ck_corpus_snapshots_overlap_tokens"
    )
    op.execute(
        "ALTER TABLE corpus_snapshots RENAME CONSTRAINT "
        "ck_corpus_versions_overlap_target TO ck_corpus_snapshots_overlap_target"
    )
    op.execute(
        "ALTER TABLE corpus_snapshots RENAME CONSTRAINT "
        "ck_corpus_versions_target_max TO ck_corpus_snapshots_target_max"
    )
    op.execute("ALTER TABLE queries RENAME COLUMN corpus_version_id TO corpus_snapshot_id")
    op.execute(
        "ALTER TABLE queries RENAME CONSTRAINT "
        "fk_queries_corpus_version_id TO fk_queries_corpus_snapshot_id"
    )
    op.execute(
        "ALTER TABLE corpus_state RENAME COLUMN "
        "active_corpus_version_id TO active_corpus_snapshot_id"
    )
    op.execute(
        "ALTER TABLE corpus_state RENAME CONSTRAINT "
        "fk_corpus_state_active_corpus_version_id TO "
        "fk_corpus_state_active_corpus_snapshot_id"
    )
    op.execute("ALTER TABLE retrieval_runs DROP CONSTRAINT IF EXISTS ck_retrieval_runs_token_count")
    op.execute(
        """
        ALTER TABLE retrieval_runs
            DROP COLUMN IF EXISTS original_search_text,
            DROP COLUMN IF EXISTS rephrased,
            DROP COLUMN IF EXISTS search_token_count
        """
    )

    op.execute(
        """
        CREATE TABLE corpus_documents (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            corpus_snapshot_id UUID NOT NULL,
            document_key TEXT NOT NULL,
            title TEXT NOT NULL,
            document_type TEXT,
            issuer TEXT,
            source_location TEXT NOT NULL,
            official_url TEXT,
            content_hash TEXT NOT NULL,
            artifact_uri TEXT,
            extraction_status TEXT NOT NULL DEFAULT 'extracted',
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_corpus_documents PRIMARY KEY (id),
            CONSTRAINT fk_corpus_documents_corpus_snapshot_id
                FOREIGN KEY (corpus_snapshot_id) REFERENCES corpus_snapshots (id),
            CONSTRAINT uq_corpus_documents_corpus_snapshot_document_key
                UNIQUE (corpus_snapshot_id, document_key)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE clauses (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            corpus_document_id UUID NOT NULL,
            clause_key TEXT NOT NULL,
            clause_ref TEXT,
            section_path TEXT,
            ordinal INTEGER NOT NULL,
            text_exact TEXT NOT NULL,
            CONSTRAINT pk_clauses PRIMARY KEY (id),
            CONSTRAINT fk_clauses_corpus_document_id
                FOREIGN KEY (corpus_document_id) REFERENCES corpus_documents (id),
            CONSTRAINT uq_clauses_document_clause_key
                UNIQUE (corpus_document_id, clause_key)
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_clauses_document_clause_ref ON clauses (corpus_document_id, clause_ref)"
    )
    op.execute(
        """
        CREATE TABLE clause_chunks (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            clause_id UUID NOT NULL,
            chunker_version TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            token_count INTEGER NOT NULL,
            embedding_text TEXT NOT NULL,
            input_hash TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_clause_chunks PRIMARY KEY (id),
            CONSTRAINT fk_clause_chunks_clause_id
                FOREIGN KEY (clause_id) REFERENCES clauses (id),
            CONSTRAINT uq_clause_chunks_clause_version_index
                UNIQUE (clause_id, chunker_version, chunk_index),
            CONSTRAINT ck_clause_chunks_char_start CHECK (char_start >= 0),
            CONSTRAINT ck_clause_chunks_char_range CHECK (char_end > char_start),
            CONSTRAINT ck_clause_chunks_token_count CHECK (token_count > 0),
            CONSTRAINT ck_clause_chunks_embedding_text CHECK (embedding_text <> '')
        )
        """
    )
    op.execute("CREATE INDEX ix_clause_chunks_chunker_version ON clause_chunks (chunker_version)")
    op.execute(
        """
        CREATE TABLE clause_embeddings (
            chunk_id UUID NOT NULL,
            embedding_model_id TEXT NOT NULL
                DEFAULT 'Qwen/Qwen3-Embedding-0.6B-int8-onnx',
            embedding vector(1024) NOT NULL,
            input_hash TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_clause_embeddings PRIMARY KEY (chunk_id, embedding_model_id),
            CONSTRAINT fk_clause_embeddings_chunk_id
                FOREIGN KEY (chunk_id) REFERENCES clause_chunks (id)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE answer_citations (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            answer_id UUID NOT NULL,
            claim_id UUID NOT NULL,
            position INTEGER NOT NULL,
            clause_id UUID NOT NULL,
            chunk_id UUID,
            quote TEXT NOT NULL,
            CONSTRAINT pk_answer_citations PRIMARY KEY (id),
            CONSTRAINT fk_answer_citations_answer_id
                FOREIGN KEY (answer_id) REFERENCES answers (id),
            CONSTRAINT fk_answer_citations_claim_id
                FOREIGN KEY (claim_id) REFERENCES answer_claims (id),
            CONSTRAINT fk_answer_citations_clause_id
                FOREIGN KEY (clause_id) REFERENCES clauses (id),
            CONSTRAINT fk_answer_citations_chunk_id
                FOREIGN KEY (chunk_id) REFERENCES clause_chunks (id),
            CONSTRAINT uq_answer_citations_answer_position
                UNIQUE (answer_id, position)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE retrieval_candidates (
            retrieval_run_id UUID NOT NULL,
            chunk_id UUID NOT NULL,
            clause_id UUID NOT NULL,
            rank INTEGER NOT NULL,
            distance DOUBLE PRECISION NOT NULL,
            clause_rank INTEGER NOT NULL,
            included_in_prompt BOOLEAN NOT NULL DEFAULT false,
            cited_in_answer BOOLEAN NOT NULL DEFAULT false,
            reject_reason TEXT,
            CONSTRAINT pk_retrieval_candidates PRIMARY KEY (retrieval_run_id, chunk_id),
            CONSTRAINT fk_retrieval_candidates_run_id
                FOREIGN KEY (retrieval_run_id) REFERENCES retrieval_runs (id),
            CONSTRAINT fk_retrieval_candidates_chunk_id
                FOREIGN KEY (chunk_id) REFERENCES clause_chunks (id),
            CONSTRAINT fk_retrieval_candidates_clause_id
                FOREIGN KEY (clause_id) REFERENCES clauses (id)
        )
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP TABLE IF EXISTS
            retrieval_candidates,
            answer_citations,
            clause_embeddings,
            clause_chunks,
            clauses,
            corpus_documents
        CASCADE
        """
    )
    op.execute(
        "ALTER TABLE retrieval_runs ADD COLUMN original_search_text TEXT NOT NULL DEFAULT ''"
    )
    op.execute("ALTER TABLE retrieval_runs ALTER COLUMN original_search_text DROP DEFAULT")
    op.execute("ALTER TABLE retrieval_runs ADD COLUMN rephrased BOOLEAN NOT NULL DEFAULT false")
    op.execute("ALTER TABLE retrieval_runs ALTER COLUMN rephrased DROP DEFAULT")
    op.execute(
        "ALTER TABLE retrieval_runs ADD COLUMN search_token_count INTEGER NOT NULL DEFAULT 0"
    )
    op.execute("ALTER TABLE retrieval_runs ALTER COLUMN search_token_count DROP DEFAULT")
    op.execute(
        "ALTER TABLE retrieval_runs ADD CONSTRAINT ck_retrieval_runs_token_count "
        "CHECK (search_token_count >= 0)"
    )
    op.execute("ALTER TABLE corpus_snapshots RENAME TO corpus_versions")
    op.execute("ALTER TABLE corpus_versions RENAME COLUMN snapshot_label TO version_label")
    op.execute(
        "ALTER TABLE corpus_versions RENAME CONSTRAINT "
        "pk_corpus_snapshots TO pk_corpus_versions"
    )
    op.execute(
        "ALTER TABLE corpus_versions RENAME CONSTRAINT "
        "uq_corpus_snapshots_snapshot_label TO uq_corpus_versions_version_label"
    )
    op.execute(
        "ALTER TABLE corpus_versions RENAME CONSTRAINT "
        "ck_corpus_snapshots_status TO ck_corpus_versions_status"
    )
    op.execute(
        "ALTER TABLE corpus_versions RENAME CONSTRAINT "
        "ck_corpus_snapshots_target_tokens TO ck_corpus_versions_target_tokens"
    )
    op.execute(
        "ALTER TABLE corpus_versions RENAME CONSTRAINT "
        "ck_corpus_snapshots_max_tokens TO ck_corpus_versions_max_tokens"
    )
    op.execute(
        "ALTER TABLE corpus_versions RENAME CONSTRAINT "
        "ck_corpus_snapshots_overlap_tokens TO ck_corpus_versions_overlap_tokens"
    )
    op.execute(
        "ALTER TABLE corpus_versions RENAME CONSTRAINT "
        "ck_corpus_snapshots_overlap_target TO ck_corpus_versions_overlap_target"
    )
    op.execute(
        "ALTER TABLE corpus_versions RENAME CONSTRAINT "
        "ck_corpus_snapshots_target_max TO ck_corpus_versions_target_max"
    )
    op.execute("ALTER TABLE queries RENAME COLUMN corpus_snapshot_id TO corpus_version_id")
    op.execute(
        "ALTER TABLE queries RENAME CONSTRAINT "
        "fk_queries_corpus_snapshot_id TO fk_queries_corpus_version_id"
    )
    op.execute(
        "ALTER TABLE corpus_state RENAME COLUMN "
        "active_corpus_snapshot_id TO active_corpus_version_id"
    )
    op.execute(
        "ALTER TABLE corpus_state RENAME CONSTRAINT "
        "fk_corpus_state_active_corpus_snapshot_id TO "
        "fk_corpus_state_active_corpus_version_id"
    )

    op.execute(
        """
        CREATE TABLE corpus_documents (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            corpus_version_id UUID NOT NULL,
            document_key TEXT NOT NULL,
            title TEXT NOT NULL,
            document_type TEXT,
            issuer TEXT,
            source_location TEXT NOT NULL,
            official_url TEXT,
            content_hash TEXT NOT NULL,
            artifact_uri TEXT,
            extraction_status TEXT NOT NULL DEFAULT 'extracted',
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_corpus_documents PRIMARY KEY (id),
            CONSTRAINT fk_corpus_documents_corpus_version_id
                FOREIGN KEY (corpus_version_id) REFERENCES corpus_versions (id),
            CONSTRAINT uq_corpus_documents_corpus_version_document_key
                UNIQUE (corpus_version_id, document_key)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE clauses (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            corpus_document_id UUID NOT NULL,
            clause_key TEXT NOT NULL,
            clause_ref TEXT,
            section_path TEXT,
            page_from INTEGER,
            page_to INTEGER,
            ordinal INTEGER NOT NULL,
            text_exact TEXT NOT NULL,
            text_for_search TEXT NOT NULL,
            anchor_url TEXT,
            CONSTRAINT pk_clauses PRIMARY KEY (id),
            CONSTRAINT fk_clauses_corpus_document_id
                FOREIGN KEY (corpus_document_id) REFERENCES corpus_documents (id),
            CONSTRAINT uq_clauses_document_clause_key
                UNIQUE (corpus_document_id, clause_key)
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_clauses_document_clause_ref ON clauses (corpus_document_id, clause_ref)"
    )
    op.execute(
        """
        CREATE TABLE clause_chunks (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            clause_id UUID NOT NULL,
            chunker_version TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            token_count INTEGER NOT NULL,
            embedding_text TEXT NOT NULL,
            input_hash TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_clause_chunks PRIMARY KEY (id),
            CONSTRAINT fk_clause_chunks_clause_id
                FOREIGN KEY (clause_id) REFERENCES clauses (id),
            CONSTRAINT uq_clause_chunks_clause_version_index
                UNIQUE (clause_id, chunker_version, chunk_index),
            CONSTRAINT ck_clause_chunks_char_start CHECK (char_start >= 0),
            CONSTRAINT ck_clause_chunks_char_range CHECK (char_end > char_start),
            CONSTRAINT ck_clause_chunks_token_count CHECK (token_count > 0),
            CONSTRAINT ck_clause_chunks_embedding_text CHECK (embedding_text <> '')
        )
        """
    )
    op.execute("CREATE INDEX ix_clause_chunks_chunker_version ON clause_chunks (chunker_version)")
    op.execute(
        """
        CREATE TABLE clause_embeddings (
            chunk_id UUID NOT NULL,
            embedding_model_id TEXT NOT NULL
                DEFAULT 'Qwen/Qwen3-Embedding-0.6B-int8-onnx',
            embedding vector(1024) NOT NULL,
            input_hash TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_clause_embeddings PRIMARY KEY (chunk_id, embedding_model_id),
            CONSTRAINT fk_clause_embeddings_chunk_id
                FOREIGN KEY (chunk_id) REFERENCES clause_chunks (id)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE answer_citations (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            answer_id UUID NOT NULL,
            claim_id UUID NOT NULL,
            position INTEGER NOT NULL,
            clause_id UUID NOT NULL,
            chunk_id UUID,
            quote TEXT NOT NULL,
            CONSTRAINT pk_answer_citations PRIMARY KEY (id),
            CONSTRAINT fk_answer_citations_answer_id
                FOREIGN KEY (answer_id) REFERENCES answers (id),
            CONSTRAINT fk_answer_citations_claim_id
                FOREIGN KEY (claim_id) REFERENCES answer_claims (id),
            CONSTRAINT fk_answer_citations_clause_id
                FOREIGN KEY (clause_id) REFERENCES clauses (id),
            CONSTRAINT fk_answer_citations_chunk_id
                FOREIGN KEY (chunk_id) REFERENCES clause_chunks (id),
            CONSTRAINT uq_answer_citations_answer_position
                UNIQUE (answer_id, position)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE retrieval_candidates (
            retrieval_run_id UUID NOT NULL,
            chunk_id UUID NOT NULL,
            clause_id UUID NOT NULL,
            rank INTEGER NOT NULL,
            distance DOUBLE PRECISION NOT NULL,
            clause_rank INTEGER NOT NULL,
            included_in_prompt BOOLEAN NOT NULL DEFAULT false,
            cited_in_answer BOOLEAN NOT NULL DEFAULT false,
            reject_reason TEXT,
            CONSTRAINT pk_retrieval_candidates PRIMARY KEY (retrieval_run_id, chunk_id),
            CONSTRAINT fk_retrieval_candidates_run_id
                FOREIGN KEY (retrieval_run_id) REFERENCES retrieval_runs (id),
            CONSTRAINT fk_retrieval_candidates_chunk_id
                FOREIGN KEY (chunk_id) REFERENCES clause_chunks (id),
            CONSTRAINT fk_retrieval_candidates_clause_id
                FOREIGN KEY (clause_id) REFERENCES clauses (id)
        )
        """
    )
