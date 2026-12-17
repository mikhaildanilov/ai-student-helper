"""Снимки корпуса без версионирования документов

Существующие таблицы документов и снимков очищаются без переноса данных;
corpus_state сбрасывается, чтобы API не использовал пустой активный снимок до новой сборки.

Revision ID: 0004_corpus_snapshots
Revises: 0003_local_qwen_embeddings
Create Date: 2026-12-18 00:00:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0004_corpus_snapshots"
down_revision: str | None = "0003_local_qwen_embeddings"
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
            corpus_documents,
            document_versions,
            documents,
            document_sources
        CASCADE
        """
    )
    op.execute("ALTER TABLE corpus_versions DROP CONSTRAINT IF EXISTS fk_corpus_versions_base")
    op.execute("ALTER TABLE corpus_versions DROP CONSTRAINT IF EXISTS ck_corpus_versions_status")
    op.execute(
        """
        UPDATE corpus_versions
        SET status = CASE status
            WHEN 'published' THEN 'archived'
            WHEN 'rejected' THEN 'failed'
            ELSE 'building'
        END
        """
    )
    op.execute("DELETE FROM corpus_state")
    op.execute(
        """
        ALTER TABLE corpus_versions
            DROP COLUMN IF EXISTS base_corpus_version_id,
            DROP COLUMN IF EXISTS validated_at,
            DROP COLUMN IF EXISTS published_at,
            ADD COLUMN fingerprint TEXT NOT NULL DEFAULT '',
            ADD COLUMN activated_at TIMESTAMPTZ
        """
    )
    op.execute("ALTER TABLE corpus_versions ALTER COLUMN status SET DEFAULT 'building'")
    op.execute(
        "ALTER TABLE corpus_versions ADD CONSTRAINT ck_corpus_versions_status "
        "CHECK (status IN ('building', 'active', 'archived', 'failed'))"
    )
    op.execute("ALTER TABLE queries DROP COLUMN IF EXISTS as_of_date")
    op.execute("ALTER TABLE retrieval_runs DROP CONSTRAINT IF EXISTS ck_retrieval_runs_time_scope")
    op.execute(
        """
        ALTER TABLE retrieval_runs
            DROP COLUMN IF EXISTS evaluation_date,
            DROP COLUMN IF EXISTS time_scope
        """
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
    op.execute("ALTER TABLE corpus_versions DROP CONSTRAINT IF EXISTS ck_corpus_versions_status")
    op.execute(
        """
        UPDATE corpus_versions
        SET status = CASE status
            WHEN 'active' THEN 'published'
            WHEN 'failed' THEN 'rejected'
            ELSE 'validated'
        END
        """
    )
    op.execute(
        """
        ALTER TABLE corpus_versions
            DROP COLUMN IF EXISTS fingerprint,
            DROP COLUMN IF EXISTS activated_at,
            ADD COLUMN base_corpus_version_id UUID,
            ADD COLUMN validated_at TIMESTAMPTZ,
            ADD COLUMN published_at TIMESTAMPTZ
        """
    )
    op.execute(
        "ALTER TABLE corpus_versions ADD CONSTRAINT fk_corpus_versions_base "
        "FOREIGN KEY (base_corpus_version_id) REFERENCES corpus_versions (id)"
    )
    op.execute("ALTER TABLE corpus_versions ALTER COLUMN status SET DEFAULT 'draft'")
    op.execute(
        "ALTER TABLE corpus_versions ADD CONSTRAINT ck_corpus_versions_status "
        "CHECK (status IN ('draft', 'validated', 'rejected', 'published'))"
    )
    op.execute("ALTER TABLE queries ADD COLUMN as_of_date DATE NOT NULL DEFAULT CURRENT_DATE")
    op.execute("ALTER TABLE queries ALTER COLUMN as_of_date DROP DEFAULT")
    op.execute(
        "ALTER TABLE retrieval_runs ADD COLUMN evaluation_date DATE NOT NULL DEFAULT CURRENT_DATE"
    )
    op.execute("ALTER TABLE retrieval_runs ALTER COLUMN evaluation_date DROP DEFAULT")
    op.execute(
        "ALTER TABLE retrieval_runs ADD COLUMN time_scope VARCHAR(16) NOT NULL DEFAULT 'current'"
    )
    op.execute("ALTER TABLE retrieval_runs ALTER COLUMN time_scope DROP DEFAULT")
    op.execute(
        "ALTER TABLE retrieval_runs ADD CONSTRAINT ck_retrieval_runs_time_scope "
        "CHECK (time_scope IN ('current', 'explicit_date'))"
    )

    op.execute(
        """
        CREATE TABLE document_sources (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            document_key TEXT NOT NULL,
            name TEXT NOT NULL,
            source_kind TEXT NOT NULL DEFAULT 'file',
            source_location TEXT NOT NULL,
            official_url TEXT,
            revision_label TEXT,
            approved_at DATE,
            effective_from DATE,
            effective_to DATE,
            parser_key TEXT NOT NULL DEFAULT 'docx',
            enabled BOOLEAN NOT NULL DEFAULT true,
            last_checked_at TIMESTAMPTZ,
            last_error_code TEXT,
            CONSTRAINT pk_document_sources PRIMARY KEY (id),
            CONSTRAINT uq_document_sources_document_key UNIQUE (document_key),
            CONSTRAINT ck_document_sources_source_kind CHECK (source_kind = 'file'),
            CONSTRAINT ck_document_sources_parser_key CHECK (parser_key = 'docx'),
            CONSTRAINT ck_document_sources_effective_period
                CHECK (effective_to IS NULL OR effective_from IS NULL
                       OR effective_to > effective_from)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE documents (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            source_id UUID NOT NULL,
            document_key TEXT NOT NULL,
            title TEXT NOT NULL,
            document_type TEXT,
            issuer TEXT,
            CONSTRAINT pk_documents PRIMARY KEY (id),
            CONSTRAINT fk_documents_source_id
                FOREIGN KEY (source_id) REFERENCES document_sources (id),
            CONSTRAINT uq_documents_document_key UNIQUE (document_key)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE document_versions (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            document_id UUID NOT NULL,
            extraction_version INTEGER NOT NULL DEFAULT 1,
            revision_label TEXT,
            approved_at DATE,
            effective_from DATE,
            effective_to DATE,
            fetched_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            official_url TEXT,
            artifact_uri TEXT,
            content_hash TEXT NOT NULL,
            extraction_status TEXT NOT NULL DEFAULT 'extracted',
            CONSTRAINT pk_document_versions PRIMARY KEY (id),
            CONSTRAINT fk_document_versions_document_id
                FOREIGN KEY (document_id) REFERENCES documents (id),
            CONSTRAINT uq_document_versions_content_hash_extraction
                UNIQUE (document_id, content_hash, extraction_version),
            CONSTRAINT ck_document_versions_extraction CHECK (extraction_version > 0),
            CONSTRAINT ck_document_versions_effective_period
                CHECK (effective_to IS NULL OR effective_from IS NULL
                       OR effective_to > effective_from)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE corpus_documents (
            corpus_version_id UUID NOT NULL,
            document_version_id UUID NOT NULL,
            is_current BOOLEAN NOT NULL,
            CONSTRAINT pk_corpus_documents PRIMARY KEY (corpus_version_id, document_version_id),
            CONSTRAINT fk_corpus_documents_corpus_version_id
                FOREIGN KEY (corpus_version_id) REFERENCES corpus_versions (id),
            CONSTRAINT fk_corpus_documents_document_version_id
                FOREIGN KEY (document_version_id) REFERENCES document_versions (id)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE clauses (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            document_version_id UUID NOT NULL,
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
            CONSTRAINT fk_clauses_document_version_id
                FOREIGN KEY (document_version_id) REFERENCES document_versions (id),
            CONSTRAINT uq_clauses_version_clause_key
                UNIQUE (document_version_id, clause_key)
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_clauses_version_clause_ref ON clauses (document_version_id, clause_ref)"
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
