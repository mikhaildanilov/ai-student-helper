"""Локальная ONNX-модель Qwen и GigaChat-2

Revision ID: 0003_local_qwen_embeddings
Revises: 0002_prepare_timeout_constraint
Create Date: 2026-12-17 00:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_local_qwen_embeddings"
down_revision: str | None = "0002_prepare_timeout_constraint"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SEED_CONFIG_ID = "8d8e0f0d-1d7c-4a0f-9d1a-4a0e3d1c2b11"
QWEN_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B-int8-onnx"
QWEN_ARTIFACT_SHA256 = "6d0ea863f78b4a84afa3c7fcba1ec341572b5e28121aef77b7092b1dfdf679c7"


def upgrade() -> None:
    op.add_column(
        "rag_configs",
        sa.Column(
            "embedding_artifact_sha256",
            sa.Text(),
            nullable=False,
            server_default=sa.text("''"),
        ),
    )
    op.add_column(
        "corpus_versions",
        sa.Column(
            "embedding_artifact_sha256",
            sa.Text(),
            nullable=False,
            server_default=sa.text("''"),
        ),
    )
    op.execute(
        f"""
        UPDATE rag_configs
        SET generation_model_id = 'GigaChat-2',
            embedding_model_id = '{QWEN_MODEL_ID}',
            embedding_artifact_sha256 = '{QWEN_ARTIFACT_SHA256}',
            embedding_max_input_tokens = 32768
        WHERE id = '{SEED_CONFIG_ID}'
        """
    )
    op.alter_column(
        "rag_configs",
        "generation_model_id",
        server_default=sa.text("'GigaChat-2'"),
    )
    op.alter_column(
        "rag_configs",
        "embedding_model_id",
        server_default=sa.text(f"'{QWEN_MODEL_ID}'"),
    )
    op.alter_column(
        "rag_configs",
        "embedding_max_input_tokens",
        server_default=sa.text("32768"),
    )
    op.alter_column(
        "corpus_versions",
        "embedding_model_id",
        server_default=sa.text(f"'{QWEN_MODEL_ID}'"),
    )
    op.alter_column(
        "clause_embeddings",
        "embedding_model_id",
        server_default=sa.text(f"'{QWEN_MODEL_ID}'"),
    )
    op.alter_column("rag_configs", "embedding_artifact_sha256", server_default=None)
    op.alter_column("corpus_versions", "embedding_artifact_sha256", server_default=None)


def downgrade() -> None:
    op.execute(
        f"""
        UPDATE rag_configs
        SET generation_model_id = 'GigaChat-2-Lite',
            embedding_model_id = 'Embeddings',
            embedding_max_input_tokens = 512
        WHERE id = '{SEED_CONFIG_ID}'
        """
    )
    op.alter_column(
        "rag_configs",
        "generation_model_id",
        server_default=sa.text("'GigaChat-2-Lite'"),
    )
    op.alter_column(
        "rag_configs",
        "embedding_model_id",
        server_default=sa.text("'Embeddings'"),
    )
    op.alter_column(
        "rag_configs",
        "embedding_max_input_tokens",
        server_default=sa.text("512"),
    )
    op.alter_column("corpus_versions", "embedding_model_id", server_default=None)
    op.alter_column("clause_embeddings", "embedding_model_id", server_default=None)
    op.drop_column("corpus_versions", "embedding_artifact_sha256")
    op.drop_column("rag_configs", "embedding_artifact_sha256")
