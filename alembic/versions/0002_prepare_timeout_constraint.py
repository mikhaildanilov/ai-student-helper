"""Уточнение ограничения queries для PREPARE_TIMEOUT

Revision ID: 0002_prepare_timeout_constraint
Revises: 0001_initial
Create Date: 2026-12-16 00:00:01
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002_prepare_timeout_constraint"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_CHECK = (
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
    ")"
)

NEW_CHECK = (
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
    ")"
)


def upgrade() -> None:
    op.drop_constraint("ck_queries_mode_fields", "queries", type_="check")
    op.create_check_constraint("ck_queries_mode_fields", "queries", NEW_CHECK)


def downgrade() -> None:
    op.drop_constraint("ck_queries_mode_fields", "queries", type_="check")
    op.create_check_constraint("ck_queries_mode_fields", "queries", OLD_CHECK)
