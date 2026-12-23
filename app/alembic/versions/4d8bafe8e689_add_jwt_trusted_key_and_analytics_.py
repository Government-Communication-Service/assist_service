"""add_jwt_trusted_key_and_analytics_paging_indexes

Revision ID: 4d8bafe8e689
Revises: 375cdac072eb
Create Date: 2026-11-18 16:46:58.376405

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "4d8bafe8e689"
down_revision: Union[str, None] = "375cdac072eb"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

PAGING_INDEXES = {
    "ix_message_created_at_id": ("message", "created_at"),
    "ix_tool_call_created_at_id": ("tool_call", "created_at"),
    "ix_llm_internal_response_created_at_id": ("llm_internal_response", "created_at"),
    "ix_document_user_mapping_created_at_id": ("document_user_mapping", "created_at"),
    "ix_chat_created_at_id": ("chat", "created_at"),
    "ix_user_updated_at_id": ("user", "updated_at"),
    "ix_chat_classification_mapping_updated_at_id": ("chat_classification_mapping", "updated_at"),
}

# indisvalid is false when a CONCURRENTLY build failed part way through. Such an index is ignored by the
# planner but still occupies the name, so it must be dropped and rebuilt rather than skipped.
INDEX_STATE = sa.text(
    "SELECT i.indisvalid FROM pg_class c "
    "JOIN pg_index i ON i.indexrelid = c.oid "
    "WHERE c.relname = :name AND c.relkind = 'i' AND pg_table_is_visible(c.oid)"
)


def upgrade() -> None:
    # The paging indexes go on large, busy tables, so they're built without blocking writes.
    with op.get_context().autocommit_block():
        bind = op.get_bind()
        for name, (table, timestamp_column) in PAGING_INDEXES.items():
            is_valid = bind.execute(INDEX_STATE, {"name": name}).scalar()
            if is_valid is False:
                op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
                is_valid = None
            if is_valid is None:
                op.execute(f'CREATE INDEX CONCURRENTLY {name} ON "{table}" ({timestamp_column}, id)')

    # Last, so it commits together with the revision: autocommit_block() commits whatever came before it, and a
    # failed index build would then leave a table that makes every retry fail.
    op.create_table(
        "jwt_trusted_key",
        sa.Column("kid", sa.Text(), nullable=False),
        sa.Column("issuer", sa.Text(), nullable=False),
        sa.Column("algorithm", sa.Text(), nullable=False),
        sa.Column("public_key", sa.Text(), nullable=False),
        sa.Column("allowed_scopes", postgresql.ARRAY(sa.Text()), server_default="{}", nullable=False),
        sa.Column("max_token_lifetime_seconds", sa.Integer(), server_default="300", nullable=False),
        sa.Column("not_before", sa.DateTime(), nullable=True),
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("uuid", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=True),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=True),
        sa.Column("deleted_at", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("kid"),
    )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        for name in PAGING_INDEXES:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
    op.drop_table("jwt_trusted_key")
