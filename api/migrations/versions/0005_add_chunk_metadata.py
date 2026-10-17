"""Add JSONB metadata column to document_chunks for page numbers and section headers."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0005_add_chunk_metadata"
down_revision = "0004_add_checkpoint_tables"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("document_chunks", sa.Column("metadata", JSONB, nullable=True))


def downgrade() -> None:
    op.drop_column("document_chunks", "metadata")
