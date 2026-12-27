"""phase 2a.1 temporal bi-state kg and provenance columns

Revision ID: 7c2f9a1b4e21
Revises: 4e6e769d79e7
Create Date: 2026-12-27 16:52:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "7c2f9a1b4e21"
down_revision: Union[str, Sequence[str], None] = "4e6e769d79e7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add Phase 2A temporal and provenance columns safely (SQLite batch mode)."""
    with op.batch_alter_table("meetings", schema=None) as batch_op:
        batch_op.add_column(sa.Column("meeting_seq", sa.Integer(), nullable=True))
        batch_op.create_index(batch_op.f("ix_meetings_meeting_seq"), ["meeting_seq"], unique=False)

    with op.batch_alter_table("knowledge_relationships", schema=None) as batch_op:
        batch_op.add_column(sa.Column("valid_from", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("valid_to", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(
            sa.Column(
                "status",
                sa.String(length=30),
                server_default="ACTIVE",
                nullable=False,
            )
        )
        batch_op.add_column(sa.Column("superseded_by_rel_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("confidence", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("span_start", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("span_end", sa.Integer(), nullable=True))
        batch_op.create_index(
            batch_op.f("ix_knowledge_relationships_status"),
            ["status"],
            unique=False,
        )
        batch_op.create_foreign_key(
            "fk_knowledge_relationships_superseded_by",
            "knowledge_relationships",
            ["superseded_by_rel_id"],
            ["id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    """Remove Phase 2A temporal and provenance columns."""
    with op.batch_alter_table("knowledge_relationships", schema=None) as batch_op:
        batch_op.drop_constraint("fk_knowledge_relationships_superseded_by", type_="foreignkey")
        batch_op.drop_index(batch_op.f("ix_knowledge_relationships_status"))
        batch_op.drop_column("span_end")
        batch_op.drop_column("span_start")
        batch_op.drop_column("confidence")
        batch_op.drop_column("superseded_by_rel_id")
        batch_op.drop_column("status")
        batch_op.drop_column("valid_to")
        batch_op.drop_column("valid_from")

    with op.batch_alter_table("meetings", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_meetings_meeting_seq"))
        batch_op.drop_column("meeting_seq")
