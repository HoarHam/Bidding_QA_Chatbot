"""messages.skills: 记录助手回答使用的运行时 Skills

用于历史回放、Langfuse 观测和 Ragas 评测；旧消息为 NULL。

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-10 10:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSONType = sa.JSON().with_variant(JSONB(), "postgresql")


def upgrade() -> None:
    op.add_column("messages", sa.Column("skills", JSONType, nullable=True))


def downgrade() -> None:
    op.drop_column("messages", "skills")
