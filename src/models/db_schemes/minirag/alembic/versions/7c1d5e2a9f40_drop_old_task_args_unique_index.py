"""drop the old unique index on (task_name, task_args_hash)

It blocked running the same request twice. The index added in 243ca8b683b0,
which also includes celery_task_id, is the one that should stay.

Revision ID: 7c1d5e2a9f40
Revises: 243ca8b683b0
Create Date: 2026-12-30 12:00:00

"""
from typing import Sequence, Union

from alembic import op


revision: str = '7c1d5e2a9f40'
down_revision: Union[str, None] = '243ca8b683b0'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_index('ixz_task_name_args_hash', table_name='celery_task_executions')


def downgrade() -> None:
    op.create_index('ixz_task_name_args_hash', 'celery_task_executions',
                    ['task_name', 'task_args_hash'], unique=True)
