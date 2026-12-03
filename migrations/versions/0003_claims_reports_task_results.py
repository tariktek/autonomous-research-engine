"""claims, reports, task results (EV-04, EV-05, FR-04, OR-02)

task_results keeps one research result per (run, task, round), replacing tasks.result_json
(existing values are copied as their round, default 0; the old column stays but is unused).
claims.ordinal is an identity giving insertion order; claim_evidence.position keeps link order.
reports are versioned per run (1, 2, ...).

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-03 16:56:26.715637
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0003'
down_revision: str | None = '0002'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table('task_results',
    sa.Column('run_id', sa.UUID(), nullable=False),
    sa.Column('task_key', sa.String(length=16), nullable=False),
    sa.Column('round', sa.Integer(), nullable=False),
    sa.Column('result_json', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['run_id'], ['runs.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('run_id', 'task_key', 'round')
    )
    op.execute(
        """
        INSERT INTO task_results (run_id, task_key, round, result_json)
        SELECT run_id, task_key,
               CASE WHEN jsonb_typeof(result_json -> 'round') = 'number'
                    THEN (result_json ->> 'round')::int ELSE 0 END,
               result_json
        FROM tasks
        WHERE result_json IS NOT NULL AND jsonb_typeof(result_json) = 'object'
        """
    )
    op.create_table('claims',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('run_id', sa.UUID(), nullable=False),
    sa.Column('ordinal', sa.BigInteger(), sa.Identity(always=True), nullable=False),
    sa.Column('task_key', sa.String(length=16), nullable=False),
    sa.Column('round', sa.Integer(), nullable=False),
    sa.Column('text', sa.Text(), nullable=False),
    sa.Column('conditions', sa.Text(), nullable=False),
    sa.Column('verdict', sa.String(length=16), nullable=False),
    sa.Column('explanation', sa.Text(), nullable=False),
    sa.Column('reason_code', sa.String(length=64), nullable=True),
    sa.Column('superseded', sa.Boolean(), server_default='false', nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['run_id'], ['runs.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_claims_run_id_ordinal', 'claims', ['run_id', 'ordinal'], unique=False)
    op.create_table('claim_evidence',
    sa.Column('claim_id', sa.UUID(), nullable=False),
    sa.Column('position', sa.Integer(), nullable=False),
    sa.Column('evidence_id', sa.UUID(), nullable=False),
    sa.Column('relation', sa.String(length=16), nullable=False),
    sa.Column('quote', sa.Text(), nullable=False),
    sa.Column('condition', sa.Text(), nullable=False),
    sa.ForeignKeyConstraint(['claim_id'], ['claims.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['evidence_id'], ['evidence.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('claim_id', 'position')
    )
    op.create_index('ix_claim_evidence_evidence_id', 'claim_evidence', ['evidence_id'], unique=False)
    op.create_table('reports',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('run_id', sa.UUID(), nullable=False),
    sa.Column('version', sa.Integer(), nullable=False),
    sa.Column('markdown', sa.Text(), nullable=False),
    sa.Column('doc_json', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['run_id'], ['runs.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('run_id', 'version')
    )


def downgrade() -> None:
    op.drop_table('reports')
    op.drop_index('ix_claim_evidence_evidence_id', table_name='claim_evidence')
    op.drop_table('claim_evidence')
    op.drop_index('ix_claims_run_id_ordinal', table_name='claims')
    op.drop_table('claims')
    # Pre-0003 code reads round-0 results from tasks.result_json.
    op.execute(
        """
        UPDATE tasks SET result_json = tr.result_json
        FROM task_results tr
        WHERE tr.run_id = tasks.run_id AND tr.task_key = tasks.task_key AND tr.round = 0
        """
    )
    op.drop_table('task_results')
