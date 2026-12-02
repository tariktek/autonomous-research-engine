"""sources and evidence (EV-01, EV-02)

sources.url_keys holds every normalized URL of a source (requested/final/canonical) for
per-run dedup via a GIN index; evidence.ordinal is an identity used for keyset pagination.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-02 23:48:59.922229
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0002'
down_revision: str | None = '0001'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table('sources',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('run_id', sa.UUID(), nullable=False),
    sa.Column('url', sa.Text(), nullable=False),
    sa.Column('normalized_url', sa.Text(), nullable=False),
    sa.Column('final_url', sa.Text(), nullable=True),
    sa.Column('canonical_url', sa.Text(), nullable=True),
    sa.Column('url_keys', postgresql.ARRAY(sa.Text()), nullable=False),
    sa.Column('title', sa.Text(), nullable=True),
    sa.Column('provider', sa.String(length=64), nullable=False),
    sa.Column('query', sa.Text(), nullable=False),
    sa.Column('status', sa.String(length=32), nullable=False),
    sa.Column('kind', sa.String(length=32), nullable=False),
    sa.Column('trust_reason', sa.Text(), nullable=False),
    sa.Column('published_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('date_reason', sa.Text(), nullable=False),
    sa.Column('retrieved_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('content_type', sa.String(length=200), nullable=True),
    sa.Column('content_hash', sa.String(length=64), nullable=True),
    sa.Column('extraction_method', sa.String(length=16), nullable=True),
    sa.Column('error_code', sa.String(length=100), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['run_id'], ['runs.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('run_id', 'normalized_url')
    )
    op.create_index('ix_sources_run_id_content_hash', 'sources', ['run_id', 'content_hash'], unique=False)
    op.create_index('ix_sources_url_keys', 'sources', ['url_keys'], unique=False, postgresql_using='gin')
    op.create_table('evidence',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('run_id', sa.UUID(), nullable=False),
    sa.Column('source_id', sa.UUID(), nullable=False),
    sa.Column('ordinal', sa.BigInteger(), sa.Identity(always=True), nullable=False),
    sa.Column('task_key', sa.String(length=16), nullable=False),
    sa.Column('passage', sa.Text(), nullable=False),
    sa.Column('locator', sa.String(length=300), nullable=False),
    sa.Column('passage_hash', sa.String(length=64), nullable=False),
    sa.Column('content_hash', sa.String(length=64), nullable=True),
    sa.Column('extraction_method', sa.String(length=16), nullable=False),
    sa.Column('retrieved_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('published_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('trust_reason', sa.Text(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['run_id'], ['runs.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['source_id'], ['sources.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('source_id', 'passage_hash')
    )
    op.create_index('ix_evidence_run_id_ordinal', 'evidence', ['run_id', 'ordinal'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_evidence_run_id_ordinal', table_name='evidence')
    op.drop_table('evidence')
    op.drop_index('ix_sources_url_keys', table_name='sources', postgresql_using='gin')
    op.drop_index('ix_sources_run_id_content_hash', table_name='sources')
    op.drop_table('sources')
