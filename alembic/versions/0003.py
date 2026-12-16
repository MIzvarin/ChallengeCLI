"""Correlate anonymous chat events without backfilling unrelated historical rows."""

from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade():
    op.execute("ALTER TABLE monitoring.events ADD COLUMN request_id uuid")
    op.execute("""CREATE INDEX events_request ON monitoring.events (request_id)
                  WHERE request_id IS NOT NULL""")


def downgrade():
    op.execute("ALTER TABLE monitoring.events DROP COLUMN request_id")
