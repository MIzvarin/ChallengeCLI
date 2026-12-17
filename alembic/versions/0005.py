"""Measure cache savings, queue depth and subscription utilisation."""

from alembic import op

revision = "0005"
down_revision = "0004"


def upgrade():
    op.execute(
        "ALTER TABLE monitoring.events ADD COLUMN saved_usd numeric, ADD COLUMN value numeric"
    )


def downgrade():
    op.execute("ALTER TABLE monitoring.events DROP COLUMN saved_usd, DROP COLUMN value")
