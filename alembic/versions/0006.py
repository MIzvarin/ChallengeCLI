"""Keep account-scoped chat receipts independent of chat history."""

from alembic import op

revision = "0006"
down_revision = "0005"


def upgrade():
    op.execute("""CREATE TABLE chat_receipts (
        account_id bigint NOT NULL REFERENCES accounts ON DELETE CASCADE,
        local_id uuid NOT NULL,
        fingerprint bytea NOT NULL,
        accepted_at timestamptz NOT NULL DEFAULT statement_timestamp(),
        completed boolean NOT NULL DEFAULT false,
        PRIMARY KEY (account_id, local_id)
    )""")
    op.execute("CREATE INDEX chat_receipts_expiry ON chat_receipts (accepted_at)")


def downgrade():
    op.execute("DROP TABLE chat_receipts")
