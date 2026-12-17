"""Persist rolling account quotas and atomic daily spending reservations."""

from alembic import op

revision = "0004"
down_revision = "0003"


def upgrade():
    op.execute("""CREATE TABLE chat_requests (
        account_id bigint NOT NULL REFERENCES accounts ON DELETE CASCADE,
        accepted_at timestamptz NOT NULL DEFAULT statement_timestamp()
    )""")
    op.execute("CREATE INDEX chat_requests_by_account ON chat_requests (account_id, accepted_at)")
    # Quotas are server-owned, like sessions. Neither tenants nor Grafana can read them.
    op.execute("""CREATE TABLE daily_spending (
        day date PRIMARY KEY,
        usd numeric NOT NULL CHECK (usd >= 0)
    )""")
    op.execute("""INSERT INTO daily_spending(day, usd)
        SELECT (now() AT TIME ZONE 'Europe/Moscow')::date, coalesce(sum(flash_usd), 0)
        FROM monitoring.events
        WHERE kind = 'llm'
          AND occurred_at >= date_trunc('day', now(), 'Europe/Moscow')""")
    op.execute("GRANT SELECT ON daily_spending TO fitagent_monitor")
    op.execute("ALTER TABLE monitoring.events DROP CONSTRAINT events_kind_check")
    op.execute("""ALTER TABLE monitoring.events ADD CONSTRAINT events_kind_check
        CHECK (kind IN ('agent','llm','tool','queue','quota','cache','fallback'))""")


def downgrade():
    op.execute("DELETE FROM monitoring.events WHERE kind NOT IN ('agent','llm','tool')")
    op.execute("ALTER TABLE monitoring.events DROP CONSTRAINT events_kind_check")
    op.execute("""ALTER TABLE monitoring.events ADD CONSTRAINT events_kind_check
        CHECK (kind IN ('agent','llm','tool'))""")
    op.execute("DROP TABLE daily_spending")
    op.execute("DROP TABLE chat_requests")
