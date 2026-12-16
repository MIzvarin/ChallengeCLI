"""Anonymous operational events and a dedicated Grafana reader."""

from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade():
    op.execute("CREATE ROLE fitagent_monitor LOGIN NOSUPERUSER NOBYPASSRLS CONNECTION LIMIT 5")
    op.execute("ALTER ROLE fitagent_monitor SET statement_timeout = '10s'")
    op.execute("CREATE SCHEMA monitoring")
    op.execute("""CREATE TABLE monitoring.events (
        occurred_at timestamptz NOT NULL,
        kind text NOT NULL CHECK (kind IN ('agent','llm','tool')),
        name text NOT NULL,
        duration_ms double precision NOT NULL,
        error text,
        retry boolean NOT NULL,
        model text,
        input_tokens bigint,
        cached_tokens bigint,
        output_tokens bigint,
        cost_usd numeric,
        cost_source text CHECK (cost_source IN ('provider','estimate')),
        flash_usd numeric
    )""")
    op.execute("CREATE INDEX events_time ON monitoring.events (occurred_at)")
    op.execute("GRANT USAGE ON SCHEMA monitoring TO fitagent_monitor")
    op.execute("GRANT SELECT ON monitoring.events TO fitagent_monitor")


def downgrade():
    op.execute("DROP TABLE monitoring.events")
    op.execute("DROP SCHEMA monitoring")
    op.execute("DROP ROLE fitagent_monitor")
