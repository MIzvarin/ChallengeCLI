"""Apply the versioned schema using the same secret DSN as the API."""

import os

from sqlalchemy import create_engine

from alembic import context

with create_engine(os.environ["DATABASE_URL"], hide_parameters=True).connect() as connection:
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()
