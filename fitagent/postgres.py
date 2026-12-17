"""Transactional PostgreSQL persistence for the existing domain repositories."""

import os
from contextlib import contextmanager
from functools import lru_cache
from threading import local

from sqlalchemy import create_engine

from fitagent.deadline import remaining
from fitagent.storage import Storage


@lru_cache(maxsize=1)
def database():
    return create_engine(
        os.environ["DATABASE_URL"],
        hide_parameters=True,
        pool_size=5,
        max_overflow=5,
        pool_timeout=10,
        pool_pre_ping=True,
    )


class Record(tuple):
    """Support both positional reads and dict(row), excluding the private tenant key."""

    def __new__(cls, columns, values):
        result = super().__new__(cls, values)
        result.columns = columns
        return result

    def keys(self):
        return self.columns

    def __getitem__(self, key):
        return super().__getitem__(self.columns.index(key) if isinstance(key, str) else key)


def records(cursor):
    columns = tuple(item.name for item in cursor.description or ())
    indexes = tuple(i for i, name in enumerate(columns) if name != "owner_id")
    public = tuple(columns[i] for i in indexes)
    return lambda values: Record(public, (values[i] for i in indexes))


# Only repository SQL templates enter this adapter. User values stay bound parameters.
UPSERTS = {
    "settings": "(owner_id,key) DO UPDATE SET value=excluded.value",
    "chat_state": "(owner_id,key) DO UPDATE SET value=excluded.value",
    "summaries": "(owner_id,cache_key) DO UPDATE SET content=excluded.content,created_at=excluded.created_at",
    "daily_plans": "(owner_id,day) DO UPDATE SET attempt=excluded.attempt,expires_at=excluded.expires_at,input_key=excluded.input_key,message_id=NULL",
}


def statement(query):
    if "FROM sqlite_sequence" in query:
        if "name='sticky_facts'" in query:
            return "SELECT COALESCE(MAX(last_id),0)+1 FROM fact_counter"
        if "name='topics'" in query:
            return "SELECT COALESCE(MAX(id),0)+1 FROM topics"
        raise ValueError("Неизвестный счётчик.")
    if query.startswith("SELECT strftime("):
        return """SELECT to_char(timezone('UTC', now()), 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')"""
    if query.startswith("INSERT OR REPLACE INTO "):
        query = query.replace("INSERT OR REPLACE INTO ", "INSERT INTO ", 1)
        table = query.split()[2].partition("(")[0]
        query += " ON CONFLICT " + UPSERTS[table]
    elif query.startswith("INSERT OR IGNORE INTO "):
        query = (
            query.replace("INSERT OR IGNORE INTO ", "INSERT INTO ", 1) + " ON CONFLICT DO NOTHING"
        )
    query = query.replace("ON CONFLICT(id)", "ON CONFLICT(owner_id,id)")
    query = query.replace("ON CONFLICT(key)", "ON CONFLICT(owner_id,key)")
    query = query.replace(
        "CAST(value AS INTEGER)+1", "CAST(CAST(settings.value AS BIGINT)+1 AS TEXT)"
    )
    query = query.replace(" IS NOT ?", " IS DISTINCT FROM ?").replace(
        " IS ?", " IS NOT DISTINCT FROM ?"
    )
    query = query.replace("instr(content, ?)", "strpos(content, ?)")
    return query.replace("%", "%%").replace("?", "%s")


class RepositoryConnection:
    """Expose the subset of DB-API used by the shared domain repositories."""

    def __init__(self, connection, store):
        self.connection = connection
        self.store = store
        self.lastrowid = None

    def execute(self, query, parameters=()):
        if query in ("BEGIN", "BEGIN IMMEDIATE"):
            # PostgresStorage already began this transaction before switching roles.
            return None
        cursor = self.connection.cursor(row_factory=records)
        sql = statement(query)
        returning = sql.startswith(
            (
                "INSERT INTO messages(",
                "INSERT INTO profiles(",
                "INSERT INTO pending_actions(",
                "INSERT INTO sticky_facts(category,",
            )
        )
        cursor.execute(sql + (" RETURNING id" if returning else ""), tuple(parameters))
        # Only known non-domain writes are safe to ignore for a retry. Mark
        # before commit: a lost connection can leave its outcome uncertain.
        if not cursor.statusmessage.startswith("SELECT") and not query.startswith(
            (
                "INSERT INTO events(",
                "INSERT OR REPLACE INTO summaries ",
                "DELETE FROM summaries WHERE cache_key LIKE ",
                "INSERT OR IGNORE INTO settings VALUES ('session', ?)",
            )
        ):
            self.store.has_domain_writes = True
        if returning:
            self.lastrowid = cursor.fetchone()[0]
            cursor.close()
            return self
        return cursor

    def executemany(self, query, rows):
        with self.connection.cursor() as cursor:
            self.store.has_domain_writes = True
            cursor.executemany(statement(query), rows)


class PostgresStorage(Storage):
    """One user, one transaction per domain operation, RLS enforced even for table owners."""

    def __init__(self, account_id):
        self.account_id = account_id
        self.has_domain_writes = False
        self._active = local()

    @contextmanager
    def connect(self, *, session=None):
        remaining()
        existing = getattr(self._active, "raw", None)
        if existing is not None:
            if session is not None:
                raise RuntimeError("Проверка сессии требует отдельной транзакции.")
            with existing.transaction():
                yield RepositoryConnection(existing, self)
            return
        with database().begin() as connection:
            raw = connection.connection.driver_connection
            left = remaining()
            if left is not None:
                raw.execute(
                    "SELECT set_config('statement_timeout', %s, true)",
                    (str(max(1, int(left * 1000))),),
                )
            # Serialize window writes with logout without blocking it during model calls.
            if (
                session is not None
                and not raw.execute(
                    "SELECT 1 FROM sessions WHERE id=%s AND account_id=%s AND expires_at>now() FOR KEY SHARE",
                    (session, self.account_id),
                ).fetchone()
            ):
                yield None
                return
            raw.execute("SET LOCAL ROLE fitagent_tenant")
            raw.execute("SELECT set_config('fitagent.owner_id', %s, true)", (str(self.account_id),))
            raw.execute("SELECT pg_advisory_xact_lock(%s::bigint)", (self.account_id,))
            self._active.raw = raw
            try:
                yield RepositoryConnection(raw, self)
                remaining()
            finally:
                del self._active.raw
