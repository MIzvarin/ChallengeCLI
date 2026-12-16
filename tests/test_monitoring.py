"""Check the real writer, retention and access boundaries in an isolated test database."""

import os
import unittest
from queue import Queue
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from fastapi import HTTPException, Response
from fastapi.testclient import TestClient
from sqlalchemy import text

from fitagent.api import app, current_session
from fitagent.monitoring import chat_scope, record
from fitagent.postgres import database


def test_chat_scope():
    def handle(identity, tasks, message=None):
        record("llm", "answer", perf_counter())
        if message == "ошибка":
            raise HTTPException(503)
        tasks.add_task(record, "tool", "daily_plan", perf_counter())
        return Response(status_code=200)

    events = Queue()
    with (
        patch.dict(app.dependency_overrides, {current_session: lambda: (1, "test")}),
        patch("fitagent.api.process", side_effect=handle),
        patch("fitagent.monitoring._active.is_set", return_value=True),
        patch("fitagent.monitoring._events", events),
    ):
        client = TestClient(app)
        assert client.post("/api/chat", json={"text": "ошибка"}).status_code == 503
        failed = [events.get_nowait() for _ in range(2)]
        assert failed[0]["request_id"].version == 4
        assert failed[0]["request_id"] == failed[1]["request_id"]
        assert failed[1]["error"] == "http_503"
        assert client.post("/api/chat", json={"text": "план"}).status_code == 200
        success = [events.get_nowait() for _ in range(3)]
        assert [row["kind"] for row in success] == ["llm", "agent", "tool"]
        assert success[0]["request_id"].version == 4
        assert {row["request_id"] for row in success} == {success[0]["request_id"]}
        assert failed[0]["request_id"] != success[0]["request_id"]
        assert client.get("/api/state").status_code == 200
        assert events.get_nowait()["request_id"] is None
        assert events.get_nowait()["request_id"] is None
        assert events.empty()


def test_monitoring():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        raise unittest.SkipTest("Для проверки мониторинга укажите TEST_DATABASE_URL.")
    marker = uuid4().hex
    with patch.dict(os.environ, DATABASE_URL=url):
        database.cache_clear()
        try:
            with database().begin() as conn:
                conn.execute(
                    text("""INSERT INTO monitoring.events
                    (occurred_at,kind,name,duration_ms,retry)
                    VALUES (now()-interval '241 hours','tool',:name,1,false)"""),
                    {"name": marker},
                )
            with TestClient(app), chat_scope():
                record(
                    "llm",
                    marker,
                    perf_counter(),
                    retry=True,
                    model="deepseek-flash",
                    data={
                        "usage": {"input_tokens": 10, "output_tokens": 5, "cost": 0},
                        "content": "private",
                    },
                )
                record("tool", marker, perf_counter(), error="timeout")
            with database().begin() as conn:
                conn.execute(text("SET LOCAL ROLE fitagent_monitor"))
                assert conn.scalar(
                    text("""SELECT NOT has_table_privilege('accounts','SELECT')
                    AND NOT has_table_privilege('monitoring.events','INSERT')
                    AND NOT has_table_privilege('monitoring.events','DELETE')""")
                )
                rows = (
                    conn.execute(
                        text("""SELECT * FROM monitoring.events
                    WHERE name=:name ORDER BY kind"""),
                        {"name": marker},
                    )
                    .mappings()
                    .all()
                )
                assert len(rows) == 2 and "private" not in str(rows)
                assert rows[0]["request_id"].version == 4
                assert rows[0]["request_id"] == rows[1]["request_id"]
                assert rows[0]["retry"] and rows[0]["cost_usd"] == 0 and rows[0]["flash_usd"] > 0
                assert rows[1]["error"] == "timeout"
        finally:
            with database().begin() as conn:
                conn.execute(
                    text("DELETE FROM monitoring.events WHERE name=:name"), {"name": marker}
                )
            database().dispose()
            database.cache_clear()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        [unittest.FunctionTestCase(test_chat_scope), unittest.FunctionTestCase(test_monitoring)]
    )
