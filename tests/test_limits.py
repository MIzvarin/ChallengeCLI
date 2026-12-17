"""API admission, worker recovery and spending isolation without external inference."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import Decimal
from threading import Event
from unittest.mock import patch
from uuid import uuid4

from fastapi import Response
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, text

from fitagent import api, limits
from fitagent.limits import BudgetExceeded, TurnQueue, accept_request, reserve


def test_queue_fifo_and_recovery():
    queue = TurnQueue(workers=1, capacity=2, timeout=5)
    pending = Event()
    order = []

    def observe(kind, name, started, **kwargs):
        if name == "depth":
            pending.set()

    def work(uid):
        with queue.slot(uid) as status:
            assert status == "wait"
            order.append(uid)

    with (
        patch("fitagent.monitoring.record", side_effect=observe),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        with queue.slot(1) as status:
            assert status == "wait"
            pending.clear()
            first = pool.submit(work, 2)
            assert pending.wait(2)
            pending.clear()
            second = pool.submit(work, 3)
            assert pending.wait(2)
            with queue.slot(2) as duplicate, queue.slot(4) as excess:
                assert duplicate == "busy"
                assert excess == "full"
        first.result(timeout=3)
        second.result(timeout=3)
        assert order == [2, 3]
    with unittest.TestCase().assertRaises(ValueError), queue.slot(1):
        raise ValueError()
    work(1)


@contextmanager
def client_for(uid):
    with (
        patch.dict(api.app.dependency_overrides, {api.current_session: lambda: (uid, "test")}),
        patch.object(api, "database"),
        patch.object(api, "accept_request", return_value=0) as quota,
        patch.object(api, "handle", return_value=Response(status_code=200)) as handle,
    ):
        yield TestClient(api.app), quota, handle


def test_queue_errors_and_logout():
    queue = TurnQueue(workers=1, capacity=1, timeout=0)
    with (
        patch.object(api, "TURNS", queue),
        client_for(1) as (client, quota, handle),
    ):
        with queue.slot(1):
            assert client.post("/api/chat", json={"text": "Вопрос"}).status_code == 409
        with queue.slot(2):
            failed = client.post("/api/chat", json={"text": "Вопрос"})
            assert failed.status_code == 503
            assert failed.headers["retry-after"] == "60"
            assert "минуту" in failed.json()["detail"]
        with api.database().begin() as connection:
            connection.execute.return_value.scalar.return_value = None
        assert client.post("/api/chat", json={"text": "Вопрос"}).status_code == 401
        quota.assert_not_called()
        handle.assert_not_called()


def test_limits_are_visible_even_after_domain_fallback():
    def swallowed(*args):
        try:
            with reserve(Decimal("6")):
                raise AssertionError("Дорогой запрос не должен быть отправлен")
        except BudgetExceeded:
            return Response(status_code=200)

    with client_for(1) as (client, quota, handle):
        quota.return_value = 61
        failed = client.post("/api/chat", json={"text": "Вопрос"})
        assert failed.status_code == 429
        assert failed.headers["retry-after"] == "61"
        assert "через 2 мин" in failed.json()["detail"]
        handle.assert_not_called()

        quota.return_value = 0
        handle.side_effect = swallowed
        failed = client.post("/api/chat", json={"text": "Вопрос"})
        assert failed.status_code == 429
        assert 0 < int(failed.headers["retry-after"]) <= 86400
        assert "00:00 МСК" in failed.json()["detail"]
        handle.side_effect = None
        assert client.post("/api/chat", json={"text": "/profile"}).status_code == 200


@contextmanager
def isolated_database():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        raise unittest.SkipTest("Задайте TEST_DATABASE_URL для теста лимитов PostgreSQL.")
    schema = "limits_" + uuid4().hex
    admin = create_engine(url)
    db = create_engine(url, connect_args={"prepare_threshold": None})

    @event.listens_for(db, "begin")
    def select_schema(conn):
        conn.exec_driver_sql(f"SET LOCAL search_path TO {schema}")

    try:
        with admin.begin() as conn:
            conn.execute(text(f"CREATE SCHEMA {schema}"))
            for table in ("accounts", "chat_requests", "daily_spending"):
                conn.execute(
                    text(f"CREATE TABLE {schema}.{table} (LIKE public.{table} INCLUDING ALL)")
                )
        with patch.object(limits, "database", return_value=db):
            yield db
    finally:
        db.dispose()
        with admin.begin() as conn:
            conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
        admin.dispose()


def test_postgres_quota_and_rolling_window():
    with isolated_database() as db:
        with db.begin() as conn:
            conn.execute(
                text("INSERT INTO accounts(username,password_hash) VALUES ('a','x'),('b','y')")
            )
        for _ in range(30):
            assert accept_request(db, 1) == 0
        assert 0 < accept_request(db, 1) <= 3600
        assert accept_request(db, 2) == 0
        with db.begin() as conn:
            conn.execute(text("UPDATE chat_requests SET accepted_at=now()-interval '61 minutes'"))
        assert accept_request(db, 1) == 0


def test_postgres_last_quota_slot_is_atomic():
    with isolated_database() as db:
        with db.begin() as conn:
            uid = conn.scalar(
                text("INSERT INTO accounts(username,password_hash) VALUES ('a','x') RETURNING id")
            )
            conn.execute(
                text(
                    "INSERT INTO chat_requests(account_id) SELECT :uid FROM generate_series(1,29)"
                ),
                dict(uid=uid),
            )
        with ThreadPoolExecutor(max_workers=5) as pool:
            waits = list(pool.map(lambda _: accept_request(db, uid), range(5)))
        assert waits.count(0) == 1
        assert all(0 <= wait <= 3600 for wait in waits)


def test_postgres_reservation_race_and_settlement():
    def charge(_):
        try:
            with reserve(Decimal("1")):
                return True
        except BudgetExceeded:
            return False

    with isolated_database() as db:
        with ThreadPoolExecutor(max_workers=5) as pool:
            assert sum(pool.map(charge, range(10))) == 5
        with db.begin() as conn:
            conn.execute(text("UPDATE daily_spending SET day=day-1"))
        with reserve("4") as settle:
            with unittest.TestCase().assertRaises(BudgetExceeded), reserve("2"):
                raise AssertionError
            settle("0.3")
        with reserve("4.7"):
            pass
        with db.begin() as conn:
            assert conn.execute(text("SELECT usd FROM daily_spending")).scalars().all() == [5, 5]


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
