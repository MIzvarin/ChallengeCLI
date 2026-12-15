"""API validation and optional real PostgreSQL integration without model charges."""

import os
import unittest
from datetime import timedelta
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import text
from support import seed_accepted_goal

from fitagent.api import app
from fitagent.auth import decode_token
from fitagent.domain import next_check
from fitagent.postgres import PostgresStorage, database
from fitagent.server import build_service, remember, saved_window


def test_private_validation():
    client = TestClient(app)
    assert client.get("/api/state").status_code == 401
    result = client.post("/api/auth/login", json={"username": "ошибка", "password": "hush"})
    assert result.status_code == 422
    assert "Логин" in result.text and "пароль" in result.text and "hush" not in result.text
    assert result.headers["cache-control"] == "no-store"
    with patch("fitagent.api.authenticate", side_effect=RuntimeError("postgres secret")):
        result = client.post("/api/auth/login", json={"username": "test", "password": "hush1234"})
    assert result.status_code == 503 and "secret" not in result.text


def check_first_message_of_day(client, headers, service, sid):
    store = service.store
    store.save_profile(
        dict(
            height=180,
            weight=80,
            sex="мужской",
            age=40,
            birth_date="1986-01-02",
            goal="Поддерживать вес",
            target=None,
        ),
        service.clock(),
        next_check(service.clock()),
    )
    seed_accepted_goal(service)
    assert store.latest("profiles")["weight"] == 80
    assert len(service.memory.repository.load()["facts"]) >= 2
    yesterday = service.clock() - timedelta(days=1)
    with patch.object(service, "clock", return_value=yesterday):
        remember(service, sid)
    with (
        patch("fitagent.server.daily_task") as task,
        patch("fitagent.server.command", return_value="Ответ"),
    ):
        assert client.post("/api/chat", json={"text": "Привет"}, headers=headers).status_code == 200
        assert client.get("/api/state", headers=headers).status_code == 200
        task.assert_called_once_with(store.account_id, service.client.session_id)


def check_expired_session(client, credentials, service, sid, another_sid):
    store = service.store
    remember(service, another_sid)
    assert saved_window(store, another_sid)
    with database().begin() as conn:
        conn.execute(
            text("UPDATE sessions SET expires_at=now() WHERE id=:sid"),
            dict(sid=another_sid),
        )
    assert client.post("/api/auth/login", json=credentials).status_code == 200
    assert saved_window(store, another_sid) is None
    assert saved_window(store, sid)


def test_authentication_and_data_isolation():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        raise unittest.SkipTest(
            "Для интеграционного теста укажите TEST_DATABASE_URL после миграций."
        )
    with patch.dict(os.environ, DATABASE_URL=url, JWT_SECRET=uuid4().hex):
        database.cache_clear()
        client = TestClient(app)
        first = dict(username=uuid4().hex, password=uuid4().hex)
        second = dict(username=uuid4().hex, password=uuid4().hex)
        try:
            assert client.get("/api/health").status_code == 200
            tokens = client.post("/api/auth/register", json=first).json()
            assert client.post("/api/auth/register", json=first).status_code == 409
            assert (
                client.post("/api/auth/login", json={**first, "password": uuid4().hex}).status_code
                == 401
            )
            another = client.post("/api/auth/login", json=first).json()
            another_sid = decode_token(another["access_token"], "access")["sid"]
            identity = decode_token(tokens["access_token"], "access")
            sid = identity["sid"]
            other = client.post("/api/auth/register", json=second).json()
            headers = {"Authorization": "Bearer " + tokens["access_token"]}
            replay = {"refresh_token": tokens["refresh_token"]}
            rotated = client.post("/api/auth/refresh", json=replay)
            assert rotated.status_code == 200
            assert client.post("/api/auth/refresh", json=replay).status_code == 401
            assert client.post("/api/chat", json={"text": "  "}, headers=headers).status_code == 422
            state = client.post("/api/chat", json={"text": "1991-04-14"}, headers=headers)
            assert state.status_code == 200 and "рост" in state.json()["messages"][-1]["content"]
            assert not state.json()["profile_ready"]
            assert client.get("/api/state", headers=headers).json() == state.json()
            isolated = client.get(
                "/api/state", headers={"Authorization": "Bearer " + other["access_token"]}
            )
            assert "1991-04-14" not in isolated.text and "дату рождения" in isolated.text
            store = PostgresStorage(identity["uid"])
            service = build_service(store)
            check_first_message_of_day(client, headers, service, sid)
            check_expired_session(client, first, service, sid, another_sid)
            assert store.reserve_daily_plan(service.clock())[0]
            assert (
                client.post("/api/chat", json={"text": "/clear"}, headers=headers).status_code
                == 200
            )
            assert store.latest("profiles") is None
            assert saved_window(store, sid)
            assert (
                client.post(
                    "/api/auth/logout", json={"refresh_token": rotated.json()["refresh_token"]}
                ).status_code
                == 204
            )
            assert client.get("/api/state", headers=headers).status_code == 401
            assert saved_window(store, sid) is None
            remember(service, sid)
            assert saved_window(store, sid) is None
        finally:
            with database().begin() as conn:
                conn.execute(text("DELETE FROM accounts WHERE username=:username"), [first, second])
            database().dispose()
            database.cache_clear()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
