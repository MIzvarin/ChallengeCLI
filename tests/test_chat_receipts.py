"""Client-generated chat IDs and transaction boundaries for lost responses."""

import os
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

from fastapi import Response
from fastapi.testclient import TestClient
from sqlalchemy import text

from fitagent import api, chat_receipts
from fitagent.auth import decode_token
from fitagent.deadline import DeadlineExceeded
from fitagent.limits import BudgetExceeded
from fitagent.postgres import PostgresStorage, RepositoryConnection, database
from fitagent.provider_failure import ProviderFailure


def test_invalid_local_id():
    with patch.dict(api.app.dependency_overrides, {api.current_session: lambda: (1, "test")}):
        client = TestClient(api.app)
        for value in ("", "private-input", "00000000-0000-1000-8000-000000000000", 42):
            result = client.post("/api/chat", json={"text": "Вопрос", "localId": value})
            assert result.status_code == 422
            detail = result.json()["detail"]
            assert "localId" in detail and "UUID версии 4" in detail
            assert "private-input" not in detail


def test_replay_does_not_spend_quota_or_repeat_work():
    key = uuid4()
    with (
        patch.dict(os.environ, JWT_SECRET=uuid4().hex),
        patch.dict(api.app.dependency_overrides, {api.current_session: lambda: (1, "test")}),
        patch.object(api, "database") as database_mock,
        patch.object(api, "poll", return_value=Response(status_code=200)) as poll,
        patch.object(api, "handle") as handle,
        patch.object(api, "accept_request") as quota,
    ):
        client = TestClient(api.app)
        with database_mock().begin() as conn:
            row = conn.execute.return_value.first.return_value
            row.fingerprint = chat_receipts.fingerprint(1, key, "/help")
            row.completed = True

        def send(message):
            return client.post("/api/chat", json={"text": message, "localId": str(key)})

        assert send(" /help ").status_code == 200
        poll.assert_called_once()
        conflict = send("/clear")
        assert conflict.status_code == 409 and conflict.headers["X-Chat-Final"] == "1"
        row.completed = False
        unfinished = send("/help")
        assert unfinished.status_code == 409 and "проверьте" in unfinished.json()["detail"]
        quota.assert_not_called()
        handle.assert_not_called()


def test_release_only_confirmed_failures_without_effects():
    engine = MagicMock()
    store = PostgresStorage(7)
    key = uuid4()
    db = RepositoryConnection(MagicMock(), store)
    cursor = db.connection.cursor.return_value
    cursor.statusmessage = "SELECT 1"
    db.execute("SELECT id FROM profiles")
    cursor.statusmessage = "INSERT 0 1"
    db.execute("INSERT INTO events(created_at,kind,details) VALUES (?,?,?)")
    db.execute("INSERT OR REPLACE INTO summaries VALUES (?,?,?)")
    db.execute("INSERT OR IGNORE INTO settings VALUES ('session', ?)")
    assert not store.has_domain_writes

    def check(error, expect_release):
        engine.reset_mock()
        with (
            unittest.TestCase().assertRaises(type(error)),
            chat_receipts.protect(engine, store, key),
        ):
            raise error
        if expect_release:
            engine.begin.assert_called_once()
            delete = engine.begin.return_value.__enter__.return_value.execute
            assert delete.call_args.args[1] == dict(uid=7, local_id=key)
        else:
            engine.begin.assert_not_called()

    check(ProviderFailure(503), True)
    check(BudgetExceeded(), True)
    check(DeadlineExceeded(), False)
    check(ProviderFailure(504), True)
    check(ValueError("Проверьте данные."), True)
    check(RuntimeError(), False)
    db.execute("INSERT OR REPLACE INTO settings VALUES ('wake_time',?)", ("08:00",))
    assert store.has_domain_writes
    check(ProviderFailure(503), False)
    check(BudgetExceeded(), False)
    check(ProviderFailure(504), False)
    check(ValueError("Проверьте данные."), False)


def test_postgres_chat_receipts():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        raise unittest.SkipTest("Задайте TEST_DATABASE_URL для теста повторной отправки.")
    with patch.dict(os.environ, DATABASE_URL=url, JWT_SECRET=uuid4().hex):
        database.cache_clear()
        client = TestClient(api.app)
        accounts = [dict(username=uuid4().hex, password=uuid4().hex) for _ in range(2)]
        try:
            sessions = [
                client.post("/api/auth/register", json=account).json()["access_token"]
                for account in accounts
            ]
            uid = decode_token(sessions[0], "access")["uid"]
            local_id = str(uuid4())

            def send(message="/help", key=local_id, token=sessions[0]):
                return client.post(
                    "/api/chat",
                    json={"text": message, "localId": key},
                    headers={"Authorization": "Bearer " + token},
                )

            # Another API process has already started a turn for this account.
            with database().begin() as other:
                other.execute(text("SELECT pg_advisory_xact_lock(:key)"), dict(key=-uid))
                busy = send()
                assert busy.status_code == 409 and "X-Chat-Final" not in busy.headers

            with patch.object(api, "handle", wraps=api.handle) as handle:
                assert send().status_code == 200
                conflict = send("/clear")
                assert conflict.status_code == 409 and conflict.headers["X-Chat-Final"] == "1"
                assert "другого текста" in conflict.json()["detail"]
                later = send("/profile", key=str(uuid4()))
                assert later.status_code == 200
                assert send().json() == later.json()
                assert handle.call_count == 2

                # A second account can independently submit the same local ID.
                assert send(token=sessions[1]).status_code == 200
                assert handle.call_count == 3
                with database().begin() as conn:
                    assert (
                        conn.scalar(
                            text("SELECT count(*) FROM chat_requests WHERE account_id=:uid"),
                            dict(uid=uid),
                        )
                        == 2
                    )
                    conn.execute(
                        text("""UPDATE chat_receipts SET accepted_at=now()-interval '25 hours'
                                WHERE account_id=:uid AND local_id=:key"""),
                        dict(uid=uid, key=local_id),
                    )
                assert send().status_code == 200
                assert handle.call_count == 4

            def unavailable(store, sid, tasks, message):
                service = api.build_service(store)
                store.event("api_request", {}, service.clock())
                raise ProviderFailure(503)

            def partial(store, sid, tasks, message):
                store.set_wake_time("08:00")
                raise ProviderFailure(503)

            fresh = str(uuid4())
            with patch.object(api, "handle", side_effect=unavailable):
                assert send(key=fresh).status_code == 503
            assert send(key=fresh).status_code == 200
            fresh = str(uuid4())
            with patch.object(api, "handle", side_effect=partial) as failed:
                assert send(key=fresh).status_code == 503
                assert send(key=fresh).status_code == 409
                failed.assert_called_once()

            # An unknown timeout outcome must never be treated as a safe retry.
            fresh = str(uuid4())
            with patch.object(api, "handle", side_effect=DeadlineExceeded) as failed:
                assert send(key=fresh).status_code == 504
                retry = send(key=fresh)
                assert retry.status_code == 409 and retry.headers["X-Chat-Final"] == "1"
                assert "проверьте" in retry.json()["detail"]
                failed.assert_called_once()
        finally:
            with database().begin() as conn:
                conn.execute(text("DELETE FROM accounts WHERE username=:username"), accounts)
            database().dispose()
            database.cache_clear()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
