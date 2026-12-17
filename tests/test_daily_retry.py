"""Reopen the chat to recover a missing daily plan without retrying on every poll."""

import tempfile
import unittest
from contextlib import nullcontext
from datetime import datetime
from unittest.mock import patch

from fastapi.testclient import TestClient
from test_fitagent import profile

from fitagent import api, daily_plan, server
from fitagent.deadline import remaining, time_budget
from fitagent.domain import next_check
from fitagent.storage import Storage


def test_reopen_after_overload_retries_once_but_polling_does_not():
    now = datetime.now().astimezone()
    window = dict(day=now.date().isoformat(), offer=None, draft=None, ready=False, last_reply=None)
    with (
        tempfile.TemporaryDirectory() as directory,
        patch.dict(api.app.dependency_overrides, {api.current_session: lambda: (1, "login")}),
        patch.object(api, "PostgresStorage", return_value=Storage(directory)) as storage,
        patch.object(server, "PostgresStorage", storage),
        patch.object(server, "saved_window", return_value=window),
        patch.object(server, "tool_call", return_value={"isError": False}) as generate,
    ):
        store = storage.return_value
        store.account_id = 1
        client = TestClient(api.app)
        opened = {"X-Chat-Open": "1"}
        assert client.get("/api/state", headers=opened).status_code == 200
        generate.assert_not_called()
        store.save_profile(profile(), now, next_check(now))
        with patch.object(server.TURNS, "slot", return_value=nullcontext("full")):
            assert client.get("/api/state", headers=opened).status_code == 200
        for _ in range(2):
            state = client.get("/api/state").json()
            assert "Откройте чат ещё раз" in state["messages"][-1]["content"]
        generate.assert_not_called()
        assert client.get("/api/state", headers=opened).status_code == 200
        generate.assert_called_once()
        attempt, _ = store.reserve_daily_plan(now)
        assert client.get("/api/state", headers=opened).status_code == 200
        assert store.finish_daily_plan(now.date().isoformat(), attempt, "План", now)
        assert client.get("/api/state", headers=opened).status_code == 200
        generate.assert_called_once()


def test_daily_queue_failure_is_private_and_never_crosses_clear():
    with tempfile.TemporaryDirectory() as directory:
        store = Storage(directory)
        session = store.session_id()
        now = datetime.now().astimezone()
        with (
            patch.object(server, "PostgresStorage", return_value=store),
            patch.object(server, "tool_call", side_effect=RuntimeError("secret")),
        ):
            with patch.object(server.TURNS, "slot", return_value=nullcontext("busy")):
                server.daily_task(1, session)
                assert not store.chat_messages(now=now)
            server.daily_task(1, session)
            assert store.chat_messages(now=now)[-1]["content"] == daily_plan.ERROR
            with patch.object(server.TURNS, "slot", return_value=nullcontext("timeout")):
                server.daily_task(1, session)
                assert "нагрузки" in store.chat_messages(now=now)[-1]["content"]
                store.clear()
                server.daily_task(1, session)
                assert not store.chat_messages(now=now)


def test_daily_task_does_not_inherit_chat_deadline():
    observed = []

    def generate(*args, **kwargs):
        observed.append(remaining())
        return {"isError": False}

    with (
        tempfile.TemporaryDirectory() as directory,
        patch.object(server, "PostgresStorage", return_value=Storage(directory)) as storage,
        patch.object(server, "tool_call", side_effect=generate),
        time_budget(60),
    ):
        server.daily_task(1, storage.return_value.session_id())
        assert observed == [None]
        assert 0 < remaining() <= 60


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
