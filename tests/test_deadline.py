"""One deadline covers admission, retries, and late responses."""

import asyncio
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from fitagent import api, deadline, inference
from fitagent.deadline import DeadlineExceeded, remaining, time_budget
from fitagent.limits import TurnQueue


def test_wait_uses_remaining_time_and_releases_queue():
    queue = TurnQueue(workers=1, capacity=1)
    with queue.slot(1), time_budget(0.01):
        with unittest.TestCase().assertRaises(DeadlineExceeded), queue.slot(2):
            raise AssertionError
    with queue.slot(2) as status:
        assert status == "wait"
    assert remaining() is None


def test_provider_retry_shares_deadline():
    now = [0]
    calls = []

    def serve(request):
        calls.append(request.extensions["timeout"])
        now[0] += 3
        return httpx.Response(503, headers={"Retry-After": "2"})

    with (
        patch.object(deadline, "monotonic", lambda: now[0]),
        patch.object(inference, "sleep") as pause,
        patch.dict("os.environ", DATABASE_URL=""),
        httpx.Client(
            transport=httpx.MockTransport(serve), timeout=httpx.Timeout(30, connect=1)
        ) as client,
        time_budget(330),
        unittest.TestCase().assertRaises(DeadlineExceeded),
    ):
        now[0] = 326
        inference.post(
            client, "https://example.test", headers={}, payload={"model": "test"}, purpose="test"
        )
    pause.assert_not_called()
    assert calls == [dict(connect=1, read=4, write=4, pool=4)]


def test_expiry_before_sending_releases_reservation():
    now = [0]

    def begin(*args):
        now[0] = 330

    with (
        patch.object(deadline, "monotonic", lambda: now[0]),
        patch.object(inference, "reservation") as reserve,
        patch.object(httpx.Client, "post") as send,
        time_budget(330),
        unittest.TestCase().assertRaises(DeadlineExceeded),
    ):
        inference.post(
            httpx.Client,
            "https://example.test",
            headers={},
            payload={"model": "test"},
            purpose="test",
            begin=begin,
        )
    send.assert_not_called()
    reserve.return_value.__enter__.return_value.assert_called_once_with(0)


def test_late_response_cannot_start_another_call():
    now = [0]

    def serve(request):
        now[0] += 331
        return httpx.Response(200, json={})

    with (
        patch.object(deadline, "monotonic", lambda: now[0]),
        patch.dict("os.environ", DATABASE_URL=""),
        httpx.Client(transport=httpx.MockTransport(serve)) as client,
        time_budget(330),
    ):
        for _ in range(2):
            with unittest.TestCase().assertRaises(DeadlineExceeded):
                inference.post(
                    client,
                    "https://example.test",
                    headers={},
                    payload={"model": "test"},
                    purpose="test",
                )
        assert now == [331]


def test_timeout_includes_authentication_and_is_chat_only():
    async def slow_identity():
        assert remaining() is not None
        await asyncio.sleep(0.08)
        return 1, "session"

    with (
        patch.dict(api.app.dependency_overrides, {api.current_session: slow_identity}),
        patch.object(deadline, "CHAT_SECONDS", 0.02),
        patch.object(api, "process") as process,
    ):
        client = TestClient(api.app)
        response = client.post("/api/chat", json={"text": "вопрос"})
        assert response.status_code == 504
        assert "Обновите чат" in response.json()["detail"]
        assert response.headers["Retry-After"] == "1"
        process.assert_not_called()
        with patch.object(api, "signing_key"), patch.object(api, "database"):
            assert client.get("/api/health").status_code == 200


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
