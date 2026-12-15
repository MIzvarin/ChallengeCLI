"""Cumulative token history and modal chart regressions; no real API requests."""

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

from support import EMPTY_TURN, safe_response

from fitagent.domain import validate_profile
from fitagent.service import FitnessService
from fitagent.storage import Storage

NOW = datetime(2026, 11, 11, tzinfo=timezone.utc)


def fixture(directory):
    store = Storage(directory)
    client = SimpleNamespace(
        model="test-model",
        generate=Mock(return_value="Ответ"),
        generate_structured=Mock(return_value=EMPTY_TURN),
        generate_safety=Mock(side_effect=safe_response),
    )
    service = FitnessService(store, client, clock=lambda: NOW)
    service.save(validate_profile(180, 80, "мужской", "1996-01-01", "Стать сильнее", ""))
    return store, client, service


def add_usage(store, purpose="answer", incoming=100, outgoing=20, now=NOW):
    store.event("api_request", {"purpose": purpose}, now)
    store.event(
        "api_usage",
        {
            "purpose": purpose,
            "input_tokens": incoming,
            "output_tokens": outgoing,
            "cached_tokens": 80,
        },
        now,
    )


def test_history_and_summary_cover_every_call_and_survive_restart():
    with tempfile.TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        purposes = ("answer", "summarization", "goal_assessment")
        for index in range(300):
            add_usage(store, purposes[index % 3], now=NOW - timedelta(days=300 - index))
        report = Storage(directory).token_usage(include_history=True)
        assert len(report["history"]) == report["requests"] == 300
        assert report["history"][0] == {"request": 1, "total_tokens": 120, "incomplete": False}
        assert report["history"][-1] == {
            "request": 300,
            "total_tokens": 36_000,
            "incomplete": False,
        }
        assert report["history"][-1]["total_tokens"] == report["total_tokens"]
        assert {
            key: value for key, value in report.items() if key != "history"
        } == store.token_usage()
        service.clear()
        assert Storage(directory).token_usage(include_history=True)["history"] == []
        client.generate.assert_not_called()


def test_history_preserves_unknown_partial_zero_and_orphan_usage():
    with tempfile.TemporaryDirectory() as directory:
        store = Storage(directory)
        store.event("api_request", {"purpose": "answer"}, NOW)
        add_usage(store, "goal_assessment", incoming=30, outgoing=None)
        add_usage(store, "summarization", incoming=10, outgoing=5)
        # Existing databases may also contain usage without a matching request event.
        store.event("api_usage", {"purpose": "answer", "input_tokens": 0, "output_tokens": 0}, NOW)
        report = store.token_usage(include_history=True)
        assert [point["total_tokens"] for point in report["history"]] == [None, 30, 45, 45]
        assert [point["incomplete"] for point in report["history"]] == [True, True, False, False]
        assert [point["request"] for point in report["history"]] == [1, 2, 3, 4]
        assert report["incomplete_requests"] == 2
        assert report["total_tokens"] == 45


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    )
