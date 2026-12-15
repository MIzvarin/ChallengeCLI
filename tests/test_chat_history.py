"""Persistent chat display and the independent weekly LLM window; no real API calls."""

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

from support import EMPTY_TURN, allow_goal_continue, safe_response, seed_accepted_goal

from fitagent.domain import validate_profile
from fitagent.service import FitnessService
from fitagent.storage import Storage

NOW = datetime(2026, 11, 10, 12, tzinfo=timezone.utc)


def fixture(directory):
    store = Storage(directory)
    client = SimpleNamespace(
        model="test-model",
        generate=Mock(return_value="Свежий ответ"),
        generate_structured=Mock(return_value=EMPTY_TURN),
        generate_safety=Mock(side_effect=safe_response),
    )
    service = FitnessService(store, client, clock=lambda: NOW)
    return store, client, service


def test_chat_messages_include_all_dates_and_statuses():
    with tempfile.TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        service.save(validate_profile(180, 80, "мужской", "1996-01-01", "Стать сильнее", ""))
        seed_accepted_goal(service)
        allow_goal_continue(client)
        for role, content, stamp, status in (
            ("user", "Старый вопрос", NOW - timedelta(days=30), "complete"),
            ("assistant", "Старый ответ", NOW - timedelta(days=30), "complete"),
            ("user", "Неудачный вопрос", NOW, "failed"),
            ("user", "Прерванный вопрос", NOW, "pending"),
        ):
            store.message(role, content, stamp, status)
        messages = Storage(directory).chat_messages()
        assert [message["content"] for message in messages] == [
            "Старый вопрос",
            "Старый ответ",
            "Неудачный вопрос",
            "Прерванный вопрос",
        ]
        assert [message["status"] for message in messages] == [
            "complete",
            "complete",
            "failed",
            "pending",
        ]
        assert messages[0]["created_at"] == (NOW - timedelta(days=30)).isoformat()
        assert not client.generate.called
        service.clear()
        assert Storage(directory).chat_messages() == []


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    )
