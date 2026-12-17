"""Model tool sequences in real chat sessions with isolated persistence."""

import json
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from test_fitagent import profile as sample_profile
from test_memory import EMPTY, error, facts, fixture, operation

from fitagent.api import app, current_session
from fitagent.assistant_tools import FAILED
from fitagent.server import command


def scripted(service, *steps, operations=(), profile=None):
    service.assistant_tools = True
    payloads = []
    calls = iter(steps)

    def structured(messages, schema, purpose="memory_extraction"):
        if purpose == "memory_extraction":
            return json.dumps(
                dict(json.loads(EMPTY), operations=operations, profile_change=profile)
            )
        assert purpose == "assistant_tool"
        payloads.append(json.loads(messages[-1]["content"]))
        tool, arguments = next(calls)
        call = dict(tool=tool, query=None, start=None, end=None, limit=None)
        return json.dumps(call | arguments)

    service.client.generate_structured.side_effect = structured
    return payloads


def test_create_confirm_then_filter_and_calculate():
    with TemporaryDirectory() as d:
        store, _, service = fixture(d)
        weight = operation(
            "Вес 78 кг",
            category="measurements",
            key="weight_new",
            value=dict(text="Вес 78 кг", quantity=78, unit="кг", qualifier=None),
        )
        calls = scripted(service, ("create", {}), ("finish", {}), operations=[weight])
        reply = service.chat("Вес 78 кг")
        assert "/confirm 1" in reply and "78 кг" in reply
        assert len(store.weights()) == 1
        assert "подтверждение" in calls[-1]["results"][0]["result"]
        service.chat("/confirm 1")
        assert len(store.weights()) == 2
        assert "обработано" in error(lambda: service.chat("/confirm 1"))
        calls = scripted(
            service,
            ("weights", dict(start="2026-11-14", end="2026-11-14", limit=2)),
            ("calculate", dict(query="average")),
            ("finish", {}),
        )
        assert "79 кг" in service.chat("Найди измерения веса за 14 ноября и посчитай среднее")
        assert [r["kg"] for r in calls[1]["results"][0]["result"]] == [80, 78]
        assert "79 кг" in calls[2]["results"][1]["result"]


def test_changes_cancel_and_stale():
    with TemporaryDirectory() as d:
        _, _, service = fixture(d)
        for action in (1, 2):
            scripted(service, ("create", {}), ("finish", {}), operations=[operation()])
            assert f"/confirm {action}" in service.chat("Не люблю брокколи")
            if action == 1:
                service.chat("/cancel 1")
        assert not facts(service)
        service.save(sample_profile(height=182))
        assert "изменились" in error(lambda: service.chat("/confirm 2"))
        assert not facts(service)


def test_combined_height_and_preference_are_one_confirmation():
    with TemporaryDirectory() as d:
        _, _, service = fixture(d)
        profile = dict(
            birth_date=None,
            height=181,
            sex=None,
            goal=None,
            target=None,
            clear_target=False,
            source_quote="Рост 181 см",
        )
        scripted(service, ("update", {}), ("finish", {}), operations=[operation()], profile=profile)
        reply = service.chat("Рост 181 см. Не люблю брокколи")
        assert reply.count("/confirm") == 1 and "брокколи" in reply
        assert service.current_profile()["height"] == 180 and not facts(service)
        service.chat("/confirm 1")
        assert service.current_profile()["height"] == 181 and facts(service)
        assert "changes" in [call.args[1] for call in service.client.generate_safety.call_args_list]
        scripted(service, ("find_facts", dict(query="брокколи")), ("finish", {}))
        assert "Не люблю брокколи" in service.chat("Мои предпочтения про брокколи?")


def test_missing_value_failure_and_direct_command():
    with TemporaryDirectory() as d:
        store, client, service = fixture(d)
        scripted(service, ("clarify_weight", {}))
        assert "от 25 до 400 кг" in service.chat("Запиши мой вес")
        scripted(service, ("training_today", {}))
        with patch.object(service, "training_tool", side_effect=RuntimeError("secret")):
            assert error(lambda: service.chat("Какая тренировка сегодня?")) == FAILED
        scripted(service, ("confirm", {}))
        assert "выбрать действие" in error(lambda: service.chat("Выполни команду"))
        client.generate_structured.reset_mock()
        assert "07:00" in command(service, "/wake 07:00")
        client.generate_structured.assert_not_called()
        assert len(store.weights()) == 1


def test_chat_endpoint_height_confirmation_for_both_clients():
    with TemporaryDirectory() as d:
        store, _, service = fixture(d)
        service.save(sample_profile(height=179))
        message = "Измени рост на 180 см"
        change = dict(
            birth_date=None,
            height=180,
            sex=None,
            goal=None,
            target=None,
            clear_target=False,
            source_quote=message,
        )
        scripted(service, ("update", {}), ("update", {}), profile=change)
        with (
            patch.dict(app.dependency_overrides, {current_session: lambda: (1, "test")}),
            patch("fitagent.api.PostgresStorage", return_value=store),
            patch("fitagent.api.database"),
            patch("fitagent.api.accept_request", return_value=0),
            patch("fitagent.server.build_service", return_value=service),
            patch("fitagent.server.is_today", return_value=True),
            patch("fitagent.server.remember"),
        ):
            client = TestClient(app)
            before = client.post("/api/chat", json={"text": message})
            assert before.status_code == 200, before.text
            assert "179 см" in before.json()["profile"]
            proposal = before.json()["messages"][-1]["content"]
            assert proposal.count("/confirm") == 1 and "/confirm 1" in proposal
            assert "Рост — 180 см" in proposal and "birth_date" not in proposal
            after = client.post("/api/chat", json={"text": "/confirm 1"})
            assert after.status_code == 200, after.text
            assert "180 см" in after.json()["profile"]
            assert len(after.json()["progress"]) == len(before.json()["progress"])


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(test)
        for name, test in globals().items()
        if name.startswith("test_")
    )
