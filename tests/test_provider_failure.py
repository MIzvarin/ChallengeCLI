"""Public HTTP errors for provider failures hidden by domain-specific adapters."""

import json
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
from support import safety_json
from test_documentation_help import route
from test_memory import EMPTY, responses_reply

from fitagent import api, inference, server
from fitagent.documentation_help import UNAVAILABLE, DocumentationHelp
from fitagent.provider import DEFAULT_MODEL, GO_CHAT_URL, ModelClient
from fitagent.provider_failure import (
    ProviderFailure,
    failure_scope,
    raise_if_failed,
    record_failure,
)
from fitagent.topic_schema import TURN_SCHEMA


@contextmanager
def chat_client(handle):
    with (
        patch.dict(api.app.dependency_overrides, {api.current_session: lambda: (1, "login")}),
        patch.object(api, "database"),
        patch.object(api, "accept_request", return_value=0),
        patch.object(api, "handle", side_effect=handle),
        patch.dict("os.environ", DATABASE_URL="", FITAGENT_OFFLINE=""),
        patch.dict(inference.circuits, clear=True),
        patch.object(inference, "sleep"),
    ):
        yield TestClient(api.app)


def test_failed_inference_keeps_timeout_and_unavailable_separate_from_user_input():
    model = ModelClient("private", GO_CHAT_URL, DEFAULT_MODEL, "session", Mock())

    def handle(store, sid, tasks, text):
        if text == "/wake XX":
            raise ValueError("Укажите время подъёма в формате ЧЧ:ММ.")
        try:
            model.generate([], 12, "answer")
        except ValueError:
            raise ValueError("Доменное сообщение.") from None

    for outcome, status, explanation in (
        (httpx.ReadTimeout("private"), 504, "не успел"),
        (httpx.ConnectError("private"), 503, "недоступен"),
        (httpx.Response(503, text="private"), 503, "недоступен"),
        (httpx.Response(200, json={"error": "private"}), 503, "недоступен"),
        (httpx.Response(200, text="private"), 503, "недоступен"),
    ):
        with (
            chat_client(handle) as client,
            patch.object(httpx.Client, "post", side_effect=[outcome, outcome]),
        ):
            result = client.request("POST", "/api/chat", json={"text": "Вопрос"})
            assert result.status_code == status, result.text
            assert explanation in result.text and "повторите" in result.text
            assert "private" not in result.text and "Доменное" not in result.text
            assert int(result.headers["Retry-After"]) > 0
            result = client.request("POST", "/api/chat", json={"text": "/wake XX"})
            assert result.status_code == 422 and "ЧЧ:ММ" in result.text
            assert "Retry-After" not in result.headers


def test_circuit_wait_is_preserved_and_local_unavailability_hides_configuration():
    def handle(store, sid, tasks, text):
        model = ModelClient(text, GO_CHAT_URL, DEFAULT_MODEL, "session", Mock())
        model.generate([], 12, "answer")

    with chat_client(handle) as client:
        with patch.object(inference.circuits[DEFAULT_MODEL], "acquire", return_value=(None, 17)):
            response = client.post("/api/chat", json={"text": "Вопрос"})
            assert response.status_code == 503 and response.headers["Retry-After"] == "17"
        with patch.dict("os.environ", FITAGENT_OFFLINE="1"):
            response = client.post("/api/chat", json={"text": "Вопрос"})
            assert response.status_code == 503 and "облаку" not in response.text
        with unittest.TestCase().assertRaises(ProviderFailure), failure_scope():
            ModelClient("", GO_CHAT_URL, DEFAULT_MODEL, "session", Mock()).generate(
                [], 12, "answer"
            )


def test_invalid_structured_output_is_not_a_user_error():
    model = ModelClient("private", GO_CHAT_URL, DEFAULT_MODEL, "session", Mock())
    with (
        patch.dict(inference.circuits, clear=True),
        patch.dict("os.environ", DATABASE_URL="", FITAGENT_OFFLINE=""),
        patch.object(httpx.Client, "post", return_value=responses_reply("private")),
        unittest.TestCase().assertRaises(ProviderFailure) as failure,
        failure_scope(),
    ):
        model.generate_structured([], {"type": "object", "properties": {}})
        raise ValueError("Некорректная структура")
    assert failure.exception.status_code == 503


def test_valid_route_memory_and_safety_clear_a_recovered_provider_failure():
    model = ModelClient("private", GO_CHAT_URL, DEFAULT_MODEL, "session", Mock())
    guide = DocumentationHelp(Mock(), model, Mock(), index_path="unused", use_cache=False)
    answers = [
        responses_reply(json.dumps(dict(route(""), tools=[], menu=False))),
        responses_reply(EMPTY),
        responses_reply(safety_json()),
    ]
    with (
        patch.dict(inference.circuits, clear=True),
        patch.dict("os.environ", DATABASE_URL="", FITAGENT_OFFLINE=""),
        patch.object(httpx.Client, "post", side_effect=answers),
        failure_scope(),
    ):
        record_failure()
        assert guide.route("Привет", [], routing={}) == ({}, "Привет", False)
        raise_if_failed()
        assert model.generate_structured([], TURN_SCHEMA) == EMPTY
        raise_if_failed()
        messages = [{"role": "user", "content": '{"required_rule_ids":["system"]}'}]
        assert model.generate_safety(messages, "request") == safety_json()
        raise_if_failed()


def test_adapters_report_total_failures_and_allow_partial_results():
    def failed_plan(*args, **kwargs):
        record_failure(timeout=True)
        return {"isError": True, "content": [{"text": "private"}]}

    with (
        patch.object(server, "tool_call", side_effect=failed_plan),
        unittest.TestCase().assertRaises(ProviderFailure) as failure,
        failure_scope(),
    ):
        server.command(Mock(), "/plan")
    assert failure.exception.status_code == 504
    guide = Mock()
    guide.store.session_id.return_value = "session"
    guide.answer.return_value = UNAVAILABLE
    with patch("fitagent.documentation_help.routing_history", return_value={}):
        with unittest.TestCase().assertRaises(ProviderFailure), failure_scope():
            record_failure()
            guide.route.return_value = ({"help": {}}, "", False)
            DocumentationHelp.prepare_turn(guide, "Справка", "session", Mock())
        guide.store.save_exchange.assert_not_called()
        with failure_scope():
            record_failure()
            guide.route.return_value = ({"help": {}}, "другой вопрос", False)
            ordinary, _ = DocumentationHelp.prepare_turn(guide, "Вопрос", "session", Mock())
            assert ordinary == "другой вопрос"


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
