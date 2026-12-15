"""Verify that personal payloads use loopback and cloud help accepts only public commands."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from support import EMPTY_TURN, safe_response, safety_json
from test_fitagent import profile

from fitagent.documentation_help import NO_ANSWER
from fitagent.local_model import (
    OLLAMA_MODEL,
    SAFETY_INPUT_LIMIT,
    SAFETY_SUMMARY_PURPOSE,
    request_size,
)
from fitagent.maintenance import ask_documentation, build_service
from fitagent.provider import CloudConnectionError
from fitagent.public_help import CLOUD_LABEL, OFFLINE_MODE
from fitagent.safety_schema import SAFETY_CONTEXT_ERROR, SAFETY_ERROR
from fitagent.storage import Storage

PRIVATE_QUESTION = "У меня вымышленное заболевание «Тестовые канарейки»."


def ollama_reply(content, *, reason="stop"):
    return httpx.Response(
        200, json={"done": True, "done_reason": reason, "message": {"content": content}}
    )


def test_personal_chat_and_safety_use_loopback_even_when_go_is_selected():
    phases = []

    def respond(request):
        assert str(request.url) == "http://127.0.0.1:11434/api/chat"
        assert "Authorization" not in request.headers
        body = json.loads(request.content)
        assert body["model"] == OLLAMA_MODEL
        properties = body.get("format", {}).get("properties", {})
        if "operations" in properties:
            assert PRIVATE_QUESTION in body["messages"][1]["content"]
            phases.append("memory")
            return ollama_reply(EMPTY_TURN)
        if "action" in properties:
            phases.append("nutrition_route")
            return ollama_reply(
                json.dumps(
                    {
                        "action": "none",
                        "question": "Уточните состояние. Вопрос не относится к подбору еды.",
                        "period": "",
                        "food_format": "unknown",
                        "cheaper": False,
                        "goal_related": False,
                        "budget_rub": None,
                    }
                )
            )
        if "checks" in properties:
            payload = json.loads(body["messages"][1]["content"])
            assert payload["question"] == PRIVATE_QUESTION
            assert properties["checks"]["items"]["properties"]["rule_id"]["enum"] == ["system"]
            phases.append(payload["stage"])
            return ollama_reply(safe_response(body["messages"], payload["stage"]))
        phases.append("answer")
        assert PRIVATE_QUESTION in body["messages"][1]["content"]
        return ollama_reply("Ответ локальной модели.")

    factory = httpx.Client
    transport = httpx.MockTransport(respond)
    with (
        TemporaryDirectory() as directory,
        patch.dict(os.environ, {"FITAGENT_MODEL_PROVIDER": "go", "OPENCODE_API_KEY": "secret"}),
        patch(
            "httpx.Client", side_effect=lambda **kwargs: factory(transport=transport, **kwargs)
        ) as http,
        patch("fitagent.maintenance.ModelClient") as cloud,
    ):
        service = build_service(Storage(directory))
        service.save(profile())
        assert service.answer(PRIVATE_QUESTION) == "Ответ локальной модели."
        assert service.documentation_help.ollama is not None
        assert phases == ["memory", "nutrition_route", "request", "answer", "response"]
        assert all(call.kwargs["trust_env"] is False for call in http.call_args_list)
        assert PRIVATE_QUESTION not in service.store.activity_logs()
        cloud.assert_not_called()


def test_incomplete_or_uncovered_local_safety_reply_cannot_authorize_operation():
    replies = iter([ollama_reply(safety_json(), reason="length"), ollama_reply(safety_json(()))])
    factory = httpx.Client
    transport = httpx.MockTransport(lambda request: next(replies))
    with (
        TemporaryDirectory() as directory,
        patch.dict(os.environ, {"FITAGENT_MODEL_PROVIDER": "go"}),
        patch("httpx.Client", side_effect=lambda **kwargs: factory(transport=transport, **kwargs)),
        patch("fitagent.maintenance.ModelClient") as cloud,
    ):
        service = build_service(Storage(directory))
        snapshot = {"facts": [], "previous_versions": []}
        for _ in range(2):
            with unittest.TestCase().assertRaises(ValueError) as error:
                service.safety.check("request", PRIVATE_QUESTION, snapshot, profile())
            assert str(error.exception) == SAFETY_ERROR
        cloud.assert_not_called()
        assert PRIVATE_QUESTION not in service.store.activity_logs()


def test_safety_compacts_history_under_chat_limit_without_losing_rules():
    tail = "Последняя реплика уточняет, о какой тренировке идёт речь."
    history = 'Ответ: "предыдущая реплика"\n' * 950 + tail
    assert 47_000 <= len(history.encode()) < 50_000
    sent = []

    def reply(messages, schema, purpose, audit, **kwargs):
        sent.append(json.loads(messages[-1]["content"]))
        assert request_size(messages) <= SAFETY_INPUT_LIMIT
        return safe_response(messages, "request")

    with TemporaryDirectory() as directory:
        service = build_service(Storage(directory))
        safety_fact = {
            "id": 7,
            "category": "health_constraints",
            "valid_from": service.clock().isoformat(),
            "value": {"text": "Тестовое ограничение нагрузки"},
        }
        snapshot = {"facts": [safety_fact], "previous_versions": []}
        with (
            patch.object(service, "summarize", return_value="Краткое обсуждение.") as summary,
            patch("fitagent.local_model.ollama_chat", side_effect=reply),
        ):
            assert (
                service.safety.check("request", "А завтра?", snapshot, profile(), dialogue=history)[
                    "status"
                ]
                == "allow"
            )
        summary.assert_called_once()
        payload = sent[0]
        assert "Краткое обсуждение." in payload["dialogue"] and tail in payload["dialogue"]
        assert payload["question"] == "А завтра?"
        assert payload["required_rule_ids"] == ["system", "fact:7"]
        assert payload["rules"][0]["value"] == safety_fact["value"]
        assert payload["context"] == snapshot["facts"]


def test_safety_reports_context_overflow_when_required_data_alone_exceeds_budget():
    with TemporaryDirectory() as directory:
        service = build_service(Storage(directory))
        snapshot = {"facts": [], "previous_versions": []}
        with (
            patch.object(service, "summarize") as summary,
            patch("fitagent.local_model.ollama_chat") as ollama,
            unittest.TestCase().assertRaises(ValueError) as error,
        ):
            service.safety.check(
                "response",
                PRIVATE_QUESTION,
                snapshot,
                profile(),
                draft="я" * 40_000,
                dialogue="История",
            )
        assert str(error.exception) == SAFETY_CONTEXT_ERROR
        summary.assert_not_called()
        ollama.assert_not_called()


def test_safety_summary_sends_small_utf8_batches_with_bounded_generation():
    history = "Я" * 11_000
    batches = []

    def reply(messages, schema, purpose, audit, *, context, output_limit):
        assert purpose == SAFETY_SUMMARY_PURPOSE and schema is None
        assert context == 16_384 and output_limit == 1024
        text = messages[-1]["content"]
        batch = text.split("ПОРЦИЯ ИСТОРИИ:\n", 1)[1]
        assert len(batch.encode()) <= 10_000
        assert not batches or "Краткая сводка" in text
        batches.append(batch)
        return "Краткая сводка"

    with TemporaryDirectory() as directory:
        service = build_service(Storage(directory))
        with patch("fitagent.local_model.ollama_chat", side_effect=reply):
            assert service.summarize(history, "Условия проверки", SAFETY_SUMMARY_PURPOSE) == (
                "Краткая сводка"
            )
        assert len(batches) == 3 and "".join(batches) == history


def test_failed_local_help_sends_only_canonical_public_input_to_go():
    quote = "`/profile` — профиль только для чтения."

    def generate(messages, schema, purpose):
        assert PRIVATE_QUESTION not in messages[1]["content"]
        payload = json.loads(messages[1]["content"])
        if purpose == "public_help_answer":
            [question] = payload["questions"]
            assert question["question"] == "Как открыть профиль только для просмотра?"
            passage = question["passages"][0]
            return json.dumps(
                {
                    "answers": [
                        [
                            {
                                "source": passage["source"],
                                "chunk_id": passage["chunk_id"],
                                "evidence": quote,
                                "evidence_first_line": 1,
                                "evidence_last_line": 1,
                                "text": "Используйте `/profile`.",
                            }
                        ]
                    ]
                }
            )
        assert purpose == "public_help_verify"
        return '{"decisions":{"1":{"support":"evidence","reason":""}}}'

    with (
        TemporaryDirectory() as directory,
        patch.dict(os.environ, {"OPENCODE_API_KEY": "test-key", "FITAGENT_OFFLINE": "0"}),
    ):
        service = build_service(Storage(directory))
        service.store.message("user", PRIVATE_QUESTION, service.clock())
        private_id = service.store.session_id()
        with (
            patch.object(
                service.documentation_help, "answer", return_value="локальная справка"
            ) as local,
            patch("fitagent.maintenance.ModelClient") as cloud,
            patch(
                "fitagent.public_help.read_documentation",
                return_value={"README.md": f"# Профиль\n\n- {quote}"},
            ),
        ):
            assert ask_documentation(service, f"/profile {PRIVATE_QUESTION}") == "локальная справка"
            assert ask_documentation(service, "/PROFILE") == "локальная справка"
            cloud.assert_not_called()
            local.return_value = NO_ANSWER
            assert ask_documentation(service, f"/profile {PRIVATE_QUESTION}") == NO_ANSWER
            cloud.assert_not_called()
            cloud.return_value.generate_structured.side_effect = generate
            assert ask_documentation(service, "/PROFILE").startswith(CLOUD_LABEL)
            assert cloud.call_args.args[3] != private_id
            assert local.call_args.kwargs == {"require_all": True}


def test_offline_setting_skips_cloud_and_catalog():
    with (
        TemporaryDirectory() as directory,
        patch.dict(os.environ, {"OPENCODE_API_KEY": "test-key", "FITAGENT_OFFLINE": "1"}),
        patch("fitagent.maintenance.ModelClient") as cloud,
        patch("httpx.Client") as http,
    ):
        service = build_service(Storage(directory))
        with patch.object(service.documentation_help, "answer", return_value=NO_ANSWER):
            assert ask_documentation(service, "/profile") == NO_ANSWER
        assert service.documentation_help.mode == OFFLINE_MODE
        with unittest.TestCase().assertRaises(ValueError):
            service.nutrition.catalog.search("гречка")
        cloud.assert_not_called()
        http.assert_not_called()


def test_incomplete_compound_local_answer_retries_the_public_parts():
    with TemporaryDirectory() as directory:
        service = build_service(Storage(directory))
        guide = service.documentation_help
        guide.path = Path(directory) / "rag.sqlite3"
        guide.path.touch()
        guide.public_fallback.cloud_factory = lambda: None
        guide.public_fallback.offline = False
        with (
            patch("fitagent.documentation_help.load_markdown_index", return_value=([], 1)),
            patch.object(
                guide,
                "_ranked_passages",
                side_effect=lambda rows, dims, settings, pending: dict.fromkeys(pending, []),
            ),
            patch.object(
                guide,
                "_grounded",
                return_value={"Что показывает график /tokens по оси Y?": ["Проверенный ответ"]},
            ),
            patch.object(
                guide.public_fallback, "_cloud_answer", return_value="Полная справка"
            ) as cloud,
        ):
            assert ask_documentation(service, "Чем отличаются /tokens и /logs?").startswith(
                CLOUD_LABEL
            )
        assert tuple(cloud.call_args.args[0]) == (
            "Что показывает график /tokens по оси Y?",
            "Что показывает журнал /logs?",
        )


def test_connection_error_sets_offline_mode_and_rate_limits_cloud_attempts():
    with TemporaryDirectory() as directory:
        service = build_service(Storage(directory))
        fallback = service.documentation_help.public_fallback
        fallback.cloud_factory = lambda: None
        fallback.offline = False
        with (
            patch("fitagent.public_help.monotonic", return_value=100) as clock,
            patch.object(service.documentation_help, "answer", return_value=NO_ANSWER),
            patch.object(
                fallback, "_cloud_answer", side_effect=[CloudConnectionError, "Публичный ответ"]
            ) as cloud,
        ):
            assert ask_documentation(service, "/profile") == NO_ANSWER
            assert service.documentation_help.mode == OFFLINE_MODE
            assert ask_documentation(service, "/tokens") == NO_ANSWER
            cloud.assert_called_once()
            clock.return_value = 131
            assert fallback.mode == OFFLINE_MODE
            assert ask_documentation(service, "/tokens").startswith(CLOUD_LABEL)
            assert fallback.mode != OFFLINE_MODE


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(test)
        for name, test in globals().items()
        if name.startswith("test_")
    )
