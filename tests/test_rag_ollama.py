import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from fitagent.documentation_help import (
    LOCAL_ROUTE_PROMPT,
    NO_ANSWER,
    UNAVAILABLE,
    DocumentationHelp,
)
from fitagent.domain import GOAL_MAX_LENGTH
from fitagent.maintenance import build_service, main
from fitagent.memory_schema import object_schema, string_schema
from fitagent.rag_history import _history_context
from fitagent.rag_local_answer import local_grounded_answer
from fitagent.rag_ollama import (
    ANSWER_CONTEXT,
    CORRECTION,
    OLLAMA_EMBEDDINGS,
    OLLAMA_MODEL,
    OLLAMA_RERANK,
    OUTPUT_LIMIT,
    ROUTING_CONTEXT,
    OllamaHelp,
    prompt_fits,
    routing_history_budget,
)
from fitagent.storage import Storage
from scripts import check_rag

QUESTION = "Чем открыть профиль?"
QUOTE = "Профиль открывает команда `/profile`."
CLAIM = {"chunk": 1, "quote": QUOTE, "text": "Откройте профиль командой `/profile`."}


def _reply(data, *, reason="stop"):
    return httpx.Response(
        200,
        json={
            "done": True,
            "done_reason": reason,
            "message": {"content": json.dumps(data, ensure_ascii=False)},
            "prompt_eval_count": 800,
            "eval_count": 30,
        },
    )


def test_ollama_rag_cli_and_chat_use_the_same_local_index_and_retry_invalid_citations():
    pending = []
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(request.url.path)
        assert request.url.host == "127.0.0.1"
        assert "Authorization" not in request.headers
        if request.url.path == "/v1/embeddings":
            assert body["model"] == OLLAMA_EMBEDDINGS[1]
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": i, "embedding": [1.0, 0.0]} for i, _ in enumerate(body["input"])
                    ]
                },
            )
        if request.url.path == "/v1/systemone":
            assert body["model"] == OLLAMA_RERANK
            return httpx.Response(
                200,
                json={"answers": {key: {"type": "noul", "noul": 0.5} for key in body["questions"]}},
            )
        assert request.url.path == "/api/chat"
        assert body["model"] == OLLAMA_MODEL
        assert body["format"]["additionalProperties"] is False
        assert body["truncate"] is body["shift"] is False
        return pending.pop(0)

    factory = httpx.Client
    transport = httpx.MockTransport(respond)
    with TemporaryDirectory() as isolated:
        root = Path(isolated)
        directory = root / "data"
        path = root / "index" / "docs.sqlite3"
        env = {
            "FITAGENT_DATA_DIR": str(directory),
            "FITAGENT_MODEL_PROVIDER": "ollama",
            "FITAGENT_OLLAMA_RAG_INDEX_PATH": str(path),
            "OPENCODE_API_KEY": "cloud-key",
        }
        documents = {"README.md": f"# Профиль\n\n{QUOTE}\n"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch("fitagent.maintenance.load_dotenv"),
            patch("fitagent.rag_cli.read_documentation", return_value=documents),
            patch("fitagent.documentation_help.read_documentation", return_value=documents),
            patch("httpx.Client", side_effect=lambda **kw: factory(transport=transport, **kw)),
            redirect_stdout(io.StringIO()) as output,
        ):
            main(["rag-index", "--strategy", "markdown"])
            assert path.is_file()
            pending.extend(
                [
                    _reply({"claims": [{**CLAIM, "quote": "Выдумано"}]}),
                    _reply({"claims": [CLAIM]}),
                    _reply({"accepted": [True]}),
                ]
            )
            main(["rag-ask", QUESTION])
            assert "Источники" in output.getvalue() and f"\n{QUOTE}\n" in output.getvalue()
            assert requests == ["/v1/embeddings"] * 2 + ["/v1/systemone"] + ["/api/chat"] * 3

            pending.extend(
                [
                    _reply(
                        {
                            "clarify": False,
                            "questions": [
                                {"text": QUESTION, "describe_command": None, "search_query": None}
                            ],
                            "parts": [{"kind": "help", "text": QUESTION}],
                        }
                    ),
                    _reply({"claims": []}),
                    _reply({"claims": [CLAIM, CLAIM, CLAIM, CLAIM]}),
                    _reply({"claims": [{**CLAIM, "chunk": 50}]}),
                ]
            )
            service = build_service(Storage(directory))
            assert service.chat(QUESTION) == NO_ANSWER
            guide = service.documentation_help
            assert (
                guide.answer({QUESTION: {"describe_command": None, "search_query": QUESTION}})
                == UNAVAILABLE
            )
            assert not pending


def test_local_context_keeps_top_chunks_reserves_output_and_respects_abstention():
    rows = [{"text": "я" * 1199, "id": str(i)} for i in range(6)]
    calls = []
    events = []

    def ask(prompt, payload, schema, purpose, **options):
        calls.append(payload)
        assert prompt_fits(prompt, payload)
        assert purpose == "help_answer"
        return options["validate"]({"claims": []})

    assert local_grounded_answer(ask, QUESTION, rows, lambda k, d: events.append((k, d))) == []
    assert [len(call["passages"]) for call in calls] == [2]
    assert events == [("help_context", {"found": 6, "selected": 2, "all_within_budget": False})]
    assert not prompt_fits("a" * (ANSWER_CONTEXT - OUTPUT_LIMIT), {})

    calls.clear()
    events.clear()
    rows = [{**row, "text": str(index)} for index, row in enumerate(rows)]
    assert local_grounded_answer(ask, QUESTION, rows, lambda k, d: events.append((k, d))) == []
    assert [[r["text"] for r in call["passages"]] for call in calls] == [
        ["0", "1", "2"],
    ]
    assert events == [("help_context", {"found": 6, "selected": 3, "all_within_budget": True})]


def test_local_answer_respects_rejected_claims():
    events = []
    calls = []

    def ask(prompt, payload, schema, purpose, *, validate=None):
        calls.append(purpose)
        if validate is not None:
            return validate({"claims": [CLAIM]})
        return {"accepted": [False]}

    rows = [{"text": QUOTE}, {"text": "Другой фрагмент."}, {"text": "Третий фрагмент."}]
    assert local_grounded_answer(ask, QUESTION, rows, lambda k, d: events.append((k, d))) == []
    assert calls == ["help_answer", "help_verify"]
    assert [kind for kind, _ in events] == ["help_context"]


def test_ollama_verifies_a_numeric_answer_with_a_citation():
    backend = OllamaHelp(lambda *_: None)
    question = "Сколько измерений веса показывает `/progress`?"
    quote = "`/progress` показывает последние 30 измерений веса."
    row = {"text": quote}
    responses = [
        json.dumps({"claims": [{"chunk": 1, "quote": quote, "text": "30"}]}),
        '{"accepted": [true]}',
    ]
    with patch.object(backend, "_chat", side_effect=responses) as chat:
        answer = local_grounded_answer(backend.structured, question, [row], backend.audit)

    assert answer == [("30", row, quote)]
    assert [call.args[3] for call in chat.call_args_list] == ["help_answer", "help_verify"]
    assert chat.call_args.args[1]["claims"] == [{"text": "30", "quote": quote}]


def test_structured_ollama_does_not_repeat_network_failures_or_leak_upstream_errors():
    events = []
    backend = OllamaHelp(lambda k, d: events.append((k, d)))
    factory = httpx.Client
    transport = httpx.MockTransport(lambda _: httpx.Response(503, text="hidden upstream message"))
    with patch("httpx.Client", side_effect=lambda **kw: factory(transport=transport, **kw)):
        with unittest.TestCase().assertRaisesRegex(ValueError, "Проверьте запуск Ollama") as error:
            backend.structured(
                "Проверка", {}, object_schema({"text": string_schema()}), "help_answer"
            )
    assert "hidden upstream message" not in str(error.exception)
    assert [kind for kind, _ in events] == ["api_request", "api_error"]


def test_ollama_records_schema_error_and_retries_with_the_same_schema():
    events = []
    backend = OllamaHelp(lambda kind, data: events.append((kind, data)))
    schema = object_schema({"text": string_schema()})
    with patch.object(
        backend, "_chat", side_effect=['{"unexpected": true}', '{"text": "Да"}']
    ) as chat:
        assert backend.structured("Проверка", {}, schema, "help_answer") == {"text": "Да"}

    assert chat.call_count == 2
    assert chat.call_args.args == (
        "Проверка" + CORRECTION,
        {},
        schema,
        "help_answer",
        ANSWER_CONTEXT,
    )
    assert events == [
        ("help_format_error", {"purpose": "help_answer", "failure": "schema"}),
        ("help_retry", {"purpose": "help_answer", "reason": "format"}),
    ]


def test_local_routing_reserves_space_for_question_and_retry_with_long_history():
    recent = [{"role": "user", "content": "вопрос " * 200}] * 15
    message = "подробный вопрос " * 90
    budget = routing_history_budget(LOCAL_ROUTE_PROMPT, message)
    history = _history_context(recent, "ответ " * 390, budget)
    assert history["history"] and history["history"][-1]["content"]
    assert prompt_fits(
        LOCAL_ROUTE_PROMPT + CORRECTION, {"message": message, **history}, ROUTING_CONTEXT
    )


def test_local_router_retries_contradictory_onboarding_help():
    question = "В каком формате FitAgent ждёт дату рождения при настройке профиля?"
    events = []

    def audit(kind, details):
        events.append((kind, details))

    backend = OllamaHelp(audit)
    decision = {
        "clarify": False,
        "questions": [{"text": question, "describe_command": None, "search_query": None}],
        "parts": [{"kind": "ordinary", "text": question}],
    }
    with TemporaryDirectory() as isolated:
        guide = DocumentationHelp(Storage(isolated), None, audit, ollama=backend)
        with patch.object(
            backend,
            "_chat",
            side_effect=[json.dumps(decision), json.dumps({**decision, "parts": []})],
        ) as chat:
            requests, ordinary, clarify = guide.route(question, [])
    assert requests == {question: {"describe_command": None, "search_query": question}}
    assert not ordinary and not clarify
    assert chat.call_count == 2
    assert events == [
        ("help_format_error", {"purpose": "help_route", "failure": "validation"}),
        ("help_retry", {"purpose": "help_route", "reason": "format"}),
    ]


def test_formatted_onboarding_answers_bypass_local_routing():
    with TemporaryDirectory() as isolated:
        with patch.dict(os.environ, {"FITAGENT_MODEL_PROVIDER": "ollama"}):
            service = build_service(Storage(isolated))
        guide = service.documentation_help
        service.start_chat()
        with patch.object(guide, "route") as route:
            assert "рост" in service.chat("1996-07-14")
            assert "вес" in service.chat("180")
            assert "пол" in service.chat("74")
            route.assert_not_called()
        assert service.onboarding.state()["answers"] == {
            "birth_date": "1996-07-14",
            "height": 180,
            "weight": 74,
        }
        assert not service.onboarding.accepts_standalone_answer("Как выбрать пол?")


def test_local_router_accepts_a_goal_at_the_form_limit():
    with TemporaryDirectory() as isolated:
        service = build_service(Storage(isolated))
        service.start_chat()
        for answer in ("1996-07-14", "180", "74", "мужской"):
            service.chat(answer)
        goal = ("Хочу устойчиво улучшить выносливость. " * 120)[:GOAL_MAX_LENGTH].rstrip()
        goal += "я" * (GOAL_MAX_LENGTH - len(goal))
        reply = json.dumps({"questions": [], "clarify": False, "parts": []})
        with patch.object(service.documentation_help.ollama, "_chat", return_value=reply) as local:
            error = unittest.TestCase().assertRaisesRegex(ValueError, "до 4000 символов")
            with error:
                service.chat(goal + "а")
            local.assert_not_called()
            assert "целевой вес" in service.chat(goal)
            local.assert_called_once()
        prompt, payload, _, purpose, context = local.call_args.args
        assert purpose == "help_route" and context > ROUTING_CONTEXT
        assert payload["message"] == goal and prompt_fits(prompt, payload, context)
        assert service.onboarding.state()["answers"]["goal"] == goal


def test_rag_benchmark_selects_the_local_index_even_when_go_is_configured():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "local" / "rag.sqlite3"
        settings = {"FITAGENT_MODEL_PROVIDER": "go", "FITAGENT_OLLAMA_RAG_INDEX_PATH": str(path)}
        with (
            patch.dict(os.environ, settings),
            patch.object(check_rag, "load_dotenv"),
            patch.object(
                check_rag, "load_markdown_index", return_value=([{"id": "row"}], 1024)
            ) as load,
            patch.object(check_rag, "benchmark", return_value=0) as benchmark,
        ):
            assert check_rag.main(["--benchmark"]) == 0
        assert load.call_args.args[:3] == (path, *OLLAMA_EMBEDDINGS[:2])
        guide, chunks = benchmark.call_args.args
        assert guide.path == path and isinstance(guide.ollama, OllamaHelp)
        assert chunks == {"row": {"id": "row"}}


def test_ollama_restores_missing_backticks_in_the_verbatim_quote():
    question = "Как подтвердить проверенный план цели в FitAgent?"
    quote = "`подтверждаю план` — принять проверенный план и его предупреждение."
    row = {"id": "goal-plan", "text": "- " + quote + "\n- Следующая строка."}
    calls = []

    def ask(prompt, payload, schema, purpose, *, validate=None):
        calls.append(purpose)
        if validate is not None:
            return validate(
                {
                    "claims": [
                        {
                            "chunk": 1,
                            "quote": quote.replace("`", ""),
                            "text": "Напишите «подтверждаю план».",
                        }
                    ]
                }
            )
        assert payload["claims"][0]["quote"] == quote
        return {"accepted": [True]}

    answer = local_grounded_answer(ask, question, [row], lambda *_: None)
    assert answer == [("Напишите «подтверждаю план».", row, quote)]
    assert calls == ["help_answer", "help_verify"]


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(test)
        for name, test in globals().items()
        if name.startswith("test_")
    )
