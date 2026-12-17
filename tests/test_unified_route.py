"""Cross-stage routing, per-account reuse and cache invalidation with synthetic data."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from tempfile import TemporaryDirectory
from threading import Barrier
from time import sleep
from unittest.mock import Mock, patch

from test_documentation_help import (
    PUBLIC_QUERY,
    assert_cited_answer,
    enable_help,
    mock_models,
    mock_retrieval,
    route,
    write_index,
)
from test_memory import EMPTY, error, fixture, operation

from fitagent.documentation_help import ROUTE_ERROR, UNAVAILABLE
from fitagent.operation_cache import cached
from fitagent.storage import Storage


def call(name, query=None):
    return dict(tool=name, query=query, start=None, end=None, limit=None)


def setup(directory, *, tools=(), menu=False, changes=(), help_route=None):
    store, client, service = fixture(directory)
    guide = enable_help(directory, service)
    service.assistant_tools = True
    service.nutrition = Mock()
    calls = []

    def respond(messages, schema, purpose="memory_extraction"):
        calls.append(purpose)
        if purpose == "unified_route":
            payload = json.loads(messages[-1]["content"])
            assert set(payload) == {"message", "today", "history"}
            return json.dumps(dict(help_route or route(""), tools=tools, menu=menu))
        assert purpose == "memory_extraction"
        return json.dumps(dict(json.loads(EMPTY), operations=changes))

    client.generate_structured.side_effect = respond
    return store, client, service, guide, calls


def test_free_chat_skips_extra_routes_but_preserves_memory_and_both_checks():
    with TemporaryDirectory() as directory:
        _, client, service, _, calls = setup(directory)
        with patch.object(service.workflow, "handle", return_value=None):
            assert service.chat("Как тренироваться дома?") == "Ответ"
        assert calls == ["unified_route", "memory_extraction"]
        assert [c.args[1] for c in client.generate_safety.call_args_list] == ["request", "response"]
        client.generate.assert_called_once()
        service.nutrition.route.assert_not_called()


def test_single_plan_executes_calculation_without_model_access_to_results():
    with TemporaryDirectory() as directory:
        _, _, service, _, calls = setup(
            directory, tools=[call("weights"), call("calculate", "average")]
        )
        assert "80 кг" in service.chat("Какой у меня средний вес?")
        assert calls == ["unified_route", "memory_extraction"]


def test_pending_fact_still_requires_confirmation():
    with TemporaryDirectory() as directory:
        _, _, service, _, calls = setup(directory, changes=[operation()])
        assert "/confirm 1" in service.chat("Не люблю брокколи")
        assert calls == ["unified_route", "memory_extraction"]


def test_menu_uses_contextual_extraction_and_safety():
    with TemporaryDirectory() as directory:
        _, client, service, _, calls = setup(directory, menu=True)
        service.nutrition.route.return_value = {"action": "clarify", "question": "На какой срок?"}
        assert service.chat("Подбери меню") == "На какой срок?"
        assert calls == ["unified_route", "memory_extraction"]
        assert "profile" in service.nutrition.route.call_args.args[0]
        assert [c.args[1] for c in client.generate_safety.call_args_list] == ["request", "response"]


def test_mixed_help_uses_only_ordinary_part_for_tool_calls():
    with TemporaryDirectory() as directory:
        message = "Где профиль? И покажи мой вес"
        mixed = route(
            "Где профиль?",
            [
                {"kind": "help", "text": "Где профиль? И "},
                {"kind": "ordinary", "text": "покажи мой вес"},
            ],
        )
        store, _, service, guide, calls = setup(
            directory, tools=[call("weights")], help_route=mixed
        )
        with patch.object(guide, "answer", return_value="Откройте /profile"):
            answer = service.chat(message)
        assert "/profile" in answer and "80 кг" in answer
        assert calls == ["unified_route", "memory_extraction"]
        assert store.chat_messages()[-2]["content"] == message


def test_invalid_plan_does_not_run_tools_or_get_cached():
    for plan in [
        [call("calculate", "count")],
        [call("profile")] * 2,
        [call("update")],
        [dict(call("weights"), limit=101)],
        [dict(call("weights"), end="2026-02-31")],
    ]:
        with TemporaryDirectory() as directory:
            _, _, service, _, calls = setup(directory, tools=plan)
            for _ in range(2):
                assert error(lambda: service.chat("Покажи профиль")) == ROUTE_ERROR
            assert calls == ["unified_route"] * 2


def test_route_cache_binds_history_date_and_session():
    with TemporaryDirectory() as directory:
        store, _, _, guide, calls = setup(directory)
        for day, history in [
            ("2026-12-17", []),
            ("2026-12-18", []),
            ("2026-12-18", [{"role": "user", "content": "Покажи вес"}]),
        ]:
            for _ in range(2):
                decision = {}
                guide.route("За сегодня", history, today=day, routing=decision)
                assert decision == {"menu": False, "tools": []}
        assert calls == ["unified_route"] * 3
        store.clear()
        guide.route("За сегодня", [], today="2026-12-17", routing={})
        assert len(calls) == 4


def test_verified_response_reused_until_documentation_changes():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        guide = enable_help(directory, service)
        calls = mock_models(client, route())
        decisions = []
        with mock_retrieval(decisions=decisions) as requests:
            first = guide.answer_request(PUBLIC_QUERY)
            assert_cited_answer(first)
            assert guide.answer_request(PUBLIC_QUERY) == first
            assert len(requests) == len(decisions) == 1
            assert len(calls) == 2
            with (guide.root / "README.md").open("a") as doc:
                doc.write("\nНовый раздел.\n")
            assert guide.answer_request(PUBLIC_QUERY) == UNAVAILABLE
            write_index(guide.path, guide.root)
            assert_cited_answer(guide.answer_request(PUBLIC_QUERY))
            assert len(requests) == 1 and len(decisions) == 2 and len(calls) == 4


def test_cache_suppresses_duplicate_work_and_respects_ttl_and_account():
    with TemporaryDirectory() as directory, TemporaryDirectory() as other:
        store = Storage(directory)
        barrier = Barrier(4)
        compute = Mock(side_effect=lambda: sleep(0.05) or "result")

        def concurrent():
            barrier.wait(timeout=5)
            return cached(store, "help_response", ["same"], compute)

        with ThreadPoolExecutor(max_workers=4) as pool:
            threads = [pool.submit(concurrent) for _ in range(4)]
            assert [thread.result(timeout=5) for thread in threads] == ["result"] * 4
        compute.assert_called_once()
        assert cached(Storage(other), "help_response", ["same"], lambda: "different") == "different"
        with patch("fitagent.operation_cache._TTL", timedelta(seconds=-1)):
            cached(store, "help_response", ["expired"], lambda: "old")
        assert cached(store, "help_response", ["expired"], lambda: "new") == "new"


def test_cache_saves_estimated_cost_but_never_caches_failed_request():
    from decimal import Decimal

    from fitagent import monitoring

    with TemporaryDirectory() as directory:
        store = Storage(directory)

        def fail():
            raise ValueError("Повторите запрос")

        assert "Повторите" in error(lambda: cached(store, "help_response", ["same"], fail))

        def success():
            monitoring.record(
                "llm",
                "help_answer",
                0,
                model="gpt-6-luna",
                data={"usage": {"input_tokens": 100, "output_tokens": 10}},
            )
            return "Ответ"

        assert cached(store, "help_response", ["same"], success) == "Ответ"
        with patch.object(monitoring, "record") as record:
            assert cached(store, "help_response", ["same"], fail) == "Ответ"
            assert record.call_args.args[:2] == ("cache", "hit")
            assert record.call_args.kwargs["saved_usd"] == Decimal("0.000015")


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(test)
        for name, test in globals().items()
        if name.startswith("test_")
    )
