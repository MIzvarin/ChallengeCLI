"""Regressions for planning and menu turns in the same chat session."""

import json
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from support import EMPTY_TURN
from test_goal_workflow import PLAN, execute_plan, prepared
from test_memory import operation
from test_nutrition import NONE, attach

from fitagent.goal_state import EXECUTION, PLANNING, VALIDATION
from fitagent.server import command


def test_suggested_continue_after_onboarding_runs_goal_planner_instead_of_menu():
    with TemporaryDirectory() as directory:
        store, client, service = prepared(directory)
        service.assistant_tools = True
        service.documentation_help = Mock()
        catalog = attach(
            service, client, route=dict(NONE, action="clarify", question="Период?"), plan=PLAN
        )
        assert service.workflow.state()["stage"] == PLANNING
        assert "продолжить" in store.chat_messages()[-1]["content"]
        command(service, "Продолжить")
        assert PLAN["criterion"] in store.chat_messages()[-1]["content"]
        assert service.workflow.state()["stage"] == VALIDATION
        assert [
            call.kwargs.get("purpose", "memory_extraction")
            for call in client.generate_structured.call_args_list
        ] == ["memory_extraction", "goal_planning"]
        service.documentation_help.prepare_turn.assert_not_called()
        catalog.search.assert_not_called()


def test_continue_does_not_replace_a_pending_menu_question_with_goal_planning():
    with TemporaryDirectory() as directory:
        store, client, service = prepared(directory)
        service.assistant_tools = True
        attach(service, client, route=dict(NONE, action="clarify"))
        command(service, "/plan")
        question = store.chat_messages()[-1]["content"]
        assert "срок" in question
        assert service.chat("продолжить") == question
        assert service.workflow.state()["stage"] == PLANNING
        assert client.generate_structured.call_args.kwargs["purpose"] == "nutrition_plan_fields"


def test_continue_outside_planning_keeps_normal_routing():
    with TemporaryDirectory() as directory:
        _, client, service = prepared(directory)
        execute_plan(service)
        attach(service, client, route=dict(NONE, action="clarify", question="На какой срок?"))
        assert service.chat("продолжить") == "На какой срок?"
        assert service.workflow.state()["stage"] == EXECUTION


def test_plan_cannot_request_cleanup_even_if_extractor_predicts_completion():
    with TemporaryDirectory() as directory:
        store, client, service = prepared(directory)
        execute_plan(service)
        service.assistant_tools = True
        attach(service, client)
        structured = client.generate_structured.side_effect

        def extract(messages, schema, purpose="memory_extraction"):
            if purpose == "memory_extraction":
                return json.dumps(dict(json.loads(EMPTY_TURN), completion=completion))
            return structured(messages, schema, purpose)

        client.generate_structured.side_effect = extract
        for completion in ("task", "goal"):
            with patch("fitagent.service.plan_from_context", return_value="Рацион") as plan:
                command(service, "/plan Готовая еда на завтра")
            plan.assert_called_once()
            assert store.chat_messages()[-1]["content"] == "Рацион"
            assert service.workflow.state()["stage"] == EXECUTION
            with store.connect() as db:
                assert not db.execute("SELECT 1 FROM pending_actions").fetchone()


def test_menu_exclusion_does_not_replace_preference_but_explicit_change_does():
    with TemporaryDirectory() as directory:
        _, client, service = prepared(directory)
        service.assistant_tools = True
        attach(service, client)
        structured = client.generate_structured.side_effect

        def preference():
            return next(
                f
                for f in service.memory.repository.load()["facts"]
                if f["category"] == "food_preferences"
            )

        original = preference()

        def extract(messages, schema, purpose="memory_extraction"):
            if purpose == "memory_extraction":
                assert "/plan" in messages[0]["content"]
                change = operation(quote, key=original["key"], fact_id=original["id"])
                return json.dumps(dict(json.loads(EMPTY_TURN), operations=[change]))
            return structured(messages, schema, purpose)

        client.generate_structured.side_effect = extract
        with patch("fitagent.service.plan_from_context", return_value="Рацион") as plan:
            quote = "Без творога"
            command(service, "/plan Готовая еда на завтра. " + quote)
            assert quote in plan.call_args.args[1]["question"]
            assert preference() == original
            quote = "Теперь люблю творог"
            command(service, "/plan Готовая еда на завтра. " + quote)
            assert preference()["value"]["text"] == quote


def test_milk_scope_is_clarified_before_shopping_and_keeps_menu_constraints():
    for prefix in ("/plan ", "Подбери меню "):
        with TemporaryDirectory() as directory:
            store, client, service = prepared(directory)
            execute_plan(service)
            catalog = attach(service, client)
            service.chat_plan = Mock(return_value="Готовое меню")
            structured = client.generate_structured.side_effect

            def respond(messages, schema, purpose="memory_extraction"):
                result = json.loads(structured(messages, schema, purpose))
                if "milk_scope_quote" in schema["properties"]:
                    payload = json.loads(messages[-1]["content"])
                    if payload.get("pending_menu"):
                        result.update(
                            milk_scope_quote="сметану можно", period="", food_format="unknown"
                        )
                    else:
                        result.update(milk_scope_quote="без молока и творога", budget_rub=800)
                return json.dumps(result)

            client.generate_structured.side_effect = respond
            command(service, prefix + "на день, готовлю дома, без молока и творога, до 800 рублей")
            assert "Какие молочные продукты допустимы" in store.chat_messages()[-1]["content"]
            catalog.search.assert_not_called()
            service.chat_plan.assert_not_called()
            service.assistant_tools = True
            assert service.chat("Сметану можно") == "Готовое меню"
            payload = service.chat_plan.call_args.args[0]["payload"]
            assert "без молока и творога" in payload["menu_request"]
            assert payload["question"] == "Сметану можно"
            route = payload["nutrition_request"]
            assert (route["budget_rub"], route["food_format"], route["period"]) == (
                800,
                "cook",
                "один день",
            )


def test_explicit_milk_scope_does_not_require_another_question():
    with TemporaryDirectory() as directory:
        _, client, service = prepared(directory)
        attach(service, client)
        structured = client.generate_structured.side_effect

        def respond(messages, schema, purpose="memory_extraction"):
            result = json.loads(structured(messages, schema, purpose))
            if "milk_scope_quote" in schema["properties"]:
                result["milk_scope_quote"] = quote
            return json.dumps(result)

        client.generate_structured.side_effect = respond
        for quote in ("только молоко", "все молочные продукты", "сыр можно"):
            payload = {"question": "Меню без молока, уточнение — " + quote}
            assert service.nutrition.plan_route(payload, None)["action"] == "shop"
        assert service.nutrition.plan_route({"question": "Без молока"}, None)["action"] == "clarify"


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(fn) for name, fn in globals().items() if name.startswith("test_")
    )
