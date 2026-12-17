"""Monitoring boundaries without paid calls or a running database."""

import unittest
from unittest.mock import ANY, Mock, call, patch

import httpx

from fitagent import assistant_tools, monitoring, plan_mcp, training, training_mcp
from fitagent.provider import DEFAULT_MODEL, GO_CHAT_URL, ModelClient
from fitagent.vkusvill import PUBLIC_SEARCH_TERMS, VkusvillClient


def test_model_usage_survives_invalid_text_and_errors_have_safe_codes():
    client = ModelClient("private_key", GO_CHAT_URL, DEFAULT_MODEL, "session", Mock())
    malformed = {"choices": [], "usage": {"prompt_tokens": 9}}
    responses = [
        httpx.Response(200, json=malformed),
        httpx.Response(429, text="private_response"),
        httpx.ReadTimeout("private_message"),
        httpx.Response(200, json={"choices": [{"message": {"content": "Ответ"}}]}),
    ]
    with (
        patch.object(monitoring, "record") as events,
        patch("httpx.Client.post", side_effect=responses),
    ):
        for _ in range(2):
            with unittest.TestCase().assertRaises(ValueError):
                client.generate([], None, "answer")
        assert client.generate([], None, "answer") == "Ответ"
    assert [event.kwargs["error"] for event in events.call_args_list] == [
        "invalid_response",
        "http_429",
        "timeout",
        None,
    ]
    assert [event.kwargs["retry"] for event in events.call_args_list] == [False, False, True, False]
    assert events.call_args_list[0] == call(
        "llm",
        "answer",
        ANY,
        model=DEFAULT_MODEL,
        data=malformed,
        retry=False,
        error="invalid_response",
    )
    assert "private_" not in str(events.call_args_list)


def test_timing_correction_marks_only_second_model_request():
    client = ModelClient("key", GO_CHAT_URL, DEFAULT_MODEL, "session", Mock())
    completed = {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Ответ"}],
            }
        ],
    }

    def proposal(client, payload):
        client.generate_structured([], {}, purpose="training_program")
        return "", {"mon": []}

    with (
        patch.object(monitoring, "record") as events,
        patch("httpx.Client.post", return_value=httpx.Response(200, json=completed)),
        patch.object(training, "request_proposal", side_effect=proposal),
        patch.object(training, "matches_timing", side_effect=[False, True]),
    ):
        training.timed_proposal(client, {"block_minutes": {"test": 10}})
        client.generate_structured([], {}, purpose="memory_extraction")
    assert [event.kwargs["retry"] for event in events.call_args_list] == [False, True, False]
    assert all(event.kwargs["error"] is None for event in events.call_args_list)


def test_catalog_attempts_count_failed_requests_and_success_individually():
    client = VkusvillClient()
    failures = [httpx.ReadTimeout("private"), httpx.ConnectError("private"), {"items": []}]
    with (
        patch.object(monitoring, "record") as events,
        patch.object(client, "_call_once", side_effect=failures),
        patch("fitagent.vkusvill.sleep"),
    ):
        assert client.search(next(iter(PUBLIC_SEARCH_TERMS))) == []
    assert events.call_args_list == [
        call("tool", "vkusvill_products_search", ANY, error="timeout", retry=False),
        call("tool", "vkusvill_products_search", ANY, error="network", retry=True),
        call("tool", "vkusvill_products_search", ANY, error=None, retry=True),
    ]


def test_tool_names_only_and_handled_plan_error():
    service = Mock()
    service.profile_text.return_value = "private"
    memory = {"pending_facts": [], "pending_safety": [], "profile_change": None}
    with (
        patch.object(monitoring, "record") as events,
        patch.object(
            assistant_tools, "select_tool", side_effect=[{"tool": "profile"}, {"tool": "finish"}]
        ),
        patch.object(training, "today_training", return_value={"status": "unknown"}),
    ):
        assert assistant_tools.run_tools(service, "private", memory, "") == "private"
        assert plan_mcp.tool_call(service, {"other": "private"})["isError"]
        training_mcp.run_tool(service, training.TODAY, {})
    assert events.call_args_list == [
        call("tool", "profile", ANY, error=None, retry=False),
        call("tool", plan_mcp.NAME, ANY, error="plan_failed"),
        call("tool", training.TODAY, ANY, error=None),
    ]


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    )
