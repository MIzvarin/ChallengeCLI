"""Cloud transport contract, without live traffic or personal information."""

import unittest
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import Mock, patch

import httpx

from fitagent import monitoring
from fitagent.inference import LUNA_MODEL
from fitagent.pricing import estimate, upper_cost
from fitagent.provider import DEFAULT_MODEL, GO_CHAT_URL, ModelClient, RoutingServiceError


def test_luna_switches_once_and_accounts_for_both_calls():
    client = ModelClient("test", GO_CHAT_URL, DEFAULT_MODEL, "session", Mock())
    responses = [
        httpx.ReadTimeout("secret"),
        httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "{}"}],
                    }
                ],
            },
        ),
    ]
    with (
        patch("httpx.Client.post", side_effect=responses) as http,
        patch("fitagent.inference.sleep"),
        patch.object(monitoring, "record") as events,
    ):
        assert client.generate_structured([], {}, "unified_route") == "{}"
    assert [c.kwargs["json"]["model"] for c in http.call_args_list] == [LUNA_MODEL, DEFAULT_MODEL]
    assert [c.args[0] for c in events.call_args_list] == ["llm", "fallback", "llm"]
    assert events.call_args_list[-1].kwargs["retry"]
    assert "secret" not in str(events.call_args_list)


@patch.dict("fitagent.inference.circuits", clear=True)
def test_retry_after_and_permanent_errors():
    client = ModelClient("test", GO_CHAT_URL, DEFAULT_MODEL, "session", Mock())
    for status, delay, count in [(429, "2", 2), (429, "180", 1), (403, "1", 1), (503, "1", 2)]:
        with (
            patch(
                "httpx.Client.post",
                return_value=httpx.Response(status, headers={"Retry-After": delay}),
            ) as http,
            patch("fitagent.inference.sleep") as sleep,
            unittest.TestCase().assertRaises(RoutingServiceError),
        ):
            client.generate_structured([], {}, "training_route")
        assert http.call_count == count
        if count == 2:
            sleep.assert_called_once_with(int(delay))
        else:
            sleep.assert_not_called()


def test_price_and_reservation():
    now = datetime.now(timezone.utc)
    data = {
        "usage": {
            "input_tokens": 100,
            "output_tokens": 10,
            "input_tokens_details": {"cached_tokens": 50},
        }
    }
    assert estimate(data, LUNA_MODEL, now) == Decimal("0.0000105")
    assert estimate(data, "jev-1.14", now) == Decimal("0.0000042")
    assert estimate(data, "qwen3-embedding-8b", now) == Decimal("0.000001")
    assert upper_cost({}, LUNA_MODEL, 8192) > estimate(data, LUNA_MODEL, now)


def test_usage_poll_has_only_numeric_aggregates():
    response = httpx.Response(
        200,
        request=httpx.Request("GET", "https://example.com"),
        json={
            "usage": {
                "weekly": {"percent": 32},
                "monthly": {"percent": 150},
                "rolling": {"percent": 0},
            }
        },
    )
    with patch("httpx.get", return_value=response), patch.object(monitoring, "record") as record:
        monitoring._usage("secret")
        assert [(c.args[1], c.kwargs["value"]) for c in record.call_args_list] == [
            ("rolling", 0),
            ("weekly", 32),
        ]
        assert "secret" not in str(record.call_args_list)


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
