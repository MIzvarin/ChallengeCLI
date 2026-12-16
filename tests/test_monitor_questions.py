"""Model-selected monitoring intervals must be bounded and independent of SQL."""

import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import call, patch

import httpx

from fitagent import monitor_questions as questions

NOW = datetime(2026, 12, 16, 11, 0, tzinfo=timezone(timedelta(hours=3)))
TODAY = {"start": "2026-12-16T00:00:00", "end": "2026-12-16T11:00:00"}
YESTERDAY = {"start": "2026-12-15T00:00:00", "end": "2026-12-16T00:00:00"}
PLAN = {
    "action": "summary",
    "periods": [TODAY, YESTERDAY],
    "sections": ["slow", "expensive"],
    "limit": 1,
}
METRICS = dict(
    requests=4,
    errors=1,
    p95_ms=1700,
    usd=2,
    tokens=50,
    retries=2,
    llm_errors=1,
    tool_errors=2,
    missing=1,
    expensive=["#1 $2", "#2 $1"],
    slow=["#3 1900 мс"],
)


def test_comparison():
    with (
        patch.object(
            questions.ModelClient, "generate_structured", return_value=json.dumps(PLAN)
        ) as model,
        patch.object(questions, "summary", side_effect=[METRICS, dict(METRICS, usd=1)]) as fetch,
        patch.object(questions, "health", return_value=True),
    ):
        result = questions.answer("Сравни вчера и сегодня", NOW)
    midnight = NOW.replace(hour=0)
    assert fetch.call_args_list == [
        call(midnight, NOW),
        call(midnight - timedelta(days=1), midnight),
    ]
    assert all(
        value in result
        for value in ("+1.000000 USD", "25.0%", "1.70 с", "#1 $2", "#3 1900 мс", "Без оценки")
    )
    assert "#2" not in result and model.call_count == 1


def test_reject_untrusted_model_output():
    with (
        patch.object(questions.ModelClient, "generate_structured") as model,
        patch.object(questions, "health", return_value=True),
        patch.object(questions, "summary") as fetch,
    ):
        for invalid in [
            dict(PLAN, sql="select 1"),
            dict(PLAN, periods=[TODAY] * 3),
            dict(PLAN, periods=[TODAY, dict(TODAY, start="2026-12-06T10:59:59")]),
            dict(PLAN, periods=[dict(TODAY, end="2026-12-17T00:00:00")]),
            dict(PLAN, periods=[dict(TODAY, end="url")]),
            dict(PLAN, limit=6),
        ]:
            model.return_value = json.dumps(invalid)
            result = questions.answer("Отчёт", NOW)
            assert "Не удалось" in result or "10 суток" in result
        fetch.assert_not_called()


def test_health_and_timeout():
    with (
        patch.object(
            questions.ModelClient,
            "generate_structured",
            return_value=json.dumps(dict(PLAN, action="health", periods=[])),
        ),
        patch.object(
            httpx,
            "get",
            side_effect=[httpx.Response(200, json={"status": "ok"}), httpx.ReadTimeout("private")],
        ) as request,
    ):
        assert "доступен" in questions.answer("Состояние", NOW)
        request.assert_called_once_with("http://api:8000/api/health", timeout=5, trust_env=False)
        assert "не отвечает" in questions.answer("Доступность", NOW)


def test_no_credentials_or_provider_errors():
    with (
        patch.dict(os.environ, GRAFANA_TOKEN="private"),
        patch.object(
            questions.ModelClient, "generate_structured", side_effect=httpx.ReadTimeout("private")
        ) as model,
    ):
        for question in ("/pair abc", "private", "glsa_xxxxxx", " "):
            assert "private" not in questions.answer(question, NOW)
        model.assert_not_called()
        assert "Повторите" in questions.answer("Сводка", NOW)
        assert "private" not in str(model.call_args)


def test_failed_metrics_are_not_zero():
    with (
        patch.object(questions.ModelClient, "generate_structured", return_value=json.dumps(PLAN)),
        patch.object(questions, "health", return_value=True),
        patch.object(questions, "summary", side_effect=RuntimeError("private")),
    ):
        result = questions.answer("Сводка", NOW)
        assert "Не удалось получить метрики" in result and "private" not in result


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
