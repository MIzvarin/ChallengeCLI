"""Actual API token usage, durable totals and the inline TUI; no paid requests."""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Event
from unittest.mock import patch

import httpx

from fitagent.domain import validate_profile
from fitagent.provider import ModelClient
from fitagent.service import FitnessService
from fitagent.storage import Storage
from fitagent.tokens import api_usage, usage_text

NOW = datetime(2026, 11, 11, tzinfo=timezone.utc)


def fixture(directory):
    store = Storage(directory)
    client = ModelClient(
        "TEST_SECRET",
        "https://example.test/chat",
        "test-model",
        store.session_id(),
        lambda kind, details: store.event(kind, details, NOW),
    )
    service = FitnessService(store, client, clock=lambda: NOW)
    service.save(validate_profile(180, 80, "мужской", "1996-01-01", "Стать сильнее", ""))
    return store, client, service


def reply(input_tokens=100, output_tokens=20, **changes):
    data = {
        "choices": [{"message": {"content": "Ответ"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "prompt_tokens_details": {"cached_tokens": 80},
        },
    }
    data.update(changes)
    return httpx.Response(200, json=data)


def assert_error(callback):
    try:
        callback()
    except ValueError:
        return
    raise AssertionError("Expected a safe API error")


def test_totals_cover_all_purposes_restart_and_more_than_visible_logs():
    with tempfile.TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        with patch("fitagent.provider.httpx.Client") as factory:
            transport = factory.return_value.__enter__.return_value
            for purpose, incoming, outgoing in (
                ("goal_assessment", 100, 10),
                ("summarization", 200, 20),
                ("answer", 300, 30),
            ):
                transport.post.return_value = reply(incoming, outgoing)
                client.generate([], None, purpose)
        for _ in range(210):
            store.event("profile_check", {"due": False}, NOW)
        assert "api_usage" not in store.logs()
        report = Storage(directory).token_usage()
        assert report == {
            "requests": 3,
            "incomplete_requests": 0,
            "last_answer": {"input_tokens": 300, "output_tokens": 30},
            "input_tokens": 600,
            "output_tokens": 60,
            "total_tokens": 660,
        }
        service.clear()
        empty = Storage(directory).token_usage()
        assert empty["requests"] == 0
        assert empty["total_tokens"] == 0
        assert empty["last_answer"] is None


def test_overlapping_calls_of_same_purpose_are_paired_even_when_completed_out_of_order():
    with tempfile.TemporaryDirectory() as directory:
        store, client, _ = fixture(directory)
        started, release = Event(), Event()

        def post(url, *, headers, json):
            if json["messages"][0]["content"] == "Первый":
                started.set()
                assert release.wait(5)
                return reply(100, 10)
            return reply(200, 20)

        with patch("fitagent.provider.httpx.Client") as factory:
            factory.return_value.__enter__.return_value.post.side_effect = post
            with ThreadPoolExecutor(max_workers=2) as executor:
                first = executor.submit(
                    client.generate, [{"role": "user", "content": "Первый"}], None, "answer"
                )
                try:
                    assert started.wait(5)
                    client.generate([{"role": "user", "content": "Второй"}], None, "answer")
                    partial = store.token_usage()
                    assert partial["requests"] == 2 and partial["incomplete_requests"] == 1
                finally:
                    release.set()
                first.result(timeout=5)

        report = Storage(directory).token_usage(include_history=True)
        assert report["requests"] == 2 and report["incomplete_requests"] == 0
        assert report["total_tokens"] == 330
        assert [entry["total_tokens"] for entry in report["history"]] == [110, 330]
        assert report["last_answer"] == {"input_tokens": 200, "output_tokens": 20}


@patch.dict("fitagent.inference.circuits", clear=True)
def test_missing_partial_failed_and_pending_statistics_are_not_zero():
    with tempfile.TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        with patch("fitagent.provider.httpx.Client") as factory:
            transport = factory.return_value.__enter__.return_value
            transport.post.return_value = reply(usage=None)
            client.generate([], None, "answer")
            report = store.token_usage()
            assert report["last_answer"] == {"input_tokens": None, "output_tokens": None}
            assert report["total_tokens"] is None
            assert report["input_tokens"] is None
            assert "нет данных" in usage_text(report)
            transport.post.return_value = reply(usage={"prompt_tokens": 150})
            client.generate([], None, "answer")
            transport.post.return_value = httpx.Response(500, text="TEST_SECRET")
            assert_error(lambda: client.generate([], None, "answer"))
        store.event("api_request", {"purpose": "answer"}, NOW)
        report = store.token_usage()
        assert report["requests"] == report["incomplete_requests"] == 5
        assert report["input_tokens"] == report["total_tokens"] == 150
        assert report["output_tokens"] is None
        assert report["last_answer"]["input_tokens"] is None
        assert "без полной статистики: 5" in usage_text(report)
        assert "TEST_SECRET" not in store.logs()


@patch.dict("fitagent.inference.circuits", clear=True)
def test_usage_is_counted_before_rejecting_bad_answers():
    with tempfile.TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        with patch("fitagent.provider.httpx.Client") as factory:
            transport = factory.return_value.__enter__.return_value
            for choices in (
                [{"message": {"content": "обрезано"}, "finish_reason": "length"}],
                [{"message": {"content": " "}}],
                [],
            ):
                transport.post.return_value = reply(choices=choices)
                assert_error(lambda: client.generate([], None, "answer"))
        report = store.token_usage()
        assert report["requests"] == 3
        assert report["incomplete_requests"] == 0
        assert report["total_tokens"] == 360


def test_new_request_does_not_reuse_previous_answer_usage():
    with tempfile.TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        with patch("fitagent.provider.httpx.Client") as factory:
            transport = factory.return_value.__enter__.return_value
            transport.post.return_value = reply()
            client.generate([], None, "answer")
            client.generate([], None, "goal_assessment")
        assert store.token_usage()["last_answer"] == {"input_tokens": 100, "output_tokens": 20}
        store.event("api_request", {"purpose": "answer"}, NOW)
        pending = store.token_usage()
        assert pending["last_answer"] == {"input_tokens": None, "output_tokens": None}
        assert pending["total_tokens"] == 240
        store.event(
            "api_usage", {"purpose": "answer", "input_tokens": 200, "output_tokens": 40}, NOW
        )
        complete = store.token_usage()
        assert complete["last_answer"] == {"input_tokens": 200, "output_tokens": 40}
        assert complete["requests"] == 3 and complete["incomplete_requests"] == 0
        assert complete["total_tokens"] == 480


def test_legacy_usage_and_invalid_numbers():
    with tempfile.TemporaryDirectory() as directory:
        store = Storage(directory)
        store.event("api_usage", {"purpose": "answer", "input_tokens": 10, "output_tokens": 0}, NOW)
        report = store.token_usage()
        assert report["requests"] == 1 and report["total_tokens"] == 10
        assert report["last_answer"]["output_tokens"] == 0
    for invalid in (None, -1, True, "100", 1.5, [], {"secret": "DO_NOT_LOG"}):
        counts = api_usage({"usage": {"prompt_tokens": invalid, "completion_tokens": invalid}})
        assert counts["input_tokens"] is None and counts["output_tokens"] is None
    for invalid in (None, [], "DO_NOT_LOG", 1):
        assert api_usage({"usage": invalid})["input_tokens"] is None
        assert api_usage(invalid)["output_tokens"] is None
    assert api_usage({"usage": {"prompt_cache_hit_tokens": 12}})["cached_tokens"] == 12


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    )
