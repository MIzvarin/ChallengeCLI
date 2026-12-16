"""Private replies, daily boundaries and deduplication of threshold incidents."""

import os
import runpy
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

import httpx

from fitagent import monitor_bot as bot

NOW = datetime(2026, 12, 16, 10, tzinfo=bot.MSK)
BASE = dict(requests=5, errors=1, p95_ms=30000, usd=3.99)


def test_pair():
    owner = runpy.run_path(str(Path(__file__).parents[1] / "deploy/pair-monitor.py"))["owner"]

    def msg(uid, text):
        return {
            "message": {"chat": {"type": "private", "id": uid}, "from": {"id": uid}, "text": text}
        }

    assert owner([msg(1, "/pair"), msg(1, "abc")], "abc") == 1
    for updates in ([msg(1, "/pair"), msg(2, "abc")], [msg(1, "/pair abc"), msg(2, "/pair abc")]):
        with unittest.TestCase().assertRaises(SystemExit):
            owner(updates, "abc")


def test_thresholds():
    state = {}
    with patch.object(bot, "send") as send:
        bot.alerts(state, BASE, NOW)
        send.assert_not_called()
        for _ in range(2):
            bot.alerts(state, dict(BASE, requests=1, p95_ms=30001, usd=4), NOW)
        assert send.call_count == 3
        bot.alerts(state, dict(BASE, usd=5), NOW)
        assert send.call_count == 4
        bot.alerts(state, dict(BASE, usd=5), NOW + timedelta(days=1))
        assert send.call_count == 5
        bot.alerts(state, dict(BASE, requests=4), NOW + timedelta(days=1))
        assert send.call_count == 6


def test_daily():
    state = {"started": True}
    with (
        patch.object(bot, "send") as send,
        patch.object(bot, "report", return_value="отчёт") as report,
        patch.object(bot, "checks", return_value=BASE),
        patch.object(bot, "health", side_effect=[False, False, False, True]),
    ):
        bot.tick(state, NOW - timedelta(seconds=1))
        send.assert_not_called()
        bot.tick(state, NOW)
        bot.tick(state, NOW + timedelta(minutes=1))
        assert send.call_count == 2
        midnight = NOW.replace(hour=0)
        report.assert_called_once_with(midnight - timedelta(days=1), midnight)
        bot.tick(state, NOW + timedelta(minutes=2))
        assert send.call_count == 3


def test_owner_only():
    with (
        patch.dict(os.environ, TELEGRAM_CHAT_ID="7"),
        patch.object(bot, "answer", return_value="ответ") as answer,
        patch.object(bot, "send") as send,
    ):
        replies = []
        for kind, chat, user in [
            ("group", 7, 7),
            ("private", 7, 4),
            ("private", 1, 1),
            ("private", 7, 7),
        ]:
            reply = bot.respond(
                {"chat": {"type": kind, "id": chat}, "from": {"id": user}, "text": "вопрос"}, NOW
            )
            replies.append(reply)
        answer.assert_called_once_with("вопрос", NOW)
        assert replies == [None, None, None, "ответ"]
        send.assert_not_called()


def update(uid, question="вопрос"):
    return {
        "update_id": uid,
        "message": {"chat": {"type": "private", "id": 7}, "from": {"id": 7}, "text": question},
    }


@patch.dict(
    os.environ,
    TELEGRAM_CHAT_ID="7",
    TELEGRAM_BOT_TOKEN="test-token",
    TELEGRAM_OFFSET_TIME="1000000",
    TELEGRAM_OFFSET="1",
)
def test_delivery_survives_restart():
    with (
        TemporaryDirectory() as directory,
        patch.object(bot, "STATE", Path(directory)),
        patch.object(bot, "time", return_value=1000) as clock,
        patch.object(bot, "telegram", side_effect=[[update(9), update(10, "/help")], []]) as api,
        patch.object(bot, "answer", return_value="ответ") as answer,
        patch.object(bot, "send", side_effect=[TimeoutError(), None, None]) as send,
    ):
        bot.poll_once(bot.inbox())
        assert bot.inbox()["offset"] == 11
        clock.return_value += 11
        bot.poll_once(bot.inbox())
        assert api.call_args.kwargs["offset"] == 11
        assert send.call_args_list == [call("ответ"), call(bot.HELP), call("ответ")]
        assert not bot.inbox()["pending"]
        answer.assert_called_once()


@patch.dict(
    os.environ,
    TELEGRAM_CHAT_ID="7",
    TELEGRAM_BOT_TOKEN="test-token",
    TELEGRAM_OFFSET_TIME="1000000",
    TELEGRAM_OFFSET="1",
)
def test_delivery_limits():
    for status, attempts in [(403, 1), (500, 3), (429, 3)]:
        response = httpx.Response(status, json={"parameters": {"retry_after": 60}})
        error = httpx.HTTPStatusError(
            "error", request=httpx.Request("POST", "https://example.org"), response=response
        )
        with (
            TemporaryDirectory() as directory,
            patch.object(bot, "STATE", Path(directory)),
            patch.object(bot, "time", return_value=1000) as clock,
            patch.object(bot, "telegram", return_value=[update(9)]),
            patch.object(bot, "answer", return_value="ответ") as answer,
            patch.object(bot, "send", side_effect=error) as send,
        ):
            bot.poll_once(bot.inbox())
            if status == 429:
                assert bot.inbox()["pending"][0]["after"] == 1060
            for _ in range(4):
                clock.return_value += 65
                bot.deliver(bot.inbox())
            assert send.call_count == attempts
            assert not bot.inbox()["pending"]
            answer.assert_called_once()


@patch.dict(
    os.environ,
    TELEGRAM_CHAT_ID="7",
    TELEGRAM_BOT_TOKEN="test-token",
    TELEGRAM_OFFSET_TIME="1000000",
    TELEGRAM_OFFSET="500",
)
def test_inactivity_and_legacy_cursor():
    with (
        TemporaryDirectory() as directory,
        patch.object(bot, "STATE", Path(directory)),
        patch.object(bot, "time", return_value=1000000) as clock,
        patch.object(bot, "telegram", side_effect=[[], [update(12, "/help")], []]) as api,
        patch.object(bot, "send") as send,
    ):
        bot.save("offset", 1000)
        os.utime(Path(directory) / "offset", (1000000, 1000000))
        bot.poll_once(bot.inbox())
        clock.return_value += 7 * 86400
        bot.poll_once(bot.inbox())
        bot.poll_once(bot.inbox())
        assert [c.kwargs["offset"] for c in api.call_args_list] == [500, 0, 13]
        send.assert_called_once_with(bot.HELP)


def test_budget_rollover():
    midnight = NOW.replace(hour=0)
    yesterday = midnight - timedelta(days=1)
    for before, final, expected in [(3.9, 4, "80%"), (4.5, 5, "100%"), (4.2, 4.9, None)]:
        state = {"started": True, "report": "2026-12-15"}
        with (
            patch.object(bot, "send") as send,
            patch.object(bot, "health", return_value=True),
            patch.object(
                bot,
                "checks",
                side_effect=[
                    dict(BASE, usd=before),
                    dict(BASE, usd=final),
                    dict(BASE, usd=4),
                    dict(BASE, usd=4),
                ],
            ) as checks,
        ):
            bot.tick(state, midnight - timedelta(seconds=10))
            send.reset_mock()
            bot.tick(state, midnight + timedelta(seconds=50))
            bot.tick(state, midnight + timedelta(seconds=110))
            assert checks.call_args_list[1] == call(yesterday, midnight)
            assert send.call_count == (2 if expected else 1)
            if expected:
                message = send.call_args_list[0].args[0]
                assert expected in message and "15.12.2026" in message
            assert "16.12.2026" in send.call_args.args[0]
            assert state["level"] == 4


def test_budget_retry_after_midnight():
    state = {"started": True, "day": "2026-12-15", "level": 4}
    midnight = NOW.replace(hour=0)
    with (
        patch.object(bot, "send") as send,
        patch.object(bot, "health", return_value=True),
        patch.object(
            bot, "checks", side_effect=[RuntimeError(), dict(BASE, usd=5), BASE]
        ) as checks,
    ):
        bot.tick(state, midnight)
        assert state["day"] == "2026-12-15"
        bot.tick(state, midnight + timedelta(minutes=1))
        assert checks.call_args_list[0] == checks.call_args_list[1]
        assert "100%" in send.call_args.args[0]
        assert state["level"] == 0


def test_inbox_isolation():
    for change in ({"TELEGRAM_CHAT_ID": "8"}, {"TELEGRAM_BOT_TOKEN": "new-token"}, {}):
        with (
            TemporaryDirectory() as directory,
            patch.object(bot, "STATE", Path(directory)),
            patch.dict(
                os.environ,
                TELEGRAM_CHAT_ID="7",
                TELEGRAM_BOT_TOKEN="test-token",
                TELEGRAM_OFFSET="1",
                TELEGRAM_OFFSET_TIME="1000",
            ),
            patch.object(bot, "send") as send,
            patch.object(bot, "telegram", return_value=[]) as api,
            patch.object(bot, "time", return_value=1100),
        ):
            old = bot.inbox()
            old.update(offset=99, pending=[{"text": "private", "after": 0, "attempts": 0}])
            if not change:
                old.pop("identity")
            bot.save("inbox", old)
            with patch.dict(os.environ, **change):
                bot.poll_once(bot.inbox())
                send.assert_not_called()
                assert api.call_args.kwargs["offset"] == 1
                saved = (Path(directory) / "inbox").read_text()
                assert (
                    "private" not in saved
                    and "test-token" not in saved
                    and "new-token" not in saved
                )


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
