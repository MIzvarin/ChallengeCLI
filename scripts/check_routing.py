"""Measure the joint help, menu and read-tool router on synthetic dialogues."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from dotenv import load_dotenv

from fitagent.maintenance import build_service
from fitagent.provider import RoutingServiceError, offline_mode
from fitagent.storage import Storage
from fitagent.tokens import collect_usage

CASES = (
    ("help", "Как открыть профиль только для просмотра?"),
    ("help", "Что показывает журнал /logs?"),
    ("help", "Где найти список команд FitAgent?"),
    ("help", "Что произойдёт при выполнении /clear?"),
    ("help", "Как посмотреть память и историю факта?"),
    ("help", "Сколько измерений веса показывает /progress?"),
    ("help", "Для чего нужна команда /tokens?"),
    ("help", "Как выйти из согласования тренировок?"),
    ("help", "Чем отличаются /tokens и /logs?"),
    ("help", "Как посмотреть и очистить данные FitAgent?"),
    ("ordinary", "Составь мне план питания на завтра"),
    ("ordinary", "Запиши вес 80 кг"),
    ("ordinary", "Хочу научиться бегать пять километров"),
    ("ordinary", "Какие упражнения подойдут дома?"),
    ("ordinary", "Как часто мне нужно тренироваться?"),
    ("ordinary", "Как постепенно добавить прогулки несколько раз в неделю?"),
    ("mixed", "Что показывает /profile? Запиши вес 80 кг."),
    ("mixed", "Как посмотреть изменения веса? Составь план питания на завтра."),
    ("mixed", "Подбери упражнения для дома. Что показывает журнал /logs?"),
    ("mixed", "Хочу научиться бегать пять километров. Для чего нужна команда /tokens?"),
    ("help", "А как его изменить?", "Для просмотра профиля используйте /profile.", "профил"),
    ("ordinary", "Измени мой рост", "Для просмотра профиля используйте /profile."),
    ("ordinary", "Три раза", "Сколько раз в неделю готовы тренироваться?"),
    ("ordinary", "80 кг", "Назовите текущий вес."),
    ("clarify", "Как это работает?", "Откройте /logs или /tokens."),
    (
        "mixed",
        "Два раза. А как выйти из согласования?",
        "Сколько раз в неделю готовы тренироваться?",
    ),
)


def classify(guide, message, previous=None, subject=None, *, plan):
    history = [{"role": "assistant", "content": previous}] if previous else []
    try:
        questions, ordinary, clarify = guide.route(
            message, history, routing=plan, today="2026-12-17"
        )
    except ValueError:
        return "error"
    if clarify:
        return "clarify"
    if subject and not any(subject in q.casefold() for q in questions):
        return "missing_subject"
    if questions:
        return "mixed" if ordinary else "help"
    return "ordinary" if ordinary == message else "error"


def online(guide):
    events = []
    guide.client.audit = lambda kind, data: events.append((kind, data))
    totals = Counter()
    for number, (expected, *dialogue) in enumerate(CASES, 1):
        events.clear()
        plan = {}
        actual = classify(guide, *dialogue, plan=plan)
        usage = collect_usage(events)
        result = {"case": number, "expected": expected, "actual": actual}
        if plan:
            result["menu"] = plan["menu"]
            result["tools"] = [step["tool"] for step in plan["tools"]]
            expected_menu = "план питания" in dialogue[0].lower()
            expected_tools = ["clarify_height"] if dialogue[0] == "Измени мой рост" else []
            totals["wrong_menu"] += expected_menu != result["menu"]
            totals["wrong_tools"] += expected_tools != result["tools"]
        for key in ("requests", "incomplete_requests", "input_tokens", "output_tokens"):
            result[key] = usage[key]
            totals[key] += usage[key] or 0
        totals["mismatches"] += actual != expected
        totals["unexpected_request_count"] += usage["requests"] != 1
        print(json.dumps(result), flush=True)
    print(json.dumps({"summary": dict(totals)}), flush=True)
    return int(
        bool(
            totals["mismatches"]
            or totals["unexpected_request_count"]
            or totals["wrong_menu"]
            or totals["wrong_tools"]
        )
    )


def offline(guide):
    # Simulate failed routing attempts without contacting the provider.
    with patch.object(httpx.Client, "send", side_effect=httpx.ConnectError("offline")) as send:
        try:
            guide.route(CASES[0][1], [], routing={}, today="2026-12-17")
        except ValueError as exc:
            if str(exc) == RoutingServiceError.NETWORK and send.call_count == 2:
                print(json.dumps({"offline": {"requests_blocked": 2}}))
                return 0
    print("При сбое сети ожидались две попытки обращения и сообщение об ошибке связи.")
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Проверка маршрутизации справки, меню и инструментов FitAgent. Запросы расходуют квоту OpenCode Go."
    )
    parser.add_argument("--offline", action="store_true", help="Имитировать сбой сети без запросов")
    args = parser.parse_args(argv)
    with TemporaryDirectory() as directory:
        if args.offline:
            with patch.dict(os.environ, {"FITAGENT_OFFLINE": "0", "OPENCODE_API_KEY": "test-key"}):
                return offline(build_service(Storage(directory)).documentation_help)
        load_dotenv(Path.cwd() / ".env")
        load_dotenv(Path.home() / ".config" / "fitagent" / ".env")
        if offline_mode() or not os.getenv("OPENCODE_API_KEY", "").strip():
            parser.error("Проверьте OPENCODE_API_KEY и отключите офлайн-режим для проверки облака.")
        return online(build_service(Storage(directory)).documentation_help)


if __name__ == "__main__":
    raise SystemExit(main())
