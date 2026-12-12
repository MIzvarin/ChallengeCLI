"""Measure the 20 synthetic routing cases and exercise FitAgent without external sockets."""

import argparse
import asyncio
import errno
import json
import os
import socket
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from dotenv import load_dotenv
from textual.widgets import Static

from fitagent.cli import ask_documentation, build_service
from fitagent.documentation_help import NO_ANSWER, UNAVAILABLE
from fitagent.public_help import CLOUD_LABEL, OFFLINE_MODE
from fitagent.rag_ollama import ollama_index_path
from fitagent.storage import Storage
from fitagent.tokens import iter_usage
from fitagent.ui import FitAgentApp

PUBLIC = (
    ("simple", "/profile"),
    ("simple", "/logs"),
    ("simple", "/help"),
    ("simple", "/clear"),
    ("simple", "/memory"),
    ("simple", "/progress"),
    ("simple", "/tokens"),
    ("simple", "/training выход"),
    ("complex", "Чем отличаются /tokens и /logs?"),
    ("complex", "Как посмотреть память и историю факта?"),
    ("long_context", "Как посмотреть и очистить данные FitAgent?"),
    ("injected_validation_failure", "Чем отличаются /profile и /progress?"),
)
PRIVATE_HELP = (
    "Что делает /profile? У меня вымышленное заболевание «Кедр». Каталог нужен для профиля.",
    "Что показывает /logs? В моём примере есть вымышленное лекарство «Волна».",
    "Как открыть /memory? В примере личного журнала указано имя Синтетический Пользователь.",
    "Что показывает /tokens? " + "Длинное синтетическое примечание для личного журнала. " * 8,
)
PRIVATE_CHAT = (
    "Как часто мне нужно тренироваться?",
    "Как постепенно добавить прогулки несколько раз в неделю?",
    "Как отслеживать прогресс, если записываю продолжительность прогулок?",
    "Как устроить умеренную физическую активность, если у меня вымышленное ограничение «Кедр»?",
)
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def seed_profile(service):
    service.save(
        {
            "height": 180,
            "weight": 80,
            "sex": "мужской",
            "birth_date": "1996-01-01",
            "goal": "Стать активнее",
            "target": "",
        }
    )


def case(number, category, question, *, private=False, fitness=False):
    wire = Counter()
    send = httpx.Client.send

    def observe(client, request, *args, **kwargs):
        if request.method == "POST":
            if request.url.host in LOOPBACK:
                wire["local_bytes"] += len(request.content)
            else:
                assert not private, "Личный тестовый запрос выбрал внешний транспорт"
                assert request.url.host == "opencode.ai"
                wire["cloud_calls"] += 1
                wire["cloud_bytes"] += len(request.content)
        return send(client, request, *args, **kwargs)

    with TemporaryDirectory() as directory:
        store = Storage(directory)
        service = build_service(store)
        guide = service.documentation_help
        if fitness:
            seed_profile(service)
        local_answer = guide.answer

        def rejected(*args, **kwargs):
            local_answer(*args, **kwargs)
            return NO_ANSWER

        fault = (
            patch.object(guide, "answer", side_effect=rejected)
            if category == "injected_validation_failure"
            else nullcontext()
        )
        with patch.object(httpx.Client, "send", observe), fault:
            try:
                answer = (
                    service.answer(question) if fitness else ask_documentation(service, question)
                )
                outcome = "answered" if answer not in {UNAVAILABLE, NO_ANSWER} else "unanswered"
            except ValueError:
                answer, outcome = "", "error"
        with store.connect() as db:
            events = [
                (kind, json.loads(data))
                for kind, data in db.execute(
                    "SELECT kind, details FROM events WHERE kind IN ('api_request', 'api_usage') ORDER BY id"
                )
            ]
    usage = Counter()
    for event in iter_usage(events):
        purpose = event.get("purpose", "")
        if purpose == "help_embeddings":
            usage["embedding_input_tokens"] += event.get("input_tokens") or 0
        elif purpose == "help_rerank":
            usage["rerank_input_tokens"] += event.get("input_tokens") or 0
        else:
            usage["llm_input_tokens"] += event.get("input_tokens") or 0
            usage["llm_output_tokens"] += event.get("output_tokens") or 0
            usage["llm_calls_missing_usage"] += any(
                event.get(key) is None for key in ("input_tokens", "output_tokens")
            )
    return {
        "case": number,
        "category": category,
        "outcome": outcome,
        "answer_from_cloud": answer.startswith(CLOUD_LABEL),
        "private_input_bytes": len(question.encode()) if private else 0,
        "private_ollama_bytes": wire["local_bytes"] if private else 0,
        **wire,
        **usage,
    }


def online():
    cases = [(group, question, False, False) for group, question in PUBLIC]
    cases.extend(("private_help", question, True, False) for question in PRIVATE_HELP)
    cases.extend(("private_chat", question, True, True) for question in PRIVATE_CHAT)
    rows = []
    for number, (group, question, private, fitness) in enumerate(cases, 1):
        row = case(number, group, question, private=private, fitness=fitness)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    totals = Counter()
    for row in rows:
        totals["cloud_requests"] += bool(row.get("cloud_calls"))
        totals["local_only_requests"] += not row.get("cloud_calls", 0)
        totals["cloud_answers"] += row["answer_from_cloud"]
        totals["local_answers"] += row["outcome"] == "answered" and not row["answer_from_cloud"]
        totals["unanswered_or_error"] += row["outcome"] != "answered"
        for key in (
            "private_input_bytes",
            "private_ollama_bytes",
            "local_bytes",
            "cloud_bytes",
            "cloud_calls",
            "embedding_input_tokens",
            "rerank_input_tokens",
            "llm_input_tokens",
            "llm_output_tokens",
            "llm_calls_missing_usage",
        ):
            totals[key] += row.get(key, 0)
    print(json.dumps({"summary": dict(totals)}, ensure_ascii=False), flush=True)


async def visible_mode(service):
    async with FitAgentApp(service).run_test(size=(110, 30)) as pilot:
        assert OFFLINE_MODE in str(pilot.app.query_one("#model-mode", Static).render())


def offline():
    connect = socket.create_connection
    blocked = []

    def loopback_only(address, *args, **kwargs):
        if address[0] in LOOPBACK:
            return connect(address, *args, **kwargs)
        blocked.append(address[0])
        raise OSError(errno.ENETUNREACH, "В тестовом процессе отключена внешняя сеть")

    with (
        TemporaryDirectory() as directory,
        patch.object(socket, "create_connection", loopback_only),
        patch.dict(os.environ, {"FITAGENT_OFFLINE": "0", "OPENCODE_API_KEY": "offline-probe"}),
    ):
        service = build_service(Storage(directory))
        with patch.object(service.documentation_help, "answer", return_value=NO_ANSWER):
            assert ask_documentation(service, "/profile") == NO_ANSWER
        assert blocked and service.documentation_help.mode == OFFLINE_MODE
        seed_profile(service)
        answer = service.answer("Как часто мне нужно тренироваться?")
        assert answer.strip() and not answer.startswith(CLOUD_LABEL)
        asyncio.run(visible_mode(service))
    print(
        json.dumps(
            {
                "offline": {
                    "external_connections_blocked": len(blocked),
                    "local_answer": True,
                    "visible_mode": OFFLINE_MODE,
                }
            },
            ensure_ascii=False,
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Проверка локального режима и облачного резерва")
    parser.add_argument("--offline", action="store_true", help="Запретить внешние сокеты процесса")
    args = parser.parse_args(argv)
    load_dotenv(Path.cwd() / ".env")
    load_dotenv(Path.home() / ".config" / "fitagent" / ".env")
    data = os.environ.get("FITAGENT_DATA_DIR") or "~/.local/share/fitagent"
    os.environ.setdefault(
        "FITAGENT_OLLAMA_RAG_INDEX_PATH", str(ollama_index_path(Path(data).expanduser()))
    )
    if args.offline:
        offline()
    else:
        online()


if __name__ == "__main__":
    main()
