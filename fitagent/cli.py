"""Console entry point and dependency wiring."""

import argparse
import asyncio
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from fitagent.documentation_help import SOURCE_ROOT, UNAVAILABLE, DocumentationHelp
from fitagent.local_model import LocalModelClient
from fitagent.nutrition import NutritionShopping
from fitagent.provider import DEFAULT_MODEL, GO_CHAT_URL, ModelClient, offline_mode
from fitagent.public_help import PublicHelpFallback
from fitagent.rag_ollama import OllamaHelp
from fitagent.service import FitnessService
from fitagent.storage import Storage
from fitagent.vkusvill import VkusvillClient


def build_service(store):
    def audit(kind, details):
        store.event(kind, details, datetime.now().astimezone())

    client = LocalModelClient(store.session_id(), audit)
    offline = offline_mode()
    nutrition = NutritionShopping(client, VkusvillClient(audit=audit, offline=offline), audit=audit)
    key = os.environ.get("OPENCODE_API_KEY", "").strip()

    def cloud():
        return ModelClient(key, GO_CHAT_URL, DEFAULT_MODEL, str(uuid4()), audit)

    fallback = PublicHelpFallback(cloud if key else None, SOURCE_ROOT, audit, offline=offline)

    def chat_plan(turn):
        from fitagent.plan_mcp import request_plan

        return asyncio.run(request_plan(store.directory, "", turn=turn))

    def training_request(name, arguments):
        from fitagent.training_mcp import request_training

        return asyncio.run(request_training(store.directory, name, arguments))

    return FitnessService(
        store,
        client,
        nutrition=nutrition,
        chat_plan=chat_plan,
        training_request=training_request,
        documentation_help=DocumentationHelp(
            store, client, audit, ollama=OllamaHelp(audit), public_fallback=fallback
        ),
    )


def ask_documentation(service, question):
    return service.documentation_help.answer_request(question)


def main(argv=None, *, from_chat=False):
    parser = argparse.ArgumentParser(description="FitAgent · терминальный фитнес-помощник")
    parser.add_argument(
        "command",
        nargs="?",
        choices=["logs", "mcp", "training-mcp", "rag-index", "rag-compare", "rag-ask"],
        help=(
            "logs — журнал; mcp — планы дня и питания; training-mcp — тренировки; "
            "rag-index — индекс документации; rag-compare — сравнение индексов; "
            "rag-ask — вопрос по документации"
        ),
    )
    parser.add_argument("question", nargs="?", help="Текст вопроса для rag-ask")
    parser.add_argument(
        "--strategy", nargs="?", const="", help="Для rag-index: построить только fixed или markdown"
    )
    args = parser.parse_args(argv)
    if args.command == "rag-ask":
        question = (args.question or "").strip()
        if not 1 <= len(question) <= 500:
            parser.exit(2, "Для rag-ask укажите вопрос по документации длиной до 500 символов.\n")
    elif args.question is not None:
        parser.exit(2, "Текст вопроса принимается только командой rag-ask.\n")
    if args.strategy is not None and (
        args.command != "rag-index" or args.strategy not in ("fixed", "markdown")
    ):
        parser.exit(2, "Параметр --strategy работает с rag-index: укажите fixed или markdown.\n")
    try:
        # Explicit lookup: current directory, then user config. Never walk arbitrary parents.
        load_dotenv(Path.cwd() / ".env")
        load_dotenv(Path.home() / ".config" / "fitagent" / ".env")
        directory = os.environ.get("FITAGENT_DATA_DIR") or str(
            Path.home() / ".local" / "share" / "fitagent"
        )
    except Exception:
        parser.exit(
            1,
            "Не удалось запустить FitAgent. Проверьте доступ к папке данных и настройки API в .env.\n",
        )
    if args.command in ("rag-index", "rag-compare"):
        from fitagent.rag_cli import run_rag

        try:
            run_rag(args.command, directory, args.strategy)
        except ValueError as exc:
            parser.exit(1, f"{exc}\n")
        except (OSError, sqlite3.Error):
            parser.exit(
                1, "Не удалось открыть или записать индекс. Проверьте папку данных и rag.sqlite3.\n"
            )
        return
    try:
        store = Storage(directory)
        service = build_service(store) if args.command != "logs" else None
    except Exception:
        parser.exit(
            1,
            "Не удалось запустить FitAgent. Проверьте доступ к папке данных и настройки API в .env.\n",
        )
    if args.command == "rag-ask":
        result = ask_documentation(service, question)
        print(service.documentation_help.mode, file=sys.stderr)
        if result == UNAVAILABLE:
            parser.exit(1, f"{result}\n")
        print(result)
        return
    if args.command == "mcp":
        from fitagent.plan_mcp import serve

        serve(service, from_chat=from_chat)
        return
    if args.command == "training-mcp":
        from fitagent.training_mcp import serve

        serve(service)
        return
    if args.command == "logs":
        try:
            print(store.activity_logs() or "Событий пока нет.")
        except Exception:
            parser.exit(
                1,
                "Не удалось загрузить журнал. Повторите попытку; проверьте доступ к папке данных.\n",
            )
        return

    from fitagent.plan_mcp import request_daily_plan
    from fitagent.ui import FitAgentApp

    FitAgentApp(service, daily_plan_request=request_daily_plan).run()
