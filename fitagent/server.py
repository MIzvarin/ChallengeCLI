"""Per-account chat orchestration for network clients."""

import json
import os
from datetime import datetime
from pathlib import Path

from fitagent import daily_plan, training
from fitagent.deadline import time_budget
from fitagent.documentation_help import DocumentationHelp
from fitagent.domain import PROFILE_SEX_OPTIONS
from fitagent.goal_workflow import ACCEPT_PLAN
from fitagent.limits import TURNS
from fitagent.meal_plan import plan_from_context
from fitagent.nutrition import NutritionShopping
from fitagent.onboarding import FACT_FIELDS, validate_wake_time
from fitagent.operation_metrics import tool_attempt
from fitagent.plan_mcp import NAME as PLAN_NAME
from fitagent.plan_mcp import tool_call
from fitagent.postgres import PostgresStorage
from fitagent.provider import DEFAULT_MODEL, GO_CHAT_URL, ModelClient, offline_mode
from fitagent.provider_failure import raise_if_failed
from fitagent.service import FitnessService
from fitagent.tokens import usage_text
from fitagent.vkusvill import VkusvillClient

HELP = """**Команды FitAgent**

- /profile — посмотреть профиль. Для изменения опишите новые данные в чате.
- /progress — последние 30 измерений веса.
- /plan [условия] — программа питания. /plan последняя корзина — повторить ссылку.
- /training [условия] — программа тренировок. /training выход — закрыть согласование.
- /wake ЧЧ:ММ или /wake нет — установить или убрать время подъёма.
- /memory — факты. /memory history НОМЕР — журнал. /memory archive — архив целей.
- /memory edit НОМЕР текст и /memory delete НОМЕР — изменить или удалить обычный факт.
- /confirm НОМЕР и /cancel НОМЕР — принять или отменить изменение.
- /tokens и /logs — расход токенов и журнал активности.
- /clear — сразу удалить профиль, цели, память, журналы и переписку.

Планирование цели проходит проверку безопасности. Для принятия плана напишите «подтверждаю план».
Чтобы исправить ограничения или лекарства, сообщите об этом в чате.
Ответы не заменяют врача."""


def build_service(store):
    def audit(kind, details):
        store.event(kind, details, datetime.now().astimezone())

    client = ModelClient(
        os.getenv("OPENCODE_API_KEY", "").strip(),
        GO_CHAT_URL,
        DEFAULT_MODEL,
        store.session_id(),
        audit,
    )
    nutrition = NutritionShopping(
        client, VkusvillClient(audit=audit, offline=offline_mode()), audit=audit
    )
    index = Path(os.getenv("FITAGENT_INDEX_DIR", ".fitagent")) / "rag.sqlite3"
    service = FitnessService(
        store,
        client,
        nutrition=nutrition,
        assistant_tools=True,
        documentation_help=DocumentationHelp(store, client, audit, index_path=index),
    )

    def chat_plan(turn):
        with tool_attempt(PLAN_NAME):
            return plan_from_context(service, turn["payload"], turn["memory"], shop=turn["shop"])

    service.chat_plan = chat_plan
    return service


def saved_window(store, sid):
    with store.connect() as db:
        row = db.execute("SELECT value FROM chat_state WHERE key=?", (f"window:{sid}",)).fetchone()
    return json.loads(row[0]) if row else None


def is_today(window, now):
    return window is not None and window.get("day") == now.date().isoformat()


def restore(service, window):
    # A confirmation is valid only on the login session that saw the exact offer.
    if window["offer"]:
        service.workflow._shown_offer = tuple(window["offer"])
    training_chat = service.training_chat
    training_chat.draft_id = window["draft"]
    training_chat.ready = window["ready"]
    training_chat.last_reply = window["last_reply"]


def remember(service, sid):
    chat = service.training_chat
    window = dict(
        day=service.clock().date().isoformat(),
        offer=service.workflow._shown_offer,
        draft=chat.draft_id,
        ready=chat.ready,
        last_reply=chat.last_reply,
    )
    with service.store.connect(session=sid) as db:
        if db is None:
            return
        db.execute(
            "INSERT OR REPLACE INTO chat_state VALUES (?,?)",
            (f"window:{sid}", json.dumps(window, ensure_ascii=False)),
        )


def choices(service):
    onboarding = service.onboarding
    state = onboarding.state()
    if state:
        field = onboarding.next_field(state)
        if field == "sex":
            return list(PROFILE_SEX_OPTIONS)
        if field in FACT_FIELDS or field in {"target", "wake_time"}:
            return ["нет"]
        if field is None:
            return ["сохранить"]
        return []
    options = []
    if service.workflow._shown_offer:
        options.append(ACCEPT_PLAN)
    if service.training_chat.ready:
        options.append(training.ACCEPT)
    if service.training_chat.draft_id:
        options.append("/training выход")
    return options


def command(service, text):
    store = service.store
    name, _, argument = text.partition(" ")
    argument = argument.strip()
    if text == "/clear":
        service.clear()
        service.workflow._shown_offer = None
        service.start_chat()
    elif text == "/profile":
        return service.profile_text()
    elif text == "/help":
        return HELP
    elif text == "/progress":
        rows = store.weights()
        return (
            "\n".join(f"{r['confirmed_at'][:10]} — {r['weight']:g} кг" for r in rows)
            or "Измерений пока нет."
        )
    elif text == "/logs":
        return store.activity_logs() or "В журнале пока нет записей."
    elif text == "/tokens":
        return usage_text(store.token_usage())
    elif name == "/wake":
        if not service.current_profile():
            raise ValueError("Укажите время подъёма в ходе опроса в чате.")
        value = validate_wake_time(argument)
        store.set_wake_time(value)
        return f"Время подъёма — {value}." if value else "Сохранено, что время подъёма меняется."
    elif name == "/memory":
        return service.memory.command(text)
    elif name == "/plan":
        result = tool_call(service, {"requirements": argument})
        if result["isError"]:
            raise_if_failed()
        if result["isError"] or argument.casefold() == "последняя корзина":
            return result["content"][0]["text"]
    elif name.startswith("/") and name not in {"/confirm", "/cancel", "/training"}:
        raise ValueError("Неизвестная команда. Список команд доступен по /help.")
    else:
        service.chat(text)


def snapshot(service):
    store = service.store
    messages = []
    for row in store.chat_messages(now=service.clock()):
        content = row["content"]
        if row["status"] == "outdated_daily_plan":
            content = "**План устарел.**\n\n" + content
        notice = {
            "pending": "Запрос ещё не завершён.",
            "failed": "Ответ не получен. При необходимости отправьте вопрос ещё раз.",
        }.get(row["status"])
        if notice:
            content += "\n\n" + notice
        action = {
            "switch": "Новая тема",
            "resume": "Возвращаемся к теме",
            "detour": "Короткое отступление",
            "mixed": "Связанные темы",
        }.get(row["topic_action"])
        if action and row["topic_title"]:
            messages.append(dict(role="assistant", content=action + ": " + row["topic_title"]))
        messages.append(dict(role=row["role"], content=content))
    report = store.token_usage(include_history=True)
    return {
        "messages": messages,
        "profile": service.profile_text(),
        "profile_ready": bool(service.current_profile()),
        "progress": [
            dict(date=r["confirmed_at"][:10], weight=r["weight"]) for r in store.weights()
        ],
        "logs": store.activity_logs().splitlines(),
        "tokens": dict(
            input=report["input_tokens"],
            output=report["output_tokens"],
            total=report["total_tokens"],
            points=[
                None if point["incomplete"] else point["total_tokens"]
                for point in report["history"]
            ],
        ),
        "choices": choices(service),
    }


@time_budget(None)
def daily_task(uid, session):
    store = PostgresStorage(uid)
    try:
        with TURNS.slot(("daily", uid)) as status:
            if status == "busy":
                # Another opening already queued this account's plan.
                return
            if status == "wait":
                service = build_service(store)
                if service.client.session_id != session:
                    return
                result = tool_call(service, {}, name=daily_plan.NAME)
                if not result["isError"]:
                    return
                failure = result["content"][0]["text"]
            else:
                failure = (
                    "Из-за высокой нагрузки не удалось подготовить план на сегодня. "
                    "Откройте чат ещё раз через минуту."
                )
    except Exception:
        # Never pass provider or driver errors to the chat.
        failure = daily_plan.ERROR
    try:
        now = datetime.now().astimezone()
        with store.connect():
            if store.session_id() == session and store.daily_plan_status(now) == "missing":
                store.message("assistant", failure, now, "control", session=session)
    except Exception:
        # The database may itself be unavailable. Reopening checks for a missing plan.
        return


def _schedule_daily(service, tasks):
    store = service.store
    if service.current_profile() and store.daily_plan_status(service.clock()) == "missing":
        tasks.add_task(daily_task, store.account_id, service.client.session_id)


def poll(store, sid, tasks=None):
    # Read a consistent view while another request is waiting for the model.
    with store.connect():
        window = saved_window(store, sid)
        if not is_today(window, datetime.now().astimezone()):
            return None
        service = build_service(store)
        restore(service, window)
        if tasks is not None:
            _schedule_daily(service, tasks)
        return snapshot(service)


def handle(store, sid, tasks, text=None):
    service = build_service(store)
    window = saved_window(store, sid)
    first = not is_today(window, service.clock())
    if window:
        restore(service, window)
    had_profile = bool(service.current_profile())
    if first:
        if not text or not had_profile:
            service.start_chat()
        if had_profile and service.due():
            store.message(
                "assistant",
                "Если режим или цель изменились, сообщите об этом в чате.",
                service.clock(),
                "control",
            )
            service.defer()
    if text:
        reply = command(service, text)
        if reply:
            store.save_exchange(service.client.session_id, text, reply, service.clock(), "control")
    if first or text:
        remember(service, sid)
    schedule = (
        first or not had_profile or (text and text.casefold() in {training.ACCEPT, ACCEPT_PLAN})
    )
    if schedule:
        _schedule_daily(service, tasks)
    return snapshot(service)
