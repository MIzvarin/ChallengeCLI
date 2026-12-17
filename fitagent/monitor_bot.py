"""Private Telegram reporting and independent minute checks for FitAgent."""

import hashlib
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Thread
from time import monotonic, sleep, time

import httpx

from fitagent.monitor_queries import checks, summary
from fitagent.monitor_questions import answer, health

MSK = timezone(timedelta(hours=3))
STATE = Path("/state")
LOG = logging.getLogger(__name__)
HELP = """Мониторинг FitAgent
/today — с полуночи по Москве
/report — предыдущие сутки
/status — доступность API
Можно спросить «Какие запросы были самыми дорогими за последние 3 часа?»
История доступна за 10 дней. Не отправляйте пароли и персональные данные."""


def telegram(method, **params):
    url = "https://api.telegram.org/bot" + os.environ["TELEGRAM_BOT_TOKEN"] + "/" + method
    response = httpx.post(url, json=params, timeout=35, trust_env=False)
    response.raise_for_status()
    result = response.json()
    if not result["ok"]:
        raise RuntimeError
    return result["result"]


def send(text):
    telegram("sendMessage", chat_id=int(os.environ["TELEGRAM_CHAT_ID"]), text=text[:3900])


def save(name, value):
    temp = STATE / (name + ".tmp")
    temp.write_text(json.dumps(value))
    temp.replace(STATE / name)


def load(name, default):
    path = STATE / name
    return json.loads(path.read_text()) if path.exists() else default


def report(start, end):
    d = summary(start, end)
    count = d["requests"]
    share = f"{d['errors'] / count:.1%}" if count else "нет запросов"
    lines = [
        f"FitAgent · {start:%d.%m %H:%M} – {end:%d.%m %H:%M} МСК",
        f"Оценка по моделям ${d['usd']:.8f} из $5 · токенов {d['tokens']}",
        f"Запросов {count}, ошибок {d['errors']} ({share})",
        f"Ошибок LLM {d['llm_errors']}, инструментов {d['tool_errors']}, повторов {d['retries']}",
    ]
    if count:
        lines.append(f"P95 ответа агента {d['p95_ms'] / 1000:.2f} с")
    if d["missing"]:
        lines.append(f"Вызовов без оценки стоимости {d['missing']}. Сумма неполная.")
    for key, title in (("expensive", "Самые дорогие запросы"), ("slow", "Самые медленные запросы")):
        lines.extend(["", title, *(d[key] or ["Нет данных."])])
    return "\n".join(lines)


def alerts(state, values, now):
    count, errors = values["requests"], values["errors"]
    conditions = {
        "errors": (
            errors * 5 > count,
            f"За 5 минут ошибок {errors} из {count} ({errors / max(1, count):.1%}). Порог 20%.",
        ),
        "slow": (
            values["p95_ms"] > 30000,
            f"P95 за 5 минут вырос до {values['p95_ms'] / 1000:.1f} с. Порог 30 с.",
        ),
    }
    for key, (active, message) in conditions.items():
        if active and not state.get(key):
            send("⚠️ FitAgent · " + message)
        state[key] = active
    budget(state, values["usd"], now)


def budget(state, usd, when):
    day = when.date().isoformat()
    previous = state.get("level", 0) if state.get("day") == day else 0
    level = 5 if usd >= 5 else 4 if usd >= 4 else 0
    if level > previous:
        send(
            f"⚠️ FitAgent · достигнуто {level * 20}% бюджета. "
            f"С учётом резерва за {when:%d.%m.%Y} МСК ${usd:.6f} из $5."
        )
    state.update(day=day, level=max(previous, level))


def tick(state, now):
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    state["failed"] = 0 if health() else state.get("failed", 0) + 1
    if state["failed"] >= 2 and not state.get("offline"):
        send("🔴 FitAgent · API не отвечает две проверки подряд.")
        state["offline"] = True
    if not state["failed"] and state.get("offline"):
        send("🟢 FitAgent · API снова доступен.")
        state["offline"] = False
    try:
        today = midnight.date().isoformat()
        if state.setdefault("day", today) != today:
            yesterday = midnight - timedelta(days=1)
            final = checks(yesterday, midnight)
            budget(state, final["usd"], yesterday)
            state.update(day=today, level=0)
        values = checks(midnight, now)
    except RuntimeError:
        if not state.get("unavailable"):
            send(
                "⚠️ FitAgent · Grafana не вернула метрики. Проверка расходов и ошибок приостановлена."
            )
            state["unavailable"] = True
        return
    state["unavailable"] = False
    alerts(state, values, now)
    day = now.date().isoformat()
    if not state.get("started"):
        send(HELP + "\n\n" + report(midnight, now))
        state["started"] = True
        if now.hour >= 10:
            state["report"] = day
    if now.hour >= 10 and state.get("report") != day:
        send(report(midnight - timedelta(days=1), midnight))
        state["report"] = day


def watch():
    state = load("watch", {})
    while True:
        started = monotonic()
        try:
            tick(state, datetime.now(MSK))
        except Exception:
            LOG.warning("Не удалось выполнить проверку или доставить отчёт. Повтор через минуту.")
        save("watch", state)
        sleep(max(0, 60 - (monotonic() - started)))


def respond(message, now):
    owner = int(os.environ["TELEGRAM_CHAT_ID"])
    chat = message.get("chat", {})
    if (
        chat.get("type") != "private"
        or chat.get("id") != owner
        or message.get("from", {}).get("id") != owner
    ):
        return
    text = message.get("text", "").strip()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if text in ("/start", "/help", "") or text.startswith("/pair"):
        return HELP
    if text == "/status":
        return "API FitAgent доступен." if health() else "API FitAgent не отвечает."
    if text in ("/today", "/report"):
        try:
            if text == "/today":
                return report(midnight, now)
            return report(midnight - timedelta(days=1), midnight)
        except Exception:
            return "Не удалось получить метрики. Повторите запрос через минуту."
    return answer(text, now)


def inbox():
    # A legacy cursor or pending reply cannot prove which chat it belongs to.
    identity = hashlib.sha256(
        (os.environ["TELEGRAM_BOT_TOKEN"] + "\0" + os.environ["TELEGRAM_CHAT_ID"]).encode()
    ).hexdigest()
    saved = load("inbox", None)
    if saved is not None and saved.get("identity") == identity:
        return saved
    fresh = {
        "identity": identity,
        "offset": int(os.environ["TELEGRAM_OFFSET"]),
        "last": int(os.getenv("TELEGRAM_OFFSET_TIME", "0")),
        "pending": [],
    }
    save("inbox", fresh)
    return fresh


def deliver(state):
    for item in state["pending"][:]:
        if item["after"] > time():
            continue
        try:
            send(item["text"])
        except Exception as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else 0
            permanent = 400 <= status < 500 and status not in (408, 429)
            item["attempts"] += 1
            if not permanent and item["attempts"] < 3:
                delay = 10 * item["attempts"]
                if status == 429:
                    try:
                        delay = max(delay, int(exc.response.json()["parameters"]["retry_after"]))
                    except (ValueError, KeyError, TypeError):
                        pass
                item["after"] = time() + delay
                save("inbox", state)
                continue
            LOG.warning("Telegram не принял ответ. Доставка прекращена.")
        state["pending"].remove(item)
        save("inbox", state)


def poll_once(state):
    deliver(state)
    # Telegram keeps messages for up to 24 hours and may randomize IDs after a week.
    # Stop advancing the old cursor a day early, including across long polling.
    offset = state["offset"] if time() - state["last"] < 6 * 86400 - 20 else 0
    updates = telegram(
        "getUpdates",
        offset=offset,
        timeout=5 if state["pending"] else 20,
        allowed_updates=["message"],
    )
    for update in updates:
        message = update.get("message", {})
        result = respond(message, datetime.now(MSK))
        if result:
            state["pending"].append({"text": result, "attempts": 0, "after": 0})
        state["offset"] = update["update_id"] + 1
        state["last"] = message.get("date", time())
        # Persist answer and cursor together before the first delivery attempt.
        save("inbox", state)
        deliver(state)


def poll():
    state = inbox()
    while True:
        try:
            poll_once(state)
        except Exception:
            LOG.warning("Не удалось обработать сообщение Telegram. Повтор через 10 секунд.")
            sleep(10)


if __name__ == "__main__":
    logging.getLogger("httpx").disabled = True
    Thread(target=poll, daemon=True).start()
    watch()
