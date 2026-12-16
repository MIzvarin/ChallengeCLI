"""Bind exactly one Telegram private chat, removing the one-use secret after success."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time
from urllib.request import urlopen


def pending(token):
    offset = 0
    while True:
        url = f"https://api.telegram.org/bot{token}/getUpdates?limit=100&offset={offset}"
        with urlopen(url, timeout=15) as result:
            page = json.load(result)["result"]
        for update in page:
            if update["update_id"] < offset:
                raise ValueError
            yield update
            offset = update["update_id"] + 1
        if len(page) < 100:
            return


def owner(updates, code, *, candidate=None, remember=None):
    awaiting_code = set()
    matched = False
    for update in updates:
        msg = update.get("message", {})
        chat = msg.get("chat", {})
        uid = chat.get("id")
        if chat.get("type") != "private" or uid != msg.get("from", {}).get("id") or not uid:
            continue
        words = msg.get("text", "").split()
        if words == ["/pair", code] or (uid in awaiting_code and words == [code]):
            if candidate and candidate != uid:
                if remember:
                    remember(None)
                raise SystemExit("Код использован в разных чатах. Создайте новый код привязки.")
            if not candidate and remember:
                remember(uid)
            candidate = uid
            matched = True
        if words == ["/pair"]:
            awaiting_code.add(uid)
        else:
            awaiting_code.discard(uid)
    if not matched:
        raise SystemExit("Отправьте боту /pair и код в личном чате.")
    return candidate


def write_env(path, values):
    output = NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    temp = Path(output.name)
    try:
        with output:
            for key, value in values.items():
                output.write(f"{key}={value}\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def pair(path=Path("telegram.env")):
    os.umask(0o077)
    env = dict(s.split("=", 1) for s in path.read_text().splitlines())
    if "TELEGRAM_CHAT_ID" in env:
        return
    token = env["TELEGRAM_BOT_TOKEN"]
    if not env.get("TELEGRAM_PAIRING_CODE"):
        raise SystemExit("Создайте новый код привязки в telegram.env.")
    cursor = {"TELEGRAM_BOT_TOKEN": token}

    def updates():
        for update in pending(token):
            cursor["TELEGRAM_OFFSET"] = update["update_id"] + 1
            cursor["TELEGRAM_OFFSET_TIME"] = update.get("message", {}).get("date") or int(time())
            yield update

    def remember(uid):
        # The next getUpdates offset acknowledges earlier pages even if the request times out.
        values = {"TELEGRAM_BOT_TOKEN": token}
        if uid:
            values.update(
                TELEGRAM_PAIRING_CODE=env["TELEGRAM_PAIRING_CODE"], TELEGRAM_CANDIDATE=uid
            )
        write_env(path, values)

    try:
        uid = owner(
            updates(),
            env["TELEGRAM_PAIRING_CODE"],
            candidate=int(env.get("TELEGRAM_CANDIDATE", 0)),
            remember=remember,
        )
    except Exception:
        raise SystemExit(
            "Проверьте доступ к Telegram и telegram.env. Повторите привязку."
        ) from None
    write_env(path, {"TELEGRAM_CHAT_ID": uid, **cursor})
    print("Личный чат подтверждён.")


if __name__ == "__main__":
    pair()
