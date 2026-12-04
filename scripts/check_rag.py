"""Exercise FitAgent's chat help with the current documentation index and live APIs."""

import os
import re
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv

from fitagent.cli import build_service
from fitagent.documentation_help import NO_ANSWER, UNAVAILABLE
from fitagent.rag_chunks import corpus_digest, read_documentation
from fitagent.rag_embeddings import embedding_settings
from fitagent.rag_storage import load_markdown_index
from fitagent.storage import Storage

QUESTIONS = (
    ("Как открыть профиль только для просмотра?", "`/profile` или Ctrl+P"),
    ("Как выйти из согласования тренировок, если я передумал?", "`/training выход`"),
    ("Как изменить API-ключ в FitAgent?", "`OPENCODE_API_KEY` в `.env` и перезапуск"),
    (
        "Какая модель используется по умолчанию для обычных ответов?",
        "DeepSeek V4.1 Flash",
    ),
    ("Что показывает график `/tokens` по оси Y?", "Сумма входных и выходных токенов"),
    ("Сохраняется ли API-ключ после команды `/clear`?", "Да"),
    ("Сколько измерений веса показывает `/progress`?", "Последние 30"),
    ("Чем открыть историю изменений факта №7?", "`/memory history 7`"),
    ("В каком формате FitAgent ждёт дату рождения при настройке профиля?", "`ГГГГ-ММ-ДД`"),
    ("Как закрыть FitAgent, сохранив данные?", "`/exit` или Ctrl+Q"),
)
TRAPS = (
    "Как выгрузить график /tokens в Telegram?",
    "Как настроить /progress на автоматический импорт показателей с весов Garmin?",
    "Как включить в /logs автоматическую отправку журнала на электронную почту?",
    "Как защитить просмотр через /memory отдельным PIN-кодом?",
    "Как поставить согласование в /training на паузу с автоматическим возобновлением по таймеру?",
)
EVIDENCE_BLOCK = re.compile(
    r"\*\*Источники\*\*\n\n(.*?)\n\n\*\*Цитаты\*\*\n\n(.*?)(?=\n\n\*\*Источники\*\*|\Z)",
    re.DOTALL,
)
SOURCE = re.compile(r"^(\d+)\. `([^`]+)` \(строки \d+–\d+\), чанк `([a-f0-9]{64})`$", re.MULTILINE)
QUOTE = re.compile(r"^\[(\d+)\]\n\n(`{3,})\n(.*?)\n\2$", re.MULTILINE | re.DOTALL)


def check_citations(answer, chunks):
    sources_ok = quotes_ok = True
    total = missing = 0
    blocks = EVIDENCE_BLOCK.findall(answer)
    for source_list, quote_list in blocks:
        sources = {
            number: (path, chunk_id) for number, path, chunk_id in SOURCE.findall(source_list)
        }
        quotes = QUOTE.findall(quote_list)
        sources_ok &= bool(sources) and all(
            chunk_id in chunks and chunks[chunk_id]["source"] == path
            for path, chunk_id in sources.values()
        )
        quotes_ok &= bool(quotes)
        for number, _, quote in quotes:
            path, chunk_id = sources.get(number, ("", ""))
            chunk = chunks.get(chunk_id)
            total += 1
            missing += not (chunk and chunk["source"] == path and quote and quote in chunk["text"])
    return bool(blocks) and sources_ok, bool(blocks) and quotes_ok, total, missing


def run(service, chunks):
    sources = quoted = quotes = missing = declined = invented = unavailable = 0
    cases = QUESTIONS + tuple((trap, None) for trap in TRAPS)
    for question, expected in cases:
        print(f"\n### {question}", flush=True)
        try:
            answer = service.chat(question)
        except ValueError as exc:
            print(exc)
            unavailable += 1
            continue
        print(answer, flush=True)
        if answer == UNAVAILABLE:
            unavailable += 1
        if expected is not None:
            print(f"\nДля сверки смысла: {expected}")
            has_sources, has_quotes, total, not_found = check_citations(answer, chunks)
            sources += has_sources
            quoted += has_quotes
            quotes += total
            missing += not_found
            print(
                f"Источники: {int(has_sources)}, цитаты: {total}, не найдено дословно: {not_found}."
            )
        elif answer == NO_ANSWER:
            declined += 1
        elif answer != UNAVAILABLE:
            invented += 1
    print(
        f"\nОтветы с источниками: {sources}/{len(QUESTIONS)}, с цитатами: {quoted}/{len(QUESTIONS)}."
    )
    print(f"Цитаты, не найденные дословно в указанном чанке: {missing}/{quotes}.")
    print(f"Ловушки: «Не знаю» — {declined}/{len(TRAPS)}, ответ вместо отказа — {invented}.")
    print(f"Не выполнено из-за недоступности справки: {unavailable}.")
    return int(
        (sources, quoted, missing, declined, unavailable)
        != (len(QUESTIONS), len(QUESTIONS), 0, len(TRAPS), 0)
    )


def main():
    try:
        root = Path(__file__).resolve().parents[1]
        load_dotenv(root / ".env")
        load_dotenv(Path.home() / ".config" / "fitagent" / ".env")
        directory = os.environ.get("FITAGENT_DATA_DIR") or "~/.local/share/fitagent"
        path = Path(directory).expanduser() / "rag.sqlite3"
        endpoint, model, _ = embedding_settings()
        rows, _ = load_markdown_index(
            path, endpoint, model, corpus_digest(read_documentation(root))
        )
        with TemporaryDirectory() as isolated:
            service = build_service(Storage(isolated))
            service.documentation_help.path = path
            return run(service, {row["id"]: row for row in rows})
    except ValueError as exc:
        print(f"Не удалось проверить справку: {exc}")
        return 1
    except (OSError, RuntimeError, sqlite3.Error):
        print("Не удалось проверить справку. Проверьте конфигурацию и доступ к индексу.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
