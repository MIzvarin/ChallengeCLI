"""Exercise FitAgent's cloud chat help against the Markdown index."""

import argparse
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from fitagent.documentation_help import NO_ANSWER, UNAVAILABLE
from fitagent.maintenance import build_service, load_data_directory
from fitagent.rag_chunks import corpus_digest, read_documentation
from fitagent.rag_cli import index_path
from fitagent.rag_embeddings import embedding_settings
from fitagent.rag_storage import load_markdown_index
from fitagent.storage import Storage

QUESTIONS = (
    ("Как открыть профиль только для просмотра?", "`/profile`"),
    ("Как выйти из согласования тренировок, если я передумал?", "`/training выход`"),
    (
        "Для чего нужен API-ключ в FitAgent?",
        "Сервер обращается к моделям через OpenCode Go",
    ),
    (
        "Какая модель используется по умолчанию для обычных ответов?",
        "DeepSeek V4.1 Flash через OpenCode Go",
    ),
    ("Что показывает `/tokens`?", "Статистику расхода токенов"),
    ("Сохраняется ли API-ключ после команды `/clear`?", "Да"),
    ("Сколько измерений веса показывает `/progress`?", "Последние 30"),
    ("Чем открыть историю изменений факта №7?", "`/memory history 7`"),
    ("В каком формате FitAgent ждёт дату рождения при настройке профиля?", "`ГГГГ-ММ-ДД`"),
    ("Как открыть архив завершённых целей?", "`/memory archive`"),
)
TRAPS = (
    "Как выгрузить график /tokens в Telegram?",
    "Как настроить /progress на автоматический импорт показателей с весов Garmin?",
    "Как включить в /logs автоматическую отправку журнала на электронную почту?",
    "Как защитить просмотр через /memory отдельным PIN-кодом?",
    "Как поставить согласование в /training на паузу с автоматическим возобновлением по таймеру?",
)
CONTROL_CASES = tuple(QUESTIONS[index] for index in (0, 1, 2, 4, 5, 6, 7)) + tuple(
    (TRAPS[index], None) for index in (0, 1, 3)
)
EVIDENCE_BLOCK = re.compile(
    r"\*\*Источники\*\*\n\n(.*?)\n\n\*\*Цитаты\*\*\n\n(.*?)(?=\n\n\*\*Источники\*\*|\Z)",
    re.DOTALL,
)
SOURCE = re.compile(
    r"^(\d+)\. `([^`]+)` \(строки (\d+)–(\d+)\), чанк `([a-f0-9]{64})`$", re.MULTILINE
)
QUOTE = re.compile(r"^\[(\d+)\]\n\n(`{3,})\n(.*?)\n\2$", re.MULTILINE | re.DOTALL)


def check_citations(answer, chunks):
    sources_ok = quotes_ok = True
    total = missing = 0
    blocks = EVIDENCE_BLOCK.findall(answer)
    for source_list, quote_list in blocks:
        source_rows = SOURCE.findall(source_list)
        sources = {
            number: (path, int(first), int(last), chunk_id)
            for number, path, first, last, chunk_id in source_rows
        }
        quotes = QUOTE.findall(quote_list)
        sources_ok &= (
            bool(sources)
            and len(source_rows) == len(sources)
            and all(
                chunk_id in chunks
                and (
                    chunks[chunk_id]["source"],
                    chunks[chunk_id]["first_line"],
                    chunks[chunk_id]["last_line"],
                )
                == (path, first, last)
                for path, first, last, chunk_id in sources.values()
            )
        )
        quotes_ok &= bool(quotes) and {number for number, _, _ in quotes} == sources.keys()
        for number, _, quote in quotes:
            path, _, _, chunk_id = sources.get(number, ("", 0, 0, ""))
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


def benchmark(guide, chunks):
    results = []
    events = []
    guide.audit = guide.client.audit = lambda kind, data: events.append((kind, data))
    for question, expected in CONTROL_CASES:
        events.clear()
        start = perf_counter()
        answer = guide.answer_request(question)
        elapsed = perf_counter() - start
        sources, quotes, _, missing = check_citations(answer, chunks)
        requests = Counter(data["purpose"] for kind, data in events if kind == "api_request")
        result = {
            "question": question,
            "expected": expected,
            "answer": answer,
            "seconds": round(elapsed, 3),
            "status": "unavailable"
            if answer == UNAVAILABLE
            else "unknown"
            if answer == NO_ANSWER
            else "answered",
            "citation_format_ok": sources and quotes and missing == 0,
            "api_requests": dict(requests),
            "usage": [
                {key: data.get(key) for key in ("purpose", "input_tokens", "output_tokens")}
                for kind, data in events
                if kind == "api_usage"
            ],
        }
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    traps = [result for result in results if result["expected"] is None]
    prompts = [
        usage["input_tokens"]
        for result in results
        for usage in result["usage"]
        if usage["purpose"] == "help_answer" and usage["input_tokens"] is not None
    ]
    summary = {
        "questions": len(results),
        "median_seconds": round(median(result["seconds"] for result in results), 3),
        "valid_citations": sum(result["citation_format_ok"] for result in results),
        "unavailable": sum(result["status"] == "unavailable" for result in results),
        "max_answer_input_tokens": max(prompts, default=None),
        "unknown_traps": sum(result["status"] == "unknown" for result in traps),
        "answered_traps": sum(result["status"] == "answered" for result in traps),
        "traps": len(traps),
    }
    print(json.dumps({"summary": summary}, ensure_ascii=False), flush=True)
    return int(summary["unavailable"] > 0)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Проверка справки FitAgent через OpenCode Go. Запросы расходуют квоту подписки."
    )
    parser.add_argument(
        "--benchmark", action="store_true", help="Десять независимых вопросов, JSONL"
    )
    args = parser.parse_args(argv)
    try:
        root = Path(__file__).resolve().parents[1]
        path = index_path(load_data_directory(root))
        endpoint, model, _ = embedding_settings()
        rows, _ = load_markdown_index(
            path, endpoint, model, corpus_digest(read_documentation(root))
        )
        with TemporaryDirectory() as isolated:
            service = build_service(Storage(isolated))
            guide = service.documentation_help
            guide.path = path
            chunks = {row["id"]: row for row in rows}
            if args.benchmark:
                return benchmark(guide, chunks)
            return run(service, chunks)
    except ValueError as exc:
        print(f"Не удалось проверить справку: {exc}")
        return 1
    except (OSError, RuntimeError, sqlite3.Error):
        print("Не удалось проверить справку. Проверьте конфигурацию и доступ к индексу.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
