"""Small, reproducible retrieval comparison against FitAgent's own docs."""

import heapq

from fitagent.rag_chunks import MARKDOWN, STRATEGIES

# Each answer needs all evidence groups. A group can have alternative sources,
# and separate groups can be satisfied by different top-3 hits.
QUESTIONS = (
    (
        "Где FitAgent хранит историю целей?",
        (
            {
                "fitagent/Storage.md": "хранит снимки профиля, историю целей",
                "README.md": (
                    "изменение цели создаёт новую запись goals; "
                    "заменённые и завершённые записи остаются в истории"
                ),
            },
        ),
    ),
    (
        "Как выйти из согласования тренировок, если я передумал?",
        ({"README.md": "/training выход закрывает согласование"},),
    ),
    (
        "Как изменить ключ подключения и какая модель используется для обычных ответов?",
        (
            {"README.md": "после изменения ключа перезапустите fitagent"},
            {"README.md": "по умолчанию fitagent использует deepseek v4.1 flash"},
        ),
    ),
    (
        "Что увидит пользователь, если API вернёт сломанный JSON?",
        ({"fitagent/ModelClient.md": "некорректный json преобразуется в безопасное сообщение"},),
    ),
    (
        "Какая команда показывает график расхода токенов?",
        (
            {
                "README.md": "/tokens — отдельное окно с графиком",
                "fitagent/TokensScreen.md": "отдельное окно /tokens для анализа расхода",
                "fitagent/FitAgentApp.md": "/tokens открывает tokensscreen с накопленным расходом",
            },
        ),
    ),
    (
        "Определяет ли приложение возраст из даты рождения?",
        ({"README.md": "возраст вычисляется из обязательной даты рождения"},),
    ),
)


def _normalized(text):
    parts = []
    for token in MARKDOWN.parse(text):
        if token.type == "inline":
            parts.append(
                "".join(
                    " " if child.type in {"softbreak", "hardbreak"} else child.content
                    for child in token.children
                    if child.type != "html_inline"
                )
            )
        elif token.type in {"code_block", "fence"}:
            parts.append(token.content)
    return " ".join(" ".join(parts).casefold().split())


def validate_questions(documents):
    normalized_docs = {source: _normalized(text) for source, text in documents.items()}
    for _, evidence in QUESTIONS:
        if not all(
            any(
                snippet in normalized_docs.get(source, "")
                for source, snippet in alternatives.items()
            )
            for alternatives in evidence
        ):
            raise ValueError(
                "Контрольные фрагменты изменились. Обновите ожидаемые ответы для сравнения индексов."
            )


def _top_three(rows, vector):
    # Both vectors are normalized by the API client before scoring or storage.
    return heapq.nlargest(
        3, rows, key=lambda row: sum(left * right for left, right in zip(row["vector"], vector))
    )


def compare_indexes(indexes, vectors):
    hits = dict.fromkeys(STRATEGIES, 0)
    for (question, evidence), vector in zip(QUESTIONS, vectors):
        print(f"\n{question}")
        for strategy in STRATEGIES:
            top = _top_three(indexes[strategy], vector)
            found_texts = [(row["source"], _normalized(row["text"])) for row in top]
            found = all(
                any(
                    found_source in alternatives and alternatives[found_source] in text
                    for found_source, text in found_texts
                )
                for alternatives in evidence
            )
            hits[strategy] += found
            locations = ", ".join(
                f"{row['source']}:{row['first_line']}–{row['last_line']}" for row in top
            )
            status = "ответ найден" if found else "полного ответа нет"
            print(f"  {strategy}: {status}; {locations}")
    return hits
