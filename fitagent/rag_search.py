"""Dense ranking for the benchmark and hybrid retrieval for chat help."""

import heapq
import re
from collections import Counter
from math import log, sqrt

TERMS = re.compile(r"/[a-z][a-z-]*|[a-z][a-z0-9._-]*|[а-яё]{3,}", re.IGNORECASE)
APP_NAME = re.compile(r"(?<![\w`./-])FitAgent(?![\w`./-])")
METADATA = ("- Исходный файл:", "- Версия документа:", "- Дата изменения:")


def _terms(text):
    return {
        term[:5] if term[0] in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя" else term
        for term in TERMS.findall(text.casefold())
    }


def embedding_query(question):
    # The whole corpus is about FitAgent; its name can outweigh the actual task.
    # Keep executable names (fitagent logs), paths and identifiers intact.
    return APP_NAME.sub("приложение", question)


def top_chunks(rows, vector):
    # Embeddings are normalized before scoring or storage.
    return heapq.nlargest(
        3, rows, key=lambda row: sum(left * right for left, right in zip(row["vector"], vector))
    )


def help_passages(rows, questions, vectors):
    eligible = [
        row
        for row in rows
        if not all(line.startswith(METADATA) for line in row["text"].splitlines() if line.strip())
    ]
    indexed = [(row, _terms(row["text"])) for row in eligible]
    frequencies = Counter(term for _, terms in indexed for term in terms)
    passages = []
    for question, vector in zip(questions, vectors):
        keywords = _terms(question) - {"fitagent"}
        weights = {
            term: log((len(indexed) + 1) / (frequencies[term] + 1))
            * (3 if term.startswith("/") else 1)
            for term in keywords
        }
        ranked = [
            (
                sum(weights[term] for term in keywords & terms) / sqrt(1 + len(terms) / 70),
                row["text"],
            )
            for row, terms in indexed
        ]
        lexical = heapq.nlargest(3, (item for item in ranked if item[0] > 0), key=lambda x: x[0])
        passages.append(
            list(
                dict.fromkeys(
                    [row["text"] for row in top_chunks(eligible, vector)]
                    + [text for _, text in lexical]
                )
            )
        )
    return passages
