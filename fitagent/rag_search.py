"""Dense ranking for the benchmark and hybrid retrieval for chat help."""

import heapq
import re
from collections import Counter
from math import fsum, log1p

from fitagent.rag_chunks import MARKDOWN

TERMS = re.compile(r"/[a-z][a-z-]*|[a-z][a-z0-9._-]*|[а-яё]{3,}", re.IGNORECASE)
APP_NAME = re.compile(r"(?<![\w`./-])FitAgent(?![\w`./-])")
METADATA = ("- Исходный файл:", "- Версия документа:", "- Дата изменения:")
COMMAND_LABEL = re.compile(r"(?:\A|[,;]\s+)`([^`\n]+)`(?: или [^`\n—]+)?[ \t]+—[ \t]+(?=\S)")
BM25_K1 = 1.2
BM25_B = 0.75


def _terms(text):
    for term in TERMS.findall(text.casefold()):
        yield term[:5] if term[0] in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя" else term


def embedding_query(question):
    # The whole corpus is about FitAgent; its name can outweigh the actual task.
    # Keep executable names (fitagent logs), paths and identifiers intact.
    return APP_NAME.sub("приложение", question)


def _one_command_typo(typed, documented):
    same_prefix = typed.startswith("/") == documented.startswith("/")
    if not same_prefix or typed.count(" ") != documented.count(" "):
        return False
    shorter, longer = sorted((typed, documented), key=len)
    if len(longer) - len(shorter) > 1:
        return False
    first = next(
        (index for index, (left, right) in enumerate(zip(shorter, longer)) if left != right),
        len(shorter),
    )
    if len(shorter) != len(longer):
        return shorter[first:] == longer[first + 1 :]
    if first == len(shorter):
        return False
    pair = shorter[first : first + 2]
    return shorter[first + 1 :] == longer[first + 1 :] or (
        " " not in pair
        and pair == longer[first : first + 2][::-1]
        and shorter[first + 2 :] == longer[first + 2 :]
    )


def command_descriptions(rows):
    """Collect direct Markdown descriptions by their documented command names."""
    descriptions = {}
    for row in rows:
        text = row["text"]
        if "`" not in text or " — " not in text:
            continue
        for token in MARKDOWN.parse(text):
            if token.type != "inline" or not COMMAND_LABEL.match(token.content):
                continue
            for label in COMMAND_LABEL.findall(token.content):
                words = []
                for word in label.split():
                    if word.startswith("[") or word.isupper():
                        break
                    words.append(word)
                label = " ".join(words)
                if label:
                    descriptions.setdefault(label, {}).setdefault(
                        token.content, {**row, "excerpt": token.content}
                    )
    return descriptions


def command_passage(descriptions, command):
    """Find an unambiguous description by name, allowing one typo."""
    if command not in descriptions:
        similar = [label for label in descriptions if _one_command_typo(command, label)]
        if len(similar) != 1:
            return None
        (command,) = similar
    matches = descriptions[command]
    return next(iter(matches.values())) if len(matches) == 1 else None


def top_chunks(rows, vector):
    # Embeddings are normalized before scoring or storage.
    return heapq.nlargest(
        3, rows, key=lambda row: sum(left * right for left, right in zip(row["vector"], vector))
    )


def _bm25_score(counts, weights, length_factor):
    return fsum(
        weights[term] * counts[term] * (BM25_K1 + 1) / (counts[term] + length_factor)
        for term in weights.keys() & counts.keys()
    )


def help_passages(rows, questions, vectors=None, *, lexical_limit=3):
    eligible = [
        row
        for row in rows
        if not all(line.startswith(METADATA) for line in row["text"].splitlines() if line.strip())
    ]
    indexed = [(row, Counter(_terms(row["text"]))) for row in eligible]
    lengths = [sum(counts.values()) for _, counts in indexed]
    corpus_size = len(indexed)
    total_terms = sum(lengths)
    average_length = total_terms / corpus_size if total_terms else 1.0
    length_factors = [
        BM25_K1 * (1 - BM25_B + BM25_B * length / average_length) for length in lengths
    ]
    document_frequencies = Counter(term for _, counts in indexed for term in counts)
    term_weights = {
        term: log1p((corpus_size - frequency + 0.5) / (frequency + 0.5))
        * (3 if term.startswith("/") else 1)
        for term, frequency in document_frequencies.items()
    }
    passages = []
    for question, vector in zip(
        questions, vectors if vectors is not None else (None,) * len(questions)
    ):
        keywords = set(_terms(question)) - {"fitagent"}
        weights = {term: term_weights[term] for term in keywords & term_weights.keys()}
        ranked = (
            (_bm25_score(counts, weights, factor), row)
            for (row, counts), factor in zip(indexed, length_factors)
        )
        lexical = heapq.nlargest(
            lexical_limit, (item for item in ranked if item[0] > 0), key=lambda x: x[0]
        )
        unique = {}
        dense = top_chunks(eligible, vector) if vector is not None else []
        for row in dense + [row for _, row in lexical]:
            unique.setdefault(row["text"], row)
        passages.append(list(unique.values()))
    return passages
