"""Build and compare documentation indexes without opening FitAgent's TUI."""

from pathlib import Path

import httpx

from fitagent.rag_benchmark import QUESTIONS, compare_indexes, validate_questions
from fitagent.rag_chunks import STRATEGIES, corpus_digest, read_documentation, split_document
from fitagent.rag_embeddings import embed_texts, embedding_settings
from fitagent.rag_ollama import OLLAMA_EMBEDDINGS, ollama_index_path, use_ollama_help
from fitagent.rag_storage import check_index_destination, load_comparable_indexes, save_indexes


def run_rag(command, directory, strategy):
    documents = read_documentation(Path.cwd())
    local = use_ollama_help()
    settings = OLLAMA_EMBEDDINGS if local else embedding_settings()
    checksum = corpus_digest(documents)
    try:
        data = Path(directory).expanduser()
        path = ollama_index_path(data) if local else data / "rag.sqlite3"
    except RuntimeError:
        raise ValueError(
            "Не удалось определить домашнюю папку. Укажите существующий путь в FITAGENT_DATA_DIR."
        ) from None
    with httpx.Client(timeout=httpx.Timeout(90, connect=15), trust_env=not local) as client:
        if command == "rag-index":
            strategies = (strategy,) if strategy else STRATEGIES
            _index(client, settings, path, checksum, documents, strategies)
        else:
            _compare(client, settings, path, checksum, documents)


def _index(client, settings, path, checksum, documents, strategies):
    grouped = {strategy: [] for strategy in strategies}
    for source, text in documents.items():
        for strategy, chunks in split_document(source, text, strategies).items():
            grouped[strategy].extend(chunks)
    if not all(grouped.values()):
        raise ValueError("Документация пуста. Добавьте текст и повторите индексацию.")
    check_index_destination(path)
    inputs = [chunk.embedding_text() for group in grouped.values() for chunk in group]
    vectors = embed_texts(client, settings, inputs)
    cursor = 0
    indexes = {}
    for strategy, group in grouped.items():
        end = cursor + len(group)
        indexes[strategy] = (group, vectors[cursor:end], sum(map(len, inputs[cursor:end])))
        cursor = end
    endpoint, model, _ = settings
    save_indexes(path, endpoint, model, checksum, indexes)
    print(f"Индексы сохранены: {path}")
    for strategy, (group, _, input_chars) in indexes.items():
        print(f"  {strategy}: {len(group)} чанков, {input_chars} символов отправлено в API.")


def _compare(client, settings, path, checksum, documents):
    validate_questions(documents)
    endpoint, model, _ = settings
    metadata, indexes, dimensions = load_comparable_indexes(path, endpoint, model, checksum)
    questions = [question for question, _ in QUESTIONS]
    vectors = embed_texts(client, settings, questions)
    if len(vectors[0]) != dimensions:
        raise ValueError("Размерность модели изменилась. Пересоберите оба индекса.")
    hits = compare_indexes(indexes, vectors)
    print("\nСравнение: фрагменты с ответом в первых трёх результатах")
    for strategy, correct in hits.items():
        print(
            f"  {strategy}: {correct}/{len(questions)} вопросов, "
            f"{len(indexes[strategy])} чанков, {metadata[strategy]['input_chars']} символов."
        )
