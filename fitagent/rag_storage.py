"""SQLite persistence for the two documentation indexes."""

import json
import math
import os
import sqlite3
import struct
from contextlib import closing
from tempfile import TemporaryFile

from fitagent.rag_chunks import CHUNK_SIZE, OVERLAP, STRATEGIES, STRATEGY_VERSIONS

INDEX_TABLE = """
    CREATE TABLE IF NOT EXISTS rag_indexes (
        strategy TEXT PRIMARY KEY, endpoint TEXT NOT NULL, model TEXT NOT NULL,
        dimensions INTEGER NOT NULL, corpus_sha256 TEXT NOT NULL,
        chunk_size INTEGER NOT NULL, overlap INTEGER NOT NULL, input_chars INTEGER NOT NULL,
        strategy_version INTEGER NOT NULL DEFAULT 1
    )
"""
CHUNK_TABLE = """
    CREATE TABLE IF NOT EXISTS rag_chunks (
        strategy TEXT NOT NULL REFERENCES rag_indexes(strategy) ON DELETE CASCADE,
        id TEXT NOT NULL, source TEXT NOT NULL, headings TEXT NOT NULL,
        first_line INTEGER NOT NULL, last_line INTEGER NOT NULL,
        text TEXT NOT NULL, vector BLOB NOT NULL,
        PRIMARY KEY (strategy, id)
    )
"""
LEGACY_INDEX_FIELDS = {
    "strategy": "TEXT",
    "endpoint": "TEXT",
    "model": "TEXT",
    "dimensions": "INTEGER",
    "corpus_sha256": "TEXT",
    "chunk_size": "INTEGER",
    "overlap": "INTEGER",
    "input_chars": "INTEGER",
}
INDEX_FIELDS = {**LEGACY_INDEX_FIELDS, "strategy_version": "INTEGER"}
CHUNK_FIELDS = {
    "strategy": "TEXT",
    "id": "TEXT",
    "source": "TEXT",
    "headings": "TEXT",
    "first_line": "INTEGER",
    "last_line": "INTEGER",
    "text": "TEXT",
    "vector": "BLOB",
}


def _connect_index(path, mode):
    uri = f"{path.absolute().as_uri()}?mode={mode}"
    return sqlite3.connect(uri, timeout=10, uri=True)


def _check_schema(db):
    objects = dict(
        db.execute(
            "SELECT name, type FROM sqlite_master WHERE lower(name) IN ('rag_indexes', 'rag_chunks')"
        )
    )
    if not objects:
        return set()
    indexes = db.execute("PRAGMA table_info(rag_indexes)").fetchall()
    chunks = db.execute("PRAGMA table_info(rag_chunks)").fetchall()
    index_fields = {column[1]: column[2].upper() for column in indexes}
    chunk_fields = {column[1]: column[2].upper() for column in chunks}
    if (
        objects != {"rag_indexes": "table", "rag_chunks": "table"}
        or index_fields not in (LEGACY_INDEX_FIELDS, INDEX_FIELDS)
        or chunk_fields != CHUNK_FIELDS
        or {column[1]: column[5] for column in indexes if column[5]} != {"strategy": 1}
        or {column[1]: column[5] for column in chunks if column[5]} != {"strategy": 1, "id": 2}
        or not any(
            (row[2], row[3], row[4], row[6]) == ("rag_indexes", "strategy", "strategy", "CASCADE")
            for row in db.execute("PRAGMA foreign_key_list(rag_chunks)")
        )
    ):
        raise ValueError(
            "Структура rag.sqlite3 не поддерживается. Укажите другую папку данных или пересоздайте индекс."
        )
    return set(index_fields)


def check_index_destination(path):
    """Reject unusable destinations before billing embedding requests."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryFile(dir=path.parent):
        pass
    if path.exists() or path.is_symlink():
        if not path.is_file():
            raise ValueError("Путь к rag.sqlite3 должен указывать на файл. Проверьте папку данных.")
        # SQLite may open a read-only file even when requested in read-write mode.
        with path.open("r+b"):
            pass
        with closing(_connect_index(path, "rw")) as db:
            db.execute("BEGIN IMMEDIATE")
            _check_schema(db)


def save_indexes(path, endpoint, model, checksum, indexes):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(_connect_index(path, "rwc")) as db, db:
        os.chmod(path, 0o600)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        columns = _check_schema(db)
        if not columns:
            db.execute(INDEX_TABLE)
            db.execute(CHUNK_TABLE)
        elif "strategy_version" not in columns:
            db.execute(
                "ALTER TABLE rag_indexes ADD COLUMN strategy_version INTEGER NOT NULL DEFAULT 1"
            )
        for strategy, (chunks, vectors, input_chars) in indexes.items():
            dimensions = len(vectors[0])
            vector_format = struct.Struct(f"<{dimensions}f")
            db.execute("DELETE FROM rag_indexes WHERE strategy = ?", (strategy,))
            db.execute(
                """INSERT INTO rag_indexes
                   (strategy, endpoint, model, dimensions, corpus_sha256, chunk_size, overlap,
                    input_chars, strategy_version)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    strategy,
                    endpoint,
                    model,
                    dimensions,
                    checksum,
                    CHUNK_SIZE,
                    OVERLAP,
                    input_chars,
                    STRATEGY_VERSIONS[strategy],
                ),
            )
            db.executemany(
                """INSERT INTO rag_chunks
                   (strategy, id, source, headings, first_line, last_line, text, vector)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    (
                        strategy,
                        chunk.id,
                        chunk.source,
                        json.dumps(chunk.headings, ensure_ascii=False),
                        chunk.first_line,
                        chunk.last_line,
                        chunk.text,
                        vector_format.pack(*vector),
                    )
                    for chunk, vector in zip(chunks, vectors)
                ),
            )


def load_comparable_indexes(path, endpoint, model, checksum):
    return _load_indexes(path, endpoint, model, checksum, STRATEGIES)


def load_markdown_index(path, endpoint, model, checksum, *, with_metadata=False):
    metadata, indexes, dimensions = _load_indexes(path, endpoint, model, checksum, ("markdown",))
    if with_metadata:
        return indexes["markdown"], dimensions, metadata["markdown"]
    return indexes["markdown"], dimensions


def _load_indexes(path, endpoint, model, checksum, strategies):
    if not path.is_file():
        raise ValueError("Индекс ещё не создан. Сначала запустите fitagent rag-index.")
    rebuild = (
        "Пересоберите оба индекса."
        if strategies == STRATEGIES
        else "Запустите fitagent rag-index --strategy markdown."
    )
    with closing(_connect_index(path, "ro")) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        if not _check_schema(db):
            raise ValueError("Индекс ещё не создан. Сначала запустите fitagent rag-index.")
        placeholders = ",".join("?" for _ in strategies)
        metadata = {
            row["strategy"]: dict(row)
            for row in db.execute(
                f"SELECT * FROM rag_indexes WHERE strategy IN ({placeholders})", strategies
            )
        }
        if not all(strategy in metadata for strategy in strategies):
            if strategies == STRATEGIES:
                raise ValueError("Нужны оба варианта индекса. Запустите fitagent rag-index.")
            raise ValueError(f"Индекс markdown ещё не создан. {rebuild}")
        expected = {
            "endpoint": endpoint,
            "model": model,
            "chunk_size": CHUNK_SIZE,
            "overlap": OVERLAP,
        }
        if checksum is not None:
            expected["corpus_sha256"] = checksum
        dimensions = metadata[strategies[0]]["dimensions"]
        for strategy in strategies:
            entry = metadata[strategy]
            if any(entry[key] != value for key, value in expected.items()):
                raise ValueError(f"Документация, модель или настройки изменились. {rebuild}")
            if entry.get("strategy_version", 1) != STRATEGY_VERSIONS[strategy]:
                raise ValueError(
                    f"Способ разбиения {strategy} изменился. "
                    f"Запустите fitagent rag-index --strategy {strategy}."
                )
            if type(dimensions) is not int or dimensions <= 0 or entry["dimensions"] != dimensions:
                raise ValueError(f"Размерность индекса не подходит. {rebuild}")
        try:
            unpack = struct.Struct(f"<{dimensions}f").unpack
            indexes = {
                strategy: [
                    {**row, "vector": unpack(row["vector"])}
                    for row in db.execute(
                        """SELECT id, source, first_line, last_line, text, vector
                           FROM rag_chunks WHERE strategy = ? ORDER BY source, first_line, id""",
                        (strategy,),
                    )
                ]
                for strategy in strategies
            }
        except (OverflowError, struct.error, TypeError):
            raise ValueError(f"Не удалось прочитать векторы. {rebuild}") from None
        if not all(indexes.values()):
            raise ValueError(f"В индексе не хватает фрагментов. {rebuild}")
        if any(
            not isinstance(row["text"], str)
            or not row["text"].strip()
            or not any(row["vector"])
            or not all(map(math.isfinite, row["vector"]))
            for rows in indexes.values()
            for row in rows
        ):
            raise ValueError(f"В индексе есть повреждённые фрагменты. {rebuild}")
    return metadata, indexes, dimensions
