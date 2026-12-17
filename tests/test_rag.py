"""FitAgent documentation indexing and evaluation without paid requests."""

import io
import json
import os
import sqlite3
import struct
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from fitagent.documentation_help import NO_ANSWER, UNAVAILABLE
from fitagent.maintenance import build_service, main
from fitagent.provider import DEFAULT_MODEL, GO_CHAT_URL, ModelClient
from fitagent.rag_benchmark import QUESTIONS, compare_indexes, validate_questions
from fitagent.rag_chunks import CHUNK_SIZE, OVERLAP, read_documentation, split_document
from fitagent.rag_embeddings import DEFAULT_EMBEDDING_MODEL, GO_EMBEDDINGS_URL, embed_texts
from fitagent.rag_storage import (
    CHUNK_TABLE,
    INDEX_TABLE,
    check_index_destination,
    load_comparable_indexes,
    save_indexes,
)
from fitagent.storage import Storage
from scripts import check_rag


def test_documentation_selection_excludes_notes_and_checks_class_sources():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        package = root / "fitagent"
        nested = package / "features"
        nested.mkdir(parents=True)
        (root / "README.md").write_text("# FitAgent", encoding="utf-8")
        (root / "OtherGuide.md").write_text("# Other", encoding="utf-8")
        (package / "Notes.md").write_text("# Notes\n\nЛичные заметки.", encoding="utf-8")
        (package / "PrivateNotes.md").write_bytes(b"\xff")
        (package / "main.py").write_text(
            "raise RuntimeError('must not import')\n\n"
            "class RealClass:\n    pass\n\n"
            "class WrongSource:\n    pass\n",
            encoding="utf-8",
        )
        (nested / "feature.py").write_text("class lowercase:\n    pass\n", encoding="utf-8")
        (package / "RealClass.md").write_text(
            "# RealClass\n\n- Исходный файл: `main.py`\n\nДокумент класса.",
            encoding="utf-8",
        )
        (nested / "lowercase.md").write_text(
            "# lowercase\n\n- Исходный файл: `feature.py`\n\nДокумент класса.",
            encoding="utf-8",
        )
        (package / "FakeClass.md").write_text(
            "# FakeClass\n\n- Исходный файл: `main.py`", encoding="utf-8"
        )
        (package / "WrongSource.md").write_text(
            "# WrongSource\n\n- Исходный файл: `another.py`", encoding="utf-8"
        )

        assert list(read_documentation(root)) == [
            "README.md",
            "fitagent/RealClass.md",
            "fitagent/features/lowercase.md",
        ]


def test_fixed_windows_overlap_and_keep_source_metadata():
    source = "fitagent/Sample.md"
    text = "# Sample\n\n" + "а" * 1150 + "\n\n## Next\n\n" + "б" * 1320
    chunks = split_document(source, text)["fixed"]
    assert [len(chunk.text) for chunk in chunks[:2]] == [CHUNK_SIZE, CHUNK_SIZE]
    assert chunks[1].text[:OVERLAP] == chunks[0].text[-OVERLAP:]
    assert chunks[0].headings == (("Sample",), ("Sample", "Next"))
    assert (chunks[0].source, chunks[0].first_line, chunks[0].last_line) == (source, 1, 7)
    repeat = split_document(source, text)
    assert repeat["fixed"] == chunks
    assert {chunk.id for chunk in chunks}.isdisjoint(chunk.id for chunk in repeat["markdown"])


def test_markdown_preserves_complete_blocks_without_overlap():
    first = "А" * 700
    second = "Б" * 400
    text = f"# Root\n\n## Part\n\n{first}\n\n{second}\n\n- one\n- two\n\n```sh\n# code\n```\n"
    text += "\n## Other\n\nСледующий раздел.\n"
    chunks = split_document("README.md", text)["markdown"]
    assert [chunk.text for chunk in chunks] == [
        first,
        second,
        "- one\n- two",
        "```sh\n# code\n```",
        "Следующий раздел.",
    ]
    assert all(chunk.headings == (("Root", "Part"),) for chunk in chunks[:-1])
    assert chunks[-1].headings == (("Root", "Other"),)
    assert (chunks[0].first_line, chunks[0].last_line) == (5, 5)
    assert chunks[0].embedding_text() == "Root → Part\n\n" + first


def test_markdown_indexes_reference_link_definitions_at_their_source_lines():
    text = (
        "# Запуск\n\n"
        "Откройте [инструкцию][guide].\n\n"
        "[guide]: https://example.test/guide\n"
        '  "Инструкция по запуску"\n'
    )
    chunks = split_document("README.md", text)["markdown"]
    assert chunks[0].text == "Откройте [инструкцию][guide]."
    assert 'https://example.test/guide\n  "Инструкция по запуску"' in chunks[1].embedding_text()
    assert (chunks[1].first_line, chunks[1].last_line) == (5, 6)
    assert chunks[1].headings == (("Запуск",),)


def test_markdown_splits_long_block_with_bounded_overlap_and_no_lost_text():
    paragraph = " ".join(f"Слово{number:04d}." for number in range(250))
    text = f"# Root\n\n{paragraph}\n\n## Other\n\nДругое.\n"
    chunks = split_document("README.md", text)["markdown"]
    ends = []
    for chunk in chunks[:-1]:
        begin = paragraph.index(chunk.text)
        if ends:
            assert 0 < ends[-1] - begin <= OVERLAP
        else:
            assert begin == 0
        ends.append(begin + len(chunk.text))
        assert len(chunk.text) <= CHUNK_SIZE
        assert chunk.headings == (("Root",),)
    assert ends[-1] == len(paragraph)
    assert chunks[-1].text == "Другое."
    # Even one word extending past every available natural boundary makes progress.
    unbroken = split_document("README.md", "я" * 2501)["markdown"]
    assert [len(chunk.text) for chunk in unbroken] == [1200, 1200, 382]


def test_markdown_overlap_is_one_eighth_of_only_the_previous_new_text():
    first = "а" * 399 + ". "
    second = "б" * 1080 + ". "
    third = "в" * 700
    chunks = split_document("README.md", first + second + third)["markdown"]
    assert [chunk.text for chunk in chunks] == [
        first,
        first[-50:] + second,
        second[-135:] + third,
    ]


def test_markdown_reduces_overlap_to_keep_the_next_list_item_whole():
    first = "- " + "а" * 1100 + "\n"
    second = "- " + "б" * 1100
    chunks = split_document("README.md", first + second)["markdown"]
    assert [chunk.text for chunk in chunks] == [first, first[-98:] + second]


def test_markdown_keeps_a_list_marker_with_the_start_of_a_long_url():
    url = "https://example.test/" + "a" * 1300
    for marker in ("- ", "1. ", "-\n  ", "- - ", "1. - ", "- [ ] ", "- [x] "):
        body = marker + url
        chunks = split_document("README.md", body)["markdown"]
        assert chunks[0].text == body[:CHUNK_SIZE]
        assert chunks[1].text == body[CHUNK_SIZE - OVERLAP :]
        assert len(chunks) == 2


def test_api_orders_vectors_by_response_index_and_rejects_malformed_batches():
    payload = [
        {"index": 1, "embedding": [0, 2]},
        {"index": 0, "embedding": [2, 0]},
    ]
    settings = GO_EMBEDDINGS_URL, DEFAULT_EMBEDDING_MODEL, "test-secret"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"data": payload}))
    with httpx.Client(transport=transport) as client:
        assert embed_texts(client, settings, ["one", "two"]) == [(1.0, 0.0), (0.0, 1.0)]
        payload[0]["index"] = 0
        with unittest.TestCase().assertRaisesRegex(ValueError, "неверные векторы"):
            embed_texts(client, settings, ["one", "two"])


def test_comparison_accepts_the_readme_answer_about_goal_history():
    question, evidence = QUESTIONS[0]
    answer = {
        "source": "README.md",
        "first_line": 1,
        "last_line": 2,
        "text": (
            "База: `~/.local/share/fitagent/fitagent.sqlite3`.\n"
            "Изменение цели создаёт новую запись `goals`; "
            "заменённые и завершённые записи остаются в истории."
        ),
        "vector": (1.0, 0.0),
    }
    with patch("fitagent.rag_benchmark.QUESTIONS", ((question, evidence),)):
        with redirect_stdout(io.StringIO()):
            assert compare_indexes({"fixed": [answer], "markdown": [answer]}, [(1, 0)]) == {
                "fixed": 1,
                "markdown": 1,
            }


def test_comparison_ignores_formatting_changes_in_readme_answers():
    root = Path(__file__).resolve().parents[1]
    documents = read_documentation(root)
    documents["README.md"] = documents["README.md"].replace(
        "DeepSeek V4.1 Flash", "`DeepSeek V4.1 Flash`"
    )
    validate_questions(documents)

    answer = {
        "source": "README.md",
        "first_line": 1,
        "last_line": 2,
        "text": (
            "`OPENCODE_API_KEY` **нужен для обращения к моделям**.\n\n"
            "`DeepSeek V4.1 Flash` обрабатывает чат."
        ),
        "vector": (1.0, 0.0),
    }
    with patch("fitagent.rag_benchmark.QUESTIONS", (QUESTIONS[2],)):
        with redirect_stdout(io.StringIO()):
            assert compare_indexes({"fixed": [answer], "markdown": [answer]}, [(1, 0)]) == {
                "fixed": 1,
                "markdown": 1,
            }


def test_comparison_requires_both_fragments_in_the_top_three():
    question, evidence = QUESTIONS[2]
    source = "README.md"
    first, second = (alternatives[source] for alternatives in evidence)
    common = {"source": source, "first_line": 1, "last_line": 2}
    complete = {**common, "text": first + "\n" + second, "vector": (1.0, 0.0)}
    partial = {**common, "text": first, "vector": (1.0, 0.0)}
    missed = {**common, "text": second, "vector": (0.0, 1.0)}
    unrelated = {**common, "text": "Другой текст.", "vector": (1.0, 0.0)}
    indexes = {"fixed": [complete], "markdown": [missed, unrelated, partial, unrelated]}
    with patch("fitagent.rag_benchmark.QUESTIONS", ((question, evidence),)):
        with redirect_stdout(io.StringIO()):
            assert compare_indexes(indexes, [(1.0, 0.0)]) == {"fixed": 1, "markdown": 0}
    question, evidence = QUESTIONS[0]
    alternative_source = "fitagent/Storage.md"
    alternative = {
        **complete,
        "source": alternative_source,
        "text": evidence[0][alternative_source],
    }
    with patch("fitagent.rag_benchmark.QUESTIONS", ((question, evidence),)):
        with redirect_stdout(io.StringIO()):
            assert compare_indexes({"fixed": [complete], "markdown": [alternative]}, [(1, 0)]) == {
                "fixed": 0,
                "markdown": 1,
            }


def _snapshot(path):
    with closing(sqlite3.connect(path)) as db:
        return (
            db.execute("SELECT * FROM rag_indexes ORDER BY strategy").fetchall(),
            db.execute("SELECT * FROM rag_chunks ORDER BY strategy, id").fetchall(),
        )


def test_old_index_requires_markdown_rebuild_and_preserves_fixed_rows():
    endpoint = GO_EMBEDDINGS_URL
    model = DEFAULT_EMBEDDING_MODEL
    checksum = "same documents"
    with TemporaryDirectory() as directory:
        path = Path(directory) / "rag.sqlite3"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""
                CREATE TABLE rag_indexes (
                    strategy TEXT PRIMARY KEY, endpoint TEXT NOT NULL, model TEXT NOT NULL,
                    dimensions INTEGER NOT NULL, corpus_sha256 TEXT NOT NULL,
                    chunk_size INTEGER NOT NULL, overlap INTEGER NOT NULL, input_chars INTEGER NOT NULL
                )
            """)
            db.execute(CHUNK_TABLE)
            for strategy in ("fixed", "markdown"):
                db.execute(
                    "INSERT INTO rag_indexes VALUES (?, ?, ?, 2, ?, 1200, 150, 8)",
                    (strategy, endpoint, model, checksum),
                )
                db.execute(
                    """INSERT INTO rag_chunks
                       VALUES (?, ?, 'README.md', '[]', 1, 1, 'Документ', ?)""",
                    (strategy, strategy + "-v1", struct.pack("<2f", 0.0, 1.0)),
                )
        with unittest.TestCase().assertRaisesRegex(ValueError, "--strategy markdown"):
            load_comparable_indexes(path, endpoint, model, checksum)

        chunks = split_document("README.md", "Документ.")["markdown"]
        save_indexes(path, endpoint, model, checksum, {"markdown": (chunks, [(1.0, 0.0)], 9)})
        metadata, indexes, dimensions = load_comparable_indexes(path, endpoint, model, checksum)
        assert dimensions == 2
        assert metadata["fixed"]["strategy_version"] == 1
        assert metadata["markdown"]["strategy_version"] == 4
        assert indexes["fixed"][0]["id"] == "fixed-v1"
        assert indexes["markdown"][0]["id"] == chunks[0].id


def test_sqlite_check_save_and_read_use_the_same_relative_path_with_a_colon():
    if os.name == "nt":
        raise unittest.SkipTest("Двоеточие недопустимо в имени каталога Windows.")
    with TemporaryDirectory() as directory:
        original_directory = Path.cwd()
        os.chdir(directory)
        try:
            Path("rag-data").mkdir()
            path = Path("file:rag-data") / "rag.sqlite3"
            endpoint = GO_EMBEDDINGS_URL
            model = DEFAULT_EMBEDDING_MODEL
            indexes = {
                strategy: (chunks, [(1.0,)], len(chunks[0].text))
                for strategy, chunks in split_document("README.md", "Документ").items()
            }
            check_index_destination(path)
            save_indexes(path, endpoint, model, "checksum", indexes)
            check_index_destination(path)
            _, saved, _ = load_comparable_indexes(path, endpoint, model, "checksum")
            assert saved["fixed"][0]["text"] == saved["markdown"][0]["text"] == "Документ"
            assert not (Path("rag-data") / "rag.sqlite3").exists()
        finally:
            os.chdir(original_directory)


def test_cli_checks_index_destination_before_requests():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        not_a_directory = root / "not-a-directory"
        not_a_directory.touch()
        invalid_sqlite = root / "invalid-sqlite"
        invalid_sqlite.mkdir()
        (invalid_sqlite / "rag.sqlite3").write_text("Не база данных.", encoding="utf-8")
        db_is_directory = root / "db-is-directory"
        (db_is_directory / "rag.sqlite3").mkdir(parents=True)
        wrong_schema = root / "wrong-schema"
        wrong_schema.mkdir()
        with closing(sqlite3.connect(wrong_schema / "rag.sqlite3")) as db, db:
            db.execute("CREATE TABLE rag_indexes (strategy TEXT PRIMARY KEY)")
            db.executemany("INSERT INTO rag_indexes VALUES (?)", [("fixed",), ("markdown",)])
        wrong_column_type = root / "wrong-column-type"
        wrong_column_type.mkdir()
        with closing(sqlite3.connect(wrong_column_type / "rag.sqlite3")) as db, db:
            db.execute(INDEX_TABLE.replace("dimensions INTEGER", "dimensions TEXT"))
            db.execute(CHUNK_TABLE)
        cases = (
            (not_a_directory, "Проверьте папку данных"),
            (invalid_sqlite, "Проверьте папку данных"),
            (db_is_directory, "должен указывать на файл"),
            (wrong_schema, "Структура rag.sqlite3 не поддерживается"),
            (wrong_column_type, "Структура rag.sqlite3 не поддерживается"),
            ("~fitagent_rag_unknown_test_user/data", "Не удалось определить домашнюю папку"),
        )
        with (
            patch("fitagent.maintenance.load_dotenv"),
            patch("fitagent.rag_cli.embed_texts") as request,
        ):
            for path, message in cases:
                errors = io.StringIO()
                env = {
                    "FITAGENT_DATA_DIR": str(path),
                    "OPENCODE_API_KEY": "test-secret",
                }
                with patch.dict(os.environ, env, clear=True), redirect_stderr(errors):
                    with unittest.TestCase().assertRaises(SystemExit) as failure:
                        main(["rag-index", "--strategy", "fixed"])
                assert failure.exception.code == 1
                assert message in errors.getvalue()
            errors = io.StringIO()
            env = {
                "FITAGENT_DATA_DIR": str(wrong_schema),
                "OPENCODE_API_KEY": "test-secret",
            }
            with patch.dict(os.environ, env, clear=True), redirect_stderr(errors):
                with unittest.TestCase().assertRaises(SystemExit) as failure:
                    main(["rag-compare"])
            assert failure.exception.code == 1
            assert "Структура rag.sqlite3 не поддерживается" in errors.getvalue()
            request.assert_not_called()


def test_cli_builds_compares_and_preserves_indexes_on_api_and_sqlite_failures():
    requests = []
    fail = False

    def respond(request):
        requests.append(json.loads(request.content))
        assert str(request.url) == GO_EMBEDDINGS_URL
        assert request.headers["Authorization"] == "Bearer test-secret"
        assert requests[-1]["model"] == DEFAULT_EMBEDDING_MODEL
        if fail:
            return httpx.Response(429, text="hidden upstream message")
        records = [
            {"index": index, "embedding": [1.0, 0.0]}
            for index in reversed(range(len(requests[-1]["input"])))
        ]
        return httpx.Response(200, json={"data": records})

    factory = httpx.Client
    transport = httpx.MockTransport(respond)
    output = io.StringIO()
    errors = io.StringIO()
    with (
        TemporaryDirectory() as directory,
        patch.dict(
            os.environ,
            {
                "FITAGENT_DATA_DIR": directory,
                "OPENCODE_API_KEY": "test-secret",
            },
            clear=True,
        ),
        patch("fitagent.maintenance.load_dotenv"),
        patch(
            "fitagent.rag_cli.httpx.Client",
            side_effect=lambda **kw: factory(transport=transport, **kw),
        ),
        redirect_stdout(output),
        redirect_stderr(errors),
    ):
        main(["rag-index"])
        path = Path(directory) / "rag.sqlite3"
        assert not (Path(directory) / "fitagent.sqlite3").exists()
        before = _snapshot(path)
        assert {index[0] for index in before[0]} == {"fixed", "markdown"}
        assert {"README.md", "fitagent/Storage.md"} <= {chunk[2] for chunk in before[1]}
        assert len(requests) > 1
        assert all(struct.unpack("<2f", chunk[-1]) == (1, 0) for chunk in before[1])
        assert all(chunk[4] <= chunk[5] and len(chunk[6]) <= CHUNK_SIZE for chunk in before[1])

        main(["rag-compare"])
        assert requests[-1]["input"] == [question for question, _ in QUESTIONS]
        summary = output.getvalue().split("первых трёх результатах", 1)[1]
        assert all(f"{strategy}:" in summary for strategy in ("fixed", "markdown"))
        assert summary.count(f"/{len(QUESTIONS)} вопросов") == 2
        main(["rag-index", "--strategy", "fixed"])
        assert _snapshot(path) == before

        fail = True
        with unittest.TestCase().assertRaises(SystemExit) as failure:
            main(["rag-index"])
        assert failure.exception.code == 1
        assert "Достигнут лимит" in errors.getvalue()
        assert "hidden upstream message" not in errors.getvalue()
        assert "test-secret" not in errors.getvalue()
        assert _snapshot(path) == before

        fail = False
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""
                CREATE TRIGGER break_rag_write BEFORE INSERT ON rag_chunks
                WHEN NEW.strategy = 'markdown'
                BEGIN SELECT RAISE(ABORT, 'internal DB detail'); END;
            """)
        with unittest.TestCase().assertRaises(SystemExit):
            main(["rag-index"])
        assert "Проверьте папку данных" in errors.getvalue()
        assert "internal DB detail" not in errors.getvalue()
        assert _snapshot(path) == before

        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE rag_chunks SET vector = x'00' WHERE strategy = 'markdown'")
        calls = len(requests)
        with unittest.TestCase().assertRaises(SystemExit):
            main(["rag-compare"])
        assert len(requests) == calls
        assert "Не удалось прочитать векторы" in errors.getvalue()

        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE rag_indexes SET corpus_sha256 = 'older' WHERE strategy = 'fixed'")
        calls = len(requests)
        with unittest.TestCase().assertRaises(SystemExit):
            main(["rag-compare"])
        assert len(requests) == calls
        assert "Пересоберите оба индекса" in errors.getvalue()


def test_checker_reads_the_index_built_by_maintenance():
    docs = {"README.md": "# Справка\n\nОписание команды /profile."}
    with TemporaryDirectory() as directory:
        home = Path(directory)
        cases = [
            ({}, home / ".local" / "share" / "fitagent"),
            ({"FITAGENT_DATA_DIR": "~/data"}, home / "data"),
            ({"FITAGENT_DATA_DIR": "~/data", "FITAGENT_INDEX_DIR": "~/index"}, home / "index"),
        ]
        for settings, expected in cases:
            env = dict(settings, HOME=directory, OPENCODE_API_KEY="test-key")
            with (
                patch.dict(os.environ, env, clear=True),
                patch("fitagent.maintenance.load_dotenv"),
                patch("fitagent.rag_cli.read_documentation", return_value=docs),
                patch("scripts.check_rag.read_documentation", return_value=docs),
                patch("fitagent.rag_cli.embed_texts", return_value=[[1.0, 0.0]]),
                patch("scripts.check_rag.run", return_value=0) as run,
                redirect_stdout(io.StringIO()),
            ):
                main(["rag-index", "--strategy", "markdown"])
                assert check_rag.main([]) == 0
                service, chunks = run.call_args.args
                assert service.documentation_help.path == expected / "rag.sqlite3"
                assert chunks


def test_cli_asks_cloud_help_with_default_markdown_index():
    question = "Как открыть профиль?"
    docs = {"README.md": "# Профиль\n\nПрофиль доступен по команде /profile."}
    with (
        TemporaryDirectory() as directory,
        patch.dict(
            os.environ, {"FITAGENT_DATA_DIR": directory, "OPENCODE_API_KEY": "test-key"}, clear=True
        ),
        patch("fitagent.maintenance.load_dotenv"),
        patch("fitagent.rag_cli.read_documentation", return_value=docs),
        patch("fitagent.documentation_help.read_documentation", return_value=docs),
        patch("fitagent.rag_cli.embed_texts", return_value=[[1.0, 0.0]]),
        patch("fitagent.documentation_help.embed_texts", return_value=[[1.0, 0.0]]),
        patch(
            "fitagent.documentation_help.rerank_passages",
            side_effect=lambda http, key, query, rows, **kw: rows,
        ),
        patch.object(
            ModelClient, "generate_structured", autospec=True, return_value='{"answers":[[]]}'
        ) as generate,
        patch("httpx.Client.post") as post,
        redirect_stdout(io.StringIO()) as output,
        redirect_stderr(io.StringIO()) as errors,
    ):
        main(["rag-index", "--strategy", "markdown"])
        main(["rag-ask", question])
        generate.assert_called_once()
        client, messages, _ = generate.call_args.args
        assert (client.url, client.model, client.key) == (GO_CHAT_URL, DEFAULT_MODEL, "test-key")
        assert json.loads(messages[-1]["content"])["questions"][0]["question"] == question
        assert NO_ANSWER in output.getvalue() and not errors.getvalue()
        post.assert_not_called()

        with patch(
            "fitagent.documentation_help.embed_texts",
            side_effect=ValueError("Внутренние данные запроса"),
        ) as failed:
            with unittest.TestCase().assertRaises(SystemExit) as failure:
                # A new query must miss the successful embedding cached above.
                main(["rag-ask", "Как открыть журнал?"])
        assert failure.exception.code == 1
        assert errors.getvalue().strip() == UNAVAILABLE
        failed.assert_called_once()
        generate.assert_called_once()


def test_offline_setting_skips_cloud_index_help_chat_and_catalog():
    question = "Текст, который не должен уходить в сеть"
    with (
        TemporaryDirectory() as directory,
        patch.dict(
            os.environ,
            {
                "FITAGENT_DATA_DIR": directory,
                "OPENCODE_API_KEY": "test-key",
                "FITAGENT_OFFLINE": "1",
            },
            clear=True,
        ),
        patch("fitagent.maintenance.load_dotenv"),
        patch("httpx.Client") as http,
        redirect_stderr(io.StringIO()) as errors,
    ):
        service = build_service(Storage(directory))
        service.documentation_help.path.touch()
        for args in (["rag-index"], ["rag-compare"], ["rag-ask", question]):
            with unittest.TestCase().assertRaises(SystemExit) as failure:
                main(args)
            assert failure.exception.code == 1
        with unittest.TestCase().assertRaisesRegex(ValueError, "Сетевые запросы отключены"):
            service.client.generate([{"role": "user", "content": question}], 10, "answer")
        with unittest.TestCase().assertRaises(ValueError):
            service.nutrition.catalog.search("гречка")
        assert errors.getvalue().count("Сетевые запросы отключены") == 2
        assert UNAVAILABLE in errors.getvalue()
        assert question not in errors.getvalue() and "test-key" not in errors.getvalue()
        assert not http.called


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(test)
        for name, test in globals().items()
        if name.startswith("test_")
    )
