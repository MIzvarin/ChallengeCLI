"""Chat help through the real service, local index, and mocked provider APIs."""

import asyncio
import json
import os
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from support import seed_accepted_goal
from test_fitagent import fixture, profile
from test_memory import error, extract, operation
from test_training import proposal
from textual.widgets import Input, RichLog

from fitagent.cli import build_service
from fitagent.documentation_help import NO_ANSWER, ROUTE_ERROR, UNAVAILABLE, DocumentationHelp
from fitagent.memory_schema import MEMORY_ERROR
from fitagent.rag_chunks import corpus_digest, read_documentation, split_document
from fitagent.rag_embeddings import DEFAULT_EMBEDDING_MODEL, GO_EMBEDDINGS_URL
from fitagent.rag_rerank import GO_DECISIONS_URL, RERANK_MODEL, RERANK_THRESHOLD
from fitagent.rag_search import (
    command_descriptions,
    command_passage,
    embedding_query,
    help_passages,
)
from fitagent.rag_storage import save_indexes
from fitagent.storage import CHAT_SESSION_ERROR, Storage
from fitagent.training_chat import ROUTE_ERROR as TRAINING_ROUTE_ERROR
from fitagent.ui import FitAgentApp

PROFILE_EVIDENCE = "Для просмотра профиля используйте `/profile`."
TRAINING_EVIDENCE = "Команда `/training выход` закрывает согласование тренировок."
TOKENS_EVIDENCE = "`/tokens` — окно с графиком расхода токенов."
GUIDANCE = "Введите `/profile`, чтобы открыть профиль."
PROFILE_QUESTION = "Где открыть профиль?"
PUBLIC_QUERY = "Как открыть профиль?"


def source_project(directory):
    root = Path(directory) / "project"
    package = root / "fitagent"
    package.mkdir(parents=True)
    (root / "pyproject.toml").touch()
    wrapped_evidence = PROFILE_EVIDENCE.replace(" используйте ", "\nиспользуйте ")
    (root / "README.md").write_text(
        f"# FitAgent\n\n{wrapped_evidence}\n\n- {TOKENS_EVIDENCE}\n", encoding="utf-8"
    )
    (package / "guide.py").write_text("class Guide:\n    pass\n", encoding="utf-8")
    (package / "Guide.md").write_text(
        f"# Guide\n\n- Исходный файл: `guide.py`\n\n{TRAINING_EVIDENCE}\n", encoding="utf-8"
    )
    return root


def write_index(path, root, strategy="markdown"):
    documents = read_documentation(root)
    chunks = [
        chunk
        for source, text in documents.items()
        for chunk in split_document(source, text, (strategy,))[strategy]
    ]
    vectors = [(0.0, 1.0) if TRAINING_EVIDENCE in chunk.text else (1.0, 0.0) for chunk in chunks]
    save_indexes(
        path,
        GO_EMBEDDINGS_URL,
        DEFAULT_EMBEDDING_MODEL,
        corpus_digest(documents),
        {strategy: (chunks, vectors, sum(len(chunk.text) for chunk in chunks))},
    )


def enable_help(directory, service):
    root = source_project(directory)
    help_service = DocumentationHelp(service.store, service.client, service.audit, root=root)
    write_index(help_service.path, root)
    service.documentation_help = help_service
    return help_service


def route(query=PUBLIC_QUERY, parts=(), *, command=None, search_query=None):
    return {
        "questions": [{"text": query, "describe_command": command, "search_query": search_query}]
        if query
        else [],
        "parts": list(parts),
    }


def mixed(*parts, search_query=None):
    return route(
        parts=({"kind": kind, "text": text} for kind, text in parts), search_query=search_query
    )


def reply(answer=GUIDANCE, evidence=PROFILE_EVIDENCE):
    return {"answers": [[{"text": answer, "evidence": evidence}] if answer is not None else []]}


def mock_models(client, routing, grounded=None, approved=None):
    calls = []

    def generate(messages, schema, purpose="memory_extraction"):
        assert schema["additionalProperties"] is False
        payload = json.loads(messages[-1]["content"])
        calls.append((purpose, payload))
        if purpose == "help_route":
            result = routing(payload) if callable(routing) else routing
        elif purpose == "help_answer":
            result = reply() if grounded is None else grounded
        elif purpose == "help_verify":
            decisions = approved if approved is not None else [True] * len(payload["claims"])
            result = {
                "decisions": {
                    claim["id"]: {"reason": "Проверка.", "supported": supported}
                    for claim, supported in zip(payload["claims"], decisions)
                }
            }
        elif purpose == "training_program":
            result = proposal()
        elif purpose == "goal_planning":
            if payload["state"]["stage"] == "execution" and not payload["required_information"]:
                result = {"action": "continue", "plan": "", "criterion": "", "question": ""}
            else:
                result = {
                    "action": "clarify",
                    "plan": "",
                    "criterion": "",
                    "question": "Уточните условия плана.",
                }
        else:
            assert purpose == "memory_extraction"
            return client.generate_structured.return_value
        return json.dumps(result, ensure_ascii=False)

    client.generate_structured.side_effect = generate
    return calls


@contextmanager
def mock_retrieval(status=200, vector=(1.0, 0.0), *, decisions=None, score=None, response=None):
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        if str(request.url) == GO_DECISIONS_URL:
            assert request.headers["Authorization"] == "Bearer GO_TEST_KEY"
            assert payload["model"] == RERANK_MODEL and "message" not in payload
            if decisions is not None:
                decisions.append(payload)
            if response is not None:
                custom = response(payload)
                if custom is not None:
                    return custom
            answers = {
                name: {
                    "type": "noul",
                    "noul": score(item["instructions"]["passage"]) if score else 0.99,
                }
                for name, item in reversed(list(payload["questions"].items()))
            }
            return httpx.Response(
                200, json={"answers": answers, "usage": {"input_tokens": 4, "output_tokens": 2}}
            )
        assert str(request.url) == GO_EMBEDDINGS_URL
        requests.append(payload)
        return httpx.Response(
            status,
            json={
                "data": [
                    {"index": index, "embedding": vector}
                    for index, _ in enumerate(payload["input"])
                ],
                "usage": {"prompt_tokens": 9, "total_tokens": 9},
                "error": "PRIVATE_PROVIDER_DETAIL",
            },
        )

    make_client = httpx.Client
    settings = {
        "FITAGENT_EMBEDDINGS_URL": GO_EMBEDDINGS_URL,
        "FITAGENT_EMBEDDINGS_MODEL": DEFAULT_EMBEDDING_MODEL,
        "FITAGENT_EMBEDDINGS_API_KEY": "PRIVATE_KEY",
        "OPENCODE_API_KEY": "GO_TEST_KEY",
    }
    with (
        patch.dict(os.environ, settings),
        patch(
            "fitagent.documentation_help.httpx.Client",
            side_effect=lambda **kwargs: make_client(
                transport=httpx.MockTransport(respond), **kwargs
            ),
        ),
    ):
        yield requests


def test_tui_answers_during_onboarding_and_restores_help_history():
    async def flow(directory):
        store, client, _ = fixture(directory)
        with patch("fitagent.cli.ModelClient", return_value=client):
            service = build_service(store)
        assert isinstance(service.documentation_help, DocumentationHelp)
        root = source_project(directory)
        service.documentation_help.root = root
        write_index(service.documentation_help.path, root)
        calls = mock_models(client, route())
        app = FitAgentApp(service)
        with mock_retrieval() as requests:
            async with app.run_test(size=(110, 30)) as pilot:
                await pilot.pause()
                before = service.onboarding.state()
                app.query_one("#question", Input).value = PROFILE_QUESTION
                await pilot.press("enter")
                await app.workers.wait_for_complete()
                assert service.onboarding.state() == before
                rendered = "\n".join(line.text for line in app.query_one("#chat", RichLog).lines)
                assert "Введите" in rendered and "чтобы открыть профиль" in rendered
                assert "README.md" not in rendered and "Источник:" not in rendered

            async with FitAgentApp(service).run_test(size=(110, 30)) as pilot:
                await pilot.pause()
                rendered = "\n".join(
                    line.text for line in pilot.app.query_one("#chat", RichLog).lines
                )
                assert PROFILE_QUESTION in rendered and "чтобы открыть профиль" in rendered
            assert [request["input"] for request in requests] == [[PUBLIC_QUERY]]
        assert [purpose for purpose, _ in calls] == ["help_route", "help_answer", "help_verify"]
        assert calls[0][1] == {"message": PROFILE_QUESTION}
        assert service.store.token_usage()["input_tokens"] == 13
        assert service.store.token_usage()["output_tokens"] == 2
        assert "PRIVATE" not in service.store.logs()

    with TemporaryDirectory() as directory:
        asyncio.run(flow(directory))


def test_help_about_leaving_training_does_not_close_the_draft():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        service.save(profile())
        enable_help(directory, service)
        question = "Чем закрыть согласование тренировок?"
        answer = "Введите `/training выход`."
        calls = mock_models(client, route(query=question), reply(answer, TRAINING_EVIDENCE))
        service.chat("/training")
        draft = service.training_chat.draft_id
        assert draft is not None
        with mock_retrieval(vector=(0.0, 1.0)):
            assert service.chat_with_source(question) == (answer, None)
        assert service.training_chat.draft_id == draft
        assert store.chat_messages()[-1]["status"] == "help"
        assert store.chat_messages()[-1]["content"] == answer
        assert [purpose for purpose, _ in calls].count("training_program") == 1
        assert "training_route" not in {purpose for purpose, _ in calls}
        assert calls[2][1]["questions"][0]["passages"][0] == TRAINING_EVIDENCE
        service.chat("/training выход")
        assert service.training_chat.draft_id is None


def test_mixed_turn_keeps_full_history_but_passes_only_ordinary_part_for_weight():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        service.save(profile())
        seed_accepted_goal(service)
        enable_help(directory, service)
        help_part, action = "Как открыть профиль и ", "запиши мой вес 75 кг"
        question = help_part + action
        extract(
            client,
            operation(
                "вес 75 кг",
                category="measurements",
                key="weight_new",
                value={"text": "Вес 75 кг", "quantity": 75, "unit": "кг", "qualifier": None},
            ),
        )
        search_query = "Открытие профиля пользователя"
        calls = mock_models(
            client, mixed(("help", help_part), ("ordinary", action), search_query=search_query)
        )
        decisions = []
        with (
            mock_retrieval(decisions=decisions) as requests,
            patch("fitagent.documentation_help.help_passages", wraps=help_passages) as retrieve,
        ):
            answer, source_id = service.chat_with_source(question)
        assert GUIDANCE in answer and "Уточните условия плана." in answer
        assert service.current_profile()["weight"] == 75
        rows = store.chat_messages()
        assert source_id == rows[0]["id"]
        assert [(row["role"], row["content"]) for row in rows] == [
            ("user", question),
            ("assistant", answer),
        ]
        assert requests[0]["input"] == [search_query]
        assert retrieve.call_args.args[1] == [search_query]
        assert [item["state"] for item in decisions] == [PUBLIC_QUERY]
        assert "75" not in str(decisions[0])
        assert calls[1][1]["questions"][0]["question"] == PUBLIC_QUERY
        assert "75" not in str(calls[1][1])
        assert calls[3][1]["current_user_message"]["content"] == action
        assert calls[4][1]["current_user_message"] == action
        with store.connect() as db:
            assert db.execute("SELECT message_id, quote FROM fact_sources").fetchall()[0][:] == (
                rows[0]["id"],
                "вес 75 кг",
            )


def test_mixed_onboarding_turn_uses_answer_even_when_index_is_unavailable():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        index = enable_help(directory, service)
        index.path.unlink()
        service.start_chat()
        personal, help_part = "1996-01-01.", " И как открыть профиль?"
        calls = mock_models(client, mixed(("ordinary", personal), ("help", help_part)))
        with mock_retrieval() as requests:
            answer = service.chat(personal + help_part)
        assert UNAVAILABLE in answer and "Какой у вас рост" in answer
        assert service.onboarding.state()["answers"] == {"birth_date": "1996-01-01"}
        assert store.chat_messages()[-2]["content"] == personal + help_part
        assert requests == [] and [purpose for purpose, _ in calls] == ["help_route"]


def test_mixed_onboarding_accepts_a_sex_answer():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        service.start_chat()
        state = service.onboarding.state()
        state["answers"] = {"birth_date": "1996-01-01", "height": 170, "weight": 70}
        service.onboarding.write_state(state)
        mock_models(client, mixed(("ordinary", "женский и "), ("help", "как открыть профиль?")))
        with mock_retrieval():
            answer = service.chat("женский и как открыть профиль?")
        assert GUIDANCE in answer and "Какова ваша цель?" in answer
        assert service.onboarding.state()["answers"]["sex"] == "женский"


def test_mixed_onboarding_keeps_help_and_the_original_invalid_answer():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        enable_help(directory, service)
        service.start_chat()
        state = service.onboarding.state()
        date, help_part = "1996-13-01", " и как открыть профиль?"
        mock_models(client, mixed(("ordinary", date), ("help", help_part)))
        with mock_retrieval():
            answer = service.chat(date + help_part)
        assert GUIDANCE in answer and "Дата рождения" in answer
        assert service.onboarding.state() == state
        assert [row["content"] for row in store.chat_messages()[-2:]] == [date + help_part, answer]


def test_clear_between_onboarding_message_and_progress_cannot_restore_the_draft():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        enable_help(directory, service)
        service.start_chat()
        date, help_part = "1996-01-01", " и как открыть профиль?"
        mock_models(client, mixed(("ordinary", date), ("help", help_part)))
        write_state = service.onboarding.write_state

        def clear_then_write(state, *, session=None):
            Storage(directory).clear()
            write_state(state, session=session)

        with (
            mock_retrieval(),
            patch.object(service.onboarding, "write_state", side_effect=clear_then_write),
        ):
            assert error(lambda: service.chat(date + help_part)) == CHAT_SESSION_ERROR
        assert service.onboarding.state() is None and not store.chat_messages()


def test_mixed_help_survives_training_route_error_and_keeps_draft():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        service.save(profile())
        enable_help(directory, service)
        help_part, action = "Как открыть профиль и ", "замени бег ходьбой"
        mock_models(client, mixed(("help", help_part), ("ordinary", action)))
        service.chat("/training")
        draft = service.training_chat.draft_id
        structured = client.generate_structured.side_effect

        def respond(messages, schema, purpose="memory_extraction"):
            if purpose == "training_route":
                return '{"training_reply":"неверный тип"}'
            return structured(messages, schema, purpose)

        client.generate_structured.side_effect = respond
        with mock_retrieval():
            answer = service.chat(help_part + action)
        assert GUIDANCE in answer and TRAINING_ROUTE_ERROR in answer
        assert draft and service.training_chat.draft_id == draft
        assert [row["content"] for row in store.chat_messages()[-2:]] == [
            help_part + action,
            answer,
        ]


def test_help_survives_failed_ordinary_answer_without_committing_state():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        service.save(profile())
        enable_help(directory, service)
        help_part, action = "Как открыть профиль и ", "запиши мой вес 75 кг"
        mock_models(client, mixed(("help", help_part), ("ordinary", action)))
        client.generate_structured.return_value = "{}"
        with mock_retrieval():
            answer, source_id = service.chat_with_source(help_part + action)
        assert GUIDANCE in answer and MEMORY_ERROR in answer and source_id is None
        assert service.current_profile()["weight"] == 80
        assert [(row["status"], row["content"]) for row in store.chat_messages()] == [
            ("failed", help_part + action),
            ("help", answer),
        ]


def test_no_answer_and_embedding_failure_have_distinct_messages():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        index = enable_help(directory, service)
        for unsupported in (
            reply(None, ""),
            reply("Выжмите кнопку X.", "Цитата выдумана"),
            reply("Open the profile with /profile."),
        ):
            calls = mock_models(client, route(), unsupported)
            with mock_retrieval() as requests:
                assert service.chat(PROFILE_QUESTION) == NO_ANSWER
            assert len(requests) == 1 and calls[-1][0] == "help_answer"
        for status, vector in ((429, (1.0, 0.0)), (200, (1.0, 0.0, 0.0))):
            calls = mock_models(client, route())
            with mock_retrieval(status, vector):
                assert service.chat(PROFILE_QUESTION) == UNAVAILABLE
            assert [purpose for purpose, _ in calls] == ["help_route"]
        (index.root / "README.md").write_text("# Документация изменилась\n", encoding="utf-8")
        with mock_retrieval() as requests:
            assert service.chat(PROFILE_QUESTION) == UNAVAILABLE
        assert not requests


def test_compound_help_retrieves_each_question_and_drops_an_unbacked_claim():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        questions = [PROFILE_QUESTION, "Что делает команда `/training выход`?"]
        routing = route(questions[0])
        routing["questions"].extend(route(questions[1])["questions"])
        draft = {
            "answers": [
                [
                    {"text": GUIDANCE, "evidence": PROFILE_EVIDENCE},
                    {"text": "Пароль меняется в чате.", "evidence": PROFILE_EVIDENCE},
                ],
                [{"text": TRAINING_EVIDENCE, "evidence": TRAINING_EVIDENCE}],
            ]
        }
        calls = mock_models(client, routing, draft, [True, False, True])
        service.start_chat()
        state = service.onboarding.state()
        with mock_retrieval() as requests:
            answer = service.chat("Где открыть профиль и что делает `/training выход`?")
        assert answer == f"{GUIDANCE}\n\n{TRAINING_EVIDENCE}"
        assert [request["input"] for request in requests] == [questions]
        assert [group["question"] for group in calls[1][1]["questions"]] == questions
        assert len(calls[2][1]["claims"]) == 3 and service.onboarding.state() == state


def test_command_purpose_routes_typo_to_documentation_without_retrieval_api():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        question = "Подскажи, зачме нужен `/toknes`?"
        answer = "Команда `/tokens` открывает окно с графиком расхода токенов."
        calls = mock_models(
            client, route(query=question, command="/toknes"), reply(answer, TOKENS_EVIDENCE)
        )
        decisions = []
        with mock_retrieval(decisions=decisions) as requests:
            assert service.chat(question) == answer
        assert not requests and not decisions
        assert calls[1][1]["questions"] == [{"question": question, "passages": [TOKENS_EVIDENCE]}]
        assert [purpose for purpose, _ in calls] == ["help_route", "help_answer", "help_verify"]


def test_unanswered_direct_description_falls_back_to_reranking():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        question = "Как отправить график из /tokens в Telegram?"
        search_query = "Экспорт графика /tokens в Telegram"
        calls = mock_models(
            client, route(question, command="/tokens", search_query=search_query), reply(None, "")
        )
        decisions = []
        with mock_retrieval(decisions=decisions, score=lambda _: 0.1) as requests:
            assert service.chat(question) == NO_ANSWER
        assert [purpose for purpose, _ in calls] == ["help_route", "help_answer"]
        assert [request["input"] for request in requests] == [[search_query]]
        assert [item["state"] for item in decisions] == [question]


def test_search_rewrite_falls_back_when_literals_change():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        question = "Что делает /memory history для факта №7 без даты?"
        for original, rewrite in (
            (question, "История факта №7 без даты"),
            (question, "История /memory history факта №8 без даты"),
            (question, "История /memory history факта №7 с датой"),
            (question, "История /memory history факта №7 без даты, вес 75 кг"),
            (question, "  "),
            (
                "Что делает `/training выход` при согласовании?",
                "Согласование с /training выходом",
            ),
            (
                "По какой дате /progress сортирует замеры: замера или исправления?",
                "Как /progress сортирует замеры при исправлении даты?",
            ),
            (
                "Можно ли перенести данные из факта №7 в факт №8?",
                "Перенос данных из факта №8 в факт №7",
            ),
        ):
            mock_models(client, route(original, search_query=rewrite), reply(None, ""))
            with mock_retrieval() as requests:
                assert service.chat(original) == NO_ANSWER
            assert [request["input"] for request in requests] == [[original]]


def test_search_rewrite_cannot_reintroduce_words_from_the_ordinary_part():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        guide = enable_help(directory, service)
        help_part, action = "Как открыть профиль? ", "Запомни имя Ирина"
        message = help_part + action
        for rewrite in (
            message.casefold(),
            "как открыть профиль запомни имя ирина",
            "Профиль Ирина",
        ):
            mock_models(
                client, mixed(("help", help_part), ("ordinary", action), search_query=rewrite)
            )
            questions, ordinary = guide.route(message)
            with mock_retrieval() as requests:
                assert guide.answer(questions) == GUIDANCE
            assert ordinary == action
            assert [request["input"] for request in requests] == [[PUBLIC_QUERY]]


def test_search_rewrite_cannot_reintroduce_personal_words_removed_from_a_help_question():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        question = "Как указать аллергию?"
        mock_models(
            client, route(question, search_query="Указание аллергии Ирины"), reply(None, "")
        )
        with mock_retrieval() as requests:
            assert service.chat("Как указать аллергию Ирины?") == NO_ANSWER
        assert [request["input"] for request in requests] == [[question]]


def test_command_passage_requires_one_direct_description_and_an_unambiguous_name():
    entry = "`/training [условия]` — составить программу, `/training выход` — закрыть согласование."
    rows = [{"text": f"- {entry}"}, {"text": "Чтобы отменить запрос, введите `/training выход`."}]
    descriptions = command_descriptions(rows)
    assert command_passage(descriptions, "/training") == entry
    assert command_passage(descriptions, "/training выход") == entry
    assert command_passage(descriptions, "/training выхо") == entry
    assert command_passage(descriptions, "/trainin gвыход") is None
    assert command_passage(descriptions, "/train") is None
    assert not command_descriptions(rows[1:])
    conflict = command_descriptions(rows + [{"text": "`/training выход` — другой эффект."}])
    assert command_passage(conflict, "/training выход") is None
    assert not command_descriptions([{"text": f"```\n{entry}\n```"}])
    similar = [{"text": "`/logs` — описание."}, {"text": "`/logx` — другое описание."}]
    descriptions = command_descriptions(similar)
    assert command_passage(descriptions, "/logs") == similar[0]["text"]
    assert command_passage(descriptions, "/logz") is None


def test_rerank_orders_passages_and_accepts_the_threshold():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        calls = mock_models(client, route(command="/profile"))
        decisions = []
        token_passage = f"- {TOKENS_EVIDENCE}"
        with mock_retrieval(
            decisions=decisions,
            score=lambda passage: RERANK_THRESHOLD if passage == token_passage else 0.1,
        ) as requests:
            assert service.chat(PROFILE_QUESTION) == GUIDANCE
        assert [request["input"] for request in requests] == [[PUBLIC_QUERY]]
        assert [item["state"] for item in decisions] == [PUBLIC_QUERY]
        passages = calls[1][1]["questions"][0]["passages"]
        assert passages[0] == token_passage
        assert any(PROFILE_EVIDENCE in " ".join(passage.split()) for passage in passages[1:])


def test_low_rerank_score_skips_generation_but_keeps_answerable_subquestion():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        unknown = "Можно ли экспортировать график токенов?"
        calls = mock_models(client, route(query=unknown))
        with mock_retrieval(score=lambda _: RERANK_THRESHOLD - 0.01):
            assert service.chat(unknown) == NO_ANSWER
        assert [purpose for purpose, _ in calls] == ["help_route"]

        known = "Зачем нужна команда `/tokens`?"
        routing = route(query=unknown)
        routing["questions"].extend(route(query=known, command="/tokens")["questions"])
        calls = mock_models(client, routing, reply("Открывает график токенов.", TOKENS_EVIDENCE))
        decisions = []
        with mock_retrieval(decisions=decisions, score=lambda _: 0.0) as requests:
            result = service.chat(f"{unknown} {known}")
        assert [request["input"] for request in requests] == [[unknown]]
        assert [item["state"] for item in decisions] == [unknown]
        assert calls[1][1]["questions"] == [{"question": known, "passages": [TOKENS_EVIDENCE]}]
        assert (
            result
            == f"В документации не нашёл ответа на вопрос «{unknown}».\n\nОткрывает график токенов."
        )


def test_rerank_errors_are_unavailable_not_no_answer():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        enable_help(directory, service)
        for response in (
            httpx.Response(429, json={"error": "PRIVATE_PROVIDER_DETAIL"}),
            httpx.Response(200, json={"answers": {"passage_0": {"type": "noul", "noul": True}}}),
        ):
            calls = mock_models(client, route())
            with mock_retrieval(response=lambda _: response):
                assert service.chat(PROFILE_QUESTION) == UNAVAILABLE
            assert [purpose for purpose, _ in calls] == ["help_route"]
        with mock_retrieval(score=lambda _: True):
            assert service.chat(PROFILE_QUESTION) == UNAVAILABLE
        assert "PRIVATE" not in store.logs()


def test_compound_help_keeps_other_results_when_reranking_fails():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        failed = "Как закрыть программу тренировок?"
        routing = route(query=failed)
        routing["questions"].extend(route()["questions"])
        message = f"{failed} {PUBLIC_QUERY}"
        unavailable = f"Справка по вопросу «{failed}» сейчас недоступна. Повторите его позже."

        def fail_first(payload):
            if payload["state"] == failed:
                return httpx.Response(429)
            return None

        calls = mock_models(client, routing)
        decisions = []
        with mock_retrieval(decisions=decisions, response=fail_first):
            assert service.chat(message) == f"{unavailable}\n\n{GUIDANCE}"
        assert [item["state"] for item in decisions] == [failed, PUBLIC_QUERY]
        assert [group["question"] for group in calls[1][1]["questions"]] == [PUBLIC_QUERY]

        calls = mock_models(client, routing)
        with mock_retrieval(response=fail_first, score=lambda _: 0.1):
            assert service.chat(message) == (
                f"{unavailable}\n\nВ документации не нашёл ответа на вопрос «{PUBLIC_QUERY}»."
            )
        assert [purpose for purpose, _ in calls] == ["help_route"]


def test_compound_help_keeps_verified_answer_if_fallback_generation_fails():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        failed = "Как отправить график из /tokens в Telegram?"
        routing = route()
        routing["questions"].extend(route(query=failed, command="/tokens")["questions"])
        calls = mock_models(client, routing, {"answers": [reply()["answers"][0], []]})
        generate = client.generate_structured.side_effect

        def fail_fallback(messages, schema, purpose):
            if purpose == "help_answer" and any(name == "help_verify" for name, _ in calls):
                return "{}"
            return generate(messages, schema, purpose)

        client.generate_structured.side_effect = fail_fallback
        decisions = []
        with mock_retrieval(decisions=decisions):
            result = service.chat(f"{PUBLIC_QUERY} {failed}")
        assert [item["state"] for item in decisions] == [PUBLIC_QUERY, failed]
        assert result == (
            f"{GUIDANCE}\n\nСправка по вопросу «{failed}» сейчас недоступна. Повторите его позже."
        )


def test_help_search_includes_exact_command_even_outside_dense_top_three():
    command = "`/clear` удаляет профиль и историю."
    metadata = "- Исходный файл: `clear.py`\n- Версия документа: 0.1.0"
    texts = [metadata, "Первая тема.", "Вторая тема.", "Третья тема.", command]
    rows = [
        {"text": text, "vector": (0.0, 1.0) if text == command else (1.0, 0.0)} for text in texts
    ]
    (result,) = help_passages(rows, ["Что удаляет /clear?"], [(1.0, 0.0)])
    assert command in result and metadata not in result
    assert embedding_query("Как выйти из FitAgent?") == "Как выйти из приложение?"
    assert embedding_query("Что показывает `fitagent logs`?") == "Что показывает `fitagent logs`?"


def test_help_bm25_ranks_by_term_frequency_and_normalizes_length():
    dense = ["Утренний обзор.", "Дневной обзор.", "Вечерний обзор."]
    once = "Архив история обзор."
    repeated = "Архив архив обзор."
    shorter = "Архив обзор."
    longer = "Архив обзор расписание справка настройка."
    rows = [{"text": text, "vector": (1.0, 0.0)} for text in dense] + [
        {"text": text, "vector": (0.0, 1.0)} for text in (once, longer, shorter, repeated)
    ]
    (result,) = help_passages(rows, ["Архив"], [(1.0, 0.0)])
    assert result == [*dense, repeated, shorter, once]


def test_help_bm25_gives_more_weight_to_rare_words_and_slash_commands():
    dense = ["Режим дневной.", "Режим утренний.", "Режим вечерний."]
    rare = "Архив список."
    graph = "График справка."
    command = "`/tokens` справка."
    rows = [{"text": text, "vector": (1.0, 0.0)} for text in dense] + [
        {"text": text, "vector": (0.0, 1.0)} for text in (graph, command, rare)
    ]
    words, commands = help_passages(
        rows, ["Режим архив", "График /tokens"], [(1.0, 0.0), (1.0, 0.0)]
    )
    assert words == [*dense, rare]
    assert commands == [*dense, command, graph]


def test_help_bm25_works_without_lexical_terms():
    vector = (1.0, 0.0)
    assert help_passages([{"text": "!!!", "vector": vector}], ["Архив"], [vector]) == [["!!!"]]
    assert help_passages([], ["Архив"], [vector]) == [[]]


def test_fixed_only_index_and_non_help_turn_do_not_request_embeddings():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        service.save(profile())
        seed_accepted_goal(service)
        root = source_project(directory)
        guide = DocumentationHelp(service.store, client, service.audit, root=root)
        write_index(guide.path, root, "fixed")
        service.documentation_help = guide
        calls = mock_models(
            client,
            lambda payload: route() if payload["message"] == PROFILE_QUESTION else route(""),
        )
        with mock_retrieval() as requests:
            assert service.chat(PROFILE_QUESTION) == UNAVAILABLE
            assert service.chat("Как рассчитать калории?") == "Ответ"
        assert not requests
        assert [purpose for purpose, _ in calls] == [
            "help_route",
            "help_route",
            "memory_extraction",
            "goal_planning",
        ]


def test_corrupt_fixed_metadata_does_not_break_markdown_help():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        index = enable_help(directory, service)
        write_index(index.path, index.root, "fixed")
        with service.store.connect() as db:
            db.execute("ATTACH DATABASE ? AS rag", (str(index.path),))
            db.execute(
                "UPDATE rag.rag_indexes SET endpoint=CAST(x'ff' AS TEXT) WHERE strategy='fixed'"
            )
        mock_models(client, route())
        with mock_retrieval():
            assert service.chat(PROFILE_QUESTION) == GUIDANCE


def test_invalid_mixed_route_cannot_invent_actions_or_write_to_a_cleared_session():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        enable_help(directory, service)
        action = "запиши вес 75 кг"
        for question, parts in (
            (PROFILE_QUESTION, (("help", PROFILE_QUESTION), ("ordinary", action))),
            ("не" + action, (("help", "не"), ("ordinary", action))),
        ):
            mock_models(client, mixed(*parts))
            with mock_retrieval() as requests:
                assert error(lambda: service.chat(question)) == ROUTE_ERROR
            assert requests == []
        assert not store.chat_messages()
        question = PROFILE_QUESTION + " " + action
        parts = [
            {"kind": "help", "text": PROFILE_QUESTION + " "},
            {"kind": "ordinary", "text": action},
        ]
        for bad_question in (question, question.replace("?", "")):
            mock_models(client, route(query=bad_question, parts=parts))
            with mock_retrieval() as requests:
                assert error(lambda: service.chat(question)) == ROUTE_ERROR
            assert not requests and not store.chat_messages()

        def clear_during_search(event):
            if event == "api_usage":
                Storage(directory).clear()

        service.documentation_help.audit = lambda kind, details: clear_during_search(kind)
        mock_models(client, route())
        with mock_retrieval():
            assert error(lambda: service.chat(PROFILE_QUESTION)) == CHAT_SESSION_ERROR
        assert not store.chat_messages() and service.onboarding.state() is None


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(test)
        for name, test in globals().items()
        if name.startswith("test_")
    )
