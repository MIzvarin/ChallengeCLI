"""Chat help through the real service, local index, and mocked provider APIs."""

import json
import os
import re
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

from fitagent.documentation_help import (
    CLARIFY,
    NO_ANSWER,
    ROUTE_ERROR,
    UNAVAILABLE,
    DocumentationHelp,
)
from fitagent.domain import GOAL_MAX_LENGTH
from fitagent.memory_schema import MEMORY_ERROR
from fitagent.provider import DEFAULT_MODEL, GO_CHAT_URL, ModelClient, RoutingServiceError
from fitagent.rag_chunks import corpus_digest, read_documentation, split_document
from fitagent.rag_embeddings import DEFAULT_EMBEDDING_MODEL, GO_EMBEDDINGS_URL
from fitagent.rag_history import HISTORY_BYTES, HISTORY_MESSAGE_CHARS, HISTORY_MESSAGES
from fitagent.rag_rerank import GO_DECISIONS_URL, RERANK_MODEL, RERANK_THRESHOLD
from fitagent.rag_search import (
    command_descriptions,
    command_passage,
    embedding_query,
    help_passages,
)
from fitagent.rag_storage import load_markdown_index, save_indexes
from fitagent.storage import CHAT_SESSION_ERROR, Storage
from fitagent.training_chat import ROUTE_ERROR as TRAINING_ROUTE_ERROR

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


def enable_help(directory, service, *, use_cache=True):
    root = source_project(directory)
    help_service = DocumentationHelp(
        service.store, service.client, service.audit, root=root, use_cache=use_cache
    )
    write_index(help_service.path, root)
    service.documentation_help = help_service
    return help_service


def route(query=PUBLIC_QUERY, parts=(), *, command=None, search_query=None, clarify=False):
    return {
        "clarify": clarify,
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


def cite_draft(draft, groups):
    answers = []
    for claims, group in zip(draft["answers"], groups):
        passages = group["passages"]
        cited = []
        for claim in claims:
            row = next(
                (row for row in passages if claim["evidence"] in " ".join(row["text"].split())),
                passages[0],
            )
            cited.append(
                {
                    "source": row["source"],
                    "chunk_id": row["chunk_id"],
                    "evidence_first_line": 1,
                    "evidence_last_line": 1201,
                    **claim,
                }
            )
        answers.append(cited)
    return {"answers": answers}


def assert_cited_answer(answer, text=GUIDANCE, source="README.md", evidence=PROFILE_EVIDENCE):
    assert answer.startswith(f"{text}\n\n**Источники**\n\n")
    assert re.search(rf"\d+\. `{re.escape(source)}` .*чанк `[a-f0-9]{{64}}`", answer)
    assert "**Цитаты**" in answer
    assert evidence in " ".join(answer.split())


def mock_models(client, routing, grounded=None, approved=None, *, summarize=None):
    calls = []

    def generate(messages, schema, purpose="memory_extraction"):
        assert schema["additionalProperties"] is False
        payload = json.loads(messages[-1]["content"])
        calls.append((purpose, payload))
        if purpose == "help_route":
            result = routing(payload) if callable(routing) else routing
        elif purpose == "help_history_summary":
            assert summarize is not None
            result = summarize(payload)
        elif purpose == "help_answer":
            draft = grounded(payload) if callable(grounded) else grounded
            result = cite_draft(reply() if draft is None else draft, payload["questions"])
        elif purpose == "help_verify":
            decisions = approved if approved is not None else ["evidence"] * len(payload["claims"])
            result = {
                "decisions": {
                    claim["id"]: {"reason": "Проверка.", "support": support}
                    for claim, support in zip(payload["claims"], decisions)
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


def test_help_follow_up_uses_ordinary_dialogue_only_to_resolve_the_topic():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        enable_help(directory, service)
        user = "Подготовь отчёт для Ирины."
        assistant = "График можно открыть командой `/tokens`."
        store.save_exchange(store.session_id(), user, assistant, service.clock(), "complete")
        follow_up = "Как это работает?"
        resolved = "Что показывает график `/tokens`?"
        calls = mock_models(
            client,
            route(resolved, search_query="График /tokens для Ирины"),
            reply("Команда `/tokens` открывает график расхода токенов.", TOKENS_EVIDENCE),
        )
        decisions = []
        with mock_retrieval(decisions=decisions) as requests:
            answer = service.chat(follow_up)
        assert_cited_answer(
            answer, "Команда `/tokens` открывает график расхода токенов.", evidence=TOKENS_EVIDENCE
        )
        assert calls[0] == (
            "help_route",
            {
                "message": follow_up,
                "history": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
            },
        )
        assert [request["input"] for request in requests] == [[resolved]]
        assert [item["state"] for item in decisions] == [resolved]
        assert calls[1][1]["questions"][0]["question"] == resolved
        assert calls[2][1]["claims"][0]["question"] == resolved
        assert "Ирины" not in str(calls[1:])
        assert assistant not in str(calls[1:])
        assert store.chat_messages()[-2]["content"] == follow_up


def test_ambiguous_help_follow_up_asks_for_clarification_without_search():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        enable_help(directory, service)
        store.save_exchange(
            store.session_id(),
            "Расскажи о /tokens и /logs.",
            "У FitAgent есть окна графика и журнала.",
            service.clock(),
            "help",
        )
        calls = mock_models(client, route("", clarify=True))
        with mock_retrieval() as requests:
            assert service.chat("Как это работает?") == CLARIFY
        assert [purpose for purpose, _ in calls] == ["help_route"]
        assert requests == []
        assert store.chat_messages()[-1]["status"] == "help"


def test_ambiguous_help_follow_up_keeps_the_ordinary_part_of_a_mixed_turn():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        enable_help(directory, service)
        service.start_chat()
        store.save_exchange(
            store.session_id(),
            "Расскажи о /tokens и /logs.",
            "У FitAgent есть окна графика и журнала.",
            service.clock(),
            "help",
        )
        ordinary, help_part = "1996-01-01. ", "И как это работает?"
        calls = mock_models(
            client,
            route(
                "",
                (
                    {"kind": "ordinary", "text": ordinary},
                    {"kind": "help", "text": help_part},
                ),
                clarify=True,
            ),
        )
        message = ordinary + help_part
        with mock_retrieval() as requests:
            answer = service.chat(message)
        assert CLARIFY in answer
        assert service.onboarding.state()["answers"]["birth_date"] == "1996-01-01"
        assert store.chat_messages()[-2]["content"] == message
        assert [purpose for purpose, _ in calls] == ["help_route"]
        assert requests == []


def test_follow_up_after_new_ordinary_topic_stays_in_ordinary_chat():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        service.save(profile())
        seed_accepted_goal(service)
        enable_help(directory, service)
        session, now = store.session_id(), service.clock()
        store.save_exchange(session, PROFILE_QUESTION, GUIDANCE, now, "help")
        store.save_exchange(
            session, "Какие упражнения делать дома?", "Можно начать с приседаний.", now, "complete"
        )
        calls = mock_models(client, route(""))
        with mock_retrieval() as requests:
            assert service.chat("Как это делать?") == "Ответ"
        assert calls[0][1]["history"][-1]["content"] == "Можно начать с приседаний."
        assert requests == []
        assert all(purpose not in {"help_answer", "help_verify"} for purpose, _ in calls)


def test_help_routing_history_is_bounded_and_belongs_to_the_current_session():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        guide = enable_help(directory, service)
        session, now = store.session_id(), service.clock()
        for index in range(HISTORY_MESSAGES - 1):
            store.message("user", f"Реплика {index}", now)
        store.message("assistant", "а" * (HISTORY_MESSAGE_CHARS + 1), now, "help")
        store.message("user", "Незавершённый запрос", now, "pending")
        store.message("user", "Неуспешный запрос", now, "failed")
        calls = mock_models(client, route(""))
        follow_up = "Как это работает?"
        assert guide.prepare_turn(follow_up, session, service.clock) == (follow_up, "")
        history = calls[0][1]["history"]
        assert [row["content"] for row in history[:-1]] == [
            f"Реплика {index}" for index in range(HISTORY_MESSAGES - 1)
        ]
        assert history[-1] == {"role": "assistant", "content": "а" * HISTORY_MESSAGE_CHARS}

        service.clear()
        assert error(lambda: guide.prepare_turn(follow_up, session, service.clock)) == (
            CHAT_SESSION_ERROR
        )
        assert len(calls) == 1
        assert guide.prepare_turn(follow_up, store.session_id(), service.clock) == (follow_up, "")
        assert calls[-1][1]["history"] == []


def test_help_resolves_a_reference_from_the_summary_beyond_the_recent_window():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        enable_help(directory, service)
        session, now = store.session_id(), service.clock()
        old_question, old_answer = "Где посмотреть расход?", "График доступен через `/tokens`."
        assert store.save_exchange(session, old_question, old_answer, now, "help")
        for index in range(HISTORY_MESSAGES):
            store.message("user", f"Реплика {index}", now)

        summary = "Ранее обсуждали график расхода токенов `/tokens`."
        resolved = "Что делает команда `/tokens`?"
        calls = mock_models(
            client,
            route(resolved, command="/tokens"),
            reply("Команда `/tokens` открывает окно графика.", TOKENS_EVIDENCE),
            summarize=lambda _: {"summary": summary},
        )
        follow_up = "Вернёмся к тому графику: как он работает?"
        with mock_retrieval() as requests:
            answer = service.chat(follow_up)
        assert_cited_answer(
            answer, "Команда `/tokens` открывает окно графика.", evidence=TOKENS_EVIDENCE
        )
        assert [purpose for purpose, _ in calls] == [
            "help_history_summary",
            "help_route",
            "help_answer",
            "help_verify",
        ]
        assert calls[0][1] == {
            "previous_summary": "",
            "messages": [
                {"role": "user", "content": old_question},
                {"role": "assistant", "content": old_answer},
            ],
        }
        assert calls[1][1]["history_summary"] == summary
        assert calls[1][1]["history"] == [
            {"role": "user", "content": f"Реплика {index}"} for index in range(HISTORY_MESSAGES)
        ]
        assert calls[2][1]["questions"][0]["question"] == resolved
        assert summary not in str(calls[2:])
        assert old_answer not in str(calls[1:])
        assert requests == []


def test_help_summary_is_reused_and_updates_only_when_another_message_ages_out():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        guide = enable_help(directory, service)
        session, now = store.session_id(), service.clock()
        store.message("user", "Первый вопрос", now)
        pending = store.message("user", "Запрос из другого окна", now, "pending")
        store.message("assistant", "Ранний ответ", now, "help")
        for index in range(HISTORY_MESSAGES):
            store.message("user", f"Реплика {index}", now)

        calls = mock_models(
            client, route(""), summarize=lambda data: {"summary": data["messages"][-1]["content"]}
        )
        guide.prepare_turn("Следующий вопрос", session, service.clock)
        assert [purpose for purpose, _ in calls] == ["help_history_summary", "help_route"]
        assert calls[-1][1]["history_summary"] == "Ранний ответ"
        calls.clear()
        reopened = DocumentationHelp(Storage(directory), client, service.audit, root=guide.root)
        reopened.prepare_turn("Повторный вопрос", session, service.clock)
        assert [purpose for purpose, _ in calls] == ["help_route"]
        assert calls[-1][1]["history_summary"] == "Ранний ответ"

        calls.clear()
        store.message("assistant", "Самый новый ответ", now)
        reopened.prepare_turn("Следующий вопрос", session, service.clock)
        assert calls[0] == (
            "help_history_summary",
            {
                "previous_summary": "Ранний ответ",
                "messages": [{"role": "user", "content": "Реплика 0"}],
            },
        )
        assert calls[-1][1]["history_summary"] == "Реплика 0"

        calls.clear()
        store.set_status(pending, "complete", session=session)
        reopened.prepare_turn("Запрос завершился", session, service.clock)
        assert calls[0][1]["previous_summary"] == ""
        assert [row["content"] for row in calls[0][1]["messages"]] == [
            "Первый вопрос",
            "Запрос из другого окна",
            "Ранний ответ",
            "Реплика 0",
        ]


def test_help_summary_failure_preserves_routing_with_the_recent_history():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        guide = enable_help(directory, service)
        session, now = store.session_id(), service.clock()
        store.message("user", "Старый вопрос", now)
        recent = ("😊\n" * HISTORY_MESSAGE_CHARS)[:HISTORY_MESSAGE_CHARS]
        for _ in range(HISTORY_MESSAGES):
            store.message("assistant", recent, now)

        # A summary that violates its schema must never enter the router or the cache.
        calls = mock_models(client, route(""), summarize=lambda _: {"summary": 42})
        assert guide.prepare_turn("Как это работает?", session, service.clock) == (
            "Как это работает?",
            "",
        )
        assert [purpose for purpose, _ in calls] == ["help_history_summary", "help_route"]
        context = dict(calls[-1][1])
        context.pop("message")
        assert "history_summary" not in context
        assert len(context["history"]) == HISTORY_MESSAGES
        assert all(recent.startswith(row["content"]) for row in context["history"])
        assert len(json.dumps(context, ensure_ascii=False).encode("utf-8")) <= HISTORY_BYTES

        calls = mock_models(client, route(""), summarize=lambda _: {"summary": "Ранний вопрос"})
        guide.prepare_turn("Как это работает?", session, service.clock)
        assert [purpose for purpose, _ in calls] == ["help_history_summary", "help_route"]
        context = dict(calls[-1][1])
        context.pop("message")
        assert context["history_summary"] == "Ранний вопрос"
        assert len(context["history"]) == HISTORY_MESSAGES
        assert len(json.dumps(context, ensure_ascii=False).encode("utf-8")) <= HISTORY_BYTES


def test_clear_during_help_summary_does_not_restore_it_or_send_the_old_context():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        guide = enable_help(directory, service)
        session, now = store.session_id(), service.clock()
        for index in range(HISTORY_MESSAGES + 1):
            store.message("user", f"Реплика {index}", now)

        def summarize(_):
            Storage(directory).clear()
            return {"summary": "Старая переписка."}

        calls = mock_models(client, route(""), summarize=summarize)
        assert error(lambda: guide.prepare_turn("Уточнение", session, service.clock)) == (
            CHAT_SESSION_ERROR
        )
        assert [purpose for purpose, _ in calls] == ["help_history_summary"]
        guide.prepare_turn("Уточнение", store.session_id(), service.clock)
        assert calls[-1] == ("help_route", {"message": "Уточнение", "history": []})
        for index in range(HISTORY_MESSAGES):
            store.message("user", f"Новая реплика {index}", now)
        _, older, saved, cached = store.help_history(
            store.session_id(), limit=HISTORY_MESSAGES, chars=100
        )
        assert not older and saved is None and cached is None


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
            result, source_id = service.chat_with_source(question)
        assert source_id is None
        assert_cited_answer(result, answer, "fitagent/Guide.md", TRAINING_EVIDENCE)
        assert service.training_chat.draft_id == draft
        assert store.chat_messages()[-1]["status"] == "help"
        assert store.chat_messages()[-1]["content"] == result
        assert [purpose for purpose, _ in calls].count("training_program") == 1
        assert "training_route" not in {purpose for purpose, _ in calls}
        assert calls[2][1]["questions"][0]["passages"][0]["text"] == TRAINING_EVIDENCE
        service.chat("/training выход")
        assert service.training_chat.draft_id is None


def test_mixed_turn_keeps_full_history_but_passes_only_ordinary_part_for_weight():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        service.save(profile())
        seed_accepted_goal(service)
        enable_help(directory, service)
        assert store.save_exchange(
            store.session_id(),
            "Где посмотреть мой профиль?",
            "Для этого есть отдельное окно.",
            service.clock(),
            "complete",
        )
        help_part, action = "А как его открыть? И ", "запиши мой вес 75 кг"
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
        assert source_id == rows[-2]["id"]
        assert [(row["role"], row["content"]) for row in rows[-2:]] == [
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
                source_id,
                "вес 75 кг",
            )


def test_formatted_onboarding_answers_bypass_help_routing():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        service.start_chat()
        assert "рост" in service.chat("1996-07-14")
        assert "вес" in service.chat("180")
        assert "пол" in service.chat("74")
        client.generate_structured.assert_not_called()
        assert service.onboarding.state()["answers"] == {
            "birth_date": "1996-07-14",
            "height": 180,
            "weight": 74,
        }
        assert not service.onboarding.accepts_standalone_answer("Как выбрать пол?")


def test_help_router_receives_only_goals_within_the_form_limit():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        service.start_chat()
        for answer in ("1996-07-14", "180", "74", "мужской"):
            service.chat(answer)
        goal = "Хочу улучшить выносливость".ljust(GOAL_MAX_LENGTH, ".")
        calls = mock_models(client, route(""))
        assert "до 4000 символов" in error(lambda: service.chat(goal + "а"))
        assert not calls
        assert "целевой вес" in service.chat(goal)
        assert [(purpose, payload["message"]) for purpose, payload in calls] == [
            ("help_route", goal)
        ]
        assert service.onboarding.state()["answers"]["goal"] == goal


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


def test_direct_help_request_uses_cloud_search_without_chat_history():
    with TemporaryDirectory() as directory:
        store, client, service = fixture(directory)
        guide = enable_help(directory, service)
        calls = mock_models(client, None)
        with mock_retrieval() as requests:
            assert_cited_answer(guide.answer_request(PUBLIC_QUERY))
        assert [request["input"] for request in requests] == [[PUBLIC_QUERY]]
        assert [purpose for purpose, _ in calls] == ["help_answer", "help_verify"]
        assert not store.chat_messages()


def test_no_answer_and_embedding_failure_have_distinct_messages():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        index = enable_help(directory, service, use_cache=False)
        for unsupported in (
            reply(None, ""),
            reply("Выжмите кнопку X.", "Цитата выдумана"),
            reply("   "),
            {"answers": [[{**reply()["answers"][0][0], "source": "not-a-source.md"}]]},
            {"answers": [[{**reply()["answers"][0][0], "chunk_id": "not-a-chunk"}]]},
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


def test_quote_is_verbatim_in_the_indicated_chunk():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        guide = enable_help(directory, service, use_cache=False)
        rows, _ = load_markdown_index(guide.path, GO_EMBEDDINGS_URL, DEFAULT_EMBEDDING_MODEL, None)
        by_id = {row["id"]: row for row in rows}
        mock_models(client, route())
        with mock_retrieval():
            result = service.chat(PROFILE_QUESTION)
        assert_cited_answer(result)
        source, chunk_id = re.search(r"1\. `([^`]+)` .*чанк `([a-f0-9]{64})`", result).groups()
        (quote,) = re.findall(r"\[1\]\n\n```\n(.*?)\n```", result, re.DOTALL)
        assert "\n" in quote
        assert source == by_id[chunk_id]["source"]
        assert quote in by_id[chunk_id]["text"]
        wrong_chunk = next(row for row in rows if TOKENS_EVIDENCE in row["text"])
        calls = mock_models(
            client,
            route(),
            {"answers": [[{**reply()["answers"][0][0], "chunk_id": wrong_chunk["id"]}]]},
        )
        with mock_retrieval():
            assert service.chat(PROFILE_QUESTION) == NO_ANSWER
        assert [purpose for purpose, _ in calls] == ["help_route", "help_answer", "help_answer"]


def test_cloud_help_verifies_and_displays_a_numeric_answer():
    question = "Сколько измерений веса показывает `/progress`?"
    quote = "`/progress` показывает последние 30 измерений веса."
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        guide = enable_help(directory, service)
        readme = guide.root / "README.md"
        readme.write_text(readme.read_text(encoding="utf-8") + f"\n{quote}\n", encoding="utf-8")
        write_index(guide.path, guide.root)
        calls = mock_models(client, route(question), reply("30", quote))
        with mock_retrieval():
            result = service.chat(question)
    assert_cited_answer(result, text="30", evidence=quote)
    assert calls[-1][0] == "help_verify"
    assert calls[-1][1]["claims"][0]["text"] == "30"


def test_quote_line_range_recovers_literal_text_before_semantic_verification():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service, use_cache=False)
        draft = reply(evidence=f"«{PROFILE_EVIDENCE}»")
        draft["answers"][0][0].update(evidence_first_line=1, evidence_last_line=2)
        calls = mock_models(client, route(), draft)
        with mock_retrieval():
            result = service.chat(PROFILE_QUESTION)
        assert_cited_answer(result)
        exact = PROFILE_EVIDENCE.replace(" используйте ", "\nиспользуйте ")
        assert f"```\n{exact}\n```" in result
        assert calls[-1][1]["claims"][0]["evidence"] == exact

        calls = mock_models(client, route(), draft, ["none"])
        with mock_retrieval():
            assert service.chat(PROFILE_QUESTION) == NO_ANSWER
        assert calls[-1][0] == "help_verify"

        draft = reply(evidence="используйте `/profile`.")
        mock_models(client, route(), draft, ["passage"])
        with mock_retrieval():
            result = service.chat(PROFILE_QUESTION)
        assert f"```\n{exact}\n```" in result


def test_missing_answer_gets_one_focused_pass_over_ranked_chunks():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)

        def draft(payload):
            (group,) = payload["questions"]
            return reply() if len(group["passages"]) == 2 else reply(None)

        calls = mock_models(client, route(), draft)
        with mock_retrieval():
            assert_cited_answer(service.chat(PROFILE_QUESTION))
        first, focused = [data for purpose, data in calls if purpose == "help_answer"]
        assert len(first["questions"][0]["passages"]) == 3
        assert focused["questions"][0]["passages"] == first["questions"][0]["passages"][:2]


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
        calls = mock_models(client, routing, draft, ["evidence", "none", "evidence"])
        service.start_chat()
        state = service.onboarding.state()
        with mock_retrieval() as requests:
            answer = service.chat("Где открыть профиль и что делает `/training выход`?")
        assert_cited_answer(answer)
        assert_cited_answer(
            answer[answer.index(f"\n\n{TRAINING_EVIDENCE}\n") + 2 :],
            TRAINING_EVIDENCE,
            "fitagent/Guide.md",
            TRAINING_EVIDENCE,
        )
        assert "Пароль меняется" not in answer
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
            result = service.chat(question)
        assert_cited_answer(result, answer, evidence=TOKENS_EVIDENCE)
        assert not requests and not decisions
        (group,) = calls[1][1]["questions"]
        assert group["question"] == question
        (passage,) = group["passages"]
        assert passage["text"] == TOKENS_EVIDENCE and passage["source"] == "README.md"
        assert passage["chunk_id"] in result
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
        enable_help(directory, service, use_cache=False)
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
        guide = enable_help(directory, service, use_cache=False)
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
            questions, ordinary, clarify = guide.route(message, [])
            with mock_retrieval() as requests:
                assert_cited_answer(guide.answer(questions))
            assert ordinary == action
            assert not clarify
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
    for command in ("/training", "/training выход", "/training выхо"):
        assert command_passage(descriptions, command) == {**rows[0], "excerpt": entry}
    assert command_passage(descriptions, "/trainin gвыход") is None
    assert command_passage(descriptions, "/train") is None
    assert not command_descriptions(rows[1:])
    conflict = command_descriptions(rows + [{"text": "`/training выход` — другой эффект."}])
    assert command_passage(conflict, "/training выход") is None
    assert not command_descriptions([{"text": f"```\n{entry}\n```"}])
    similar = [{"text": "`/logs` — описание."}, {"text": "`/logx` — другое описание."}]
    descriptions = command_descriptions(similar)
    assert command_passage(descriptions, "/logs")["excerpt"] == similar[0]["text"]
    assert command_passage(descriptions, "/logz") is None


def test_rerank_orders_passages_and_accepts_the_threshold():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service)
        question = "Какая команда показывает график расхода токенов?"
        answer = "График расхода токенов открывает команда `/tokens`."
        calls = mock_models(client, route(question), reply(answer, TOKENS_EVIDENCE))
        decisions = []
        token_passage = f"- {TOKENS_EVIDENCE}"
        with mock_retrieval(
            decisions=decisions,
            score=lambda passage: RERANK_THRESHOLD if passage == token_passage else 0.1,
        ) as requests:
            assert_cited_answer(service.chat(question), answer, evidence=TOKENS_EVIDENCE)
        assert [request["input"] for request in requests] == [[question]]
        assert [item["state"] for item in decisions] == [question]
        passages = calls[1][1]["questions"][0]["passages"]
        assert passages[0]["text"] == token_passage
        assert any(PROFILE_EVIDENCE in " ".join(p["text"].split()) for p in passages[1:])


def test_low_rerank_score_skips_generation_but_keeps_answerable_subquestion():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        enable_help(directory, service, use_cache=False)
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
        (group,) = calls[1][1]["questions"]
        assert group["question"] == known and group["passages"][0]["text"] == TOKENS_EVIDENCE
        refusal = f"Не знаю: в документации нет ответа на вопрос «{unknown}». {CLARIFY}\n\n"
        assert result.startswith(refusal)
        assert_cited_answer(
            result[len(refusal) :], "Открывает график токенов.", evidence=TOKENS_EVIDENCE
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
        enable_help(directory, service, use_cache=False)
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
            result = service.chat(message)
        assert result.startswith(unavailable)
        assert_cited_answer(result[len(unavailable) + 2 :])
        assert [item["state"] for item in decisions] == [failed, failed, PUBLIC_QUERY]
        assert [group["question"] for group in calls[1][1]["questions"]] == [PUBLIC_QUERY]

        calls = mock_models(client, routing)
        with mock_retrieval(response=fail_first, score=lambda _: 0.1):
            assert service.chat(message) == (
                f"{unavailable}\n\nНе знаю: в документации нет ответа на вопрос «{PUBLIC_QUERY}». "
                f"{CLARIFY}"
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
        assert_cited_answer(result)
        assert result.endswith(
            f"Справка по вопросу «{failed}» сейчас недоступна. Повторите его позже."
        )


def test_help_search_includes_exact_command_even_outside_dense_top_three():
    command = "`/clear` удаляет профиль и историю."
    metadata = "- Исходный файл: `clear.py`\n- Версия документа: 0.1.0"
    texts = [metadata, "Первая тема.", "Вторая тема.", "Третья тема.", command]
    rows = [
        {"text": text, "vector": (0.0, 1.0) if text == command else (1.0, 0.0)} for text in texts
    ]
    (result,) = help_passages(rows, ["Что удаляет /clear?"], [(1.0, 0.0)])
    assert rows[-1] in result and rows[0] not in result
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
    assert [row["text"] for row in result] == [*dense, repeated, shorter, once]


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
    assert [row["text"] for row in words] == [*dense, rare]
    assert [row["text"] for row in commands] == [*dense, command, graph]


def test_help_bm25_works_without_lexical_terms():
    vector = (1.0, 0.0)
    row = {"text": "!!!", "vector": vector}
    assert help_passages([row], ["Архив"], [vector]) == [[row]]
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
            assert_cited_answer(service.chat(PROFILE_QUESTION))


def test_route_service_failures_are_distinct_from_invalid_decisions_and_keep_draft():
    with TemporaryDirectory() as directory, patch.dict(os.environ, {"FITAGENT_OFFLINE": "0"}):
        store, _, service = fixture(directory)
        events = []
        service.client = ModelClient(
            "PRIVATE-key",
            GO_CHAT_URL,
            DEFAULT_MODEL,
            store.session_id(),
            lambda kind, data: events.append((kind, data)),
        )
        guide = enable_help(directory, service)
        chat = service.training_chat
        chat.draft_id, chat.ready, chat.last_reply = "draft", True, "Три раза?"
        malformed_decision = httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "PRIVATE-invalid"}],
                    }
                ],
            },
        )
        for ask, parse_error in (
            (lambda: service.chat("PRIVATE-вопрос"), ROUTE_ERROR),
            (lambda: chat.respond("PRIVATE-ответ"), TRAINING_ROUTE_ERROR),
        ):
            for result, expected in (
                (httpx.ConnectError("PRIVATE-network"), RoutingServiceError.NETWORK),
                (httpx.Response(503, text="PRIVATE-error"), RoutingServiceError.UNAVAILABLE),
                (httpx.Response(200, text="PRIVATE-error"), RoutingServiceError.RESPONSE),
                (httpx.Response(200, json={"status": "incomplete"}), RoutingServiceError.RESPONSE),
                (malformed_decision, parse_error),
            ):
                with (
                    patch.dict("fitagent.inference.circuits", clear=True),
                    patch.object(httpx.Client, "send", side_effect=[result, result]) as send,
                ):
                    message = error(ask)
                assert (
                    message == expected
                    and "PRIVATE" not in message
                    and send.call_count
                    == (
                        2
                        if expected
                        in (RoutingServiceError.NETWORK, RoutingServiceError.UNAVAILABLE)
                        else 1
                    )
                )
                assert "Повторите" in message or "разобрать" in message
                assert chat.draft_id == "draft" and chat.ready and chat.last_reply == "Три раза?"
                assert not store.chat_messages() and "PRIVATE" not in str(events)
        with (
            patch.dict(os.environ, {"FITAGENT_OFFLINE": "1"}),
            patch.object(httpx.Client, "send") as send,
        ):
            assert error(lambda: guide.route("Вопрос", [])) == RoutingServiceError.OFFLINE
            send.assert_not_called()


def test_cloud_router_accepts_only_consistent_single_intent_spans():
    with TemporaryDirectory() as directory:
        _, client, service = fixture(directory)
        guide = enable_help(directory, service, use_cache=False)
        message = "Подбери упражнения для дома"
        ordinary = [{"kind": "ordinary", "text": message}]
        for parts in (
            ordinary,
            [{"kind": "ordinary", "text": part} for part in ("Подбери ", "упражнения для дома")],
        ):
            calls = mock_models(client, route(query=None, parts=parts))
            assert guide.route(message, []) == ({}, message, False)
            assert len(calls) == 1

        help_parts = [{"kind": "help", "text": PROFILE_QUESTION}]
        mock_models(client, route(query=PROFILE_QUESTION, parts=help_parts))
        questions, text, clarify = guide.route(PROFILE_QUESTION, [])
        assert list(questions) == [PROFILE_QUESTION] and not text and not clarify

        for decision in (
            route(query=None, parts=[{"kind": "ordinary", "text": "Подбери упражнения"}]),
            route(query=PROFILE_QUESTION, parts=ordinary),
            route(query=None, parts=ordinary, clarify=True),
        ):
            mock_models(client, decision)
            assert error(lambda: guide.route(message, [])) == ROUTE_ERROR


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
