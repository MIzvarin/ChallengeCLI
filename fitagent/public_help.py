"""Local-first routing for a closed list of public documentation requests."""

import json
from dataclasses import asdict
from time import monotonic

from fitagent.memory_schema import unique_object, validate_shape
from fitagent.provider import CloudConnectionError
from fitagent.rag_answer import format_grounded_answer, grounded_answers
from fitagent.rag_chunks import read_documentation, split_document
from fitagent.rag_search import command_descriptions, command_passage, help_passages

LOCAL_MODE = "Локальный режим"
OFFLINE_MODE = "Офлайн · локальный режим"
CLOUD_LABEL = "**Облачная справка по публичной документации**"
TOPICS = {
    "/help": "Что делает команда /help?",
    "/profile": "Как открыть профиль только для просмотра?",
    "/progress": "Сколько измерений веса показывает /progress?",
    "/tokens": "Что показывает график /tokens по оси Y?",
    "/logs": "Что показывает журнал /logs?",
    "/memory": "Что показывает команда /memory?",
    "/clear": "Какие данные удаляет команда /clear?",
    "/training выход": "Как выйти из согласования тренировок?",
    "/memory history": "Как открыть историю изменений факта?",
}
PUBLIC_REQUESTS = {
    **{command: (command,) for command in TOPICS},
    **{f"что делает команда {command}": (command,) for command in TOPICS},
    **{question.casefold().rstrip("?"): (command,) for command, question in TOPICS.items()},
    "чем отличаются /tokens и /logs": ("/tokens", "/logs"),
    "чем отличаются /profile и /progress": ("/profile", "/progress"),
    "как посмотреть память и историю факта": ("/memory", "/memory history"),
    "как посмотреть и очистить данные fitagent": ("/profile", "/memory", "/clear"),
}
DIRECT_COMMANDS = {"/help", "/profile", "/logs", "/memory", "/clear", "/training выход"}


class PublicHelpFallback:
    """Retry trusted, code-defined questions with public documentation after local validation fails."""

    def __init__(self, cloud_factory, root, audit, *, offline=False):
        self.cloud_factory, self.root, self.audit = cloud_factory, root, audit
        self.offline = offline
        self.unreachable_until = 0

    @property
    def mode(self):
        if self.offline or self.unreachable_until:
            return OFFLINE_MODE
        return f"{LOCAL_MODE} · облачный резерв" if self.cloud_factory else LOCAL_MODE

    def answer(self, text, local_answer, *, failures):
        topics = PUBLIC_REQUESTS.get(" ".join(text.casefold().split()).rstrip("?"))
        if topics is None:
            return None
        questions = {
            TOPICS[topic]: {
                "describe_command": topic if topic in DIRECT_COMMANDS else None,
                "search_query": TOPICS[topic],
            }
            for topic in topics
        }
        local = local_answer(questions, require_all=True)
        if local not in failures:
            self.audit("model_route", {"mode": "local"})
            return local
        if self.cloud_factory is None or self.offline or monotonic() < self.unreachable_until:
            self.audit("model_route", {"mode": "local_unavailable"})
            return local
        try:
            cloud = self._cloud_answer(questions)
        except CloudConnectionError:
            self.unreachable_until = monotonic() + 30
            self.audit("model_route", {"mode": "offline"})
            return local
        except (ValueError, TypeError):
            cloud = None
        self.unreachable_until = 0
        self.audit("model_route", {"mode": "cloud" if cloud else "cloud_unavailable"})
        return f"{CLOUD_LABEL}\n\n{cloud}" if cloud else local

    def _cloud_answer(self, questions):
        # Read public project docs independently of the local index, conversation and model output.
        rows = [
            asdict(row)
            for path, source in read_documentation(self.root).items()
            for row in split_document(path, source, ("markdown",))["markdown"]
        ]
        descriptions = command_descriptions(rows)
        passages = {}
        for question, group in zip(questions, help_passages(rows, questions, lexical_limit=6)):
            command = questions[question]["describe_command"]
            direct = command_passage(descriptions, command) if command else None
            passages[question] = ([direct] if direct else []) + [
                row for row in group if direct is None or row["id"] != direct["id"]
            ]
        client = self.cloud_factory()

        def ask(prompt, payload, schema, purpose):
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]
            raw = client.generate_structured(messages, schema, purpose=f"public_{purpose}")
            data = json.loads(raw, object_pairs_hook=unique_object)
            validate_shape(data, schema)
            return data

        answers = grounded_answers(ask, passages)
        if all(question in answers for question in questions):
            return "\n\n".join(format_grounded_answer(answers[question]) for question in questions)
        return None
