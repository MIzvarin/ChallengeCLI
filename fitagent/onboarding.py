"""Resumable one-question-at-a-time chat questionnaire; no TUI dependencies."""

import json
import re

from fitagent.domain import (
    GOAL_MAX_LENGTH,
    bmi_warning,
    canonical_sex,
    profile_number,
    validate_birth_date,
    validate_profile,
)
from fitagent.goal_state import initial_state
from fitagent.memory import project
from fitagent.storage import CHAT_SESSION_ERROR, session_matches
from fitagent.training import INVITATION

QUESTIONS = (
    (
        "birth_date",
        "Укажите дату рождения: ГГГГ-ММ-ДД. FitAgent предназначен для взрослых 18–120 лет.",
    ),
    ("height", "Какой у вас рост в сантиметрах? Например: 180."),
    ("weight", "Какой у вас текущий вес в килограммах? Например: 80.5."),
    ("sex", "Выберите пол для оценки параметров питания и тренировок."),
    (
        "goal",
        f"Какова ваша цель? Опишите желаемый результат и срок, если он есть (до {GOAL_MAX_LENGTH} символов).",
    ),
    ("target", "Какой целевой вес в килограммах? Если он не задан, напишите «нет»."),
    (
        "allergies",
        "Есть ли пищевые аллергии или непереносимости? Перечислите их или напишите «нет».",
    ),
    (
        "preferences",
        "Какие продукты вы предпочитаете или исключаете по личному выбору? Опишите или напишите «нет».",
    ),
    (
        "routine",
        "Есть ли привычный режим питания? Опишите частоту, время и особенности или напишите «нет».",
    ),
    (
        "supplements",
        "Какие добавки вы уже принимаете? Укажите названия, известные дозы и частоту или напишите «нет».",
    ),
    (
        "medications",
        "Какие лекарства вы уже принимаете? Укажите названия, известные дозы и частоту или напишите «нет».",
    ),
    (
        "training",
        "Как вы сейчас тренируетесь? Опишите виды занятий и частоту или напишите «нет».",
    ),
    (
        "wake_time",
        "Во сколько вы обычно встаёте? Укажите время в формате ЧЧ:ММ или напишите «нет», если время меняется.",
    ),
)
FACT_FIELDS = {
    "allergies": ("food_restrictions", "reported_allergies", "Аллергии и непереносимости"),
    "preferences": ("food_preferences", "reported_preferences", "Пищевые предпочтения"),
    "routine": ("meal_routine", "reported_routine", "Привычный режим питания"),
    "supplements": ("supplements", "reported_regimen", "Принимаемые добавки"),
    "medications": ("medications", "reported_regimen", "Принимаемые лекарства"),
    "training": ("training_routine", "reported_routine", "Текущий режим тренировок"),
}
FORMATTED_FIELDS = {"birth_date", "height", "weight", "sex", "target", "wake_time"}
FIELD_NAMES = {
    "дата рождения": "birth_date",
    "рост": "height",
    "вес": "weight",
    "пол": "sex",
    "цель": "goal",
    "целевой вес": "target",
    "аллергии": "allergies",
    "предпочтения": "preferences",
    "режим питания": "routine",
    "добавки": "supplements",
    "лекарства": "medications",
    "тренировки": "training",
    "подъём": "wake_time",
}


def validate_wake_time(text):
    if text.casefold() == "нет":
        return None
    if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", text):
        raise ValueError("В поле «Время подъёма» укажите ЧЧ:ММ от 00:00 до 23:59 или «нет».")
    return text


class ChatOnboarding:
    def __init__(self, service):
        self.service, self.store = service, service.store

    def state(self):
        with self.store.connect() as db:
            row = db.execute("SELECT value FROM chat_state WHERE key='onboarding'").fetchone()
        return json.loads(row[0]) if row else None

    def write_state(self, state, *, session=None):
        with self.store.connect() as db:
            if session is not None:
                db.execute("BEGIN IMMEDIATE")
                if not session_matches(db, session):
                    raise ValueError(CHAT_SESSION_ERROR)
            db.execute(
                "INSERT OR REPLACE INTO chat_state VALUES ('onboarding',?)",
                (json.dumps(state, ensure_ascii=False),),
            )

    @staticmethod
    def next_field(state):
        return next((name for name, _ in QUESTIONS if name not in state["answers"]), None)

    def prompt(self, state):
        field = self.next_field(state)
        if field is not None:
            return dict(QUESTIONS)[field]
        return "Ответы собраны. Напишите «сохранить», чтобы повторить проверку. Для исправления: «цель: ...», «аллергии: ...», «лекарства: ...» или название другого поля и новый ответ."

    def start(self, *, session=None):
        if self.store.latest("profiles"):
            return None
        state = self.state()
        if state is None:
            state = {"answers": {}, "sources": {}}
            self.write_state(state, session=session)
            return (
                "Давайте заполним профиль и короткий опрос в чате — по одному вопросу. "
                "Сведения хранятся на сервере. Для ответов и проверок данные передаются в DeepSeek через OpenCode Go. "
                "Неизвестные дозировки не додумываем. Ответы не заменяют врача.\n\n"
                + self.prompt(state)
            )
        return self.prompt(state)

    def validate_answer(self, name, text):
        if name == "wake_time":
            return validate_wake_time(text)
        if name == "goal" and (not text or len(text) > GOAL_MAX_LENGTH):
            raise ValueError(f"Опишите цель (до {GOAL_MAX_LENGTH} символов).")
        if name != "goal" and (not text or len(text) > 500):
            raise ValueError("Введите непустой ответ длиной до 500 символов.")
        if name == "birth_date":
            return validate_birth_date(text, self.service.clock().date())
        if name in {"height", "weight", "target"}:
            if name == "target" and text.casefold() == "нет":
                return None
            label = {"height": "Рост", "weight": "Вес", "target": "Целевой вес"}[name]
            value = profile_number(text, label)
            low, high = (100, 250) if name == "height" else (25, 400)
            if not low <= value <= high:
                raise ValueError(f"{label}: допустимый диапазон от {low} до {high}.")
            return value
        if name == "sex":
            sex = canonical_sex(text)
            if sex is None:
                raise ValueError("Выберите «Мужской» или «Женский» в списке.")
            return sex
        if name in FACT_FIELDS and text.casefold().strip(" .!?") in {"да", "не знаю", "пропустить"}:
            raise ValueError(
                "Сразу опишите подробности или напишите «нет». Для препаратов достаточно названия; неизвестную дозу не придумывайте."
            )
        return text

    def accepts_standalone_answer(self, text):
        state = self.state()
        if state is None:
            return False
        field = self.next_field(state)
        label, separator, value = text.partition(":")
        if separator and FIELD_NAMES.get(label.strip().casefold()) == "goal":
            return len(value.strip()) > GOAL_MAX_LENGTH
        if field == "goal" and len(text) > GOAL_MAX_LENGTH:
            return True
        if field in FACT_FIELDS:
            return text.casefold() == "нет"
        if field in FORMATTED_FIELDS:
            try:
                self.validate_answer(field, text)
            except ValueError:
                return False
            return True
        return False

    def candidate(self, state):
        memory = self.service.memory.repository.load(self.service.clock())
        combined = {
            "journal": [],
            "sources": [],
            "retired": [],
            "notifications": [],
            "activity": [],
        }
        for field, (category, key, label) in FACT_FIELDS.items():
            source = state["sources"][field]
            text = state["answers"][field]
            operation = {
                "action": "upsert",
                "update_mode": "replace",
                "fact_id": None,
                "category": category,
                "key": key,
                "scope": "usual",
                "applicability": "global",
                "topic_id": None,
                "value": {
                    "text": label + ": " + text,
                    "quantity": None,
                    "unit": None,
                    "qualifier": "Со слов пользователя; неуказанные подробности неизвестны",
                },
                "valid_from": None,
                "valid_until": None,
                "valid_until_action": "keep",
                "source_quote": text,
                "clarification": None,
            }
            memory = project(memory, [operation], source, self.service.clock())
            for name in combined:
                combined[name].extend(memory[name])
        memory.update(combined)
        memory["weight_source_message_id"] = state["sources"]["weight"]
        return memory

    def respond(self, text, *, session=None, source_id=None):
        state = self.state()
        if state is None:
            self.start(session=session)
            state = self.state()
        answers = state["answers"]
        original = text
        field = text.split(":", 1)[0].strip().casefold()
        if ":" in text and field in FIELD_NAMES:
            name, text = FIELD_NAMES[field], text.split(":", 1)[1].strip()
            state.pop("warning", None)
            state.pop("warning_shown", None)
        else:
            name = self.next_field(state)
        if name is not None:
            if source_id is not None and name in FORMATTED_FIELDS:
                # The mixed reply can mark the end of a sentence around a formatted value.
                text = text.rstrip(" .;,")
            value = self.validate_answer(name, text)
            if source_id is None:
                source_id = self.store.message(
                    "user", original, self.service.clock(), "onboarding", session=session
                )
            answers[name] = value
            state["sources"][name] = source_id
            self.write_state(state, session=session)
        elif text.casefold() not in {"сохранить", "подтверждаю"}:
            return self.prompt(state)
        if any(key not in answers for key, _ in QUESTIONS):
            return self.prompt(state)
        profile = validate_profile(
            **{
                key: answers[key]
                for key in ("height", "weight", "sex", "birth_date", "goal", "target")
            },
            now=self.service.clock(),
        )
        memory = self.candidate(state)
        if session is not None and memory["session"] != session:
            raise ValueError(CHAT_SESSION_ERROR)
        result = self.service.safety.check(
            "onboarding", answers["goal"], memory, profile, report_only=True
        )
        warning = bmi_warning(profile)
        self.store.save_profile(
            profile,
            self.service.clock(),
            self.service.next_check(),
            warning,
            False,
            memory=memory,
            setup_done=True,
            wake_time=answers["wake_time"],
        )
        notice = (
            "\nПредупреждение безопасности: " + result["description"]
            if result["status"] != "allow"
            else ""
        )
        if warning:
            notice += "\nПроверка цели: " + warning
        return (
            "Профиль и ответы сохранены. Память обновлена: ограничения, предпочтения, режим, добавки, лекарства, тренировки и измерение веса. /profile — просмотр. Цель записана как желаемая, выполнение ещё не разрешено."
            + notice
            + "\n\n"
            + self.service.workflow.describe(initial_state(self.store.latest("goals")["id"]))
            + "\n\n"
            + INVITATION
        )
