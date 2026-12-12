"""Separate safety checks; no raw safety reasoning is forwarded to chat generation."""

import json

from fitagent.domain import profile_for_model, token_bound
from fitagent.local_model import (
    SAFETY_INPUT_LIMIT,
    SAFETY_SUMMARY_PURPOSE,
    LocalModelClient,
    request_size,
)
from fitagent.memory_layers import inventory_facts
from fitagent.memory_schema import SAFETY_CATEGORIES, version_covers
from fitagent.safety_schema import (
    SAFETY_CONTEXT_ERROR,
    SAFETY_ERROR,
    SAFETY_PROMPT,
    SafetyValidationError,
    parse_safety,
)

SAFETY_SUMMARY_SYSTEM = (
    "Сожми предыдущий разговор для проверки безопасности. Сохрани, к чему относятся "
    "уточнения, все ограничения здоровья, лекарства, числовые данные и последние решения."
)


def safety_rules(snapshot, now):
    return [
        {"rule_id": f"fact:{fact['id']}", "category": fact["category"], "value": fact["value"]}
        for fact in snapshot["facts"] + snapshot["previous_versions"]
        if fact["category"] in SAFETY_CATEGORIES | {"medications", "supplements"}
        and version_covers(fact, now)
    ]


class SafetyBlocked(ValueError):
    """A validated safety verdict blocked the operation."""

    def __init__(self, action, description):
        self.reason = f"{action}\nПричина: {description.strip()}"
        super().__init__(
            self.reason + "\nМожно попросить безопасный вариант или задать другой вопрос. "
            "Если сведения об ограничениях ошибочны, опишите исправление в чате — "
            "его нужно будет подтвердить. Сохранённые данные не изменены."
        )


class SafetyGuard:
    """Fail closed on transport/protocol errors; warnings alone do not block requests."""

    def __init__(self, store, client, clock, *, compact=None):
        self.store, self.client, self.clock = store, client, clock
        self.compact = compact

    def _messages(self, payload):
        user = {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}
        messages = [{"role": "system", "content": SAFETY_PROMPT}, user]
        dialogue = payload["dialogue"]
        if (
            isinstance(self.client, LocalModelClient)
            and self.compact is not None
            and isinstance(dialogue, str)
            and dialogue
            and request_size(messages) > SAFETY_INPUT_LIMIT
        ):
            user["content"] = json.dumps(dict(payload, dialogue=""), ensure_ascii=False)
            remaining = SAFETY_INPUT_LIMIT - request_size(messages)
            if remaining <= 0:
                raise SafetyValidationError("context_limit")
            # Reserve room for JSON escaping in both the payload and the message envelope.
            limit = min(token_bound(dialogue) - 1, remaining // 2)
            history = self.compact(
                dialogue.splitlines(),
                SAFETY_SUMMARY_SYSTEM,
                limit=limit,
                purpose=SAFETY_SUMMARY_PURPOSE,
            )
            user["content"] = json.dumps(dict(payload, dialogue=history), ensure_ascii=False)
        return messages

    def check(
        self,
        stage,
        question,
        snapshot,
        profile,
        draft=None,
        changes=None,
        confirmed=False,
        previous_snapshot=None,
        goal=None,
        dialogue=None,
        report_only=False,
    ):
        if report_only and stage not in {"goal_plan", "onboarding", "goal_proposal"}:
            raise ValueError("Нельзя отключить блокировку для этой проверки безопасности.")
        rules = safety_rules(snapshot, self.clock())
        previous_rules = safety_rules(previous_snapshot, self.clock()) if previous_snapshot else []
        current_rules = {rule["rule_id"]: rule for rule in rules}
        for rule in previous_rules:
            current = current_rules.get(rule["rule_id"])
            if current is not None and current["value"] != rule["value"]:
                # One stable fact number must not collapse old/new safety checks into one.
                rule["rule_id"] = "previous:" + rule["rule_id"].split(":", 1)[1]
        proposed_rules = [
            {
                "rule_id": f"proposed:{index}",
                "category": operation["category"],
                "value": operation["value"],
            }
            for index, operation in enumerate(changes if isinstance(changes, list) else [])
            if operation["category"] in SAFETY_CATEGORIES | {"medications", "supplements"}
            and operation["action"] == "upsert"
        ]
        required_rules = list(
            dict.fromkeys(
                ["system", *(rule["rule_id"] for rule in rules + previous_rules + proposed_rules)]
            )
        )
        payload = {
            "stage": stage,
            "question": question,
            "profile": profile_for_model(profile),
            "goal": goal
            if goal is not None
            else (
                {"text": profile["goal"], "target": profile.get("target")}
                if "goal" in profile
                else self.store.latest("goals")
            ),
            "dialogue": dialogue,
            "rules": rules,
            "draft": draft,
            "changes": changes,
            "confirmed": confirmed,
            "previous_rules": previous_rules,
            "proposed_rules": proposed_rules,
            "context": inventory_facts(snapshot["facts"]),
            "required_rule_ids": required_rules,
        }
        phase = "service_response"
        try:
            raw = self.client.generate_safety(self._messages(payload), stage)
            phase = "contract"
            result = parse_safety(
                raw,
                required_rules,
                exact=True,
            )
        except Exception as exc:
            details = {
                "stage": stage,
                "type": type(exc).__name__,
                "phase": phase,
                "reason": "service_error" if phase == "service_response" else "validation_error",
            }
            if isinstance(exc, SafetyValidationError):
                details.update(exc.diagnostics)
            self.store.event("safety_failed", details, self.clock())
            message = SAFETY_CONTEXT_ERROR if details["reason"] == "context_limit" else SAFETY_ERROR
            raise ValueError(message) from None
        self.store.event(
            "safety_checked", {"stage": stage, "status": result["status"]}, self.clock()
        )
        public = {key: result[key] for key in ("status", "description")}
        if public["status"] == "block" and not report_only:
            action = {
                "onboarding": "Не могу сохранить профиль с такими данными.",
                "changes": "Не могу сохранить это изменение.",
                "response": "Не могу показать подготовленный ответ.",
                "goal_response": "Не могу показать эту оценку цели.",
            }.get(stage, "Не могу выполнить эту просьбу.")
            raise SafetyBlocked(action, public["description"])
        return public
