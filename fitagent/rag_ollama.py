"""Loopback-only Ollama transport for documentation help."""

import json
import os
from pathlib import Path

from fitagent.domain import token_bound
from fitagent.local_model import LOCAL_CONTEXT_LIMIT, OLLAMA_URL, ollama_chat
from fitagent.local_model import OLLAMA_MODEL as OLLAMA_MODEL
from fitagent.memory_schema import unique_object, validate_shape
from fitagent.provider import offline_mode
from fitagent.rag_rerank import ranked_passages, rerank_scores
from fitagent.safety_schema import SafetyValidationError

OLLAMA_EMBEDDINGS = (f"{OLLAMA_URL}/v1/embeddings", "qwen3-embedding:0.6b", "")
OLLAMA_RERANK = "tev1:0.8b-q8_0"
ANSWER_CONTEXT = 8192
ROUTING_CONTEXT = 16384
OUTPUT_LIMIT = 1024
TEMPLATE_RESERVE = 256
OLLAMA_ERROR = "Локальная справка недоступна. Проверьте запуск Ollama и наличие моделей."
FORMAT_ERROR = "Локальная модель не смогла оформить ответ справки. Попробуйте уточнить вопрос."
CORRECTION = " Предыдущий ответ не прошёл проверку. Верни короткий JSON строго по схеме."


def use_ollama_help():
    return (
        offline_mode() or os.environ.get("FITAGENT_MODEL_PROVIDER", "").strip().casefold() != "go"
    )


def ollama_index_path(directory):
    configured = os.environ.get("FITAGENT_OLLAMA_RAG_INDEX_PATH", "").strip()
    return (
        Path(configured).expanduser() if configured else Path(directory) / "ollama" / "rag.sqlite3"
    )


def prompt_fits(prompt, payload, context=ANSWER_CONTEXT):
    return token_bound(json.dumps(payload, ensure_ascii=False)) <= _payload_budget(prompt, context)


def _payload_budget(prompt, context):
    return context - token_bound(prompt) - TEMPLATE_RESERVE - OUTPUT_LIMIT


def routing_history_budget(prompt, message):
    question_bytes = token_bound(json.dumps({"message": message}, ensure_ascii=False))
    context = routing_context(prompt, message)
    return min(6000, _payload_budget(prompt + CORRECTION, context) - question_bytes - 2)


def routing_context(prompt, message):
    minimal = {"message": message, "history": []}
    for context in (ROUTING_CONTEXT, 32_768):
        if prompt_fits(prompt + CORRECTION, minimal, context):
            return context
    return LOCAL_CONTEXT_LIMIT


class OllamaHelp:
    """Run the help stages locally, with constrained JSON and bounded retries."""

    def __init__(self, audit):
        self.audit = audit

    def rerank(self, http, question, passages):
        if not passages:
            return []
        scores = rerank_scores(
            http,
            "",
            question,
            [row["text"] for row in passages],
            audit=self.audit,
            endpoint=f"{OLLAMA_URL}/v1/systemone",
            model=OLLAMA_RERANK,
        )
        # Tev1 scores are not calibrated like Jev's. Use them for ordering and let
        # the grounded answer and verification decide whether a passage supports an answer.
        return ranked_passages(passages, scores, threshold=0.0)

    def structured(self, prompt, payload, schema, purpose, *, validate=None):
        if purpose == "help_route":
            context = routing_context(prompt, payload["message"])
        else:
            context = ROUTING_CONTEXT if purpose == "help_history_summary" else ANSWER_CONTEXT
        for attempt in range(2):
            instruction = prompt + CORRECTION if attempt else prompt
            if not prompt_fits(instruction, payload, context):
                raise ValueError("Вопрос и фрагменты не помещаются в локальный контекст.")
            raw = self._chat(instruction, payload, schema, purpose, context)
            try:
                data = json.loads(raw, object_pairs_hook=unique_object)
                validate_shape(data, schema)
            except (TypeError, ValueError):
                failure = "schema"
            else:
                try:
                    return validate(data) if validate else data
                except (TypeError, ValueError):
                    failure = "validation"
            self.audit("help_format_error", {"purpose": purpose, "failure": failure})
            if attempt == 0:
                self.audit("help_retry", {"purpose": purpose, "reason": "format"})
        raise ValueError(FORMAT_ERROR)

    def _chat(self, prompt, payload, schema, purpose, context):
        try:
            return ollama_chat(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                schema,
                purpose,
                self.audit,
                context=context,
                output_limit=OUTPUT_LIMIT,
            )
        except SafetyValidationError as exc:
            reason = exc.diagnostics["reason"]
            if reason == "context_limit":
                raise ValueError("Вопрос и фрагменты не помещаются в локальный контекст.") from None
            if reason in {"output_limit", "response_incomplete", "response_empty"}:
                return None
            raise ValueError(OLLAMA_ERROR) from None
