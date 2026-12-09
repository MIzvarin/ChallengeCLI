"""Loopback-only Ollama transport for documentation help."""

import json
import os
from pathlib import Path
from uuid import uuid4

import httpx

from fitagent.domain import token_bound
from fitagent.memory_schema import unique_object, validate_shape
from fitagent.rag_rerank import ranked_passages, rerank_scores
from fitagent.tokens import token_count

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_EMBEDDINGS = (f"{OLLAMA_URL}/v1/embeddings", "qwen3-embedding:0.6b", "")
OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_RERANK = "tev1:0.8b-q8_0"
ANSWER_CONTEXT = 8192
ROUTING_CONTEXT = 16384
OUTPUT_LIMIT = 1024
TEMPLATE_RESERVE = 256
OLLAMA_ERROR = "Локальная справка недоступна. Проверьте запуск Ollama и наличие моделей."
FORMAT_ERROR = "Локальная модель не смогла оформить ответ справки. Попробуйте уточнить вопрос."
CORRECTION = " Предыдущий ответ не прошёл проверку. Верни короткий JSON строго по схеме."


def use_ollama_help():
    return os.environ.get("FITAGENT_MODEL_PROVIDER", "").strip().casefold() == "ollama"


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
    return min(6000, _payload_budget(prompt + CORRECTION, ROUTING_CONTEXT) - question_bytes - 2)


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
        context = (
            ROUTING_CONTEXT if purpose in ("help_route", "help_history_summary") else ANSWER_CONTEXT
        )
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
        request = {"purpose": purpose, "request_id": str(uuid4()), "model": OLLAMA_MODEL}
        self.audit("api_request", {**request, "output_limit": OUTPUT_LIMIT})
        body = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "format": schema,
            "stream": False,
            "think": False,
            "truncate": False,
            "shift": False,
            "options": {
                "num_ctx": context,
                "num_predict": OUTPUT_LIMIT,
                "temperature": 0,
                "seed": 42,
            },
        }
        try:
            with httpx.Client(timeout=httpx.Timeout(120, connect=5), trust_env=False) as http:
                response = http.post(f"{OLLAMA_URL}/api/chat", json=body)
                response.raise_for_status()
            data = response.json(object_pairs_hook=unique_object)
            if type(data) is not dict:
                raise ValueError
        except httpx.HTTPStatusError as exc:
            self.audit("api_error", {**request, "status": exc.response.status_code})
            raise ValueError(OLLAMA_ERROR) from None
        except (httpx.HTTPError, ValueError) as exc:
            self.audit("api_error", {**request, "type": type(exc).__name__})
            raise ValueError(OLLAMA_ERROR) from None
        input_tokens = token_count(data.get("prompt_eval_count"))
        output_tokens = token_count(data.get("eval_count"))
        self.audit(
            "api_usage",
            {
                **request,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "context": context,
            },
        )
        if input_tokens is not None and input_tokens + OUTPUT_LIMIT > context:
            raise ValueError("Вопрос и фрагменты не помещаются в локальный контекст.")
        message = data.get("message")
        if (
            data.get("done") is True
            and data.get("done_reason") == "stop"
            and isinstance(message, dict)
        ):
            return message.get("content")
        return None
