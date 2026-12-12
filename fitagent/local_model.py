"""Loopback transport for personal chat and structured model calls."""

import json
from uuid import uuid4

import httpx

from fitagent.domain import token_bound
from fitagent.memory_schema import unique_object
from fitagent.safety_schema import SafetyValidationError, schema_from_safety_messages
from fitagent.tokens import token_count

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
LOCAL_ERROR = (
    "Локальная модель не ответила или не завершила ответ. "
    "Проверьте, что Ollama запущена и модель установлена, затем повторите запрос."
)
CONTEXT_ERROR = "Сообщение и история не помещаются в локальный контекст. Сократите запрос."
CONTEXT_RESERVE = 256
LOCAL_CONTEXT_LIMIT = 65_536
STRUCTURED_OUTPUT_LIMIT = 8192
SAFETY_INPUT_LIMIT = LOCAL_CONTEXT_LIMIT - STRUCTURED_OUTPUT_LIMIT
SAFETY_SUMMARY_PURPOSE = "summarization_for_safety"


def request_size(messages):
    return token_bound(json.dumps(messages, ensure_ascii=False)) + CONTEXT_RESERVE


def ollama_chat(messages, schema, purpose, audit, *, context, output_limit):
    request = {"purpose": purpose, "request_id": str(uuid4()), "model": OLLAMA_MODEL}
    audit("api_request", {**request, "output_limit": output_limit})
    body = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "think": False,
        "truncate": False,
        "shift": False,
        "options": {
            "num_ctx": context,
            "num_predict": output_limit,
            "temperature": 0,
            "seed": 42,
        },
    }
    if schema is not None:
        body["format"] = schema
    try:
        with httpx.Client(timeout=httpx.Timeout(120, connect=5), trust_env=False) as http:
            response = http.post(f"{OLLAMA_URL}/api/chat", json=body)
            response.raise_for_status()
        data = response.json(object_pairs_hook=unique_object)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        audit("api_error", {**request, "status": status})
        raise SafetyValidationError("http_error", http_status=status) from None
    except (httpx.HTTPError, ValueError) as exc:
        audit("api_error", {**request, "type": type(exc).__name__})
        if isinstance(exc, httpx.TimeoutException):
            raise SafetyValidationError("request_timeout") from None
        if isinstance(exc, httpx.HTTPError):
            raise SafetyValidationError("network_error") from None
        raise SafetyValidationError("invalid_json") from None
    if type(data) is not dict:
        raise SafetyValidationError("response_protocol")
    input_tokens = token_count(data.get("prompt_eval_count"))
    audit(
        "api_usage",
        {
            **request,
            "input_tokens": input_tokens,
            "output_tokens": token_count(data.get("eval_count")),
            "context": context,
        },
    )
    if input_tokens is not None and input_tokens + output_limit > context:
        raise SafetyValidationError("context_limit")
    if data.get("done") is not True or data.get("done_reason") != "stop":
        reason = "output_limit" if data.get("done_reason") == "length" else "response_incomplete"
        raise SafetyValidationError(reason)
    message = data.get("message")
    if not isinstance(message, dict) or message.get("tool_calls"):
        raise SafetyValidationError("response_protocol")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise SafetyValidationError("response_empty")
    return content.strip()


class LocalModelClient:
    """Answer personal requests and safety checks through a loopback-only model."""

    model = OLLAMA_MODEL

    def __init__(self, session_id, audit):
        self.session_id, self.audit = session_id, audit

    def generate(self, messages, max_tokens, purpose):
        return self._generate(messages, None, purpose, max_tokens or 4096)

    def generate_structured(self, messages, schema, purpose="memory_extraction"):
        return self._generate(messages, schema, purpose, STRUCTURED_OUTPUT_LIMIT)

    def generate_safety(self, messages, stage):
        return self.generate_structured(
            messages, schema_from_safety_messages(messages), f"safety_{stage}"
        )

    def _generate(self, messages, schema, purpose, output_limit):
        required = request_size(messages) + output_limit
        try:
            if purpose.startswith("safety_") and required > LOCAL_CONTEXT_LIMIT:
                raise SafetyValidationError("context_limit")
            context = 32_768 if required <= 32_768 else LOCAL_CONTEXT_LIMIT
            if purpose == SAFETY_SUMMARY_PURPOSE and required <= 16_384:
                context = 16_384
            return ollama_chat(
                messages, schema, purpose, self.audit, context=context, output_limit=output_limit
            )
        except SafetyValidationError as exc:
            if purpose.startswith("safety_"):
                raise
            reason = exc.diagnostics["reason"]
            raise ValueError(CONTEXT_ERROR if reason == "context_limit" else LOCAL_ERROR) from None
